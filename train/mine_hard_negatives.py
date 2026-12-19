"""Pass-2 Hard-Negative Miner for Ettin-32M/68M + 2D.

Runs a Pass-1 checkpoint over clean (and mixed) training/pool JSONL screens, finds every record
where ANY non-PII token triggered a false-positive probability >= `--fp-thr`, tags it with
`sample_weight = --weight`, and writes `mined_hard_negatives.jsonl` for Pass-2 fine-tuning!
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from screen_redact.encoding import (
    DEFAULT_BUCKETS,
    build_padded_windows,
    encode_screen_lines,
    resolve_special_ids,
)

from .dataset import align_token_labels, record_to_ordered_lines
from .model import Ettin2DForPII


@torch.no_grad()
def mine_hard_negatives(
    ckpt_dir: Path,
    input_jsonls: list[Path],
    out_jsonl: Path,
    *,
    fp_threshold: float = 0.15,
    sample_weight: float = 3.0,
    max_records: int | None = None,
    device_name: str = "cuda",
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() and device_name == "cuda" else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=True)
    special_ids = resolve_special_ids(tokenizer)
    model, _ = Ettin2DForPII.load_checkpoint(
        ckpt_dir,
        attn_implementation="sdpa" if device.type == "cuda" else "eager",
        map_location="cpu",
    )
    model = model.to(device).eval()

    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    mined: list[dict] = []
    scanned = 0
    by_app: Counter[str] = Counter()
    mined_by_app: Counter[str] = Counter()

    for path in input_jsonls:
        for raw_ln in path.read_text(encoding="utf-8").splitlines():
            if not raw_ln.strip():
                continue
            if max_records is not None and scanned >= max_records:
                break
            rec = json.loads(raw_ln)
            scanned += 1
            app = str(rec.get("app", rec.get("source", "unknown")))
            by_app[app] += 1

            lines, gt_spans, ig_spans = record_to_ordered_lines(rec, augment_rng=None)
            width, height = int(rec["width"]), int(rec["height"])
            encoded = encode_screen_lines(lines, width, height, tokenizer, special_ids)
            n = len(encoded.input_ids)
            if n == 0:
                continue

            labels = align_token_labels(encoded, gt_spans, ig_spans)
            probs = np.zeros((n,), dtype=np.float32)
            windows = build_padded_windows(encoded, special_ids, buckets=DEFAULT_BUCKETS)
            for win in windows:
                ids = torch.from_numpy(win.input_ids).to(device)
                mask = torch.from_numpy(win.attention_mask).to(device)
                boxes = torch.from_numpy(win.bboxes).to(device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = model(ids, mask, boxes)
                win_probs = torch.sigmoid(logits[0].float()).cpu().numpy()
                valid = win.source_positions >= 0
                src = win.source_positions[valid]
                probs[src] = np.maximum(probs[src], win_probs[valid])

            # Check if ANY ground-truth clean token (label == 0) scored >= fp_threshold!
            max_fp = 0.0
            fp_tokens = 0
            for y, p in zip(labels, probs, strict=True):
                if y == 0 and p >= fp_threshold:
                    fp_tokens += 1
                    if p > max_fp:
                        max_fp = float(p)

            if fp_tokens > 0:
                out_rec = dict(rec)
                out_rec["sample_weight"] = float(sample_weight)
                out_rec["mined_max_fp"] = round(max_fp, 4)
                mined.append(out_rec)
                mined_by_app[app] += 1

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in mined:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "scanned": scanned,
        "mined_count": len(mined),
        "mined_rate": round(len(mined) / max(1, scanned), 4),
        "fp_threshold": fp_threshold,
        "sample_weight": sample_weight,
        "per_app": {
            app: {
                "scanned": by_app[app],
                "mined": mined_by_app[app],
                "rate": round(mined_by_app[app] / max(1, by_app[app]), 4),
            }
            for app in sorted(by_app)
        },
    }
    return report


def main():
    parser = argparse.ArgumentParser(description="Mine Pass-2 hard negatives from a Pass-1 checkpoint")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fp-thr", type=float, default=0.15)
    parser.add_argument("--weight", type=float, default=3.0)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    report = mine_hard_negatives(
        args.ckpt,
        args.input,
        args.out,
        fp_threshold=args.fp_thr,
        sample_weight=args.weight,
        max_records=args.max_records,
        device_name=args.device,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
