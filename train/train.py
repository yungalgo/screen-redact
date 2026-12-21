"""Training, knowledge distillation, span-level leak evaluation, and threshold calibration."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from screen_redact.encoding import (
    DEFAULT_BUCKETS,
    build_padded_windows,
    encode_screen_lines,
    probs_to_spans,
    resolve_special_ids,
)

from .dataset import ScreenPIIDataset, make_collate_fn, record_to_ordered_lines
from .model import DEFAULT_BACKBONE, Ettin2DForPII, recall_weighted_focal_bce


@torch.no_grad()
def evaluate_span_metrics(
    model: Ettin2DForPII,
    eval_path: Path,
    tokenizer,
    device: torch.device,
    *,
    thresholds: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70),
    max_screens: int | None = None,
) -> dict:
    model.eval()
    sids = resolve_special_ids(tokenizer)
    records = [json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()][:max_screens]
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    cached = []

    for rec in records:
        lines, gt_spans, _ = record_to_ordered_lines(rec)
        enc = encode_screen_lines(lines, int(rec["width"]), int(rec["height"]), tokenizer, sids)
        probs = np.zeros((len(enc.input_ids),), dtype=np.float32)
        if len(enc.input_ids) > 0:
            for win in build_padded_windows(enc, sids, buckets=DEFAULT_BUCKETS):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = model(
                        torch.from_numpy(win.input_ids).to(device),
                        torch.from_numpy(win.attention_mask).to(device),
                        torch.from_numpy(win.bboxes).to(device),
                    )
                wp = torch.sigmoid(logits[0].float()).cpu().numpy()
                valid = win.source_positions >= 0
                src = win.source_positions[valid]
                probs[src] = np.maximum(probs[src], wp[valid])
        cached.append((lines, gt_spans, enc, probs, str(rec.get("app", rec.get("source", "unknown")))))

    sweep = []
    for thr in thresholds:
        tot_gt = miss_gt = part_gt = c_scr = c_scr_fp = c_ln = c_ln_fp = 0
        per_app: dict[str, dict[str, int]] = {}
        for lines, gt_spans, enc, probs, app in cached:
            st = per_app.setdefault(app, {"gt": 0, "missed": 0, "clean_screens": 0, "clean_screen_fps": 0, "clean_lines": 0, "clean_line_fps": 0})
            preds = probs_to_spans(lines, enc, probs, threshold=thr, expand_subwords=True)
            p_by_line: dict[int, list[tuple[int, int]]] = {}
            for sp in preds:
                p_by_line.setdefault(sp.line_index, []).append((sp.start, sp.end))
            if not any(gt_spans):
                c_scr += 1
                st["clean_screens"] += 1
                if preds:
                    c_scr_fp += 1
                    st["clean_screen_fps"] += 1
            for li, lgt in enumerate(gt_spans):
                lp = p_by_line.get(li, [])
                if not lgt:
                    c_ln += 1
                    st["clean_lines"] += 1
                    if lp:
                        c_ln_fp += 1
                        st["clean_line_fps"] += 1
                    continue
                for gs, ge, _ in lgt:
                    tot_gt += 1
                    st["gt"] += 1
                    if not any(ps < ge and pe > gs for ps, pe in lp):
                        miss_gt += 1
                        st["missed"] += 1
                    if not any(ps <= gs and pe >= ge for ps, pe in lp):
                        part_gt += 1
        sweep.append({
            "threshold": thr,
            "total_gt_spans": tot_gt,
            "missed_span_rate": miss_gt / max(1, tot_gt),
            "partial_leak_rate": part_gt / max(1, tot_gt),
            "clean_screen_fp_rate": c_scr_fp / max(1, c_scr),
            "clean_line_fp_rate": c_ln_fp / max(1, c_ln),
            "per_app": {
                k: {
                    "missed_rate": round(v["missed"] / max(1, v["gt"]), 4),
                    "clean_screen_fp": round(v["clean_screen_fps"] / max(1, v["clean_screens"]), 4),
                    "clean_line_fp": round(v["clean_line_fps"] / max(1, v["clean_lines"]), 4),
                    "gt": v["gt"],
                    "clean_screens": v["clean_screens"],
                }
                for k, v in sorted(per_app.items())
            },
        })

    ok = [r for r in sweep if r["missed_span_rate"] <= 0.005]
    best = max(ok, key=lambda r: (-r["clean_line_fp_rate"], r["threshold"])) if ok else min(sweep, key=lambda r: (r["missed_span_rate"], r["partial_leak_rate"], r["clean_line_fp_rate"]))
    return {"best": best, "sweep": sweep}


def train(args: argparse.Namespace):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    attn = "sdpa" if device.type == "cuda" else "eager"

    if args.resume is not None:
        tokenizer = AutoTokenizer.from_pretrained(args.resume, use_fast=True)
        model, _ = Ettin2DForPII.load_checkpoint(args.resume, attn_implementation=attn, map_location="cpu")
        model = model.to(device)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
        model = Ettin2DForPII.from_pretrained_backbone(args.backbone, coord_dim=args.coord_dim, dropout=args.dropout, attn_implementation=attn).to(device)
    sids = resolve_special_ids(tokenizer)

    teacher = None
    if args.teacher is not None:
        teacher, _ = Ettin2DForPII.load_checkpoint(args.teacher, attn_implementation=attn, map_location="cpu")
        teacher = teacher.to(device).eval()
        teacher.requires_grad_(False)

    ds = ScreenPIIDataset([args.data / "train.jsonl", *args.extra_train], tokenizer, max_length=args.max_length, augment=True, seed=args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=(device.type == "cuda"), collate_fn=make_collate_fn(sids.pad_id), drop_last=True)

    enc_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
    adp_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": args.lr, "weight_decay": 0.01}, {"params": adp_p, "lr": args.lr * 3.0, "weight_decay": 0.01}])

    total_steps = max(1, len(loader) // args.grad_accum) * args.epochs
    warmup = max(10, int(0.06 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(args.out)
    best_score, best_meta = float("inf"), {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run_loss = time.monotonic(), 0.0
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, start=1):
            ids, mask, boxes, labels, sw = (batch[k].to(device, non_blocking=True) for k in ("input_ids", "attention_mask", "bboxes", "labels", "sample_weights"))
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(ids, mask, boxes)
                gt_loss = recall_weighted_focal_bce(logits, labels, pos_weight=args.pos_weight, gamma=args.focal_gamma, sample_weights=sw)
                if teacher is not None and args.distill_alpha > 0.0 and (valid := labels >= 0).any():
                    with torch.no_grad():
                        t_logits = teacher(ids, mask, boxes)
                    temp = float(args.distill_temp)
                    kd = F.binary_cross_entropy_with_logits(logits[valid].float() / temp, torch.sigmoid(t_logits[valid].float() / temp)) * (temp * temp)
                    loss = ((1.0 - args.distill_alpha) * gt_loss + args.distill_alpha * kd) / args.grad_accum
                else:
                    loss = gt_loss / args.grad_accum
            scaler.scale(loss).backward()
            run_loss += float(loss.item()) * args.grad_accum
            if step % args.grad_accum == 0 or step == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if step % 200 == 0:
                print(f"epoch={epoch} step={step}/{len(loader)} loss={run_loss / step:.4f} lr={sched.get_last_lr()[0]:.2e}", flush=True)

        val_rep = evaluate_span_metrics(model, args.data / "val.jsonl", tokenizer, device, max_screens=args.eval_limit)
        bv = val_rep["best"]
        print(f"[Epoch {epoch}/{args.epochs}] time={time.monotonic() - t0:.1f}s loss={run_loss / max(1, len(loader)):.4f} thr={bv['threshold']:.2f} miss={bv['missed_span_rate']:.4%} part={bv['partial_leak_rate']:.4%} lFP={bv['clean_line_fp_rate']:.4%} sFP={bv['clean_screen_fp_rate']:.4%}", flush=True)
        score = bv["missed_span_rate"] * 100.0 + bv["partial_leak_rate"] * 10.0 + bv["clean_line_fp_rate"]
        if score < best_score:
            best_score = score
            best_meta = {"threshold": bv["threshold"], "buckets": list(DEFAULT_BUCKETS), "cls_id": sids.cls_id, "sep_id": sids.sep_id, "pad_id": sids.pad_id, "newline_id": sids.newline_id, "best_epoch": epoch, "val_metrics": bv}
            model.save_checkpoint(args.out, backbone_name=args.backbone, extra_meta=best_meta)
            (args.out / "val_sweep.json").write_text(json.dumps(val_rep, indent=2), encoding="utf-8")

    if (test_path := args.data / "test.jsonl").is_file() and best_meta:
        best_model, _ = Ettin2DForPII.load_checkpoint(args.out, attn_implementation=attn)
        thr = float(best_meta["threshold"])
        tr = evaluate_span_metrics(best_model.to(device), test_path, tokenizer, device, thresholds=(thr,))["sweep"][0]
        print(f"[TEST @ thr={thr:.2f}] miss={tr['missed_span_rate']:.4%} part={tr['partial_leak_rate']:.4%} lFP={tr['clean_line_fp_rate']:.4%} sFP={tr['clean_screen_fp_rate']:.4%}", flush=True)
        (args.out / "test_metrics.json").write_text(json.dumps(tr, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="Train Ettin + 2D BBox PII classifier")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--teacher", type=Path, default=None)
    p.add_argument("--distill-alpha", type=float, default=0.4)
    p.add_argument("--distill-temp", type=float, default=2.0)
    p.add_argument("--extra-train", type=Path, action="append", default=[])
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--coord-dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--pos-weight", type=float, default=2.5)
    p.add_argument("--focal-gamma", type=float, default=1.5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--eval-limit", type=int, default=None)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())


if __name__ == "__main__":
    main()
