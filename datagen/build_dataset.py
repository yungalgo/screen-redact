"""CLI entry point for building Dataset v2 (JSONL + optional rendered PNGs / GPU OCR alignment)."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from .identities import IdentityFactory
from .render import align_ocr_to_ground_truth, render_screen_image
from .screens import generate_screen


def build_split(
    out_dir: Path,
    split: str,
    count: int,
    seed: int,
    *,
    render_preview: int = 0,
    ocr_align_count: int = 0,
    model_dir: Path | None = None,
    device: str = "cuda",
) -> dict:
    rng = random.Random(seed)
    factory = IdentityFactory(split, rng)

    detector = None
    recognizer = None
    if ocr_align_count > 0:
        if model_dir is None:
            raise ValueError("--model-dir is required when --ocr-align > 0")
        from screen_redact.det import DET_MODEL, Detector
        from screen_redact.rec import REC_MODEL, Recognizer

        detector = Detector(model_dir / DET_MODEL, device=device)
        recognizer = Recognizer(
            model_dir / REC_MODEL,
            device=device,
            fixed=(device == "cuda"),
        )
        detector.prime()
        recognizer.prime()

    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "preview" / split
    if render_preview > 0:
        preview_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = out_dir / f"{split}.jsonl"
    layout_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    clean_screens = 0
    total_lines = 0
    total_spans = 0

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for i in range(count):
            use_real_ocr = i < ocr_align_count
            screen = generate_screen(
                f"{split}_{i:06d}",
                split,
                factory,
                rng,
                apply_ocr_noise=(not use_real_ocr),
            )

            if use_real_ocr and detector is not None and recognizer is not None:
                from screen_redact.ordering import order_lines

                img, gt_boxes = render_screen_image(screen, draw_gt_boxes=False)
                bgr = np.asarray(img)[:, :, ::-1].copy()
                detector.reset()
                regions = detector(bgr)
                ocr_lines = order_lines(
                    recognizer(bgr, regions), screen.width, screen.height, merge_words=True
                )
                screen = align_ocr_to_ground_truth(screen, ocr_lines, gt_boxes)

            if i < render_preview:
                vis_img, _ = render_screen_image(screen, draw_gt_boxes=True)
                vis_img.save(preview_dir / f"{screen.screen_id}_{screen.layout}.png")

            rec = screen.to_record()
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

            layout_counts[screen.layout] += 1
            total_lines += len(screen.lines)
            screen_spans = 0
            for ln in screen.lines:
                for sp in ln.spans:
                    category_counts[sp.category] += 1
                    screen_spans += 1
            total_spans += screen_spans
            if screen_spans == 0:
                clean_screens += 1

    return {
        "split": split,
        "screens": count,
        "clean_screens": clean_screens,
        "ocr_aligned_screens": min(count, ocr_align_count),
        "total_lines": total_lines,
        "total_spans": total_spans,
        "layouts": dict(sorted(layout_counts.items())),
        "categories": dict(sorted(category_counts.items())),
    }


def main():
    parser = argparse.ArgumentParser(description="Build synthetic Dataset v2 for screen-redact")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--train", type=int, default=40000, help="Number of training screens")
    parser.add_argument("--val", type=int, default=4000, help="Number of validation screens")
    parser.add_argument("--test", type=int, default=4000, help="Number of test screens")
    parser.add_argument("--seed", type=int, default=20261219, help="Base deterministic seed")
    parser.add_argument("--preview", type=int, default=0, help="Render N annotated PNG previews per split")
    parser.add_argument(
        "--ocr-align-train",
        type=int,
        default=0,
        help="Run real PaddleOCR v5 alignment on the first N training screens (GPU recommended)",
    )
    parser.add_argument(
        "--ocr-align-eval",
        type=int,
        default=0,
        help="Run real PaddleOCR v5 alignment on the first N val/test screens",
    )
    parser.add_argument("--model-dir", type=Path, default=None, help="Directory holding PP-OCRv5 ONNX models")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    manifest = {
        "version": "v2",
        "seed": args.seed,
        "splits": {},
    }
    specs = (
        ("train", args.train, args.seed + 1, args.ocr_align_train),
        ("val", args.val, args.seed + 2, args.ocr_align_eval),
        ("test", args.test, args.seed + 3, args.ocr_align_eval),
    )
    for split, count, seed, align_n in specs:
        if count <= 0:
            continue
        stats = build_split(
            args.out,
            split,
            count,
            seed,
            render_preview=args.preview,
            ocr_align_count=align_n,
            model_dir=args.model_dir,
            device=args.device,
        )
        manifest["splits"][split] = stats
        print(
            f"[{split}] screens={stats['screens']} clean={stats['clean_screens']} "
            f"lines={stats['total_lines']} spans={stats['total_spans']} "
            f"ocr_aligned={stats['ocr_aligned_screens']}"
        )

    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote Dataset v2 manifest to {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
