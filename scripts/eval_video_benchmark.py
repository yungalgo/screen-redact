"""Evaluate the 3-stage screen-redact pipeline against labeled video clips.

Expects a manifest JSON listing clips with relative paths to `video` (.mp4) and
`labels` (.json containing `frames[i] = [{x, y, w, h, visible, category, start, end}]`).
Reports full-exposure leak rate, partial-typing leak rate, clean-frame false positives,
surgical mask area %, and per-frame GPU latency.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from screen_redact.pipeline import ScreenRedactor


def _box_coverage(gt: dict, pred_boxes: tuple[tuple[int, int, int, int], ...]) -> float:
    gx, gy, gw, gh = int(gt["x"]), int(gt["y"]), int(gt["w"]), int(gt["h"])
    if gw <= 0 or gh <= 0:
        return 1.0
    if not pred_boxes:
        return 0.0
    mask = np.zeros((gh, gw), dtype=np.uint8)
    gx1, gy1 = gx + gw, gy + gh
    for px, py, pw, ph in pred_boxes:
        ix0 = max(gx, px)
        iy0 = max(gy, py)
        ix1 = min(gx1, px + pw)
        iy1 = min(gy1, py + ph)
        if ix1 > ix0 and iy1 > iy0:
            mask[iy0 - gy : iy1 - gy, ix0 - gx : ix1 - gx] = 1
    return float(mask.mean())


def evaluate_manifest(
    root_dir: Path,
    manifest_path: Path,
    scanner: ScreenRedactor,
    *,
    partition: str | None = None,
    hold_frames: int = 0,
    max_clips: int | None = None,
) -> dict:
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if partition is not None:
        entries = [e for e in entries if e.get("partition") == partition]
    if max_clips is not None:
        entries = entries[:max_clips]

    scanner._hold_frames = hold_frames

    full_frames = 0
    full_leaked_frames = 0
    full_boxes_total = 0
    full_boxes_cov90 = 0
    full_boxes_cov100 = 0

    partial_frames = 0
    partial_leaked_frames = 0

    clean_clips = 0
    clean_clips_with_fp = 0
    clean_frames = 0
    clean_frames_with_fp = 0
    clean_masked_area_sum = 0.0

    pos_masked_area_sum = 0.0
    pos_frames = 0

    distinct_latencies_ms: list[float] = []
    by_category: dict[str, dict[str, int]] = defaultdict(
        lambda: {"full_frames": 0, "full_leaks": 0, "partial_frames": 0, "partial_leaks": 0}
    )
    clip_reports: list[dict] = []

    for idx, entry in enumerate(entries, start=1):
        video_path = root_dir / entry["video"]
        labels_path = root_dir / entry["labels"]
        label_data = json.loads(labels_path.read_text(encoding="utf-8"))
        gt_frames = label_data["frames"]
        full_val = str(label_data.get("value") or "")
        is_clean_clip = bool(entry.get("clean", False))
        cat = str(entry.get("category", "unknown"))

        scanner.reset()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        prev_frame = None
        prev_boxes: tuple[tuple[int, int, int, int], ...] = ()
        clip_full_leaks = 0
        clip_partial_leaks = 0
        clip_clean_fps = 0
        clip_distinct = 0

        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            h, w = frame.shape[:2]
            frame_area = float(w * h)

            if prev_frame is not None and np.array_equal(frame, prev_frame):
                pred_boxes = prev_boxes
            else:
                t0 = time.perf_counter()
                try:
                    decision = scanner(frame)
                    pred_boxes = decision.boxes
                except ValueError:
                    # Fail closed to full-frame blackout on unreadable/nonuniform error
                    pred_boxes = ((0, 0, w, h),)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                distinct_latencies_ms.append(dt_ms)
                prev_frame = frame.copy()
                prev_boxes = pred_boxes
                clip_distinct += 1

            gts = gt_frames[f_idx] if f_idx < len(gt_frames) else []
            masked_px = sum(bw * bh for _, _, bw, bh in pred_boxes)
            masked_pct = (masked_px / frame_area) * 100.0

            if not gts:
                if is_clean_clip:
                    clean_frames += 1
                    clean_masked_area_sum += masked_pct
                    if pred_boxes:
                        clean_frames_with_fp += 1
                        clip_clean_fps += 1
            else:
                pos_frames += 1
                pos_masked_area_sum += masked_pct
                is_full_frame = any(
                    len(str(g.get("visible", ""))) >= max(1, len(full_val))
                    for g in gts
                )
                coverages = [_box_coverage(g, pred_boxes) for g in gts]
                leaked = any(c < 0.90 for c in coverages)

                if is_full_frame:
                    full_frames += 1
                    by_category[cat]["full_frames"] += 1
                    for c in coverages:
                        full_boxes_total += 1
                        if c >= 0.90:
                            full_boxes_cov90 += 1
                        if c >= 0.999:
                            full_boxes_cov100 += 1
                    if leaked:
                        full_leaked_frames += 1
                        clip_full_leaks += 1
                        by_category[cat]["full_leaks"] += 1
                else:
                    partial_frames += 1
                    by_category[cat]["partial_frames"] += 1
                    if leaked:
                        partial_leaked_frames += 1
                        clip_partial_leaks += 1
                        by_category[cat]["partial_leaks"] += 1

            f_idx += 1
        cap.release()

        if is_clean_clip:
            clean_clips += 1
            if clip_clean_fps > 0:
                clean_clips_with_fp += 1

        clip_reports.append(
            {
                "id": entry["id"],
                "category": cat,
                "mode": entry.get("mode", ""),
                "clean": is_clean_clip,
                "frames": f_idx,
                "distinct_frames": clip_distinct,
                "full_leaks": clip_full_leaks,
                "partial_leaks": clip_partial_leaks,
                "clean_fp_frames": clip_clean_fps,
            }
        )
        print(
            f"[{idx:02d}/{len(entries):02d}] {entry['id']} ({cat}/{entry.get('mode', '')}) "
            f"distinct={clip_distinct} full_leaks={clip_full_leaks} "
            f"partial_leaks={clip_partial_leaks} clean_fp={clip_clean_fps}",
            flush=True,
        )

    lat = sorted(distinct_latencies_ms)
    def _pct(p: float) -> float:
        if not lat:
            return 0.0
        return lat[min(len(lat) - 1, int(len(lat) * p))]

    return {
        "partition": partition,
        "clips": len(entries),
        "full_exposure": {
            "frames": full_frames,
            "leaked_frames": full_leaked_frames,
            "leak_rate": full_leaked_frames / max(1, full_frames),
            "box_cov90_rate": full_boxes_cov90 / max(1, full_boxes_total),
            "box_cov100_rate": full_boxes_cov100 / max(1, full_boxes_total),
        },
        "partial_exposure": {
            "frames": partial_frames,
            "leaked_frames": partial_leaked_frames,
            "leak_rate": partial_leaked_frames / max(1, partial_frames),
        },
        "clean_controls": {
            "clips": clean_clips,
            "clips_with_fp": clean_clips_with_fp,
            "frames": clean_frames,
            "frames_with_fp": clean_frames_with_fp,
            "frame_fp_rate": clean_frames_with_fp / max(1, clean_frames),
            "mean_masked_area_pct": clean_masked_area_sum / max(1, clean_frames),
        },
        "positive_mean_masked_area_pct": pos_masked_area_sum / max(1, pos_frames),
        "distinct_frame_latency_ms": {
            "count": len(lat),
            "p50": round(_pct(0.50), 2),
            "p95": round(_pct(0.95), 2),
            "p99": round(_pct(0.99), 2),
        },
        "by_category": dict(sorted(by_category.items())),
        "clips_detail": clip_reports,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark screen-redact on labeled video clips")
    parser.add_argument("--root", type=Path, required=True, help="Root directory containing manifest & clips")
    parser.add_argument("--manifest", type=Path, default=None, help="Manifest JSON path (default: <root>/manifest.json)")
    parser.add_argument("--partition", type=str, default=None, help="Filter manifest partition (e.g. validation, sealed)")
    parser.add_argument("--model-dir", type=Path, required=True, help="Directory holding PP-OCRv5 ONNX models")
    parser.add_argument("--classifier-dir", type=Path, default=None, help="Directory holding ettin_2d ONNX bundle")
    parser.add_argument("--threshold", type=float, default=None, help="Optional override classifier threshold")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None, help="Write JSON report here")
    args = parser.parse_args()

    cv2.setNumThreads(1)
    manifest = args.manifest or (args.root / "manifest.json")
    scanner = ScreenRedactor(
        args.model_dir,
        device=args.device,
        classifier_dir=args.classifier_dir,
        require_classifier=(args.classifier_dir is not None),
        classifier_threshold=args.threshold,
        hold_frames=0,
    )
    scanner.warm()
    report = evaluate_manifest(
        args.root,
        manifest,
        scanner,
        partition=args.partition,
        max_clips=args.max_clips,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "clips_detail"}, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
