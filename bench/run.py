"""CLI runner for VibeStreamBench.

Usage:
    python -m bench.run --adapters screen-redact regex-floor --device cpu
    python -m bench.run --adapters screen-redact regex-floor presidio gliner-pii --device cuda --out results.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from screen_redact.live import WinTimerResolution
from screen_redact.trt import GpuClockLock

from .adapters import create_adapter
from .clips import build_clips
from .metrics import DEADLINE_MS, aggregate_scores, clip_manifest_sha256, score_clip
from .schema import BenchClip, RedactorAdapter


def _gpu_info() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,clocks.gr,clocks.mem,pstate", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "none"


def evaluate_adapter(adapter: RedactorAdapter, clips: list[BenchClip], *, deadline_ms: float = DEADLINE_MS) -> dict:
    adapter.warm()
    # Prime on clip 0 frame 0 so lazy GPU kernels/TRT caches are settled before timing
    if clips and clips[0].frames:
        adapter.redact_frame(clips[0].frames[0].bgr)
        adapter.reset()

    clip_scores = []
    all_lats: list[float] = []
    for clip in clips:
        adapter.reset()
        boxes_per_frame = []
        lats = []
        for fr in clip.frames:
            t0 = time.perf_counter()
            boxes = adapter.redact_frame(fr.bgr)
            dt_ms = (time.perf_counter() - t0) * 1e3
            boxes_per_frame.append(boxes)
            lats.append(dt_ms)
            all_lats.append(dt_ms)
        clip_scores.append(score_clip(clip, boxes_per_frame, lats, deadline_ms=deadline_ms))

    return {
        "adapter": adapter.name,
        "summary": aggregate_scores(clip_scores, all_lats, deadline_ms=deadline_ms),
        "clips": [asdict(c) for c in clip_scores],
    }


def format_markdown_table(reports: list[dict]) -> str:
    lines = [
        "| System | Secret Recall | Secret Leak Rate | Clean Word Loss (Clean Clips) | Secret Flickers | E2E `p50` | E2E `p95` | `<= 49 ms` Pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rep in reports:
        s = rep["summary"]
        lines.append(
            f"| **{rep['adapter']}** | `{s['secret_recall_pct']:.2f}%` ({s['secret_instances'] - s['secret_leaked']}/{s['secret_instances']}) "
            f"| `{s['secret_leak_rate_pct']:.2f}%` | `{s['clean_word_loss_clean_clips_pct']:.3f}%` "
            f"| `{s['secret_flickers']}` | `{s['e2e_p50_ms']:.2f} ms` | `{s['e2e_p95_ms']:.2f} ms` | `{s['deadline_49ms_pass_pct']:.1f}%` |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="VibeStreamBench: 2560x1440 live vibecoding stream redaction benchmark")
    p.add_argument("--adapters", nargs="+", default=["screen-redact", "regex-floor"], help="Adapters to evaluate")
    p.add_argument("--clips", nargs="*", default=None, help="Optional clip name prefixes to filter")
    p.add_argument("--model-dir", type=Path, default=Path(os.environ.get("SCREEN_REDACT_MODEL_DIR", "models")))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--gliner-model", default="urchade/gliner_multi_pii-v1")
    p.add_argument("--gliner2-model", default="fastino/gliner2-base-v1")
    p.add_argument("--deadline-ms", type=float, default=DEADLINE_MS)
    p.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = p.parse_args()

    cv2.setNumThreads(4)
    clips = build_clips(args.clips)
    manifest = clip_manifest_sha256(clips)
    total_frames = sum(len(c.frames) for c in clips)
    total_secrets = sum(len(f.secrets) for c in clips for f in c.frames)
    print(f"VibeStreamBench: {len(clips)} clips, {total_frames} frames (2560x1440), {total_secrets} secret instances, manifest={manifest[:12]}")

    reports = []
    ctx = GpuClockLock() if args.device == "cuda" else _NullCtx()
    with WinTimerResolution(1), ctx:
        gpu = _gpu_info() if args.device == "cuda" else "cpu"
        for name in args.adapters:
            print(f"\n==> Evaluating adapter: {name} ({args.device})...", flush=True)
            adapter = create_adapter(name, args.model_dir, device=args.device, gliner_model=args.gliner_model, gliner2_model=args.gliner2_model)
            try:
                rep = evaluate_adapter(adapter, clips, deadline_ms=args.deadline_ms)
                reports.append(rep)
                s = rep["summary"]
                print(
                    f"    recall={s['secret_recall_pct']:.2f}% leak={s['secret_leak_rate_pct']:.2f}% "
                    f"clean_loss={s['clean_word_loss_clean_clips_pct']:.3f}% flickers={s['secret_flickers']} "
                    f"p50={s['e2e_p50_ms']:.2f}ms p95={s['e2e_p95_ms']:.2f}ms <=49ms={s['deadline_49ms_pass_pct']:.1f}%",
                    flush=True,
                )
            finally:
                adapter.close()

    print("\n" + format_markdown_table(reports))

    payload = {
        "benchmark": "VibeStreamBench",
        "version": "1.0",
        "resolution": "2560x1440",
        "manifest_sha256": manifest,
        "platform": platform.platform(),
        "device": args.device,
        "gpu": gpu,
        "results": reports,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report -> {args.out}")


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None


if __name__ == "__main__":
    main()
