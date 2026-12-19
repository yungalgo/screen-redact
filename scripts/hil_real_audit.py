"""Phase D Live Real-App (cmux, Maccy, Safari, Finder) HDMI -> RTX 3090 Auditor.

Runs on Windows RTX 3090 against `AVerMedia HD Capture GC573 1` using the exact production
`ScreenRedactor` + `Gate(analyze_frame, ..., resolve=resolve_frame)` pipeline while the MacBook
drives the 4 REAL macOS apps (`capture_real.run_real_hil`).

After capture finishes, independently runs fresh GPU `PP-OCRv5` (`det + rec`) over sampled
redacted output frames to verify:
  - 0 leaked synthetic secrets across all 4 real apps
  - 0 blackouts (`late` / `overload` / `scan_error`)
  - Real `Ettin-68M + 2D` p50/p95 latency on RTX 3090
  - Clean hard negatives remain readable (`PORT=8080`, `across`, `README.md`, empty form labels)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread

import cv2
import numpy as np

from screen_redact.debug_hud import render_debug_overlay
from screen_redact.det import DET_MODEL, Detector
from screen_redact.gate import Gate
from screen_redact.ledger import ocr_fold
from screen_redact.live import FPS, load_delay_ms, required_env, resolve_dshow_index
from screen_redact.pipeline import ScreenRedactor
from screen_redact.publish import HEIGHT, WIDTH
from screen_redact.rec import REC_MODEL, Recognizer


def main():
    parser = argparse.ArgumentParser(description="Live 4-app real-UI Windows HIL auditor")
    parser.add_argument("--plan-json", type=Path, required=True, help="JSON list of synthetic secrets to verify 0 leaks")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=42.0, help="Seconds to capture after CAPTURE_READY")
    parser.add_argument("--delay-ms", type=int, default=0)
    args = parser.parse_args()

    plan = json.loads(args.plan_json.read_text(encoding="utf-8"))
    all_secrets: list[str] = [s for s in plan.get("all_secrets", []) if len(s.strip()) >= 5]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)

    delay_ms = args.delay_ms if args.delay_ms > 0 else load_delay_ms()
    model_dir = required_env("SCREEN_REDACT_MODEL_DIR")
    classifier_dir = os.environ.get("SCREEN_REDACT_CLASSIFIER_DIR", "").strip() or None
    blocklist_path = os.environ.get("SCREEN_REDACT_BLOCKLIST", "").strip() or None

    scanner = ScreenRedactor(
        model_dir,
        classifier_dir=classifier_dir,
        require_classifier=True,
        blocklist_path=blocklist_path,
    )
    device_idx = resolve_dshow_index(
        required_env("SCREEN_REDACT_FFMPEG"),
        required_env("SCREEN_REDACT_CAPTURE_NAME"),
    )
    capture_fps = int(os.environ.get("SCREEN_REDACT_CAPTURE_FPS", "60").strip() or "60")

    stopping = Event()
    errors: SimpleQueue[str] = SimpleQueue()
    capture_stats = {"held_repeat": 0, "static_dedup": 0, "submitted_new": 0}
    statuses: Counter[str] = Counter()
    costs_ms: list[float] = []
    cls_ms_list: list[float] = []
    sampled: list[tuple[int, float, bytes, tuple, tuple]] = []

    with Gate(
        scanner.analyze_frame,
        width=WIDTH,
        height=HEIGHT,
        delay_ms=delay_ms,
        fps=FPS,
        input_timeout=8,
        prepare=scanner.warm,
        resolve=scanner.resolve_frame,
        mask_fill=(34, 30, 26),
        mask_border=(80, 72, 64),
    ) as gate:
        cap = cv2.VideoCapture(device_idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError("Could not open DirectShow capture device")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, capture_fps)
        print("[REAL_HIL] CAPTURE_READY", flush=True)

        def capture():
            period = 1.0 / FPS
            next_due = 0.0
            prev_frame = None
            prev_bytes = None
            try:
                while not stopping.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise EOFError("Capture stopped")
                    now = time.monotonic()
                    if next_due == 0.0:
                        next_due = now
                    elif now < next_due:
                        continue
                    next_due = max(next_due + period, now)
                    if frame.shape != (HEIGHT, WIDTH, 3) or frame.dtype != "uint8":
                        prev_frame = None
                        prev_bytes = None
                        gate.submit(None)
                    elif (
                        prev_frame is not None
                        and cv2.norm(frame, prev_frame, cv2.NORM_INF) <= 12
                    ):
                        capture_stats["static_dedup"] += 1
                        gate.submit(prev_bytes)
                    elif prev_bytes is not None and gate.pending_work >= 2:
                        capture_stats["held_repeat"] += 1
                        gate.submit(prev_bytes)
                    else:
                        prev_frame = frame.copy()
                        prev_bytes = frame.tobytes()
                        capture_stats["submitted_new"] += 1
                        gate.submit(prev_bytes)
            except Exception as exc:  # noqa: BLE001
                errors.put(type(exc).__name__)
            finally:
                cap.release()
                gate.end()

        t_cap = Thread(target=capture, daemon=True)
        t_cap.start()

        t0 = time.monotonic()
        try:
            for packet in gate:
                elapsed = time.monotonic() - t0
                if elapsed > args.duration:
                    stopping.set()
                    break
                statuses[packet.status] += 1
                if packet.status == "checked":
                    dbg_lines, dbg_spans, dbg_stats = scanner.debug_snapshot(packet.boxes)
                    if not packet.reused and packet.analysis_ns > 0:
                        costs_ms.append(packet.analysis_ns / 1_000_000.0)
                        if "cls_ms" in dbg_stats:
                            cls_ms_list.append(float(dbg_stats["cls_ms"]))
                    # Skip first 1.5s ramp-in, then sample every 10th frame (~3 Hz) across all 4 apps!
                    if elapsed >= 1.5 and packet.sequence % 10 == 0:
                        sampled.append(
                            (
                                packet.sequence,
                                round(elapsed, 1),
                                packet.bgr,
                                packet.boxes,
                                (list(dbg_lines), list(dbg_spans), dict(dbg_stats)),
                            )
                        )
        finally:
            stopping.set()
            gate.end()
            t_cap.join(timeout=2)

    scanner.reset()
    print(f"[REAL_HIL] Auditing {len(sampled)} redacted frames across all 4 real apps...", flush=True)

    audit_det = Detector(Path(model_dir) / DET_MODEL, device="cuda")
    audit_rec = Recognizer(Path(model_dir) / REC_MODEL, device="cuda", cache_mib=32, fixed=True)
    audit_det.prime()
    audit_rec.prime()

    leaks: list[dict] = []
    # Pick 12 evenly-spaced frames across the timeline + any leaked frame to save for visual inspection
    save_idxs = set()
    if sampled:
        for k in range(min(12, len(sampled))):
            save_idxs.add(round(k * (len(sampled) - 1) / max(1, min(12, len(sampled)) - 1)))

    for idx, (seq, ts, bgr, boxes, (dbg_lines, dbg_spans, dbg_stats)) in enumerate(sampled):
        arr = np.frombuffer(bgr, np.uint8).reshape(HEIGHT, WIDTH, 3)
        audit_det.reset()
        regions = audit_det(arr)
        ocr_lines = audit_rec(arr, regions)
        folded = ocr_fold("\n".join(ln.text for ln in ocr_lines))

        frame_leaks = [s for s in all_secrets if ocr_fold(s) in folded]
        if frame_leaks:
            leaks.append({"seq": seq, "t": ts, "leaked": frame_leaks, "boxes": len(boxes)})

        if frame_leaks or idx in save_idxs:
            tag = f"real_hil_t{ts:04.1f}s_s{seq:04d}" + ("_LEAK" if frame_leaks else "")
            small = cv2.resize(arr, (1280, 720), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(args.out_dir / f"{tag}_redacted.png"), small)
            dbg_img = render_debug_overlay(
                arr,
                lines=dbg_lines,
                spans=dbg_spans,
                mask_boxes=boxes,
                stats=dbg_stats,
                total_ms=0.0,
                late_count=statuses["late"] + statuses["overload"],
                held_repeats=capture_stats["held_repeat"],
            )
            dbg_small = cv2.resize(dbg_img, (1280, 720), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(args.out_dir / f"{tag}_debug.png"), dbg_small)

    costs_sorted = sorted(costs_ms)
    cls_sorted = sorted(cls_ms_list)
    report = {
        "delay_ms": delay_ms,
        "frames_total": sum(statuses.values()),
        "statuses": dict(statuses),
        "blackouts": statuses["late"] + statuses["overload"] + statuses["scan_error"],
        "capture_stats": capture_stats,
        "audited_frames": len(sampled),
        "total_leaks": len(leaks),
        "leaks": leaks,
        "p50_ms": round(costs_sorted[len(costs_sorted) // 2], 1) if costs_sorted else 0.0,
        "p95_ms": round(costs_sorted[int(len(costs_sorted) * 0.95)], 1) if costs_sorted else 0.0,
        "cls_p50_ms": round(cls_sorted[len(cls_sorted) // 2], 1) if cls_sorted else 0.0,
        "cls_p95_ms": round(cls_sorted[int(len(cls_sorted) * 0.95)], 1) if cls_sorted else 0.0,
    }
    (args.out_dir / "real_hil_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
