"""Autonomous 4-App + 60 FPS Video HDMI -> RTX 3090 Quality Auditor.

Runs on Windows RTX 3090 against `AVerMedia HD Capture GC573 1` using the exact production
`ScreenRedactor` + `Gate(analyze_frame, ..., resolve=resolve_frame)` pipeline at `FPS=60`
and `delay_ms=90` while the MacBook drives all 4 REAL macOS apps + 60 FPS video playback.

Automatically measures and reports:
  1. Leaks (FN): independent fresh GPU PP-OCRv5 re-scan on painted output PNGs.
  2. False positives (FP): complete table of every exact masked substring (source, score,
     frames) split into `expected_secrets` vs `unexpected_fps`.
  3. Bounding-box vertical bleed: exact pixel overlap of every mask box against every
     unflagged clean OcrLine above/below it + mean mask height / height ratio.
  4. Zero-flicker check: box-count flips, appear/disappear events, and edge jitter (px)
     across every stable hold & 60 FPS video segment.
  5. True 60 FPS video delivery & latency: per-second distinct FPS, overall delivered FPS,
     `p50_ms` / `p95_ms` (`det`, `rec`, `cls`), and `blackouts` (`late` + `overload` + `scan_error`).
  6. Crisp visual artifacts: full-frame `redacted.png` / `debug.png` PLUS native 1:1 zoomed
     crops around masked boxes so box tightness and neighbor cleanliness are 100% visible.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread

import cv2
import numpy as np

from screen_redact.debug_hud import render_debug_overlay
from screen_redact.det import DET_MODEL, Detector
from screen_redact.gate import Gate
from screen_redact.ledger import ocr_fold
from screen_redact.live import (
    FPS,
    GpuClockLock,
    WinTimerResolution,
    load_delay_ms,
    required_env,
    resolve_dshow_index,
)
from screen_redact.pipeline import ScreenRedactor
from screen_redact.publish import HEIGHT, WIDTH
from screen_redact.rec import REC_MODEL, Recognizer


def _matches_any_secret(raw_text: str, folded_secrets: list[str]) -> bool:
    clean = raw_text.strip()
    if not clean:
        return False
    f = ocr_fold(clean)
    if len(f) < 3:
        return False
    for sec in folded_secrets:
        if f in sec or sec in f:
            return True
    # Check partial overlap >= 6 chars (e.g., Maccy ellipsis truncation or 1-char OCR typo)
    if len(f) >= 6:
        for sec in folded_secrets:
            if len(sec) >= 6 and (
                f[:6] in sec
                or f[-6:] in sec
                or SequenceMatcher(None, f, sec).ratio() >= 0.72
            ):
                return True
    return False


def _measure_frame_bleed(lines, spans, boxes):
    """Return list of vertical bleed incidents where a mask box touches an unflagged neighbor line."""
    flagged_lines = {sp.line_index for sp in spans if 0 <= sp.line_index < len(lines)}
    incidents = []
    ratios = []
    for x, y, w, h in boxes:
        y1 = y + h
        x1 = x + w
        # Find best matching flagged source line to compute mask_h / line_h ratio
        best_src_h = None
        for li in flagged_lines:
            r = lines[li].region
            if r.right > x and r.x < x1 and r.bottom > y and r.y < y1:
                best_src_h = r.h if best_src_h is None else min(best_src_h, r.h)
        if best_src_h and best_src_h > 0:
            ratios.append(h / float(best_src_h))

        for idx, ln in enumerate(lines):
            if idx in flagged_lines:
                continue
            nr = ln.region
            if nr.right <= x + 4 or nr.x >= x1 - 4:
                continue
            ov = min(y1, nr.bottom) - max(y, nr.y)
            if ov > 0:
                incidents.append(
                    {
                        "bleed_px": int(ov),
                        "box": [x, y, w, h],
                        "neighbor_box": [nr.x, nr.y, nr.w, nr.h],
                        "neighbor_text": ln.text[:60],
                    }
                )
    return incidents, ratios


def _save_zoom_crop(arr: np.ndarray, boxes, out_path: Path) -> bool:
    """Save a crisp 1:1 native-pixel zoom crop around the densest cluster of masked boxes."""
    if not boxes:
        return False
    # Pick a box near the vertical center of the masked set
    ordered = sorted(boxes, key=lambda b: (b[1], b[0]))
    bx, by, bw, bh = ordered[len(ordered) // 2]
    cx = bx + bw // 2
    cy = by + bh // 2
    crop_w, crop_h = 920, 420
    x0 = max(0, min(WIDTH - crop_w, cx - crop_w // 2))
    y0 = max(0, min(HEIGHT - crop_h, cy - crop_h // 2))
    crop = arr[y0 : y0 + crop_h, x0 : x0 + crop_w]
    cv2.imwrite(str(out_path), crop)
    return True


def main():
    parser = argparse.ArgumentParser(description="Live 4-app + 60fps video Windows RTX 3090 auditor")
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=42.0)
    parser.add_argument("--delay-ms", type=int, default=0)
    args = parser.parse_args()

    plan = json.loads(args.plan_json.read_text(encoding="utf-8"))
    all_secrets: list[str] = [s for s in plan.get("all_secrets", []) if len(s.strip()) >= 5]
    folded_secrets = [ocr_fold(s.strip()) for s in all_secrets]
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
    det_ms_list: list[float] = []
    rec_ms_list: list[float] = []
    cls_ms_list: list[float] = []
    per_sec_frames: dict[int, list[int]] = defaultdict(lambda: [0, 0])  # sec -> [total, distinct_new]
    per_sec_cap: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])  # sec -> [submitted, static_dedup, held_repeat]
    cap_t0 = [0.0]
    late_by_sec: Counter[int] = Counter()
    late_details: list[dict] = []
    slow_frames: list[dict] = []
    frame_log: list[dict] = []
    masked_values: dict[tuple[str, str], dict] = {}
    bleed_incidents: list[dict] = []
    height_ratios: list[float] = []
    mask_heights: list[int] = []
    sampled: list[tuple[int, float, bytes, tuple, tuple]] = []

    with (
        WinTimerResolution(1),
        GpuClockLock(),
        Gate(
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
            hold_last_safe_ms=500,
        ) as gate,
    ):
        cap = cv2.VideoCapture(device_idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError("Could not open DirectShow capture device")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, capture_fps)
        print("[REAL_HIL] CAPTURE_READY", flush=True)

        def capture():
            period = 1.0 / FPS
            min_dt = 0.005 if capture_fps <= FPS else max(0.005, period - 0.004)
            last_cap = 0.0
            fast_motion_streak = 0
            static_streak = 0
            prev_frame = None
            prev_bytes = None
            try:
                while not stopping.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise EOFError("Capture stopped")
                    now = time.monotonic()
                    if last_cap > 0.0 and (now - last_cap) < min_dt:
                        continue
                    last_cap = now
                    if cap_t0[0] == 0.0:
                        cap_t0[0] = now
                    csec = int(now - cap_t0[0])
                    st = scanner.last_stats
                    last_ms = (
                        float(st.get("det_ms", 0.0))
                        + float(st.get("rec_ms", 0.0))
                        + float(st.get("cls_ms", 0.0))
                    )
                    if last_ms >= 16.0:
                        fast_motion_streak = 0
                    cur_max_pending = (
                        2
                        if (
                            fast_motion_streak >= 6
                            and last_ms < 12.0
                            and 7.0 <= gate.in_flight_ms <= 11.5
                            and delay_ms >= 48
                        )
                        else 1
                    )
                    if frame.shape != (HEIGHT, WIDTH, 3) or frame.dtype != "uint8":
                        prev_frame = None
                        prev_bytes = None
                        fast_motion_streak = 0
                        static_streak = 0
                        gate.submit(None)
                    elif (
                        prev_frame is not None
                        and cv2.norm(frame, prev_frame, cv2.NORM_INF) <= 12
                    ):
                        capture_stats["static_dedup"] += 1
                        per_sec_cap[csec][1] += 1
                        static_streak += 1
                        if static_streak >= 3:
                            fast_motion_streak = 0
                        gate.submit(prev_bytes)
                    elif prev_bytes is not None and gate.pending_work >= cur_max_pending:
                        capture_stats["held_repeat"] += 1
                        per_sec_cap[csec][2] += 1
                        static_streak = 0
                        gate.submit_hold()
                    else:
                        prev_bytes = frame.tobytes()
                        prev_frame = np.frombuffer(prev_bytes, np.uint8).reshape(
                            HEIGHT, WIDTH, 3
                        )
                        capture_stats["submitted_new"] += 1
                        per_sec_cap[csec][0] += 1
                        static_streak = 0
                        if last_ms < 16.0:
                            fast_motion_streak += 1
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
                sec_bucket = int(elapsed)
                if packet.status != "checked":
                    late_by_sec[sec_bucket] += 1
                    if len(late_details) < 20:
                        late_details.append(
                            {
                                "t": round(elapsed, 2),
                                "seq": packet.sequence,
                                "status": packet.status,
                                "reused": packet.reused,
                                "over_ms": round(
                                    (packet.released_ns - packet.deadline_ns) / 1e6, 1
                                ),
                                "last_stats": dict(scanner.last_stats),
                            }
                        )
                per_sec_frames[sec_bucket][0] += 1
                if not packet.reused:
                    per_sec_frames[sec_bucket][1] += 1

                if packet.status == "checked":
                    dbg_lines, dbg_spans, dbg_stats = scanner.debug_snapshot(packet.boxes)
                    dirty = int(dbg_stats.get("dirty_tiles", 0))
                    if not packet.reused and packet.analysis_ns > 0:
                        ms = packet.analysis_ns / 1_000_000.0
                        costs_ms.append(ms)
                        if ms >= delay_ms * 0.75 and len(slow_frames) < 20:
                            slow_frames.append({"t": round(elapsed, 2), "ms": round(ms, 1), **dbg_stats})
                        if "det_ms" in dbg_stats:
                            det_ms_list.append(float(dbg_stats["det_ms"]))
                        if "rec_ms" in dbg_stats:
                            rec_ms_list.append(float(dbg_stats["rec_ms"]))
                        if "cls_ms" in dbg_stats:
                            cls_ms_list.append(float(dbg_stats["cls_ms"]))

                    frame_log.append(
                        {
                            "seq": packet.sequence,
                            "t": round(elapsed, 3),
                            "reused": packet.reused,
                            "dirty": dirty,
                            "n_lines": len(dbg_lines),
                            "boxes": [list(b) for b in packet.boxes],
                        }
                    )

                    # Audit values + bleed on every freshly analyzed frame after 1.0s ramp
                    if elapsed >= 1.0 and not packet.reused:
                        for b in packet.boxes:
                            mask_heights.append(b[3])
                        bleeds, ratios = _measure_frame_bleed(dbg_lines, dbg_spans, packet.boxes)
                        height_ratios.extend(ratios)
                        for bl in bleeds:
                            bl["seq"] = packet.sequence
                            bl["t"] = round(elapsed, 2)
                            bleed_incidents.append(bl)
                        for sp in dbg_spans:
                            if 0 <= sp.line_index < len(dbg_lines):
                                txt = dbg_lines[sp.line_index].text[sp.start : sp.end].strip()
                                if not txt:
                                    continue
                                key = (txt, sp.source)
                                rec = masked_values.get(key)
                                if rec is None:
                                    masked_values[key] = {
                                        "text": txt,
                                        "source": sp.source,
                                        "min_score": round(float(sp.score), 3),
                                        "max_score": round(float(sp.score), 3),
                                        "frames": 1,
                                        "line": dbg_lines[sp.line_index].text[:90],
                                    }
                                else:
                                    rec["min_score"] = min(rec["min_score"], round(float(sp.score), 3))
                                    rec["max_score"] = max(rec["max_score"], round(float(sp.score), 3))
                                    rec["frames"] += 1

                    # Sample every 15th frame (~4 Hz at 60fps) for independent OCR leak verification
                    if elapsed >= 1.0 and packet.sequence % 15 == 0:
                        sampled.append(
                            (
                                packet.sequence,
                                round(elapsed, 2),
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
    print(f"[REAL_HIL] Independently OCR-auditing {len(sampled)} redacted frames...", flush=True)

    # Compute flicker metrics over all consecutive frames where line count stays stable (±1)
    # and screen is not mid-transition (steady holds + 60fps video playback!)
    flicker_flips = 0
    flicker_examples: list[dict] = []
    max_edge_jitter = 0
    stable_frames = 0
    for i in range(1, len(frame_log) - 1):
        prev_f, cur_f, next_f = frame_log[i - 1], frame_log[i], frame_log[i + 1]
        # Only evaluate stability when not mid-scene-switch (line count consistent across window)
        if abs(prev_f["n_lines"] - next_f["n_lines"]) > 2:
            continue
        if abs(cur_f["n_lines"] - prev_f["n_lines"]) > 2:
            continue
        if cur_f["dirty"] > 10 and cur_f["n_lines"] != prev_f["n_lines"]:
            continue
        stable_frames += 1
        pb, cb, nb = prev_f["boxes"], cur_f["boxes"], next_f["boxes"]
        if len(pb) == len(nb) and len(cb) != len(pb):
            flicker_flips += 1
            if len(flicker_examples) < 15:
                flicker_examples.append(
                    {
                        "seq": cur_f["seq"],
                        "t": cur_f["t"],
                        "prev_n": len(pb),
                        "cur_n": len(cb),
                        "next_n": len(nb),
                        "dirty": cur_f["dirty"],
                    }
                )
        if len(pb) == len(cb) and cb:
            for b1, b2 in zip(pb, cb, strict=True):
                j = max(
                    abs(b1[0] - b2[0]),
                    abs(b1[1] - b2[1]),
                    abs((b1[0] + b1[2]) - (b2[0] + b2[2])),
                    abs((b1[1] + b1[3]) - (b2[1] + b2[3])),
                )
                if j <= 20:  # same box (not a different row)
                    max_edge_jitter = max(max_edge_jitter, j)

    audit_det = Detector(Path(model_dir) / DET_MODEL, device="cuda")
    audit_rec = Recognizer(Path(model_dir) / REC_MODEL, device="cuda", cache_mib=32, fixed=True)
    audit_det.prime()
    audit_rec.prime()

    leaks: list[dict] = []
    save_idxs = set()
    if sampled:
        n_save = min(14, len(sampled))
        for k in range(n_save):
            save_idxs.add(round(k * (len(sampled) - 1) / max(1, n_save - 1)))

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
            tag = f"hil_t{ts:05.2f}s_s{seq:04d}" + ("_LEAK" if frame_leaks else "")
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
            if boxes:
                _save_zoom_crop(arr, boxes, args.out_dir / f"{tag}_zoom1to1.png")

    expected_masked = []
    unexpected_fps = []
    for rec in sorted(masked_values.values(), key=lambda x: (-x["frames"], -x["max_score"])):
        if _matches_any_secret(rec["text"], folded_secrets):
            expected_masked.append(rec)
        else:
            unexpected_fps.append(rec)

    def _pct(vals: list[float], p: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        return round(s[min(len(s) - 1, int(len(s) * p))], 2)

    fps_timeline = {
        str(sec): {
            "total_fps": tot,
            "distinct_fps": dist,
            "submitted": per_sec_cap[sec][0],
            "static_dedup": per_sec_cap[sec][1],
            "held_repeat": per_sec_cap[sec][2],
        }
        for sec, (tot, dist) in sorted(per_sec_frames.items())
    }
    peak_distinct_fps = max((dist for _tot, dist in per_sec_frames.values()), default=0)
    mean_delivered_fps = round(
        sum(tot for tot, _ in per_sec_frames.values()) / max(1, len(per_sec_frames)), 1
    )

    report = {
        "delay_ms": delay_ms,
        "target_fps": FPS,
        "mean_delivered_fps": mean_delivered_fps,
        "peak_distinct_fps": peak_distinct_fps,
        "frames_total": sum(statuses.values()),
        "statuses": dict(statuses),
        "blackouts": statuses["late"] + statuses["overload"] + statuses["scan_error"] + statuses["missing"],
        "safe_holds": statuses["held"],
        "last_error_type": gate.last_error_type,
        "late_by_sec": dict(sorted(late_by_sec.items())),
        "late_details": late_details,
        "slow_frames": slow_frames,
        "capture_stats": capture_stats,
        "latency_ms": {
            "total_p50": _pct(costs_ms, 0.50),
            "total_p95": _pct(costs_ms, 0.95),
            "total_max": round(max(costs_ms), 1) if costs_ms else 0.0,
            "det_p50": _pct(det_ms_list, 0.50),
            "det_p95": _pct(det_ms_list, 0.95),
            "rec_p50": _pct(rec_ms_list, 0.50),
            "rec_max": round(max(rec_ms_list), 1) if rec_ms_list else 0.0,
            "cls_p50": _pct(cls_ms_list, 0.50),
            "cls_p95": _pct(cls_ms_list, 0.95),
        },
        "leaks": {
            "audited_frames": len(sampled),
            "total_leaks": len(leaks),
            "details": leaks,
        },
        "bbox_quality": {
            "mean_mask_h_px": round(float(np.mean(mask_heights)), 1) if mask_heights else 0.0,
            "max_mask_h_px": max(mask_heights) if mask_heights else 0,
            "mean_h_ratio": round(float(np.mean(height_ratios)), 2) if height_ratios else 0.0,
            "bleed_events": len(bleed_incidents),
            "max_bleed_px": max((b["bleed_px"] for b in bleed_incidents), default=0),
            "bleed_samples": bleed_incidents[:15],
        },
        "flicker": {
            "stable_frames_checked": stable_frames,
            "box_count_flips": flicker_flips,
            "max_static_edge_jitter_px": max_edge_jitter,
            "flip_samples": flicker_examples,
        },
        "value_audit": {
            "expected_secret_hits": len(expected_masked),
            "unexpected_fp_count": len(unexpected_fps),
            "unexpected_fps": unexpected_fps,
            "expected_masked": expected_masked[:30],
        },
        "fps_timeline": fps_timeline,
    }
    (args.out_dir / "real_hil_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Print compact summary without gigantic fps_timeline spam
    summary = {k: v for k, v in report.items() if k != "fps_timeline"}
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
