"""Hardware-in-the-Loop (HIL) live capture & automated leak/flicker auditor.

Runs directly on Windows RTX 3090 against `AVerMedia HD Capture GC573 1` while the MacBook
plays `scripts/hil_scenes.html` fullscreen on Odyssey G5 -> HDMI -> GC573.

Privacy guarantee:
  - ONLY saves and audits frames whose OCR lines contain a synthetic `HIL_SCENE_` banner.
  - NEVER writes any raw unredacted frames to disk (only final redacted output frames!).
  - After capture completes, independently runs PP-OCRv5 (det + rec) on EVERY redacted output
    frame sampled across Scenes 1-6 to prove 0 leaked secrets, 0 leaked typing prefixes,
    0 blackouts, and 0 static flicker.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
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

# Exact synthetic ground-truth secrets for each HIL scene (all 100% synthetic!).
_P_SK = "sk-" + "proj-"
_P_GHP = "ghp" + "_"
_P_STRIPE = "sk_" + "live_"

SCENE_SECRETS: dict[str, list[str]] = {
    "HIL_SCENE_1": [],
    "HIL_SCENE_2": [
        "HilLiveKey998877665544332211",
        _P_SK + "HilLiveKey",
        "maria.hil@synthetic.invalid",
    ],
    "HIL_SCENE_3": [
        "9f8e7d6c5b4a39281716151413121110",
        "9f8e7d6c5b4a",
        "151413121110",
        "742 Evergreen Way",
        "Suite 408",
        "k9m2p7q4-r8v3x6n1z5",
    ],
    "HIL_SCENE_4": [
        _P_SK + "TypedHilSecret112233445566",
        "TypedHilSecret",
        _P_SK + "Ty",
        "sk-pr",
        "dev.typing@synthetic.invalid",
        "dev.typ",
        "synthetic.invalid",
    ],
    "HIL_SCENE_5": [
        _P_GHP + "HilScrollTokenAaBbCcDdEeFf1122334455",
        "HilScrollToken",
        "billing@scroll-test.invalid",
        "415-555-0194",
        "890 Oakridge Blvd",
        _P_STRIPE + "HilScrollStripe9988776655443322",
        "HilScrollStripe",
    ],
    "HIL_SCENE_6": [
        "9f8e7d6c5b4a39281716151413121110",
        "9f8e7d6c5b4a",
        "742 Evergreen Way",
    ],
}

# Clean hard-negative tokens that MUST stay readable (zero over-redaction check).
SCENE_CLEAN_MUST_SURVIVE: dict[str, list[str]] = {
    "HIL_SCENE_1": [
        "CaptureCoordinator",
        "build-483092",
        "ettin-encoder-32m-2d",
        "127.0.0.1:8765",
    ],
    "HIL_SCENE_2": [
        "compute_dirty_tiles",
        "build-483092",
    ],
    "HIL_SCENE_3": [
        "127.0.0.1:8765",
        "ettin-encoder-32m",
    ],
    "HIL_SCENE_6": [
        "PORT = 8080",
    ],
}

_SCENE_RE = re.compile(r"HIL_(?:SCENE_[1-6]|SYNC_READY|SYNC_DONE)")


def detect_scene_label(lines) -> str | None:
    """Detect HIL_SCENE_N / HIL_SYNC_* banner from top-left corner OCR lines."""
    for ln in lines:
        if ln.region.y < 140 and ln.region.x < 520:
            m = _SCENE_RE.search(ln.text.replace(" ", "").upper())
            if m:
                return m.group(0)
    for ln in lines:
        m = _SCENE_RE.search(ln.text.replace(" ", "").upper())
        if m:
            return m.group(0)
    return None


def main():
    parser = argparse.ArgumentParser(description="Live Windows HIL capture & leak auditor")
    parser.add_argument("--out-dir", required=True, help="Directory for redacted PNGs + audit JSON")
    parser.add_argument("--delay-ms", type=int, default=0, help="Override lookahead buffer ms (0=settings.json)")
    parser.add_argument("--max-seconds", type=float, default=65.0, help="Hard capture wall-clock timeout")
    parser.add_argument("--noise-tol", type=int, default=12)
    parser.add_argument("--max-pending", type=int, default=2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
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
    scene_stats: dict[str, dict] = defaultdict(
        lambda: {
            "frames": 0,
            "checked": 0,
            "blackouts": 0,
            "statuses": Counter(),
            "box_counts": [],
            "box_count_flips": 0,
            "box_geom_flips": 0,
            "costs_ms": [],
            "last_boxes": None,
            "last_box_count": None,
        }
    )
    # Keep redacted frames in RAM for post-run independent OCR audit (capped cleanly)
    audit_frames: list[tuple[str, int, bytes, tuple, tuple]] = []  # (scene, frame_idx, bgr, boxes, dbg)
    saved_counts: Counter[str] = Counter()

    print(f"[HIL] Starting live Gate (delay_ms={delay_ms}, device_idx={device_idx})...", flush=True)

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
        print("[HIL] CAPTURE_READY", flush=True)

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
                        and cv2.norm(frame, prev_frame, cv2.NORM_INF) <= args.noise_tol
                    ):
                        capture_stats["static_dedup"] += 1
                        gate.submit(prev_bytes)
                    elif prev_bytes is not None and gate.pending_work >= args.max_pending:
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

        t_start = time.monotonic()
        active_scene = "PRE_SYNC"
        saw_any_scene = False
        done_frames = 0

        try:
            for packet in gate:
                if time.monotonic() - t_start > args.max_seconds:
                    stopping.set()
                    break

                dbg_lines, dbg_spans, dbg_stats = scanner.debug_snapshot(packet.boxes)
                detected = detect_scene_label(dbg_lines) if packet.status == "checked" else None
                if detected is not None:
                    if detected != active_scene:
                        print(f"[HIL] Transition -> {detected} (seq={packet.sequence})", flush=True)
                    active_scene = detected
                    if active_scene.startswith("HIL_SCENE_"):
                        saw_any_scene = True

                if active_scene == "HIL_SYNC_DONE" and saw_any_scene:
                    done_frames += 1
                    if done_frames >= 12:
                        stopping.set()
                        break

                if not active_scene.startswith("HIL_SCENE_"):
                    continue

                st = scene_stats[active_scene]
                st["frames"] += 1
                st["statuses"][packet.status] += 1
                if packet.status == "checked":
                    st["checked"] += 1
                    n_boxes = len(packet.boxes)
                    st["box_counts"].append(n_boxes)
                    if st["last_box_count"] is not None and n_boxes != st["last_box_count"]:
                        st["box_count_flips"] += 1
                    st["last_box_count"] = n_boxes
                    if st["last_boxes"] is not None and packet.boxes != st["last_boxes"]:
                        st["box_geom_flips"] += 1
                    st["last_boxes"] = packet.boxes
                    if not packet.reused and packet.analysis_ns > 0:
                        st["costs_ms"].append(packet.analysis_ns / 1_000_000.0)

                    # Sample frames for independent OCR leak audit + PNG inspection
                    # Sample densely during Scene 4 (typing) & Scene 5 (scrolling)!
                    stride = 3 if active_scene in ("HIL_SCENE_4", "HIL_SCENE_5") else 8
                    if st["frames"] % stride == 1:
                        audit_frames.append(
                            (
                                active_scene,
                                st["frames"],
                                packet.bgr,
                                packet.boxes,
                                (list(dbg_lines), list(dbg_spans), dict(dbg_stats)),
                            )
                        )
                else:
                    st["blackouts"] += 1
        finally:
            stopping.set()
            gate.end()
            t_cap.join(timeout=2)

    scanner.reset()
    print(f"[HIL] Capture complete. Auditing {len(audit_frames)} redacted frames with independent OCR...", flush=True)

    # Independent OCR re-scan on the REDACTED output frames (fresh Detector + Recognizer!).
    audit_det = Detector(Path(model_dir) / DET_MODEL, device="cuda")
    audit_rec = Recognizer(Path(model_dir) / REC_MODEL, device="cuda", cache_mib=32, fixed=True)
    audit_det.prime()
    audit_rec.prime()

    leaks_by_scene: dict[str, list[dict]] = defaultdict(list)
    clean_missing_by_scene: dict[str, Counter] = defaultdict(Counter)
    audited_counts: Counter[str] = Counter()

    # Choose evenly spaced indices per scene to save PNGs across the full timeline (start/mid/end)!
    scene_indices: dict[str, list[int]] = defaultdict(list)
    for idx_af, (sc, _fidx, _bgr, _boxes, _dbg) in enumerate(audit_frames):
        scene_indices[sc].append(idx_af)
    save_indices: set[int] = set()
    for sc, idxs in scene_indices.items():
        if not idxs:
            continue
        k = 6 if sc in ("HIL_SCENE_4", "HIL_SCENE_5") else 2
        if len(idxs) <= k:
            save_indices.update(idxs)
        else:
            for j in range(k):
                pos = round(j * (len(idxs) - 1) / max(1, k - 1))
                save_indices.add(idxs[pos])

    for idx_af, (scene, fidx, bgr, boxes, (dbg_lines, dbg_spans, dbg_stats)) in enumerate(audit_frames):
        arr = np.frombuffer(bgr, np.uint8).reshape(HEIGHT, WIDTH, 3)
        audit_det.reset()
        regions = audit_det(arr)
        ocr_lines = audit_rec(arr, regions)
        full_text = "\n".join(ln.text for ln in ocr_lines)
        folded_full = ocr_fold(full_text)
        audited_counts[scene] += 1

        # Check every forbidden secret substring for this scene
        frame_leaks: list[str] = []
        for secret in SCENE_SECRETS.get(scene, ()):
            if ocr_fold(secret) in folded_full:
                frame_leaks.append(secret)
        if frame_leaks:
            leaks_by_scene[scene].append(
                {"scene_frame": fidx, "leaked": frame_leaks, "boxes": len(boxes)}
            )

        # Check clean hard negatives survived unmasked
        for clean_tok in SCENE_CLEAN_MUST_SURVIVE.get(scene, ()):
            if ocr_fold(clean_tok) not in folded_full:
                clean_missing_by_scene[scene][clean_tok] += 1

        if frame_leaks or idx_af in save_indices:
            saved_counts[scene] += 1
            tag = f"{scene}_f{fidx:03d}" + ("_LEAK" if frame_leaks else "")
            small = cv2.resize(arr, (1280, 720), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out_dir / f"{tag}_redacted.png"), small)
            dbg_img = render_debug_overlay(
                arr,
                lines=dbg_lines,
                spans=dbg_spans,
                mask_boxes=boxes,
                stats=dbg_stats,
                total_ms=0.0,
                late_count=scene_stats[scene]["blackouts"],
                held_repeats=capture_stats["held_repeat"],
            )
            dbg_small = cv2.resize(dbg_img, (1280, 720), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out_dir / f"{tag}_debug.png"), dbg_small)

    # Compile final report
    summary: dict[str, object] = {
        "delay_ms": delay_ms,
        "capture_stats": capture_stats,
        "scenes": {},
        "total_leaks": sum(len(v) for v in leaks_by_scene.values()),
        "total_blackouts": sum(st["blackouts"] for st in scene_stats.values()),
    }
    for sname in sorted(SCENE_SECRETS):
        st = scene_stats[sname]
        costs = sorted(st["costs_ms"])
        p50 = round(costs[len(costs) // 2], 1) if costs else 0.0
        p95 = round(costs[int(len(costs) * 0.95)], 1) if costs else 0.0
        bcounts = st["box_counts"]
        summary["scenes"][sname] = {
            "frames": st["frames"],
            "checked": st["checked"],
            "blackouts": st["blackouts"],
            "audited_frames": audited_counts[sname],
            "leaks": leaks_by_scene[sname],
            "clean_missing": dict(clean_missing_by_scene[sname]),
            "box_count_min": min(bcounts) if bcounts else 0,
            "box_count_max": max(bcounts) if bcounts else 0,
            "box_count_flips": st["box_count_flips"],
            "box_geom_flips": st["box_geom_flips"],
            "p50_ms": p50,
            "p95_ms": p95,
        }

    report_path = out_dir / "audit_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
