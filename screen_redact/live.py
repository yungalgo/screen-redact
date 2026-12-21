"""Standalone Windows DirectShow live capture runner -> fail-closed Gate -> OBS."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from contextlib import suppress
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread
from typing import Self

import cv2
import numpy as np

from .debug_hud import render_debug_overlay
from .gate import Gate, Output
from .pipeline import ScreenRedactor
from .publish import HEIGHT, WIDTH, Publisher
from .trt import GpuClockLock

FPS = 60


class WinTimerResolution:
    """Request 1ms Windows multimedia timer precision and Above Normal process priority."""

    _ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000

    def __init__(self, period_ms: int = 1) -> None:
        self._period_ms = period_ms
        self._active = False
        self._prev_priority: int = 0

    def __enter__(self) -> Self:
        if sys.platform != "win32":
            return self
        with suppress(OSError, AttributeError):
            if ctypes.windll.winmm.timeBeginPeriod(self._period_ms) == 0:
                self._active = True
        with suppress(OSError, AttributeError):
            k32 = ctypes.windll.kernel32
            proc = k32.GetCurrentProcess()
            prev = int(k32.GetPriorityClass(proc))
            if (
                prev
                and prev != self._ABOVE_NORMAL_PRIORITY_CLASS
                and k32.SetPriorityClass(proc, self._ABOVE_NORMAL_PRIORITY_CLASS)
            ):
                self._prev_priority = prev
        return self

    def __exit__(self, *_) -> None:
        if self._prev_priority:
            with suppress(OSError, AttributeError):
                k32 = ctypes.windll.kernel32
                k32.SetPriorityClass(k32.GetCurrentProcess(), self._prev_priority)
            self._prev_priority = 0
        if self._active:
            with suppress(OSError, AttributeError):
                ctypes.windll.winmm.timeEndPeriod(self._period_ms)
            self._active = False


def load_delay_ms() -> int:
    cfg = json.loads(Path(__file__).with_name("settings.json").read_text(encoding="utf-8"))
    delay = cfg["delay_ms"]
    if type(delay) is not int or not 1 <= delay <= 10_000:
        raise ValueError("Unusable buffer setting")
    return delay


def required_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


def _parse_rgb_to_bgr(var_name: str, default):
    raw = os.environ.get(var_name, "").strip()
    if not raw:
        return default
    parts = [int(x.strip()) for x in raw.split(",")]
    if len(parts) != 3 or not all(0 <= v <= 255 for v in parts):
        raise ValueError(f"Invalid RGB triplet in {var_name}")
    return (parts[2], parts[1], parts[0])


def resolve_dshow_index(ffmpeg_exe: str, device: str) -> int:
    """Resolve exact DirectShow video device index in CLSID_VideoInputDeviceCategory order."""
    if not Path(ffmpeg_exe).is_absolute() or not Path(ffmpeg_exe).is_file():
        raise ValueError("An absolute FFmpeg executable path is required")
    if not device or any(c in device for c in ("\x00", "\n", "\r", ":")):
        raise ValueError("Use one exact DirectShow video device name")
    proc = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    video_devices: list[str] = []
    for line in (proc.stderr or "").splitlines():
        m = re.search(r'"([^"]+)"\s+\(([^)]*)\)', line)
        if not m:
            continue
        name, kinds = m.group(1), m.group(2)
        if "video" in kinds.lower():
            video_devices.append(name)
    matches = [i for i, name in enumerate(video_devices) if name == device]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly 1 DirectShow video device matching {device!r}, found {len(matches)}"
        )
    return matches[0]


def stream_dshow(
    scanner: ScreenRedactor,
    publisher: Publisher,
    device_index: int,
    delay_ms: int,
    *,
    capture_fps: int = 60,
    noise_tol: int = 12,
    max_pending: int | None = None,
    debug_overlay: bool = False,
):
    """Capture via OpenCV CAP_DSHOW with noise-tolerant dedup & fail-closed movement backpressure.

    When heavy scrolling/dragging produces distinct frames faster than full-screen GPU scanning,
    holding the last already-checked frame while `gate.pending_work >= max_pending` smoothly
    adapts frame rate instead of overflowing the buffer and flashing solid black. Under tight
    sub-150ms buffers, `max_pending=1` prevents queuing two heavy frames past the deadline
    while keeping full 60 FPS whenever per-frame analysis stays under 16.7ms.
    """
    adaptive_pending = max_pending is None
    fixed_pending = 2 if max_pending is None else max_pending
    stopping = Event()
    errors: SimpleQueue[str] = SimpleQueue()
    counts: Counter[str] = Counter()
    capture_stats = {"held_repeat": 0, "static_dedup": 0, "submitted_new": 0}

    mask_fill = _parse_rgb_to_bgr("SCREEN_REDACT_MASK_RGB", (34, 30, 26))
    mask_border = _parse_rgb_to_bgr("SCREEN_REDACT_MASK_BORDER_RGB", (80, 72, 64))

    with (
        WinTimerResolution(1),
        GpuClockLock(),
        Gate(
            scanner.analyze_frame,
            width=WIDTH,
            height=HEIGHT,
            delay_ms=delay_ms,
            fps=FPS,
            input_timeout=5,
            prepare=scanner.warm,
            resolve=scanner.resolve_frame,
            mask_fill=mask_fill,
            mask_border=mask_border,
            hold_last_safe_ms=500,
        ) as gate,
    ):
        cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError("Could not open DirectShow capture device")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, capture_fps)

        def capture():
            period = 1.0 / FPS
            min_dt = 0.005 if capture_fps <= FPS else max(0.005, period - 0.004)
            last_cap = 0.0
            fast_motion_streak = 0
            static_streak = 0
            prev_frame: np.ndarray | None = None
            try:
                while not stopping.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise EOFError("Capture device stopped delivering frames")
                    now = time.monotonic()
                    if last_cap > 0.0 and (now - last_cap) < min_dt:
                        continue
                    last_cap = now
                    if adaptive_pending:
                        st = scanner.last_stats
                        last_ms = (
                            float(st.get("det_ms", 0.0))
                            + float(st.get("rec_ms", 0.0))
                            + float(st.get("cls_ms", 0.0))
                        )
                        if last_ms >= 16.0:
                            fast_motion_streak = 0
                        # Only pipeline depth=2 during verified sustained fast motion (60 FPS video),
                        # NEVER on a cold scene switch right after static dedup (prevents piling
                        # two cold switches past a tight <50ms deadline!).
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
                    else:
                        cur_max_pending = fixed_pending
                    if frame.shape != (HEIGHT, WIDTH, 3) or frame.dtype != "uint8":
                        prev_frame = None
                        fast_motion_streak = 0
                        static_streak = 0
                        gate.submit(None)
                    elif (
                        prev_frame is not None
                        and cv2.norm(frame, prev_frame, cv2.NORM_INF) <= noise_tol
                    ):
                        capture_stats["static_dedup"] += 1
                        static_streak += 1
                        if static_streak >= 3:
                            fast_motion_streak = 0
                        gate.submit(prev_frame)
                    elif prev_frame is not None and gate.pending_work >= cur_max_pending:
                        # Worker already has a distinct frame queued; hold the last ALREADY-VERIFIED
                        # frame for 1 tick instead of piling onto the unfinished in-flight job.
                        capture_stats["held_repeat"] += 1
                        static_streak = 0
                        gate.submit_hold()
                    else:
                        prev_frame = np.ascontiguousarray(frame.copy())
                        prev_frame.flags.writeable = False
                        capture_stats["submitted_new"] += 1
                        static_streak = 0
                        if adaptive_pending and last_ms < 16.0:
                            fast_motion_streak += 1
                        gate.submit(prev_frame)
            except Exception as exc:  # noqa: BLE001 — surface capture failure type and black out
                errors.put(type(exc).__name__)
            finally:
                cap.release()
                gate.end()

        thread = Thread(target=capture, name="capture", daemon=True)
        thread.start()
        try:
            start = time.monotonic()
            window_costs_ms: list[float] = []
            for packet in gate:
                if debug_overlay and packet.status in ("checked", "held"):
                    arr = (
                        packet.bgr
                        if isinstance(packet.bgr, np.ndarray)
                        else np.frombuffer(packet.bgr, np.uint8).reshape(HEIGHT, WIDTH, 3)
                    )
                    dbg_lines, dbg_spans, dbg_stats = scanner.debug_snapshot(packet.boxes)
                    annotated = render_debug_overlay(
                        arr,
                        lines=dbg_lines,
                        spans=dbg_spans,
                        mask_boxes=packet.boxes,
                        stats=dbg_stats,
                        total_ms=packet.analysis_ns / 1_000_000.0 if packet.analysis_ns else 0.0,
                        late_count=counts["late"] + counts["overload"],
                        held_repeats=capture_stats["held_repeat"] + counts["held"],
                    )
                    annotated.flags.writeable = False
                    packet = Output(
                        packet.sequence,
                        packet.captured_ns,
                        packet.deadline_ns,
                        packet.released_ns,
                        packet.status,
                        packet.boxes,
                        annotated,
                        packet.analysis_ns,
                        False,
                    )
                publisher.send(packet)
                counts[packet.status] += 1
                if packet.status == "checked" and not packet.reused and packet.analysis_ns > 0:
                    window_costs_ms.append(packet.analysis_ns / 1_000_000.0)
                if packet.status not in ("checked", "held") and counts[packet.status] in (1, 5, 25):
                    diag = {
                        "status": packet.status,
                        "count": counts[packet.status],
                        "error_type": gate.last_error_type,
                        "pending": gate.pending_work,
                        **scanner.last_stats,
                    }
                    print("Black output", json.dumps(diag), flush=True, file=sys.stderr)
                if time.monotonic() - start >= 5:
                    p50 = round(sorted(window_costs_ms)[len(window_costs_ms) // 2], 1) if window_costs_ms else 0.0
                    p95 = round(sorted(window_costs_ms)[int(len(window_costs_ms) * 0.95)], 1) if window_costs_ms else 0.0
                    report = {
                        **dict(counts),
                        "p50_ms": p50,
                        "p95_ms": p95,
                        **capture_stats,
                        **scanner.last_stats,
                    }
                    print(json.dumps(report), flush=True)
                    window_costs_ms.clear()
                    start = time.monotonic()
            reason = errors.get() if not errors.empty() else "closed"
            raise RuntimeError("Capture stopped (" + reason + ")")
        finally:
            stopping.set()
            publisher.black()
            thread.join(timeout=2)


def main():
    parser = argparse.ArgumentParser(description="screen-redact live OBS runner")
    parser.add_argument("--check", action="store_true", help="Warm-up & synthetic redaction check only")
    parser.add_argument("--slate", action="store_true", help="Send 12s synthetic slate to OBS")
    parser.add_argument("--capture", action="store_true", help="Run live filtered DirectShow capture")
    parser.add_argument("--require-classifier", action="store_true", help="Fail if Ettin2D ONNX is missing")
    parser.add_argument("--debug-overlay", action="store_true", help="Draw green OCR outlines, mask tags, and timing HUD in OBS preview")
    args = parser.parse_args()

    if sum((args.check, args.slate, args.capture)) != 1:
        parser.error("Choose exactly one mode: --check, --slate, or --capture")
    if args.capture and sys.platform != "win32":
        raise RuntimeError("Live DirectShow capture requires Windows")

    cv2.setNumThreads(4)
    delay_ms = load_delay_ms()

    model_dir = required_env("SCREEN_REDACT_MODEL_DIR")
    classifier_dir = os.environ.get("SCREEN_REDACT_CLASSIFIER_DIR", "").strip() or None
    blocklist_path = os.environ.get("SCREEN_REDACT_BLOCKLIST", "").strip() or None

    scanner = ScreenRedactor(
        model_dir,
        classifier_dir=classifier_dir,
        require_classifier=args.require_classifier,
        blocklist_path=blocklist_path,
    )

    if args.check:
        with GpuClockLock():
            scanner.warm()
        mode = "Ettin2D + floor" if scanner.classifier is not None else "floor-only"
        print(f"Model and synthetic redaction check passed ({mode}). Capture is off.")
        return

    if args.slate:
        from .slate import play

        with Publisher(required_env("SCREEN_REDACT_CHANNEL")) as sink:
            play(scanner, sink, delay_ms)
        return

    try:
        with Publisher(required_env("SCREEN_REDACT_CHANNEL")) as sink:
            idx = resolve_dshow_index(
                required_env("SCREEN_REDACT_FFMPEG"),
                required_env("SCREEN_REDACT_CAPTURE_NAME"),
            )
            in_fps = int(os.environ.get("SCREEN_REDACT_CAPTURE_FPS", "60").strip() or "60")
            stream_dshow(
                scanner,
                sink,
                idx,
                delay_ms,
                capture_fps=in_fps,
                debug_overlay=args.debug_overlay,
            )
    finally:
        scanner.reset()


if __name__ == "__main__":
    main()
