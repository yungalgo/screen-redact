"""Standalone Windows DirectShow live capture runner -> fail-closed Gate -> OBS."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import secrets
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

from .config import Settings, load_settings
from .debug_hud import render_debug_overlay
from .gate import Gate, Output
from .pipeline import ScreenRedactor
from .publish import HEIGHT, WIDTH, Publisher
from .trt import GpuClockLock

FPS = 60


def frames_within_tol(a: np.ndarray, b: np.ndarray, tol: int) -> bool:
    """Exact L-inf equivalence check with contiguous-row coarse probe (>200x faster scroll reject)."""
    h = a.shape[0]
    step = max(1, h >> 4)
    for r in range(step >> 1, h, step):
        if cv2.norm(a[r], b[r], cv2.NORM_INF) > tol:
            return False
    return cv2.norm(a, b, cv2.NORM_INF) <= tol


class WinTimerResolution:
    _ABOVE_NORMAL = 0x00008000

    def __init__(self, period_ms: int = 1) -> None:
        self._period_ms, self._active, self._prev_prio = period_ms, False, 0

    def __enter__(self) -> Self:
        if sys.platform != "win32":
            return self
        with suppress(OSError, AttributeError):
            self._active = ctypes.windll.winmm.timeBeginPeriod(self._period_ms) == 0
        with suppress(OSError, AttributeError):
            k32 = ctypes.windll.kernel32
            proc = k32.GetCurrentProcess()
            prev = int(k32.GetPriorityClass(proc))
            if prev and prev != self._ABOVE_NORMAL and k32.SetPriorityClass(proc, self._ABOVE_NORMAL):
                self._prev_prio = prev
        return self

    def __exit__(self, *_) -> None:
        with suppress(OSError, AttributeError):
            if self._prev_prio:
                ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), self._prev_prio)
                self._prev_prio = 0
            if self._active:
                ctypes.windll.winmm.timeEndPeriod(self._period_ms)
                self._active = False


def load_delay_ms() -> int:
    return load_settings().delay_ms


def required_env(name: str) -> str:
    if not (val := os.environ.get(name, "").strip()):
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


def resolve_dshow_index(ffmpeg_exe: str, device: str) -> int:
    if not Path(ffmpeg_exe).is_absolute() or not Path(ffmpeg_exe).is_file():
        raise ValueError("An absolute FFmpeg executable path is required")
    if not device or any(c in device for c in ("\x00", "\n", "\r", ":")):
        raise ValueError("Use one exact DirectShow video device name")
    proc = subprocess.run([ffmpeg_exe, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10, check=False)
    devs = [m.group(1) for ln in (proc.stderr or "").splitlines() if (m := re.search(r'"([^"]+)"\s+\(([^)]*)\)', ln)) and "video" in m.group(2).lower()]
    matches = [i for i, n in enumerate(devs) if n == device]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly 1 DirectShow video device matching {device!r}, found {len(matches)}")
    return matches[0]


def stream_dshow(
    scanner: ScreenRedactor, publisher: Publisher, device_index: int, delay_ms: int, *,
    capture_fps: int = 60, noise_tol: int = 12, max_pending: int | None = None,
    debug_overlay: bool = False, settings: Settings | None = None,
):
    cfg = settings if settings is not None else load_settings()
    out_fps, adaptive, fixed_p = cfg.fps, max_pending is None, (2 if max_pending is None else max_pending)
    stopping, errors, counts = Event(), SimpleQueue(), Counter()
    cap_stats = {"held_repeat": 0, "static_dedup": 0, "submitted_new": 0}

    with (
        WinTimerResolution(1),
        GpuClockLock(),
        Gate(scanner.analyze_frame, width=WIDTH, height=HEIGHT, delay_ms=delay_ms, fps=out_fps, input_timeout=5, prepare=scanner.warm, resolve=scanner.resolve_frame, mask_fill=cfg.mask_fill_bgr, mask_border=cfg.mask_border_bgr, hold_last_safe_ms=cfg.hold_last_safe_ms) as gate,
    ):
        cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError("Could not open DirectShow capture device")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, capture_fps)

        def capture():
            min_dt = 0.005 if capture_fps <= out_fps else max(0.005, 1.0 / out_fps - 0.004)
            last_cap, fast_s, static_s, prev = 0.0, 0, 0, None
            try:
                while not stopping.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise EOFError("Capture device stopped delivering frames")
                    now = time.monotonic()
                    if last_cap > 0.0 and (now - last_cap) < min_dt:
                        continue
                    last_cap = now
                    st = scanner.last_stats
                    last_ms = float(st.get("det_ms", 0.0)) + float(st.get("rec_ms", 0.0)) + float(st.get("cls_ms", 0.0))
                    if adaptive:
                        fast_s = 0 if last_ms >= 16.0 else fast_s
                        cur_max = 2 if (fast_s >= 6 and last_ms < 12.0 and 7.0 <= gate.in_flight_ms <= 11.5 and delay_ms >= 48) else 1
                    else:
                        cur_max = fixed_p
                    if frame.shape != (HEIGHT, WIDTH, 3) or frame.dtype != "uint8":
                        prev, fast_s, static_s = None, 0, 0
                        gate.submit(None)
                    elif prev is not None and frames_within_tol(frame, prev, noise_tol):
                        cap_stats["static_dedup"] += 1
                        static_s += 1
                        if static_s >= 3:
                            fast_s = 0
                        gate.submit(prev)
                    elif prev is not None and gate.pending_work >= cur_max:
                        cap_stats["held_repeat"] += 1
                        static_s = 0
                        gate.submit_hold()
                    else:
                        prev = np.ascontiguousarray(frame.copy())
                        prev.flags.writeable = False
                        cap_stats["submitted_new"] += 1
                        static_s = 0
                        if adaptive and last_ms < 16.0:
                            fast_s += 1
                        gate.submit(prev)
            except Exception as exc:  # noqa: BLE001
                errors.put(type(exc).__name__)
            finally:
                cap.release()
                gate.end()

        thread = Thread(target=capture, name="capture", daemon=True)
        thread.start()
        try:
            start, costs_ms = time.monotonic(), []
            for pkt in gate:
                if debug_overlay and pkt.status in ("checked", "held"):
                    arr = pkt.bgr if isinstance(pkt.bgr, np.ndarray) else np.frombuffer(pkt.bgr, np.uint8).reshape(HEIGHT, WIDTH, 3)
                    dl, ds, dst = scanner.debug_snapshot(pkt.boxes)
                    ann = render_debug_overlay(arr, lines=dl, spans=ds, mask_boxes=pkt.boxes, stats=dst, total_ms=pkt.analysis_ns / 1e6 if pkt.analysis_ns else 0.0, late_count=counts["late"] + counts["overload"], held_repeats=cap_stats["held_repeat"] + counts["held"])
                    ann.flags.writeable = False
                    pkt = Output(pkt.sequence, pkt.captured_ns, pkt.deadline_ns, pkt.released_ns, pkt.status, pkt.boxes, ann, pkt.analysis_ns, False)
                publisher.send(pkt)
                counts[pkt.status] += 1
                if pkt.status == "checked" and not pkt.reused and pkt.analysis_ns > 0:
                    costs_ms.append(pkt.analysis_ns / 1e6)
                if pkt.status not in ("checked", "held") and counts[pkt.status] in (1, 5, 25):
                    print("Black output", json.dumps({"status": pkt.status, "count": counts[pkt.status], "error_type": gate.last_error_type, "pending": gate.pending_work, **scanner.last_stats}), flush=True, file=sys.stderr)
                if time.monotonic() - start >= 5:
                    sm = sorted(costs_ms)
                    print(json.dumps({**dict(counts), "p50_ms": round(sm[len(sm) // 2], 1) if sm else 0.0, "p95_ms": round(sm[int(len(sm) * 0.95)], 1) if sm else 0.0, **cap_stats, **scanner.last_stats}), flush=True)
                    costs_ms.clear()
                    start = time.monotonic()
            raise RuntimeError("Capture stopped (" + (errors.get() if not errors.empty() else "closed") + ")")
        finally:
            stopping.set()
            publisher.black()
            thread.join(timeout=2)


def resolve_channel_id() -> str:
    """Resolve private 32-hex OBS channel ID, auto-creating in %LOCALAPPDATA%\\screen-redact\\channel.txt on Windows."""
    if (env_ch := os.environ.get("SCREEN_REDACT_CHANNEL", "").strip()):
        return env_ch
    if (local := Path("channel.txt")).is_file():
        ch = local.read_text(encoding="utf-8").strip()
        if re.fullmatch(r"[a-f0-9]{32}", ch):
            return ch
    if sys.platform == "win32" and (appdata := os.environ.get("LOCALAPPDATA", "").strip()):
        auto = Path(appdata) / "screen-redact" / "channel.txt"
        if auto.is_file():
            ch = auto.read_text(encoding="utf-8").strip()
            if re.fullmatch(r"[a-f0-9]{32}", ch):
                return ch
        ch = secrets.token_hex(16)
        auto.parent.mkdir(parents=True, exist_ok=True)
        auto.write_text(ch, encoding="ascii")
        return ch
    return required_env("SCREEN_REDACT_CHANNEL")


def main():
    p = argparse.ArgumentParser(description="screen-redact live OBS runner")
    for flag in ("--check", "--slate", "--capture", "--require-classifier", "--allow-floor-only", "--debug-overlay"):
        p.add_argument(flag, action="store_true")
    p.add_argument("--settings", type=Path, default=None)
    args = p.parse_args()
    if sum((args.check, args.slate, args.capture)) != 1:
        p.error("Choose exactly one mode: --check, --slate, or --capture")
    if args.capture and sys.platform != "win32":
        raise RuntimeError("Live DirectShow capture requires Windows")
    cv2.setNumThreads(4)
    cfg = load_settings(args.settings)
    # Fail-closed default: always require the neural Ettin-2D classifier unless explicitly opted out.
    req_cls = not args.allow_floor_only
    scanner = ScreenRedactor(
        required_env("SCREEN_REDACT_MODEL_DIR"),
        classifier_dir=os.environ.get("SCREEN_REDACT_CLASSIFIER_DIR", "").strip() or None,
        require_classifier=req_cls,
        blocklist_path=cfg.blocklist_path, allowlist_path=cfg.allowlist_path,
        blocklist_required=cfg.blocklist_required, allowlist_required=cfg.allowlist_required,
        classifier_threshold=cfg.threshold, redact_home_paths=cfg.redact_home_paths, retroactive_typing=cfg.retroactive_typing,
        hover_lock=cfg.hover_lock, lookahead_window_frames=max(180, (cfg.fps * cfg.delay_ms) // 1000 + 30),
    )
    if args.check:
        with GpuClockLock():
            scanner.warm()
        det_ep = "TensorRT" if scanner.detector._trt_sess is not None else scanner.detector.any_session.get_providers()[0]
        rec_ep = "TensorRT" if scanner.recognizer._is_trt else scanner.recognizer.session.get_providers()[0]
        cls_ep = scanner.classifier.session.get_providers()[0] if scanner.classifier else "disabled"
        print(f"Providers: det={det_ep}, rec={rec_ep}, screen-redact-32m={cls_ep}")
        if scanner.detector.device == "cuda" and "TensorrtExecutionProvider" not in cls_ep and det_ep != "TensorRT":
            print("Note: TensorRT runtime not detected (running CUDA EP). Install `--extra runtime-trt` for 2-3x lower latency.", file=sys.stderr)
        print(f"Model and synthetic redaction check passed ({'screen-redact-32m + floor' if scanner.classifier else 'floor-only'}). Capture is off.")
        return
    if args.slate:
        from .slate import play

        with Publisher(resolve_channel_id()) as sink:
            play(scanner, sink, cfg.delay_ms)
        return
    try:
        with Publisher(resolve_channel_id()) as sink:
            idx = resolve_dshow_index(required_env("SCREEN_REDACT_FFMPEG"), required_env("SCREEN_REDACT_CAPTURE_NAME"))
            stream_dshow(scanner, sink, idx, cfg.delay_ms, capture_fps=int(os.environ.get("SCREEN_REDACT_CAPTURE_FPS", str(cfg.fps)).strip() or str(cfg.fps)), debug_overlay=args.debug_overlay, settings=cfg)
    finally:
        scanner.reset()


if __name__ == "__main__":
    main()
