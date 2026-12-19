"""Standalone Windows DirectShow live capture runner -> fail-closed Gate -> OBS."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread

import cv2

from .gate import Gate
from .pipeline import ScreenRedactor
from .publish import HEIGHT, WIDTH, Publisher

FPS = 30


def load_delay_ms() -> int:
    cfg = json.loads(Path(__file__).with_name("settings.json").read_text(encoding="utf-8"))
    delay = cfg["delay_ms"]
    if type(delay) is not int or not 1 <= delay <= 1900:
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
    noise_tol: int = 8,
):
    """Capture via OpenCV CAP_DSHOW with noise-tolerant frame dedup into fail-closed Gate."""
    stopping = Event()
    errors: SimpleQueue[str] = SimpleQueue()
    counts: Counter[str] = Counter()

    mask_fill = _parse_rgb_to_bgr("SCREEN_REDACT_MASK_RGB", (34, 30, 26))
    mask_border = _parse_rgb_to_bgr("SCREEN_REDACT_MASK_BORDER_RGB", (80, 72, 64))

    with Gate(
        scanner,
        width=WIDTH,
        height=HEIGHT,
        delay_ms=delay_ms,
        fps=FPS,
        input_timeout=5,
        prepare=scanner.warm,
        mask_fill=mask_fill,
        mask_border=mask_border,
    ) as gate:
        cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError("Could not open DirectShow capture device")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, capture_fps)

        def capture():
            period = 1.0 / FPS
            next_due = 0.0
            prev_frame = None
            prev_bytes = None
            try:
                while not stopping.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise EOFError("Capture device stopped delivering frames")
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
                        and cv2.norm(frame, prev_frame, cv2.NORM_INF) <= noise_tol
                    ):
                        gate.submit(prev_bytes)
                    else:
                        prev_frame = frame.copy()
                        prev_bytes = frame.tobytes()
                        gate.submit(prev_bytes)
            except Exception as exc:  # noqa: BLE001 — surface capture failure type and black out
                errors.put(type(exc).__name__)
            finally:
                cap.release()
                gate.end()

        thread = Thread(target=capture, name="capture", daemon=True)
        thread.start()
        try:
            start = time.monotonic()
            for packet in gate:
                publisher.send(packet)
                counts[packet.status] += 1
                if packet.status != "checked" and counts[packet.status] == 1:
                    print("Black output", packet.status, flush=True, file=sys.stderr)
                if time.monotonic() - start >= 10:
                    print(json.dumps(dict(counts)), flush=True)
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
    args = parser.parse_args()

    if sum((args.check, args.slate, args.capture)) != 1:
        parser.error("Choose exactly one mode: --check, --slate, or --capture")
    if args.capture and sys.platform != "win32":
        raise RuntimeError("Live DirectShow capture requires Windows")

    cv2.setNumThreads(1)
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
            stream_dshow(scanner, sink, idx, delay_ms, capture_fps=in_fps)
    finally:
        scanner.reset()


if __name__ == "__main__":
    main()
