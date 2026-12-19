"""Optional 12-second synthetic video-only OBS verification slate (no capture device)."""

from __future__ import annotations

from threading import Thread
from time import perf_counter_ns, sleep

import cv2
import numpy as np

from .gate import Gate
from .publish import HEIGHT, SLOTS, WIDTH

FRAMES = 360
RATE = 30


def images():
    base = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    base[:] = (46, 34, 27)

    def line(a, title, y, scale, color):
        cv2.putText(
            a, title, (220, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 3, cv2.LINE_AA
        )

    line(base, "LOCAL CHECK", 256, 1.5, (188, 221, 103))
    line(base, "screen-redact", 455, 3.2, (251, 249, 246))
    line(base, "Synthetic video only", 1160, 1.35, (183, 178, 174))

    value = base.copy()
    line(value, "test@device.invalid", 635, 2.0, (200, 207, 248))
    line(value, "Password: trial_03!", 800, 2.0, (253, 236, 226))
    # Verify only the sensitive value regions (not the static "Password:" label when surgical).
    changed = cv2.absdiff(base, value)
    gray = cv2.cvtColor(changed, cv2.COLOR_BGR2GRAY) != 0
    # Email line (~580..660) + password value right of "Password:" (x >= 560, y >= 730)
    target = np.zeros_like(gray)
    target[560:670, :] = gray[560:670, :]
    target[730:840, 560:] = gray[730:840, 560:]
    return base.tobytes(), value.tobytes(), target


def active(i: int) -> bool:
    return 60 <= i < 180 or i == 210 or 240 <= i < 330


def play(scan, publisher, delay: int):
    clean, signal, target = images()
    errors: list[str] = []
    with Gate(
        scan, width=WIDTH, height=HEIGHT, delay_ms=delay, fps=RATE, prepare=scan.warm
    ) as gate:

        def feed():
            try:
                start = perf_counter_ns() + 30_000_000
                for i in range(FRAMES):
                    stamp = start + round(i * 1e9 / RATE)
                    remaining = stamp - perf_counter_ns()
                    if remaining > 0:
                        sleep(remaining / 1e9)
                    gate.submit(signal if active(i) else clean, stamp)
            except Exception as exc:  # noqa: BLE001 — fail closed on synthetic feed error
                errors.append(type(exc).__name__)
            finally:
                gate.end()

        thread = Thread(target=feed, daemon=True)
        thread.start()
        count = 0
        try:
            for packet in gate:
                a = np.frombuffer(packet.bgr, np.uint8).reshape(HEIGHT, WIDTH, 3)
                if packet.status != "checked" or not a.any():
                    raise RuntimeError("The synthetic stream missed a decision")
                if active(packet.sequence) and a[target].any():
                    raise RuntimeError("The synthetic mask did not cover the sensitive text")
                publisher.send(packet)
                count += 1
            if errors or count != FRAMES:
                raise RuntimeError("Interrupted synthetic stream")
            sleep(min(SLOTS / RATE, (2000 - delay) / 1000))
        finally:
            publisher.black()
            gate.end()
            thread.join(timeout=1)
    print(
        "360 synthetic frames passed the sender check. The capture device was not opened."
    )
