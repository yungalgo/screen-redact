"""Optional 12-second synthetic video-only OBS verification slate (no capture device)."""

from __future__ import annotations

from threading import Thread
from time import perf_counter_ns, sleep

import cv2
import numpy as np

from .gate import Gate
from .publish import HEIGHT, SLOTS, WIDTH

FRAMES, RATE = 360, 30


def images():
    base = np.full((HEIGHT, WIDTH, 3), (46, 34, 27), np.uint8)
    for title, y, scale, color in (
        ("LOCAL CHECK", 256, 1.5, (188, 221, 103)),
        ("stream-shield", 455, 3.2, (251, 249, 246)),
        ("Synthetic video only", 1160, 1.35, (183, 178, 174)),
    ):
        cv2.putText(base, title, (220, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 3, cv2.LINE_AA)
    value = base.copy()
    cv2.putText(value, "test@device.invalid", (220, 635), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (200, 207, 248), 3, cv2.LINE_AA)
    cv2.putText(value, "Password: trial_03!", (220, 800), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (253, 236, 226), 3, cv2.LINE_AA)
    gray = cv2.cvtColor(cv2.absdiff(base, value), cv2.COLOR_BGR2GRAY) != 0
    target = np.zeros_like(gray)
    target[560:670, :] = gray[560:670, :]
    target[730:840, 560:] = gray[730:840, 560:]
    return base.tobytes(), value.tobytes(), target


def active(i: int) -> bool:
    return 60 <= i < 180 or i == 210 or 240 <= i < 330


def play(scan, publisher, delay: int):
    clean, signal, target = images()
    errors: list[str] = []
    with Gate(scan, width=WIDTH, height=HEIGHT, delay_ms=delay, fps=RATE, prepare=scan.warm) as gate:
        def feed():
            try:
                start = perf_counter_ns() + 30_000_000
                for i in range(FRAMES):
                    stamp = start + round(i * 1e9 / RATE)
                    if (rem := stamp - perf_counter_ns()) > 0:
                        sleep(rem / 1e9)
                    gate.submit(signal if active(i) else clean, stamp)
            except Exception as exc:  # noqa: BLE001
                errors.append(type(exc).__name__)
            finally:
                gate.end()

        t = Thread(target=feed, daemon=True)
        t.start()
        count = 0
        try:
            for pkt in gate:
                a = np.frombuffer(pkt.bgr, np.uint8).reshape(HEIGHT, WIDTH, 3)
                if pkt.status != "checked" or not a.any():
                    raise RuntimeError("The synthetic stream missed a decision")
                if active(pkt.sequence) and a[target].any():
                    raise RuntimeError("The synthetic mask did not cover the sensitive text")
                publisher.send(pkt)
                count += 1
            if errors or count != FRAMES:
                raise RuntimeError("Interrupted synthetic stream")
            sleep(SLOTS / RATE)
        finally:
            publisher.black()
            gate.end()
            t.join(timeout=1)
    print("360 synthetic frames passed the sender check. The capture device was not opened.")
