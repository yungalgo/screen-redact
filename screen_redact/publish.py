"""Four-slot local shared-memory frame bus for the dedicated OBS input (zero double-copy)."""

from __future__ import annotations

import ctypes
import mmap
import os
import re
import struct
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from .gate import Output

WIDTH, HEIGHT = 2560, 1440
HEADER = struct.Struct("<8sIIQQ")
MAGIC = b"PBSAFE02"
SLOTS = 4
ENTRY = struct.Struct("<QQ")
PIXELS = HEADER.size + SLOTS * ENTRY.size
STRIDE = 4 * HEIGHT * WIDTH
SIZE = PIXELS + SLOTS * STRIDE


class _Win:
    def __init__(self, name: str):
        from ctypes import wintypes as w

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateMutexW.argtypes, k.CreateMutexW.restype = [w.LPVOID, w.BOOL, w.LPCWSTR], w.HANDLE
        k.WaitForSingleObject.argtypes, k.WaitForSingleObject.restype = [w.HANDLE, w.DWORD], w.DWORD
        k.ReleaseMutex.argtypes, k.ReleaseMutex.restype = [w.HANDLE], w.BOOL
        k.CloseHandle.argtypes, k.CloseHandle.restype = [w.HANDLE], w.BOOL
        k.GetTickCount64.restype = ctypes.c_ulonglong
        self.k = k
        base = "Local\\" + name
        ctypes.set_last_error(0)
        self.owner = k.CreateMutexW(None, False, base + "-writer")
        if not self.owner:
            raise ctypes.WinError(ctypes.get_last_error())
        if ctypes.get_last_error() == 183:
            k.CloseHandle(self.owner)
            raise RuntimeError("Already publishing")
        self.guard = k.CreateMutexW(None, False, base + "-guard")
        if not self.guard:
            err = ctypes.get_last_error()
            k.CloseHandle(self.owner)
            raise ctypes.WinError(err)
        try:
            self.data = mmap.mmap(-1, SIZE, tagname=base)
        except BaseException:
            k.CloseHandle(self.guard)
            k.CloseHandle(self.owner)
            raise

    def now(self) -> int:
        return self.k.GetTickCount64()

    @contextmanager
    def locked(self):
        if self.k.WaitForSingleObject(self.guard, 100) not in (0, 0x80):
            raise RuntimeError("Publication lock unavailable")
        try:
            yield self.data
        finally:
            if not self.k.ReleaseMutex(self.guard):
                raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        self.data.close()
        self.k.CloseHandle(self.guard)
        self.k.CloseHandle(self.owner)


class _Linux:
    def __init__(self, name: str):
        self.path = Path("/dev/shm") / name
        self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            os.ftruncate(self.fd, SIZE)
            self.data = mmap.mmap(self.fd, SIZE)
        except BaseException:
            os.close(self.fd)
            self.path.unlink()
            raise

    def now(self) -> int:
        return time.monotonic_ns() // 1_000_000

    @contextmanager
    def locked(self):
        import fcntl

        until = time.monotonic() + 0.1
        while True:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
                    raise TimeoutError("Publication lock unavailable") from None
                time.sleep(0.0005)
        try:
            yield self.data
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)

    def close(self):
        self.path.unlink()
        self.data.close()
        os.close(self.fd)


class Publisher:
    def __init__(self, channel: str):
        if not re.fullmatch("[a-f0-9]{32}", channel):
            raise ValueError("Use a private channel ID of 32 lowercase hex characters")
        self._staging = np.empty((HEIGHT, WIDTH, 4), np.uint8)
        self._entries = bytearray(SLOTS * ENTRY.size)
        self._repeat = self._serial = 0
        self._last = -1
        self._previous = None
        self._previous_frame: np.ndarray | None = None
        name = "privacy-" + channel
        if sys.platform == "win32":
            self._bus = _Win(name)
        elif sys.platform == "linux":
            self._bus = _Linux(name)
        else:
            raise RuntimeError("No publisher for this platform")
        try:
            self.black()
        except BaseException:
            self._bus.close()
            raise

    def _write(self, *, repeated: bool = False, src_bgr: np.ndarray | None = None):
        slot = self._serial % SLOTS
        self._repeat = self._repeat + 1 if repeated else 0
        with self._bus.locked() as data:
            data[: HEADER.size] = bytes(HEADER.size)
            if self._serial == 0:
                for i in range(SLOTS):
                    start = PIXELS + i * STRIDE
                    data[start : start + STRIDE] = memoryview(self._staging).cast("B")
            elif self._repeat < SLOTS:
                start = PIXELS + slot * STRIDE
                if src_bgr is not None:
                    slot_view = np.frombuffer(data, np.uint8, count=STRIDE, offset=start).reshape(HEIGHT, WIDTH, 4)
                    cv2.cvtColor(src_bgr, cv2.COLOR_BGR2BGRA, dst=slot_view)
                else:
                    data[start : start + STRIDE] = memoryview(self._staging).cast("B")
            self._serial += 1
            stamp = self._bus.now()
            ENTRY.pack_into(self._entries, slot * ENTRY.size, self._serial, stamp)
            data[HEADER.size : PIXELS] = self._entries
            HEADER.pack_into(data, 0, MAGIC, WIDTH, HEIGHT, self._serial, stamp)

    def _cover(self):
        self._previous = None
        self._previous_frame = None
        self._staging.fill(0)
        self._staging[:, :, 3] = 255
        self._write()

    def black(self):
        self._entries[:] = bytes(len(self._entries))
        self._cover()

    def send(self, output: Output):
        if type(output) is not Output or output.sequence != self._last + 1:
            self.black()
            raise ValueError("Unordered output")
        self._last = output.sequence
        if output.status not in ("checked", "held"):
            self._cover()
            return
        now = time.perf_counter_ns()
        if not output.captured_ns < output.deadline_ns <= output.released_ns <= now:
            self.black()
            raise ValueError("Invalid release clock")
        if now - output.captured_ns > 12_000_000_000:
            self.black()
            raise TimeoutError("Stream over budget")
        if self._previous is output.bgr:
            if hasattr(self, "_bus"):
                self._write(repeated=True, src_bgr=getattr(self, "_previous_frame", None))
            else:
                self._write(repeated=True)
            return
        frame = (
            output.bgr
            if isinstance(output.bgr, np.ndarray)
            else np.frombuffer(output.bgr, np.uint8).reshape(HEIGHT, WIDTH, 3)
        )
        if hasattr(self, "_bus"):
            self._write(src_bgr=frame)
        else:
            cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA, dst=self._staging)
            self._write()
        self._previous = output.bgr
        self._previous_frame = frame

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.black()
        finally:
            self._bus.close()
