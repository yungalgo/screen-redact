"""Fail-closed ordered queue with one analyzer worker, hard deadline, and monotonic hold."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from threading import Condition, Event, Thread
from time import perf_counter_ns

import numpy as np

from .types import Box


@dataclass(frozen=True, slots=True)
class Masks:
    """An explicit verdict. An empty tuple is an affirmative clear decision."""

    boxes: tuple[Box, ...]


@dataclass(frozen=True, slots=True)
class Output:
    sequence: int
    captured_ns: int
    deadline_ns: int
    released_ns: int
    status: str
    boxes: tuple[Box, ...]
    bgr: bytes | np.ndarray = field(repr=False)
    analysis_ns: int
    reused: bool


_HOLD_SLOT = object()


@dataclass(slots=True, eq=False)
class _Job:
    original: bytes | np.ndarray | None = field(repr=False)
    expires: int
    job_id: int = 0
    result: bytes | np.ndarray | None = field(default=None, repr=False)
    analysis: object | None = field(default=None, repr=False)
    boxes: tuple[Box, ...] = ()
    ready: int = 0
    cost: int = 0
    failure: str = ""
    refs: int = 0

    def release(self) -> None:
        self.original = self.analysis = self.result = None


def _validate_decision(decision: Masks, width: int, height: int) -> None:
    if type(decision) is not Masks or type(decision.boxes) is not tuple:
        raise ValueError("No explicit decision")
    for box in decision.boxes:
        if type(box) is not tuple or len(box) != 4 or not all(type(i) is int for i in box):
            raise ValueError("Invalid geometry")
        x, y, w, h = box
        if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
            raise ValueError("Mask outside image")


def _draw_boxes(pixels: np.ndarray, boxes: tuple[Box, ...], fill: tuple[int, int, int], border: tuple[int, int, int] | None) -> None:
    for x, y, w, h in boxes:
        pixels[y : y + h, x : x + w] = fill
        if border is not None and w >= 2 and h >= 2:
            pixels[y, x : x + w] = pixels[y + h - 1, x : x + w] = border
            pixels[y : y + h, x] = pixels[y : y + h, x + w - 1] = border


def paint_array(source: np.ndarray, shape: tuple[int, int, int], decision: Masks, *, fill: tuple[int, int, int] = (0, 0, 0), border: tuple[int, int, int] | None = None) -> np.ndarray:
    h, w, c = shape
    _validate_decision(decision, w, h)
    if type(source) is not np.ndarray or source.dtype != np.uint8 or source.shape != shape or not source.flags.c_contiguous or c != 3:
        raise ValueError("Invalid source")
    if not decision.boxes:
        if source.flags.writeable:
            source = source.copy()
            source.flags.writeable = False
        return source
    pixels = source.copy()
    _draw_boxes(pixels, decision.boxes, fill, border)
    pixels.flags.writeable = False
    return pixels


def paint(source: bytes, shape: tuple[int, int, int], decision: Masks, *, fill: tuple[int, int, int] = (0, 0, 0), border: tuple[int, int, int] | None = None) -> bytes:
    h, w, c = shape
    _validate_decision(decision, w, h)
    if type(source) is not bytes or c != 3 or len(source) != h * w * c:
        raise ValueError("Invalid source")
    if not decision.boxes:
        return source
    buf = bytearray(source)
    _draw_boxes(np.frombuffer(buf, np.uint8).reshape(shape), decision.boxes, fill, border)
    return bytes(buf)


class Gate:
    """One producer, one consumer; fail-closed, bounded hold horizon, strictly monotonic."""

    def __init__(
        self, scan, *, width: int, height: int, delay_ms: int, fps: int = 30,
        input_timeout: float | None = None, prepare=None, resolve=None,
        mask_fill: tuple[int, int, int] = (0, 0, 0), mask_border: tuple[int, int, int] | None = None,
        hold_last_safe_ms: int = 0,
    ):
        if not all(type(v) is int and v > 0 for v in (width, height, delay_ms, fps)) or delay_ms > 10_000 or type(hold_last_safe_ms) is not int or hold_last_safe_ms < 0:
            raise ValueError("Invalid geometry, rate or delay")
        self._input_timeout, self._scan, self._resolve = input_timeout, scan, resolve
        self._mask_fill, self._mask_border = mask_fill, mask_border
        self._delay, self._hold_last_safe_ns, self._period = delay_ms * 1_000_000, hold_last_safe_ms * 1_000_000, 1_000_000_000 // fps
        self._shape, self._black, self._cover = (height, width, 3), bytes(width * height * 3), ((0, 0, width, height),)
        self._slots: deque = deque()
        self._work: deque[_Job] = deque()
        self._last: _Job | None = None
        self._last_ready: _Job | None = None
        self._last_safe_pixels: bytes | np.ndarray | None = None
        self._last_safe_boxes: tuple[Box, ...] = ()
        self._last_safe_ns = self._next_job_id = self._last_emitted_job_id = 0
        self._time, self._cv = -1, Condition()
        self.capacity = (fps * delay_ms + 999) // 1000 + 5
        self.accepted = self.analyzed = self.failures = self.expired = self.peak_slots = 0
        self._in_flight = self._in_flight_start_ns = 0
        self.last_error_type, self._ended, self._cancel, self._usable, self._started = "", False, False, False, Event()
        self._thread = Thread(target=self._worker, args=(prepare,), name="stream-shield-worker", daemon=True)
        self._thread.start()
        if prepare is not None and (not self._started.wait(120) or not self._usable):
            self.close()
            raise RuntimeError("Analyzer preparation failed before capture")

    @property
    def pending_work(self) -> int:
        with self._cv:
            return len(self._work) + self._in_flight

    @property
    def in_flight_ms(self) -> float:
        with self._cv:
            return 0.0 if (not self._in_flight or self._in_flight_start_ns <= 0) else (perf_counter_ns() - self._in_flight_start_ns) / 1e6

    def _begin_slot_locked(self, captured_ns: int | None) -> tuple[int, int]:
        now = perf_counter_ns()
        stamp = now if captured_ns is None else captured_ns
        if self._ended:
            raise RuntimeError("Input closed")
        if type(stamp) is not int or stamp < 0 or stamp <= self._time or stamp > now:
            raise ValueError("Invalid capture clock")
        if len(self._slots) >= self.capacity:
            raise BufferError("Output stalled. Stop capture.")
        self._time = stamp
        return stamp, stamp + self._delay

    def _gc_job(self, job: _Job | None) -> None:
        if job is not None and job.refs <= 0 and job not in (self._last, self._last_ready):
            job.release()

    def submit(self, pixels: bytes | np.ndarray | None, captured_ns: int | None = None):
        with self._cv:
            stamp, due = self._begin_slot_locked(captured_ns)
            same = False
            v_bytes = type(pixels) is bytes and len(pixels) == len(self._black)
            v_arr = type(pixels) is np.ndarray and pixels.dtype == np.uint8 and pixels.shape == self._shape and pixels.flags.c_contiguous
            if v_arr:
                pixels.flags.writeable = False
            if not (v_bytes or v_arr):
                job = self._last = None
            elif self._last is not None and not self._last.failure and (self._last.original is pixels or (v_bytes and type(self._last.original) is bytes and self._last.original == pixels)):
                job, same = self._last, True
                job.expires = due
                job.refs += 1
            else:
                prev = self._last
                self._next_job_id += 1
                job = _Job(pixels, due, job_id=self._next_job_id, refs=1)
                self._last = job
                self._gc_job(prev)
                self._work.append(job)
            self._slots.append((self.accepted, stamp, due, job, same))
            self.accepted += 1
            self.peak_slots = max(self.peak_slots, len(self._slots))
            self._cv.notify_all()

    def submit_hold(self, captured_ns: int | None = None):
        with self._cv:
            stamp, due = self._begin_slot_locked(captured_ns)
            self._slots.append((self.accepted, stamp, due, _HOLD_SLOT, self._next_job_id))
            self.accepted += 1
            self.peak_slots = max(self.peak_slots, len(self._slots))
            self._cv.notify_all()

    def _paint_src(self, src: bytes | np.ndarray, verdict: Masks) -> bytes | np.ndarray:
        fn = paint_array if isinstance(src, np.ndarray) else paint
        return fn(src, self._shape, verdict, fill=self._mask_fill, border=self._mask_border)  # type: ignore[arg-type]

    def _worker(self, prepare):
        if prepare is not None:
            try:
                prepare()
                self._usable = True
            except Exception:  # noqa: BLE001
                return
            finally:
                self._started.set()
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._work or self._ended)
                if self._cancel or not self._work:
                    return
                job = self._work.popleft()
                start = perf_counter_ns()
                if start >= job.expires:
                    job.failure = "expired"
                    self.expired += 1
                    continue
                self._in_flight, self._in_flight_start_ns = 1, start
            err_type, analysis_obj = "", None
            try:
                src = job.original
                if src is None:
                    raise ValueError("Missing source pixels")
                verdict = self._scan(src if isinstance(src, np.ndarray) else np.frombuffer(src, np.uint8).reshape(self._shape))
                if self._resolve is None:
                    output, boxes, error = self._paint_src(src, verdict), verdict.boxes, ""
                else:
                    if verdict is None:
                        raise ValueError("Missing frame analysis")
                    output, boxes, analysis_obj, error = None, (), verdict, ""
            except Exception as exc:  # noqa: BLE001
                output, boxes, analysis_obj, error, err_type = None, (), None, "scan_error", type(exc).__name__
            with self._cv:
                self._in_flight = self._in_flight_start_ns = 0
                if self._cancel:
                    return
                job.result, job.boxes, job.failure, job.analysis = output, boxes, error, analysis_obj
                job.ready = perf_counter_ns()
                job.cost = job.ready - start
                self.analyzed += 1
                self.failures += bool(error)
                if err_type:
                    self.last_error_type = err_type
                if not error:
                    prev_ready, self._last_ready = self._last_ready, job
                    self._gc_job(prev_ready)
                if job.ready > job.expires and len(self._work) > 1 and self._work[0].expires - job.ready < self._period:
                    skipped = self._work.popleft()
                    skipped.failure, skipped.original = "overload", None
                    self.expired += 1
                if self._resolve is None and job not in (self._last, self._last_ready):
                    job.original = None

    def end(self):
        with self._cv:
            self._ended = True
            for ref in (self._last, self._last_ready):
                if ref is not None and ref.refs <= 0:
                    ref.release()
            self._last = self._last_ready = None
            self._cv.notify_all()

    def _materialize_job(self, job: _Job) -> tuple[str, bytes | np.ndarray, tuple[Box, ...], int]:
        if self._resolve is not None:
            if job.analysis is None or job.original is None:
                return "scan_error", self._black, self._cover, 0
            try:
                verdict = self._resolve(job.analysis)
                if job.result is not None and job.boxes == verdict.boxes:
                    return "checked", job.result, job.boxes, job.cost
                job.result, job.boxes = self._paint_src(job.original, verdict), verdict.boxes
                return "checked", job.result, job.boxes, job.cost
            except Exception as exc:  # noqa: BLE001
                self.last_error_type, job.failure = type(exc).__name__, "scan_error"
                return "scan_error", self._black, self._cover, 0
        return ("checked", job.result, job.boxes, job.cost) if job.result is not None else ("scan_error", self._black, self._cover, 0)

    def take(self) -> Output:
        with self._cv:
            if not self._cv.wait_for(lambda: self._slots or self._ended, timeout=self._input_timeout):
                raise TimeoutError("Capture timed out")
            if not self._slots:
                raise StopIteration
            seq, stamp, due, job, reused = self._slots[0]
            while (rem := due - perf_counter_ns()) > 0 and not self._cancel:
                self._cv.wait(rem / 1e9)
            if self._cancel:
                raise StopIteration
            self._slots.popleft()
            status, pixels, boxes, cost, emitted_id, fresh = "missing", self._black, self._cover, 0, None, False

            if job is _HOLD_SLOT:
                cap_id, reused, rj = int(reused), True, self._last_ready
                if rj is not None and not rj.failure and rj.ready and rj.ready <= due and self._last_emitted_job_id < rj.job_id <= cap_id:
                    status, pixels, boxes, cost = self._materialize_job(rj)
                    if status == "checked":
                        emitted_id, fresh = rj.job_id, True
                elif self._last_safe_pixels is not None and self._hold_last_safe_ns > 0 and (perf_counter_ns() - self._last_safe_ns) <= self._hold_last_safe_ns:
                    status, pixels, boxes = "checked", self._last_safe_pixels, self._last_safe_boxes
                else:
                    status = "late"
            elif job is not None:
                job.refs -= 1
                if self._work and self._work[0] is job and job.expires == due:
                    self._work.popleft()
                    job.failure = "expired"
                    self.expired += 1
                if job.failure == "overload":
                    status = "overload"
                elif not job.ready or job.ready > due:
                    status = "late"
                elif job.failure:
                    status = "scan_error"
                else:
                    status, pixels, boxes, cost = self._materialize_job(job)
                    if status == "checked":
                        if job.job_id < self._last_emitted_job_id and self._last_safe_pixels is not None:
                            pixels, boxes, reused = self._last_safe_pixels, self._last_safe_boxes, True
                        else:
                            emitted_id, fresh = job.job_id, True
                self._gc_job(job)

            released = perf_counter_ns()
            if status == "checked":
                self._last_safe_pixels, self._last_safe_boxes = pixels, boxes
                if fresh:
                    self._last_safe_ns = released
                if emitted_id is not None and emitted_id > self._last_emitted_job_id:
                    self._last_emitted_job_id = emitted_id
            elif status in ("late", "overload") and self._hold_last_safe_ns > 0 and self._last_safe_pixels is not None and (released - self._last_safe_ns) <= self._hold_last_safe_ns:
                status, pixels, boxes, reused = "held", self._last_safe_pixels, self._last_safe_boxes, True
            else:
                self._last_safe_pixels, self._last_safe_boxes, self._last_safe_ns, self._last_ready = None, (), 0, None
            return Output(seq, stamp, due, released, status, boxes, pixels, cost, reused)

    def __iter__(self):
        while True:
            try:
                yield self.take()
            except StopIteration:
                return

    def drain(self, timeout: float):
        self.end()
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            raise TimeoutError("Analyzer did not drain")

    def close(self):
        with self._cv:
            self._cancel = self._ended = True
            self._last = self._last_ready = self._last_safe_pixels = None
            self._last_safe_boxes = ()
            self._slots.clear()
            self._work.clear()
            self._cv.notify_all()
        self._thread.join(timeout=0.25)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
