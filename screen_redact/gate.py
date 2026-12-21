"""Fail-closed ordered queue with one analyzer worker and a hard decision deadline."""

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


def paint_array(
    source: np.ndarray,
    shape: tuple[int, int, int],
    decision: Masks,
    *,
    fill: tuple[int, int, int] = (0, 0, 0),
    border: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Single-copy GIL-released immutable array paint (zero bytearray->bytes double copy)."""
    if type(decision) is not Masks or type(decision.boxes) is not tuple:
        raise ValueError("No explicit decision")
    height, width, channels = shape
    if (
        type(source) is not np.ndarray
        or source.dtype != np.uint8
        or source.shape != shape
        or not source.flags.c_contiguous
        or channels != 3
    ):
        raise ValueError("Invalid source")
    if not decision.boxes:
        if source.flags.writeable:
            source = source.copy()
            source.flags.writeable = False
        return source
    for box in decision.boxes:
        if (
            type(box) is not tuple
            or len(box) != 4
            or not all(type(i) is int for i in box)
        ):
            raise ValueError("Invalid geometry")
        x, y, w, h = box
        if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
            raise ValueError("Mask outside image")
    pixels = source.copy()
    for x, y, w, h in decision.boxes:
        pixels[y : y + h, x : x + w] = fill
        if border is not None and w >= 2 and h >= 2:
            pixels[y, x : x + w] = border
            pixels[y + h - 1, x : x + w] = border
            pixels[y : y + h, x] = border
            pixels[y : y + h, x + w - 1] = border
    pixels.flags.writeable = False
    return pixels


def paint(
    source: bytes,
    shape: tuple[int, int, int],
    decision: Masks,
    *,
    fill: tuple[int, int, int] = (0, 0, 0),
    border: tuple[int, int, int] | None = None,
) -> bytes:
    """Validate the entire decision, then overwrite all channels with opaque pixels."""
    if type(decision) is not Masks or type(decision.boxes) is not tuple:
        raise ValueError("No explicit decision")
    height, width, channels = shape
    if (
        type(source) is not bytes
        or channels != 3
        or len(source) != height * width * channels
    ):
        raise ValueError("Invalid source")
    if not decision.boxes:
        return source
    for box in decision.boxes:
        if (
            type(box) is not tuple
            or len(box) != 4
            or not all(type(i) is int for i in box)
        ):
            raise ValueError("Invalid geometry")
        x, y, w, h = box
        if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
            raise ValueError("Mask outside image")
    if len(decision.boxes) == 1 and fill == (0, 0, 0) and border is None:
        x, y, w, h = decision.boxes[0]
        blank = bytes(w * channels)
        view = memoryview(source)
        segments = []
        last = 0
        for row in range(y, y + h):
            start = (row * width + x) * channels
            segments.extend((view[last:start], blank))
            last = start + len(blank)
        segments.append(view[last:])
        return b"".join(segments)
    result = bytearray(source)
    pixels = np.frombuffer(result, np.uint8).reshape(shape)
    for x, y, w, h in decision.boxes:
        pixels[y : y + h, x : x + w] = fill
        if border is not None and w >= 2 and h >= 2:
            pixels[y, x : x + w] = border
            pixels[y + h - 1, x : x + w] = border
            pixels[y : y + h, x] = border
            pixels[y : y + h, x + w - 1] = border
    return bytes(result)


class Gate:
    """One capture producer and one output consumer. A gate belongs to one stream.

    Pixel buffers are immutable. Only identical adjacent images share a job.
    Workers never write to an output frame or a subsequent job. On failure the
    only replacement is a fresh slot displaying the opaque full-frame cover.
    """

    def __init__(
        self,
        scan,
        *,
        width: int,
        height: int,
        delay_ms: int,
        fps: int = 30,
        input_timeout: float | None = None,
        prepare=None,
        resolve=None,
        mask_fill: tuple[int, int, int] = (0, 0, 0),
        mask_border: tuple[int, int, int] | None = None,
        hold_last_safe_ms: int = 0,
    ):
        if (
            not all(type(v) is int and v > 0 for v in (width, height, delay_ms, fps))
            or delay_ms > 10_000
            or type(hold_last_safe_ms) is not int
            or hold_last_safe_ms < 0
        ):
            raise ValueError("Invalid geometry, rate or delay")
        self._input_timeout = input_timeout
        self._scan = scan
        self._resolve = resolve
        self._mask_fill = mask_fill
        self._mask_border = mask_border
        self._delay = delay_ms * 1_000_000
        self._hold_last_safe_ns = hold_last_safe_ms * 1_000_000
        self._period = 1_000_000_000 // fps
        self._shape = (height, width, 3)
        self._black = bytes(width * height * 3)
        self._cover = ((0, 0, width, height),)
        self._slots = deque()
        self._work = deque()
        self._last = None
        self._last_ready: _Job | None = None
        self._last_safe_pixels: bytes | np.ndarray | None = None
        self._last_safe_boxes: tuple[Box, ...] = ()
        self._last_safe_ns: int = 0
        self._next_job_id: int = 0
        self._last_emitted_job_id: int = -1
        self._time = -1
        self._cv = Condition()
        self.capacity = (fps * delay_ms + 999) // 1000 + 5
        self.accepted = 0
        self.analyzed = 0
        self.failures = 0
        self.expired = 0
        self.peak_slots = 0
        self._in_flight = 0
        self._in_flight_start_ns = 0
        self.last_error_type = ""
        self._ended = False
        self._cancel = False
        self._started = Event()
        self._usable = False
        self._thread = Thread(
            target=self._worker, args=(prepare,), name="screen-redact-worker", daemon=True
        )
        self._thread.start()
        if prepare is not None and (not self._started.wait(120) or not self._usable):
            self.close()
            raise RuntimeError("Analyzer preparation failed before capture")

    @property
    def pending_work(self) -> int:
        """Number of distinct unanalyzed/in-flight frames currently queued for the worker."""
        with self._cv:
            return len(self._work) + self._in_flight

    @property
    def in_flight_ms(self) -> float:
        """Elapsed milliseconds of the currently running analyzer job (0.0 if idle)."""
        with self._cv:
            if not self._in_flight or self._in_flight_start_ns <= 0:
                return 0.0
            return (perf_counter_ns() - self._in_flight_start_ns) / 1_000_000.0

    def submit(self, pixels: bytes | np.ndarray | None, captured_ns: int | None = None):
        """A missing or malformed image gets a black slot. A full queue stops input."""
        now = perf_counter_ns()
        stamp = now if captured_ns is None else captured_ns
        with self._cv:
            if self._ended:
                raise RuntimeError("Input closed")
            if (
                type(stamp) is not int
                or stamp < 0
                or stamp <= self._time
                or stamp > now
            ):
                raise ValueError("Invalid capture clock")
            if len(self._slots) >= self.capacity:
                raise BufferError("Output stalled. Stop capture.")
            self._time = stamp
            due = stamp + self._delay
            same = False
            valid_bytes = type(pixels) is bytes and len(pixels) == len(self._black)
            valid_arr = (
                type(pixels) is np.ndarray
                and pixels.dtype == np.uint8
                and pixels.shape == self._shape
                and pixels.flags.c_contiguous
            )
            if valid_arr:
                pixels.flags.writeable = False
            if not (valid_bytes or valid_arr):
                job = None
                self._last = None
            elif (
                self._last is not None
                and not self._last.failure
                and (
                    self._last.original is pixels
                    or (valid_bytes and type(self._last.original) is bytes and self._last.original == pixels)
                )
            ):
                job = self._last
                job.expires = due
                job.refs += 1
                same = True
            else:
                if (
                    self._last is not None
                    and self._last.refs <= 0
                    and self._last is not self._last_ready
                ):
                    self._last.original = None
                    self._last.analysis = None
                    self._last.result = None
                self._next_job_id += 1
                job = _Job(pixels, due, job_id=self._next_job_id, refs=1)
                self._last = job
                self._work.append(job)
            self._slots.append((self.accepted, stamp, due, job, same))
            self.accepted += 1
            self.peak_slots = max(self.peak_slots, len(self._slots))
            self._cv.notify_all()

    def submit_hold(self, captured_ns: int | None = None):
        """Queue a monotonic hold slot for 1 tick during analyzer backpressure.

        Resolved lazily at release time (`take()`): if a newer in-flight frame finishes before
        this slot's deadline, that newer verified frame is emitted immediately; otherwise the
        most recently emitted verified frame is held so output NEVER moves backwards in time and
        NEVER cascades late blackouts.
        """
        now = perf_counter_ns()
        stamp = now if captured_ns is None else captured_ns
        with self._cv:
            if self._ended:
                raise RuntimeError("Input closed")
            if (
                type(stamp) is not int
                or stamp < 0
                or stamp <= self._time
                or stamp > now
            ):
                raise ValueError("Invalid capture clock")
            if len(self._slots) >= self.capacity:
                raise BufferError("Output stalled. Stop capture.")
            self._time = stamp
            due = stamp + self._delay
            self._slots.append((self.accepted, stamp, due, _HOLD_SLOT, self._next_job_id))
            self.accepted += 1
            self.peak_slots = max(self.peak_slots, len(self._slots))
            self._cv.notify_all()

    def _worker(self, prepare):
        if prepare is not None:
            try:
                prepare()
                self._usable = True
            except Exception:  # noqa: BLE001 — fail closed before capture opens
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
                self._in_flight = 1
                self._in_flight_start_ns = start
            err_type = ""
            analysis_obj = None
            try:
                src_orig = job.original
                if src_orig is None:
                    raise ValueError("Missing source pixels")
                if isinstance(src_orig, np.ndarray):
                    original = src_orig
                else:
                    original = np.frombuffer(src_orig, np.uint8).reshape(self._shape)
                verdict = self._scan(original)
                if self._resolve is None:
                    if isinstance(src_orig, np.ndarray):
                        output = paint_array(
                            src_orig,
                            self._shape,
                            verdict,
                            fill=self._mask_fill,
                            border=self._mask_border,
                        )
                    else:
                        output = paint(
                            src_orig,
                            self._shape,
                            verdict,
                            fill=self._mask_fill,
                            border=self._mask_border,
                        )
                    boxes = verdict.boxes
                else:
                    if verdict is None:
                        raise ValueError("Missing frame analysis")
                    output = None
                    boxes = ()
                    analysis_obj = verdict
                error = ""
            except Exception as exc:  # noqa: BLE001 — fail closed to black without leaking screen text
                # Never forward exception text; only store exception class name.
                output, boxes, error = None, (), "scan_error"
                analysis_obj = None
                err_type = type(exc).__name__
            with self._cv:
                self._in_flight = 0
                self._in_flight_start_ns = 0
                if self._cancel:
                    return
                job.result, job.boxes, job.failure = output, boxes, error
                job.analysis = analysis_obj
                job.ready = perf_counter_ns()
                job.cost = job.ready - start
                self.analyzed += 1
                self.failures += bool(error)
                if err_type:
                    self.last_error_type = err_type
                if not error:
                    prev_ready = self._last_ready
                    self._last_ready = job
                    if (
                        prev_ready is not None
                        and prev_ready is not job
                        and prev_ready is not self._last
                        and prev_ready.refs <= 0
                    ):
                        prev_ready.original = None
                        prev_ready.analysis = None
                        prev_ready.result = None
                if (
                    job.ready > job.expires
                    and len(self._work) > 1
                    and self._work[0].expires - job.ready < self._period
                ):
                    skipped = self._work.popleft()
                    skipped.failure = "overload"
                    skipped.original = None
                    self.expired += 1
                if (
                    self._resolve is None
                    and job is not self._last
                    and job is not self._last_ready
                ):
                    job.original = None

    def end(self):
        """Seal the input, preserving outstanding decisions through final output."""
        with self._cv:
            self._ended = True
            for ref in (self._last, self._last_ready):
                if ref is not None and ref.refs <= 0:
                    ref.original = None
                    ref.analysis = None
                    ref.result = None
            self._last = None
            self._last_ready = None
            self._cv.notify_all()

    def _materialize_job(self, job: _Job) -> tuple[str, bytes | np.ndarray, tuple[Box, ...], int]:
        """Resolve and paint a completed job (caller holds `self._cv`)."""
        if self._resolve is not None:
            if job.analysis is None or job.original is None:
                return "scan_error", self._black, self._cover, 0
            try:
                resolved_verdict = self._resolve(job.analysis)
                if job.result is not None and job.boxes == resolved_verdict.boxes:
                    return "checked", job.result, job.boxes, job.cost
                if isinstance(job.original, np.ndarray):
                    pixels: bytes | np.ndarray = paint_array(
                        job.original,
                        self._shape,
                        resolved_verdict,
                        fill=self._mask_fill,
                        border=self._mask_border,
                    )
                else:
                    pixels = paint(
                        job.original,
                        self._shape,
                        resolved_verdict,
                        fill=self._mask_fill,
                        border=self._mask_border,
                    )
                job.result = pixels
                job.boxes = resolved_verdict.boxes
                return "checked", pixels, job.boxes, job.cost
            except Exception as exc:  # noqa: BLE001 — fail closed to black
                self.last_error_type = type(exc).__name__
                job.failure = "scan_error"
                return "scan_error", self._black, self._cover, 0
        if job.result is None:
            return "scan_error", self._black, self._cover, 0
        return "checked", job.result, job.boxes, job.cost

    def take(self) -> Output:
        """Wait through the deadline even on an early clear, error or missing image."""
        with self._cv:
            if not self._cv.wait_for(
                lambda: self._slots or self._ended, timeout=self._input_timeout
            ):
                raise TimeoutError("Capture timed out")
            if not self._slots:
                raise StopIteration
            seq, stamp, due, job, reused = self._slots[0]
            while (remaining := due - perf_counter_ns()) > 0 and not self._cancel:
                self._cv.wait(remaining / 1e9)
            if self._cancel:
                raise StopIteration
            self._slots.popleft()
            status = "missing"
            pixels = self._black
            boxes = self._cover
            cost = 0
            emitted_job_id: int | None = None
            fresh_verified = False

            if job is _HOLD_SLOT:
                cap_job_id = int(reused)
                reused = True
                ready_job = self._last_ready
                if (
                    ready_job is not None
                    and not ready_job.failure
                    and ready_job.ready
                    and ready_job.ready <= due
                    and self._last_emitted_job_id < ready_job.job_id <= cap_job_id
                ):
                    status, pixels, boxes, cost = self._materialize_job(ready_job)
                    if status == "checked":
                        emitted_job_id = ready_job.job_id
                        fresh_verified = True
                elif self._last_safe_pixels is not None:
                    now_hold = perf_counter_ns()
                    if (
                        self._hold_last_safe_ns == 0
                        or (now_hold - self._last_safe_ns) <= self._hold_last_safe_ns
                    ):
                        status = "checked"
                        pixels = self._last_safe_pixels
                        boxes = self._last_safe_boxes
                    else:
                        status = "late"
                elif (
                    ready_job is not None
                    and not ready_job.failure
                    and ready_job.ready
                    and ready_job.ready <= due
                    and ready_job.job_id <= cap_job_id
                ):
                    status, pixels, boxes, cost = self._materialize_job(ready_job)
                    if status == "checked":
                        emitted_job_id = ready_job.job_id
                        fresh_verified = True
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
                        if (
                            job.job_id < self._last_emitted_job_id
                            and self._last_safe_pixels is not None
                        ):
                            # Never move backwards in time if an older job lands after a newer one.
                            pixels = self._last_safe_pixels
                            boxes = self._last_safe_boxes
                            reused = True
                        else:
                            emitted_job_id = job.job_id
                            fresh_verified = True
                if (
                    job.refs <= 0
                    and job is not self._last
                    and job is not self._last_ready
                ):
                    job.original = None
                    job.analysis = None
                    job.result = None
            released = perf_counter_ns()
            if status == "checked":
                self._last_safe_pixels = pixels
                self._last_safe_boxes = boxes
                if fresh_verified:
                    self._last_safe_ns = released
                if emitted_job_id is not None and emitted_job_id > self._last_emitted_job_id:
                    self._last_emitted_job_id = emitted_job_id
            elif (
                status in ("late", "overload")
                and self._hold_last_safe_ns > 0
                and self._last_safe_pixels is not None
                and (released - self._last_safe_ns) <= self._hold_last_safe_ns
            ):
                # Fail-closed transient hold: re-emit the already-verified, already-redacted
                # previous frame instead of strobing full-screen black during typing/scrolling.
                # Hard blackout still fires immediately on scan_error, missing, Frame 0, or stall.
                status = "held"
                pixels = self._last_safe_pixels
                boxes = self._last_safe_boxes
                reused = True
            else:
                self._last_safe_pixels = None
                self._last_safe_boxes = ()
                self._last_safe_ns = 0
                self._last_emitted_job_id = -1
            return Output(
                seq, stamp, due, released, status, boxes, pixels, cost, reused
            )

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
        """Abort without ever flushing raw pixels. A hung scanner cannot delay blackout."""
        with self._cv:
            self._cancel = True
            self._ended = True
            self._last = None
            self._last_ready = None
            self._last_safe_pixels = None
            self._last_safe_boxes = ()
            self._last_emitted_job_id = -1
            self._slots.clear()
            self._work.clear()
            self._cv.notify_all()
        self._thread.join(timeout=0.25)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
