import random
import unittest
from threading import Event, Thread, get_ident
from time import perf_counter_ns, sleep
from unittest.mock import patch

import numpy as np

from stream_shield.gate import Gate, Masks, paint

FIRST = b"raw-contents"
SECOND = FIRST[:-1] + b"!"
DARK = bytes(len(FIRST))
KEEP = Masks(())
COVER = Masks(((1, 0, 1, 1),))


def build(scan, delay=100):
    return Gate(scan, width=2, height=2, delay_ms=delay)


class BufferTests(unittest.TestCase):
    def test_warm_up_precedes_capture_on_same_worker(self):
        threads = []

        def warm():
            threads.append(get_ident())

        def scan(_):
            threads.append(get_ident())
            return KEEP

        with Gate(scan, width=2, height=2, delay_ms=75, prepare=warm) as gate:
            self.assertEqual(len(threads), 1)
            self.assertNotEqual(get_ident(), threads[0])
            gate.submit(FIRST)
            self.assertEqual(gate.take().bgr, FIRST)
            self.assertEqual(threads, [threads[0], threads[0]])

    def test_no_input_on_failed_warm_up(self):
        def fail():
            raise ValueError("private diagnostic")

        with self.assertRaisesRegex(RuntimeError, "preparation failed") as error:
            Gate(lambda _: KEEP, width=2, height=2, delay_ms=20, prepare=fail)
        self.assertNotIn("private diagnostic", str(error.exception))

    def test_immutable_source_and_complete_mask(self):
        def scanner(a):
            self.assertFalse(a.flags.writeable)
            self.assertRaises(ValueError, a.setflags, write=True)
            return COVER

        with build(scanner) as stream:
            stream.submit(FIRST)
            stream.end()
            item = stream.take()
            self.assertEqual(item.bgr, FIRST[:3] + bytes(3) + FIRST[6:])
            self.assertEqual(item.status, "checked")
            self.assertNotIn("contents", repr(item))
            self.assertGreaterEqual(item.released_ns, item.deadline_ns)
            self.assertEqual(item.deadline_ns - item.captured_ns, 100_000_000)
            self.assertRaises(StopIteration, stream.take)

    def test_colored_fill_and_border(self):
        src = bytes([200] * (6 * 6 * 3))
        out = paint(
            src,
            (6, 6, 3),
            Masks(((1, 1, 4, 4),)),
            fill=(10, 20, 30),
            border=(40, 50, 60),
        )
        arr = np.frombuffer(out, np.uint8).reshape(6, 6, 3)
        self.assertTrue((arr[0, 0] == [200, 200, 200]).all())
        self.assertTrue((arr[1, 1] == [40, 50, 60]).all())
        self.assertTrue((arr[2, 2] == [10, 20, 30]).all())

    def test_one_byte_changes_need_new_decisions(self):
        seen = []

        def scanner(a):
            seen.append(a.tobytes())
            return COVER if a.tobytes() == SECOND else KEEP

        frames = [FIRST, FIRST, SECOND, SECOND, FIRST]
        with build(scanner) as stream:
            for row in frames:
                stream.submit(row)
            stream.end()
            outputs = list(stream)
        self.assertEqual(seen, [FIRST, SECOND, FIRST])
        self.assertEqual([x.sequence for x in outputs], list(range(5)))
        self.assertEqual([x.reused for x in outputs], [False, True, False, True, False])
        self.assertEqual(
            [x.bgr for x in outputs],
            [paint(row, (2, 2, 3), COVER if row == SECOND else KEEP) for row in frames],
        )

    def test_neither_missing_nor_mutable_can_bypass(self):
        with build(lambda _: KEEP) as s:
            for frame in [None, b"", FIRST[:-1], bytearray(FIRST), FIRST, None]:
                s.submit(frame)
            s.end()
            self.assertEqual([o.bgr for o in s], [DARK] * 4 + [FIRST, DARK])
            self.assertEqual(s.analyzed, 1)

    def test_exceptions_and_invalid_geometry(self):
        answers = iter(
            [
                None,
                Masks([]),
                Masks(((0, 0, 0, 1),)),
                Masks(((0.0, 1, 1, 1),)),
                Masks(((0, 0, 1, 1), (-1, 1, 3, 1))),
                Masks(((1, 1, 2, 1),)),
            ]
        )
        with build(lambda _: next(answers), 200) as s:
            for _ in range(4):
                s.submit(FIRST)
                s.submit(SECOND)
            s.end()
            outputs = list(s)
            self.assertEqual(len(outputs), 8)
            self.assertTrue(
                all(
                    o.status == "scan_error"
                    and o.bgr == DARK
                    and o.boxes == ((0, 0, 2, 2),)
                    for o in outputs
                )
            )
            self.assertEqual(s.failures, 8)

    def test_late_even_when_consumer_reads_later(self):
        finish = Event()

        def scanner(_):
            finish.wait(3)
            return KEEP

        with build(scanner, 35) as s:
            s.submit(FIRST)
            sleep(0.07)
            finish.set()
            sleep(0.05)
            o = s.take()
            self.assertEqual((o.status, o.bgr), ("late", DARK))
            s.submit(SECOND)
            self.assertEqual(s.take().bgr, SECOND)

    def test_overload_does_not_leave_all_frames_one_tick_late(self):
        entered, resume = Event(), Event()
        clock = [1_000_000_000]
        seen = []
        third = b"third sample"

        def scan(a):
            data = a.tobytes()
            seen.append(data)
            if data == FIRST:
                entered.set()
                resume.wait(2)
                clock[0] = 1_110_000_000
            else:
                clock[0] += 36_000_000
            return COVER

        with (
            patch("stream_shield.gate.perf_counter_ns", side_effect=lambda: clock[0]),
            build(scan, 100) as stream,
        ):
            stream.submit(FIRST)
            self.assertTrue(entered.wait(1))
            clock[0] = 1_033_000_000
            stream.submit(SECOND)
            clock[0] = 1_066_000_000
            stream.submit(third)
            resume.set()
            stream.drain(timeout=2)
            clock[0] = 1_200_000_000
            outputs = list(stream)
            self.assertEqual(seen, [FIRST, third])
            self.assertEqual(
                [o.status for o in outputs], ["late", "overload", "checked"]
            )

    def test_paint_matches_independent_raster(self):
        rng = random.Random(302)
        rows, cols = 29, 41
        source = rng.randbytes(rows * cols * 3)
        for n in (1, 2, 7):
            boxes = []
            reference = bytearray(source)
            for _ in range(n):
                x, y = rng.randrange(cols), rng.randrange(rows)
                w, h = rng.randint(1, cols - x), rng.randint(1, rows - y)
                boxes.append((x, y, w, h))
                for j in range(y, y + h):
                    for k in range(x, x + w):
                        pos = (j * cols + k) * 3
                        reference[pos : pos + 3] = bytes(3)
            result = paint(source, (rows, cols, 3), Masks(tuple(boxes)))
            self.assertIs(type(result), bytes)
            self.assertEqual(result, bytes(reference))

    def test_invalid_clocks_and_cancel(self):
        with build(lambda _: COVER) as s:
            stamp = perf_counter_ns()
            s.submit(FIRST, stamp)
            self.assertRaises(ValueError, s.submit, SECOND, stamp)
            self.assertRaises(ValueError, s.submit, SECOND, stamp - 1)
            self.assertRaises(ValueError, s.submit, SECOND, stamp + 10**10)
            s.end()
            self.assertRaises(RuntimeError, s.submit, FIRST)
            self.assertEqual(len(list(s)), 1)

        stream = build(lambda _: KEEP, 800)
        stream.submit(FIRST)
        outputs = []
        pending = Thread(target=lambda: outputs.extend(stream))
        pending.start()
        stream.close()
        pending.join(timeout=1)
        self.assertFalse(pending.is_alive())
        self.assertEqual(outputs, [])

    def test_backpressure_sample_and_hold_prevents_movement_blackouts(self):
        # Simulate slow 70ms full-screen movement at 30fps (33ms period) behind a 350ms buffer.
        # With pending_work >= 2 backpressure holding the last verified frame, ZERO frames expire!
        def slow_scan(_):
            sleep(0.07)
            return COVER

        with Gate(slow_scan, width=2, height=2, delay_ms=350, fps=30) as gate:
            prev = None
            held = 0

            def producer():
                nonlocal prev, held
                for i in range(18):
                    frame = bytes([i % 250 + 1]) * 12
                    if prev is not None and gate.pending_work >= 2:
                        held += 1
                        gate.submit(prev)
                    else:
                        prev = frame
                        gate.submit(frame)
                    sleep(0.033)
                gate.end()

            t = Thread(target=producer, daemon=True)
            t.start()
            outputs = list(gate)
            t.join(timeout=2)

        self.assertEqual(len(outputs), 18)
        self.assertGreater(held, 0)
        self.assertTrue(all(o.status == "checked" for o in outputs))
        self.assertTrue(all(o.boxes == COVER.boxes for o in outputs))

    def test_fail_closed_hold_last_safe_eliminates_late_blackout_but_blacks_out_on_error_or_stall(self):
        # Frame 0 passes cleanly (masked pixels); Frame 1 takes 110ms (>60ms delay -> held);
        # Frame 2 raises scan_error -> MUST drop immediately to solid black (never hold on error!).
        calls = [0]

        def flaky_scan(arr):
            calls[0] += 1
            if calls[0] == 1:
                return Masks(((0, 0, 1, 1),))
            if calls[0] == 2:
                sleep(0.11)
                return KEEP
            raise RuntimeError("detector boom")

        with Gate(
            flaky_scan,
            width=2,
            height=2,
            delay_ms=60,
            fps=30,
            hold_last_safe_ms=400,
        ) as gate:
            gate.submit(FIRST)
            out0 = gate.take()
            self.assertEqual(out0.status, "checked")
            self.assertEqual(out0.boxes, ((0, 0, 1, 1),))

            # Frame 1 exceeds 60ms deadline -> MUST emit already-verified out0 pixels with status="held"!
            gate.submit(SECOND)
            out1 = gate.take()
            self.assertEqual(out1.status, "held")
            self.assertEqual(out1.bgr, out0.bgr)
            self.assertEqual(out1.boxes, out0.boxes)

            # Wait for Frame 1 worker to finish so Frame 2 runs and raises scan_error
            sleep(0.08)
            third = bytes(range(200, 212))
            gate.submit(third)
            out2 = gate.take()
            self.assertEqual(out2.status, "scan_error")
            self.assertEqual(out2.bgr, bytes(12))
            self.assertEqual(out2.boxes, ((0, 0, 2, 2),))

    def test_submit_hold_reuses_last_ready_job_instead_of_in_flight_job(self):
        calls = [0]

        def slow_second(_):
            calls[0] += 1
            if calls[0] == 1:
                return Masks(((0, 0, 1, 1),))
            sleep(0.12)
            return KEEP

        with Gate(slow_second, width=2, height=2, delay_ms=60, fps=30, hold_last_safe_ms=400) as gate:
            gate.submit(FIRST)
            out0 = gate.take()
            self.assertEqual(out0.status, "checked")

            # Start slow frame 1, then immediately submit_hold() for frame 2 while frame 1 is in flight!
            gate.submit(SECOND)
            sleep(0.01)
            gate.submit_hold()
            out1 = gate.take()
            out2 = gate.take()
            self.assertEqual(out1.status, "held")
            self.assertEqual(out1.bgr, out0.bgr)
            # Frame 2 reused the ALREADY-VERIFIED out0 job directly (checked, not cascading late)!
            self.assertEqual(out2.status, "checked")
            self.assertEqual(out2.bgr, out0.bgr)
            self.assertTrue(out2.reused)

    def test_publisher_accepts_held_safe_frame_and_covers_errors(self):
        from time import perf_counter_ns

        from stream_shield.gate import Output
        from stream_shield.publish import HEIGHT, WIDTH, Publisher

        pub = Publisher.__new__(Publisher)
        pub._staging = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
        pub._entries = bytearray(64)
        pub._repeat = 0
        pub._serial = 0
        pub._last = -1
        pub._previous = None
        events: list[str] = []
        pub._write = lambda *, repeated=False: events.append("repeat" if repeated else "write")
        pub._cover = lambda: (setattr(pub, "_previous", None), events.append("cover"))

        frame = bytes(WIDTH * HEIGHT * 3)
        now = perf_counter_ns()
        cap = now - 60_000_000
        due = now - 10_000_000
        rel = now - 1_000_000

        pub.send(Output(0, cap, due, rel, "checked", (), frame, 5_000_000, False))
        # Fail-closed safe hold reuses the exact previous verified frame without blacking out!
        pub.send(Output(1, cap + 1, due + 1, rel + 1, "held", (), frame, 0, True))
        # Hard failures still fail closed to opaque black!
        pub.send(Output(2, cap + 2, due + 2, rel + 2, "late", ((0, 0, WIDTH, HEIGHT),), frame, 0, False))
        pub.send(Output(3, cap + 3, due + 3, rel + 3, "scan_error", ((0, 0, WIDTH, HEIGHT),), frame, 0, False))
        self.assertEqual(events, ["write", "repeat", "cover", "cover"])

    def test_submit_hold_never_moves_backwards_in_time_when_in_flight_finishes_on_time(self):
        calls = [0]

        def medium_second(_):
            calls[0] += 1
            if calls[0] == 2:
                # Slower than 1 frame tick (16ms), but finishes WELL before 80ms deadline!
                sleep(0.03)
            return KEEP

        third = bytes(range(150, 162))
        with Gate(medium_second, width=2, height=2, delay_ms=80, fps=30, hold_last_safe_ms=400) as gate:
            gate.submit(FIRST)
            out0 = gate.take()
            self.assertEqual(out0.bgr, FIRST)

            # Submit SECOND (takes 30ms), then submit_hold() 10ms later while SECOND is still in flight!
            gate.submit(SECOND)
            sleep(0.01)
            gate.submit_hold()
            sleep(0.03)
            gate.submit(third)

            out1 = gate.take()
            out2 = gate.take()
            out3 = gate.take()
            # Output MUST stay strictly monotonic: FIRST -> SECOND -> SECOND -> third (NEVER SECOND -> FIRST!)
            self.assertEqual(out1.status, "checked")
            self.assertEqual(out1.bgr, SECOND)
            self.assertEqual(out2.status, "checked")
            self.assertEqual(out2.bgr, SECOND)
            self.assertTrue(out2.reused)
            self.assertEqual(out3.status, "checked")
            self.assertEqual(out3.bgr, third)

    def test_zero_copy_readonly_ndarray_submit_and_paint(self):
        arr = np.full((2, 2, 3), 200, dtype=np.uint8)
        with Gate(lambda _: Masks(((0, 0, 1, 1),)), width=2, height=2, delay_ms=40, fps=30) as gate:
            gate.submit(arr)
            self.assertFalse(arr.flags.writeable)
            gate.submit(arr)  # O(1) identity dedup
            out0 = gate.take()
            out1 = gate.take()
            self.assertEqual(out0.status, "checked")
            self.assertIsInstance(out0.bgr, np.ndarray)
            self.assertFalse(out0.bgr.flags.writeable)
            self.assertEqual(tuple(out0.bgr[0, 0]), (0, 0, 0))
            self.assertEqual(tuple(out0.bgr[1, 1]), (200, 200, 200))
            self.assertIs(out1.bgr, out0.bgr)
            self.assertTrue(out1.reused)
            self.assertEqual(gate.analyzed, 1)
