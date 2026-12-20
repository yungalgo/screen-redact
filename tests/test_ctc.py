import numpy as np

from screen_redact.ctc import (
    decode_ctc_with_spans,
    merge_nearby_boxes,
    span_to_box,
    stitch_tiled_lines,
)
from screen_redact.types import CharSpan, OcrLine, Region


def test_ctc_decode_collapses_repeats_and_maps_pixel_bounds():
    vocab = ["", "A", "B", "C", " "]
    # 16 time steps across bucket_width=320, with resized crop width=160 covering steps 0..8
    # Crop rect in screen coords: x=100, w=80 -> each canvas px = 0.5 screen px
    # Emit " A B " with repeated indices: [4, 0, 1, 1, 0, 4, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    indices = np.array([4, 0, 1, 1, 0, 4, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    scores = np.full(16, 0.95, dtype=np.float32)

    text, conf, spans = decode_ctc_with_spans(
        indices,
        scores,
        vocab,
        rect=Region(100, 200, 80, 24),
        scaled_width=160,
        bucket_width=320,
    )
    assert text == "A B"
    assert abs(conf - 0.95) < 1e-5
    assert len(spans) == 3
    # 'A' spans steps [2, 4) -> canvas [40, 80) -> screen [120, 140)
    assert spans[0] == CharSpan(120, 140)
    # ' ' spans step [5, 6) -> canvas [100, 120) -> screen [150, 160)
    assert spans[1] == CharSpan(150, 160)
    # 'B' spans step [6, 7) -> canvas [120, 140) -> screen [160, 170)
    assert spans[2] == CharSpan(160, 170)


def test_stitch_tiled_lines_exact_text_overlap():
    parent = Region(0, 100, 1000, 20)
    t0 = "API_KEY=sk-proj-abc123"
    s0 = tuple(CharSpan(i * 20, (i + 1) * 20) for i in range(len(t0)))
    c0 = OcrLine(Region(0, 100, 440, 20), t0, 0.96, s0)

    # Tile 1 starts at x=240 covering "proj-abc123def456"
    t1 = "proj-abc123def456"
    s1 = tuple(CharSpan(220 + i * 20, 220 + (i + 1) * 20) for i in range(len(t1)))
    c1 = OcrLine(Region(220, 100, 360, 20), t1, 0.94, s1)

    stitched = stitch_tiled_lines(parent, [c0, c1])
    assert stitched.text == "API_KEY=sk-proj-abc123def456"
    assert len(stitched.char_spans) == len(stitched.text)
    assert stitched.char_spans[-1].x1 == s1[-1].x1


def test_surgical_span_to_box_only_covers_secret_subspan():
    text = "TOKEN=secret1234"
    spans = tuple(CharSpan(100 + i * 10, 100 + (i + 1) * 10) for i in range(len(text)))
    line = OcrLine(Region(100, 300, 160, 20), text, 0.99, spans)

    # Secret starts at index 6 ("secret1234" -> screen x = 160..260)
    box = span_to_box(line, 6, 16, 2560, 1440)
    x, y, w, h = box
    assert x > 140  # Does NOT needlessly wipe out "TOKEN" at x=100..150
    assert x <= 160
    assert x + w >= 260
    assert y < 300 and y + h > 320


def test_merge_nearby_boxes():
    boxes = [(100, 200, 50, 20), (156, 201, 40, 19), (100, 400, 50, 20)]
    merged = merge_nearby_boxes(boxes, x_gap=12)
    assert merged == ((100, 200, 96, 20), (100, 400, 50, 20))


def test_merge_nearby_boxes_never_merges_vertically_adjacent_rows():
    # Two stacked lines touching slightly vertically must stay separate 1-line pills.
    boxes = [(100, 200, 220, 20), (100, 218, 220, 20)]
    merged = merge_nearby_boxes(boxes)
    assert len(merged) == 2
