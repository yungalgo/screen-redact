from screen_redact.ordering import (
    merge_same_row_lines,
    order_lines,
    split_spatial_panes,
)
from screen_redact.types import CharSpan, OcrLine, Region


def test_split_pane_xy_cut_keeps_left_and_right_panes_contiguous():
    # Top macOS menu bar spans both sides; body has left pane (x=40..900) and right pane (x=1350..2300)
    lines = [
        OcrLine(Region(24, 6, 80, 18), "Cursor", 0.99),
        OcrLine(Region(2300, 6, 120, 18), "4:15 PM", 0.99),
        # Interleaved input order (naive y-sort)
        OcrLine(Region(40, 120, 500, 22), "LEFT_1", 0.99),
        OcrLine(Region(1350, 120, 500, 22), "RIGHT_1", 0.99),
        OcrLine(Region(40, 160, 500, 22), "LEFT_2", 0.99),
        OcrLine(Region(1350, 160, 500, 22), "RIGHT_2", 0.99),
        OcrLine(Region(40, 200, 500, 22), "LEFT_3", 0.99),
        OcrLine(Region(1350, 200, 500, 22), "RIGHT_3", 0.99),
    ]
    ordered = [ln.text for ln in order_lines(lines, 2560, 1440)]
    assert ordered == [
        "Cursor",
        "4:15 PM",
        "LEFT_1",
        "LEFT_2",
        "LEFT_3",
        "RIGHT_1",
        "RIGHT_2",
        "RIGHT_3",
    ]


def test_same_row_label_and_value_stay_left_to_right():
    lines = [
        OcrLine(Region(600, 200, 240, 22), "alice@example.io", 0.99),
        OcrLine(Region(420, 202, 80, 20), "Email", 0.99),
        OcrLine(Region(420, 260, 80, 20), "Phone", 0.99),
        OcrLine(Region(600, 258, 200, 22), "(415) 555-0192", 0.99),
    ]
    # Gap between 500 and 600 is 100px (> 3.5% of 1920 = 67px) so XY-cut splits labels vs values if pure columns,
    # whereas compact label/value gap (40px) stays paired row-by-row.
    compact = [
        OcrLine(Region(540, 200, 240, 22), "alice@example.io", 0.99),
        OcrLine(Region(420, 202, 80, 20), "Email", 0.99),
        OcrLine(Region(420, 260, 80, 20), "Phone", 0.99),
        OcrLine(Region(540, 258, 200, 22), "(415) 555-0192", 0.99),
    ]
    ordered = [ln.text for ln in order_lines(compact, 2560, 1440)]
    assert ordered == ["Email", "alice@example.io", "Phone", "(415) 555-0192"]
    assert len(order_lines(lines, 1920, 1080)) == 4


def test_merge_same_row_words_rejoins_large_browser_font_boxes():
    # Simulates PP-OCRv5_det splitting large Safari text into individual word boxes
    words = [
        OcrLine(Region(739, 646, 66, 36), "142", 1.0, tuple(CharSpan(739 + i * 22, 739 + (i + 1) * 22) for i in range(3))),
        OcrLine(Region(806, 644, 145, 43), "Example", 1.0, tuple(CharSpan(806 + i * 20, 806 + (i + 1) * 20) for i in range(7))),
        OcrLine(Region(948, 645, 92, 43), "Way,", 1.0, tuple(CharSpan(948 + i * 23, 948 + (i + 1) * 23) for i in range(4))),
        OcrLine(Region(1040, 643, 107, 44), "Test", 1.0, tuple(CharSpan(1040 + i * 26, 1040 + (i + 1) * 26) for i in range(4))),
        OcrLine(Region(1126, 643, 96, 46), "City", 1.0, tuple(CharSpan(1126 + i * 24, 1126 + (i + 1) * 24) for i in range(4))),
    ]
    merged = merge_same_row_lines(words)
    assert len(merged) == 1
    assert merged[0].text == "142 Example Way, Test City"
    assert len(merged[0].char_spans) == len(merged[0].text)
    assert merged[0].region.x == 739 and merged[0].region.right == 1222


def test_split_spatial_panes_separates_left_and_right_columns():
    lines = [
        OcrLine(Region(40, 120, 400, 20), "L1", 0.99),
        OcrLine(Region(40, 600, 400, 20), "L2", 0.99),
        OcrLine(Region(40, 1100, 400, 20), "L3", 0.99),
        OcrLine(Region(1400, 120, 400, 20), "R1", 0.99),
        OcrLine(Region(1400, 600, 400, 20), "R2", 0.99),
    ]
    panes = split_spatial_panes(lines, 2560, 1440)
    assert panes == [[0, 1, 2], [3, 4]]
