from screen_redact.ordering import order_lines
from screen_redact.types import OcrLine, Region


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
