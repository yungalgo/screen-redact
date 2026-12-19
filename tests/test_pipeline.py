from screen_redact.pipeline import propagate_flagged_spans
from screen_redact.types import OcrLine, Region, TextSpan


def test_propagate_flagged_spans_catches_left_and_right_duplicates_with_ocr_confusables():
    lines = [
        # Left floating preview popover (OCR reads leading '0' as '0')
        OcrLine(Region(600, 760, 340, 24), "0be290d4a39b4d468d724b8d29ae06c1", 0.98),
        # Right Maccy row (OCR reads leading '0' as 'O', flagged by Ettin)
        OcrLine(Region(1006, 898, 341, 24), "Obe290d4a39b4d468d724b8d29ae06c1", 0.97),
        # Unrelated clean code line
        OcrLine(Region(40, 200, 300, 24), "git status --short", 0.99),
    ]
    initial = [TextSpan(1, 0, 32, "ettin2d", 0.89)]
    propagated = propagate_flagged_spans(lines, initial)

    flagged_lines = {sp.line_index for sp in propagated}
    assert flagged_lines == {0, 1}
    dup = next(sp for sp in propagated if sp.line_index == 0)
    assert dup.source == "propagated"
    assert lines[0].text[dup.start : dup.end] == "0be290d4a39b4d468d724b8d29ae06c1"


def test_propagate_ignores_short_tokens_and_punctuation():
    lines = [
        OcrLine(Region(10, 10, 80, 20), "id = 1234", 0.99),
        OcrLine(Region(10, 40, 80, 20), "id = 9999", 0.99),
    ]
    initial = [TextSpan(0, 5, 9, "ettin2d", 0.9)]
    propagated = propagate_flagged_spans(lines, initial)
    assert len(propagated) == 1
