from dataclasses import dataclass

import numpy as np

from stream_shield.encoding import (
    SpecialIds,
    build_padded_windows,
    encode_screen_lines,
    probs_to_spans,
)
from stream_shield.types import OcrLine, Region


@dataclass
class _FakeEncoding:
    ids: list[int]
    offsets: list[tuple[int, int]]


class _WhitespaceSubwordTokenizer:
    """Deterministic lightweight tokenizer splitting into 4-char subwords for unit tests."""

    def token_to_id(self, tok: str):
        return {"[CLS]": 1, "[SEP]": 2, "[PAD]": 0}.get(tok)

    def encode(self, text: str, add_special_tokens: bool = False):
        if text == "\n":
            return _FakeEncoding([3], [(0, 1)])
        ids, offsets = [], []
        i = 0
        while i < len(text):
            if text[i].isspace():
                i += 1
                continue
            j = min(len(text), i + 4)
            while j > i + 1 and text[j - 1].isspace():
                j -= 1
            sub = text[i:j]
            ids.append(10 + (sum(ord(c) for c in sub) % 500))
            offsets.append((i, j))
            i = j
        return _FakeEncoding(ids, offsets)


def test_sliding_windows_cover_every_token_without_truncation():
    tok = _WhitespaceSubwordTokenizer()
    sids = SpecialIds(cls_id=1, sep_id=2, pad_id=0, newline_id=3)
    lines = [
        OcrLine(Region(20, 20 + i * 24, 600, 18), f"line_{i:03d} alpha beta gamma delta", 0.99)
        for i in range(40)
    ]
    enc = encode_screen_lines(lines, 2560, 1440, tok, sids)
    assert len(enc.input_ids) > 128

    windows = build_padded_windows(enc, sids, buckets=(64, 128), overlap=16)
    assert len(windows) >= 2
    covered = set()
    for w in windows:
        assert w.input_ids.shape[1] in (64, 128)
        assert w.input_ids[0, 0] == sids.cls_id
        for pos in w.source_positions:
            if pos >= 0:
                covered.add(int(pos))
    assert covered == set(range(len(enc.input_ids)))


def test_subword_boundary_expansion_stops_at_equals_and_whitespace():
    tok = _WhitespaceSubwordTokenizer()
    sids = SpecialIds(cls_id=1, sep_id=2, pad_id=0, newline_id=3)
    line = OcrLine(Region(20, 100, 400, 20), "API_KEY=uefx234x2x-j21dx98r3 clean", 0.99)
    enc = encode_screen_lines([line], 2560, 1440, tok, sids)

    # Flag only ONE middle subword inside `uefx234x2x-j21dx98r3`
    probs = np.zeros((len(enc.input_ids),), dtype=np.float32)
    for idx, (c0, c1) in enumerate(enc.char_spans):
        if 12 <= c0 < 18:
            probs[idx] = 0.95
            break

    spans = probs_to_spans([line], enc, probs, threshold=0.5, expand_subwords=True)
    assert len(spans) == 1
    flagged = line.text[spans[0].start : spans[0].end]
    # Expanded to full token WITHOUT eating "API_KEY=" or " clean"!
    assert flagged == "uefx234x2x-j21dx98r3"
