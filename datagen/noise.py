"""Realistic OCR text & bounding-box perturbation engine preserving exact ground-truth spans."""

from __future__ import annotations

import random

_CONFUSIONS = {"0": "O", "O": "0", "1": "l", "l": "1", "I": "l", "5": "S", "S": "5", "8": "B", ":": ".", "_": "-"}


def perturb_line_and_spans(
    text: str,
    spans: list[tuple[int, int, str]],
    rng: random.Random,
    *,
    char_sub_prob: float = 0.015,
    space_drop_prob: float = 0.04,
    truncate_prob: float = 0.03,
) -> tuple[str, list[tuple[int, int, str]]]:
    if not text:
        return text, spans
    if len(text) > 36 and rng.random() < truncate_prob:
        cut = rng.randint(max(16, len(text) // 2), len(text) - 4)
        text = text[:cut] + "..."
        spans = [(s, min(e, cut), cat) for s, e, cat in spans if s < cut]

    new_chars, starts, ends = [], [], []
    for ch in text:
        st = len(new_chars)
        if ch == " " and rng.random() < space_drop_prob:
            starts.append(st)
            ends.append(st)
            continue
        new_chars.append(_CONFUSIONS[ch] if (ch in _CONFUSIONS and rng.random() < char_sub_prob) else ch)
        starts.append(st)
        ends.append(len(new_chars))

    n_old = len(text)
    out_spans = [
        (ns, ne, cat)
        for s, e, cat in spans
        if (cs := max(0, min(n_old, s))) < (ce := max(cs, min(n_old, e)))
        and (ns := starts[cs]) < (ne := ends[ce - 1])
    ]
    return "".join(new_chars), out_spans


def jitter_bbox(x: int, y: int, w: int, h: int, screen_w: int, screen_h: int, rng: random.Random, *, max_jitter: int = 3) -> tuple[int, int, int, int]:
    nx = max(0, min(screen_w - 4, x + rng.randint(-max_jitter, max_jitter)))
    ny = max(0, min(screen_h - 4, y + rng.randint(-max_jitter, max_jitter)))
    return (nx, ny, max(4, min(screen_w - nx, w + rng.randint(-max_jitter, max_jitter))), max(8, min(screen_h - ny, h + rng.randint(-2, 2))))
