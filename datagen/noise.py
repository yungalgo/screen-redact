"""Realistic PaddleOCR v5 text & bounding-box perturbation engine for Dataset v2.

Applies controlled OCR-like errors (0/O, 1/l, dropped spaces, truncation, bbox jitter)
while keeping every ground-truth sensitive character span (start, end) mathematically exact.
"""

from __future__ import annotations

import random

_CONFUSIONS = {
    "0": "O",
    "O": "0",
    "1": "l",
    "l": "1",
    "I": "l",
    "5": "S",
    "S": "5",
    "8": "B",
    ":": ".",
    "_": "-",
}


def perturb_line_and_spans(
    text: str,
    spans: list[tuple[int, int, str]],
    rng: random.Random,
    *,
    char_sub_prob: float = 0.015,
    space_drop_prob: float = 0.04,
    truncate_prob: float = 0.03,
) -> tuple[str, list[tuple[int, int, str]]]:
    """Perturb text while remapping every (start, end, category) span accurately."""
    if not text:
        return text, spans

    # Optional right-edge truncation with ellipsis (common in popups & narrow panes)
    if len(text) > 36 and rng.random() < truncate_prob:
        cut = rng.randint(max(16, len(text) // 2), len(text) - 4)
        text = text[:cut] + "..."
        remapped: list[tuple[int, int, str]] = []
        for s, e, cat in spans:
            if s < cut:
                remapped.append((s, min(e, cut), cat))
        spans = remapped

    # Character-level edits preserving exact index mapping old_idx -> new_idx
    new_chars: list[str] = []
    old_to_new_start: list[int] = []
    old_to_new_end: list[int] = []

    for ch in text:
        start_pos = len(new_chars)
        if ch == " " and rng.random() < space_drop_prob:
            # Drop space
            old_to_new_start.append(start_pos)
            old_to_new_end.append(start_pos)
            continue
        if ch in _CONFUSIONS and rng.random() < char_sub_prob:
            new_chars.append(_CONFUSIONS[ch])
        else:
            new_chars.append(ch)
        old_to_new_start.append(start_pos)
        old_to_new_end.append(len(new_chars))

    new_text = "".join(new_chars)
    out_spans: list[tuple[int, int, str]] = []
    n_old = len(text)
    for s, e, cat in spans:
        cs = max(0, min(n_old, s))
        ce = max(cs, min(n_old, e))
        if cs >= ce:
            continue
        ns = old_to_new_start[cs]
        ne = old_to_new_end[ce - 1]
        if ns < ne:
            out_spans.append((ns, ne, cat))
    return new_text, out_spans


def jitter_bbox(
    x: int,
    y: int,
    w: int,
    h: int,
    screen_w: int,
    screen_h: int,
    rng: random.Random,
    *,
    max_jitter: int = 3,
) -> tuple[int, int, int, int]:
    jx = rng.randint(-max_jitter, max_jitter)
    jy = rng.randint(-max_jitter, max_jitter)
    jw = rng.randint(-max_jitter, max_jitter)
    jh = rng.randint(-2, 2)
    nx = max(0, min(screen_w - 4, x + jx))
    ny = max(0, min(screen_h - 4, y + jy))
    nw = max(4, min(screen_w - nx, w + jw))
    nh = max(8, min(screen_h - ny, h + jh))
    return (nx, ny, nw, nh)
