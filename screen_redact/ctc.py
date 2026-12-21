"""CTC decoding with per-character pixel coordinates, tile stitching, and surgical mask boxes."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .types import Box, CharSpan, OcrLine, Region


def decode_ctc_with_spans(
    indices: np.ndarray,
    scores: np.ndarray,
    vocab: Sequence[str],
    *,
    rect: Region,
    scaled_width: int,
    bucket_width: int,
) -> tuple[str, float, tuple[CharSpan, ...]]:
    """Decode one CTC argmax row and project every emitted char into [rect.x, rect.right]."""
    steps = len(indices)
    if steps == 0 or scaled_width <= 0 or bucket_width <= 0 or rect.w <= 0:
        return "", 0.0, ()

    is_start = np.empty(steps, dtype=bool)
    is_start[0] = True
    if steps > 1:
        is_start[1:] = indices[1:] != indices[:-1]
    starts = np.flatnonzero(is_start)
    ends = np.empty_like(starts)
    ends[:-1], ends[-1] = starts[1:], steps
    classes = indices[starts]
    keep = classes != 0
    if not np.any(keep):
        return "", 0.0, ()

    step_w = bucket_width / float(steps)
    px_per = rect.w / float(scaled_width)
    f_scaled = float(scaled_width)
    rx, rright, vlen = rect.x, rect.right, len(vocab)
    chars: list[str] = []
    probs: list[float] = []
    spans: list[CharSpan] = []

    for st_i, en_i, cls_i in zip(
        starts[keep].tolist(), ends[keep].tolist(), classes[keep].tolist(), strict=True
    ):
        token = vocab[cls_i] if 0 <= cls_i < vlen else ""
        if not token:
            continue
        peak = float(scores[st_i]) if en_i == st_i + 1 else float(scores[st_i:en_i].max())
        c0 = min(f_scaled, max(0.0, st_i * step_w))
        c1 = min(f_scaled, max(c0, en_i * step_w))
        x0 = min(rright - 1, max(rx, rx + int(c0 * px_per)))
        x1 = min(rright, max(x0 + 1, rx + math.ceil(c1 * px_per)))
        if len(token) == 1:
            chars.append(token)
            probs.append(peak)
            spans.append(CharSpan(x0, x1))
        else:
            sw, tlen = max(1, x1 - x0), len(token)
            for j, ch in enumerate(token):
                cx0 = x0 + (j * sw) // tlen
                cx1 = min(rright, max(cx0 + 1, x0 + ((j + 1) * sw) // tlen))
                chars.append(ch)
                probs.append(peak)
                spans.append(CharSpan(cx0, cx1))

    left, right = 0, len(chars)
    while left < right and chars[left].isspace():
        left += 1
    while right > left and chars[right - 1].isspace():
        right -= 1
    if left >= right:
        return "", 0.0, ()
    return "".join(chars[left:right]), float(sum(probs[left:right]) / (right - left)), tuple(spans[left:right])


def _best_text_overlap(left: str, right: str, max_check: int = 48) -> int:
    for k in range(min(len(left), len(right), max_check), 2, -1):
        if left.endswith(right[:k]):
            return k
    return 0


def stitch_tiled_lines(parent: Region, chunks: Sequence[OcrLine]) -> OcrLine:
    """Merge horizontally tiled OCR readings of one wide line preserving char_spans."""
    valid = sorted((c for c in chunks if c.text), key=lambda c: c.region.x)
    if not valid:
        return OcrLine(parent, "", 0.0, ())
    if len(valid) == 1:
        c = valid[0]
        return OcrLine(parent, c.text, c.confidence, c.char_spans)

    text_acc = valid[0].text
    spans_acc = list(valid[0].char_spans)
    conf_w = valid[0].confidence * len(text_acc)
    total_c = len(text_acc)
    prev_right = valid[0].region.right

    for nxt in valid[1:]:
        ov0, ov1 = nxt.region.x, prev_right
        if spans_acc and nxt.char_spans:
            ti = len(spans_acc)
            while ti > 0 and spans_acc[ti - 1].x1 >= ov0 - 16:
                ti -= 1
            hi = 0
            while hi < len(nxt.char_spans) and nxt.char_spans[hi].x0 <= ov1 + 16:
                hi += 1
            m = _best_text_overlap(text_acc[ti:], nxt.text[:hi])
            if m >= 3:
                add = nxt.text[m:]
                text_acc += add
                spans_acc.extend(nxt.char_spans[m:])
                conf_w += nxt.confidence * len(add)
                total_c += len(add)
            else:
                x_mid = (ov0 + ov1) * 0.5
                kl = len(spans_acc)
                while kl > 0 and (spans_acc[kl - 1].x0 + spans_acc[kl - 1].x1) * 0.5 >= x_mid:
                    kl -= 1
                sr = 0
                while sr < len(nxt.char_spans) and (nxt.char_spans[sr].x0 + nxt.char_spans[sr].x1) * 0.5 < x_mid:
                    sr += 1
                text_acc = text_acc[:kl] + nxt.text[sr:]
                spans_acc = spans_acc[:kl] + list(nxt.char_spans[sr:])
                added = max(0, len(nxt.text) - sr)
                conf_w += nxt.confidence * added
                total_c += added
        else:
            m = _best_text_overlap(text_acc, nxt.text)
            add = nxt.text[m:] if m >= 3 else (" " + nxt.text)
            text_acc += add
            spans_acc = []
            conf_w += nxt.confidence * len(add)
            total_c += len(add)
        prev_right = max(prev_right, nxt.region.right)

    return OcrLine(
        parent,
        text_acc,
        float(conf_w / max(1, total_c)),
        tuple(spans_acc) if len(spans_acc) == len(text_acc) else (),
    )


def span_to_box(
    line: OcrLine,
    start_char: int,
    end_char: int,
    frame_w: int,
    frame_h: int,
    *,
    pad_x_ratio: float = 0.28,
    pad_y_ratio: float = 0.08,
    min_pad_x: int = 4,
    min_pad_y: int = 2,
) -> Box:
    """Project character range [start_char, end_char) on an OcrLine to a snug pixel Box."""
    r = line.region
    pad_x = max(min_pad_x, round(r.h * pad_x_ratio))
    pad_y = max(min_pad_y, round(r.h * pad_y_ratio))
    n = len(line.text)
    s = max(0, min(n, start_char))
    e = max(s, min(n, end_char))
    if line.char_spans and len(line.char_spans) == n and s < e and not (s == 0 and e == n):
        x0 = min(sp.x0 for sp in line.char_spans[s:e]) - pad_x
        x1 = max(sp.x1 for sp in line.char_spans[s:e]) + pad_x
        if s == 0:
            x0 = min(x0, r.x - pad_x)
        if e == n:
            x1 = max(x1, r.right + pad_x)
    else:
        x0, x1 = r.x - pad_x, r.right + pad_x
    x0 = max(0, min(frame_w - 1, x0))
    y0 = max(0, min(frame_h - 1, r.y - pad_y))
    x1 = max(x0 + 1, min(frame_w, x1))
    y1 = max(y0 + 1, min(frame_h, r.bottom + pad_y))
    return (x0, y0, x1 - x0, y1 - y0)


def merge_nearby_boxes(
    boxes: Sequence[Box],
    *,
    x_gap: int = 10,
    y_overlap_ratio: float = 0.75,
) -> tuple[Box, ...]:
    """Merge overlapping/adjacent boxes on the same row to a provably idempotent fixpoint."""
    if len(boxes) <= 1:
        return tuple(boxes)

    current = sorted(boxes, key=lambda b: (b[1], b[0]))
    while True:
        merged: list[list[int]] = []
        changed = False
        for x, y, w, h in current:
            x1, y1, cy_b = x + w, y + h, y + h * 0.5
            joined = False
            for cur in reversed(merged):
                cx, cy, cw, ch = cur
                cx1, cy1 = cx + cw, cy + ch
                if y > cy1 + 4:
                    continue
                iy = min(y1, cy1) - max(y, cy)
                min_h = min(h, ch)
                if iy <= 0 or iy < y_overlap_ratio * min_h or abs(cy_b - (cy + ch * 0.5)) > 0.35 * min_h:
                    continue
                if x <= cx1 + x_gap and x1 >= cx - x_gap:
                    nx0, ny0 = min(x, cx), min(y, cy)
                    cur[:] = [nx0, ny0, max(x1, cx1) - nx0, max(y1, cy1) - ny0]
                    joined = True
                    changed = True
                    break
            if not joined:
                merged.append([x, y, w, h])
        current = sorted(((b[0], b[1], b[2], b[3]) for b in merged), key=lambda b: (b[1], b[0], b[2], b[3]))
        if not changed:
            return tuple(current)
