"""CTC greedy decoding with exact per-character horizontal pixel coordinates,
wide-line tile stitching, and surgical span-to-pixel mask projection.
"""

from __future__ import annotations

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
    """Decode one CTC argmax row and map every emitted character to screen X pixels.

    Args:
        indices: 1D integer array of shape (T,) with blank=0.
        scores: 1D float array of shape (T,) of top-1 probabilities.
        vocab: Mapping from class index to character string (vocab[0] == "").
        rect: Expanded crop rectangle in screen pixels that was fed to OCR.
        scaled_width: Width in pixels of the resized crop inside the bucket canvas.
        bucket_width: Total width of the padded tensor canvas fed to the recognizer.

    Returns:
        (stripped_text, mean_confidence, char_spans) where len(char_spans) == len(stripped_text).
    """
    steps = len(indices)
    if steps == 0 or scaled_width <= 0 or bucket_width <= 0:
        return "", 0.0, ()

    step_canvas_w = bucket_width / float(steps)
    px_per_canvas = rect.w / float(scaled_width)

    chars: list[str] = []
    probs: list[float] = []
    spans: list[CharSpan] = []

    t = 0
    while t < steps:
        cls = int(indices[t])
        if cls == 0:
            t += 1
            continue
        start_t = t
        peak_prob = float(scores[t])
        t += 1
        while t < steps and int(indices[t]) == cls:
            peak_prob = max(peak_prob, float(scores[t]))
            t += 1
        end_t = t

        token = vocab[cls] if 0 <= cls < len(vocab) else ""
        if not token:
            continue

        # Project [start_t, end_t) from bucket canvas back to screen X coordinates.
        c0 = max(0.0, min(float(scaled_width), start_t * step_canvas_w))
        c1 = max(c0, min(float(scaled_width), end_t * step_canvas_w))
        x0 = rect.x + int(c0 * px_per_canvas)
        x1 = rect.x + int(np.ceil(c1 * px_per_canvas))
        x0 = max(rect.x, min(rect.right - 1, x0))
        x1 = max(x0 + 1, min(rect.right, x1))

        # Handle rare multi-character vocab entries cleanly by subdividing uniformly.
        if len(token) == 1:
            chars.append(token)
            probs.append(peak_prob)
            spans.append(CharSpan(x0, x1))
        else:
            span_w = max(1, x1 - x0)
            for j, ch in enumerate(token):
                cx0 = x0 + (j * span_w) // len(token)
                cx1 = x0 + ((j + 1) * span_w) // len(token)
                chars.append(ch)
                probs.append(peak_prob)
                spans.append(CharSpan(cx0, max(cx0 + 1, cx1)))

    if not chars:
        return "", 0.0, ()

    # Strip leading and trailing whitespace while keeping exact char_spans alignment.
    left = 0
    right = len(chars)
    while left < right and chars[left].isspace():
        left += 1
    while right > left and chars[right - 1].isspace():
        right -= 1

    if left >= right:
        return "", 0.0, ()

    text = "".join(chars[left:right])
    conf = float(sum(probs[left:right]) / (right - left))
    return text, conf, tuple(spans[left:right])


def _best_text_overlap(left_text: str, right_text: str, max_check: int = 48) -> int:
    """Return length of longest exact suffix of left_text matching prefix of right_text."""
    limit = min(len(left_text), len(right_text), max_check)
    for k in range(limit, 2, -1):
        if left_text.endswith(right_text[:k]):
            return k
    return 0


def stitch_tiled_lines(parent: Region, chunks: Sequence[OcrLine]) -> OcrLine:
    """Merge horizontally tiled OCR readings of one wide line into one OcrLine.

    Uses exact suffix-prefix text overlap inside the overlapping X band when present,
    falling back to an exact screen-pixel midpoint cut so secrets straddling a tile
    boundary remain unbroken with accurate monotonically increasing char_spans.
    """
    valid = [c for c in chunks if c.text]
    if not valid:
        return OcrLine(parent, "", 0.0, ())
    if len(valid) == 1:
        only = valid[0]
        return OcrLine(parent, only.text, only.confidence, only.char_spans)

    ordered = sorted(valid, key=lambda c: c.region.x)
    text_acc = ordered[0].text
    spans_acc = list(ordered[0].char_spans)
    conf_weighted = ordered[0].confidence * max(1, len(ordered[0].text))
    total_chars = max(1, len(ordered[0].text))
    prev_right = ordered[0].region.right

    for nxt in ordered[1:]:
        overlap_start = nxt.region.x
        overlap_end = prev_right
        x_mid = (overlap_start + overlap_end) * 0.5

        # First try exact suffix/prefix match on text lying near the overlap band.
        if spans_acc and nxt.char_spans:
            # Restrict match candidates to chars reasonably near the tile overlap.
            tail_idx = len(spans_acc)
            while tail_idx > 0 and spans_acc[tail_idx - 1].x1 >= overlap_start - 16:
                tail_idx -= 1
            head_idx = 0
            while head_idx < len(nxt.char_spans) and nxt.char_spans[head_idx].x0 <= overlap_end + 16:
                head_idx += 1

            left_tail = text_acc[tail_idx:]
            right_head = nxt.text[:head_idx]
            match_len = _best_text_overlap(left_tail, right_head)
            if match_len >= 3:
                add_text = nxt.text[match_len:]
                add_spans = list(nxt.char_spans[match_len:])
                text_acc += add_text
                spans_acc.extend(add_spans)
                conf_weighted += nxt.confidence * len(add_text)
                total_chars += len(add_text)
                prev_right = max(prev_right, nxt.region.right)
                continue

            # Fallback: geometric midpoint cut in screen pixels.
            keep_left = len(spans_acc)
            while keep_left > 0 and (spans_acc[keep_left - 1].x0 + spans_acc[keep_left - 1].x1) * 0.5 >= x_mid:
                keep_left -= 1
            skip_right = 0
            while skip_right < len(nxt.char_spans) and (nxt.char_spans[skip_right].x0 + nxt.char_spans[skip_right].x1) * 0.5 < x_mid:
                skip_right += 1

            text_acc = text_acc[:keep_left] + nxt.text[skip_right:]
            spans_acc = spans_acc[:keep_left] + list(nxt.char_spans[skip_right:])
            added = len(nxt.text) - skip_right
            conf_weighted += nxt.confidence * max(0, added)
            total_chars += max(0, added)
            prev_right = max(prev_right, nxt.region.right)
        else:
            match_len = _best_text_overlap(text_acc, nxt.text)
            add_text = nxt.text[match_len:] if match_len >= 3 else (" " + nxt.text)
            text_acc += add_text
            spans_acc = []
            conf_weighted += nxt.confidence * len(add_text)
            total_chars += len(add_text)
            prev_right = max(prev_right, nxt.region.right)

    conf = float(conf_weighted / max(1, total_chars))
    if len(spans_acc) != len(text_acc):
        spans_acc = []
    return OcrLine(parent, text_acc, conf, tuple(spans_acc))


def span_to_box(
    line: OcrLine,
    start_char: int,
    end_char: int,
    frame_w: int,
    frame_h: int,
    *,
    pad_x_ratio: float = 0.55,
    pad_y_ratio: float = 0.22,
    min_pad_x: int = 6,
    min_pad_y: int = 3,
) -> Box:
    """Project character range [start_char, end_char) on an OcrLine to a padded pixel Box.

    Falls back to covering the full OcrLine region if char_spans are unavailable
    or indices cover the whole line.
    """
    r = line.region
    pad_x = max(min_pad_x, round(r.h * pad_x_ratio))
    pad_y = max(min_pad_y, round(r.h * pad_y_ratio))

    n = len(line.text)
    s = max(0, min(n, start_char))
    e = max(s, min(n, end_char))

    if (
        line.char_spans
        and len(line.char_spans) == n
        and s < e
        and not (s == 0 and e == n)
    ):
        x0 = min(sp.x0 for sp in line.char_spans[s:e]) - pad_x
        x1 = max(sp.x1 for sp in line.char_spans[s:e]) + pad_x
    else:
        x0 = r.x - pad_x
        x1 = r.right + pad_x

    y0 = r.y - pad_y
    y1 = r.bottom + pad_y

    x0 = max(0, min(frame_w - 1, x0))
    y0 = max(0, min(frame_h - 1, y0))
    x1 = max(x0 + 1, min(frame_w, x1))
    y1 = max(y0 + 1, min(frame_h, y1))
    return (x0, y0, x1 - x0, y1 - y0)


def merge_nearby_boxes(boxes: Sequence[Box], *, x_gap: int = 12, y_overlap_ratio: float = 0.6) -> tuple[Box, ...]:
    """Merge overlapping or tightly adjacent boxes on the same text row to cut visual noise."""
    if len(boxes) <= 1:
        return tuple(boxes)

    ordered = sorted(boxes, key=lambda b: (b[1], b[0]))
    merged: list[list[int]] = []
    for x, y, w, h in ordered:
        x1, y1 = x + w, y + h
        joined = False
        for cur in reversed(merged):
            cx, cy, cw, ch = cur
            cx1, cy1 = cx + cw, cy + ch
            if y > cy1 + 4:
                continue
            iy = min(y1, cy1) - max(y, cy)
            min_h = min(h, ch)
            if iy <= 0 or iy < y_overlap_ratio * min_h:
                continue
            if x <= cx1 + x_gap and x1 >= cx - x_gap:
                nx0 = min(x, cx)
                ny0 = min(y, cy)
                nx1 = max(x1, cx1)
                ny1 = max(y1, cy1)
                cur[0], cur[1], cur[2], cur[3] = nx0, ny0, nx1 - nx0, ny1 - ny0
                joined = True
                break
        if not joined:
            merged.append([x, y, w, h])
    return tuple(sorted((b[0], b[1], b[2], b[3]) for b in merged))
