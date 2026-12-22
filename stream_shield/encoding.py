"""Shared screen-to-token + 2D bounding-box encoder (NumPy-backed, zero train/serve skew)."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from weakref import WeakKeyDictionary

import numpy as np

from .types import OcrLine, TextSpan

DEFAULT_BUCKETS = (128, 192, 256, 384, 512, 640, 768, 1024)
_LINE_TOK_CACHE: WeakKeyDictionary[object, OrderedDict[str, tuple[np.ndarray, tuple[tuple[int, int], ...]]]] = WeakKeyDictionary()
_STOP_CHARS = frozenset(" \t\r\n=:;,()[]{}<>\"'`|")
_CLS_BOX = np.array((0, 0, 1000, 1000, 1000, 1000), dtype=np.int64)


@dataclass(frozen=True, slots=True)
class SpecialIds:
    cls_id: int
    sep_id: int
    pad_id: int
    newline_id: int


@dataclass(slots=True)
class EncodedScreen:
    input_ids: np.ndarray | list[int]
    bboxes: np.ndarray | list[tuple[int, int, int, int, int, int]]
    line_indices: np.ndarray | list[int]
    char_spans: list[tuple[int, int]]


@dataclass(slots=True)
class PaddedWindow:
    input_ids: np.ndarray
    attention_mask: np.ndarray
    bboxes: np.ndarray
    source_positions: np.ndarray


def unwrap_fast_tokenizer(tokenizer):
    return getattr(tokenizer, "backend_tokenizer", tokenizer)


def resolve_special_ids(tokenizer) -> SpecialIds:
    fast = unwrap_fast_tokenizer(tokenizer)
    pick = lambda cands, fb: next((int(t) for c in cands if (t := fast.token_to_id(c)) is not None), fb)
    sep_id = pick(("[SEP]", "</s>", "<|end_of_text|>"), 2)
    nl = fast.encode("\n", add_special_tokens=False).ids
    return SpecialIds(pick(("[CLS]", "<s>", "<|begin_of_text|>"), 0), sep_id, pick(("[PAD]", "<pad>"), 1), int(nl[0]) if nl else sep_id)


def _tokenize_lines_cached(fast, texts: list[str]) -> list[tuple[np.ndarray, tuple[tuple[int, int], ...]]]:
    encode = (lambda ts: fast.encode_batch(ts, add_special_tokens=False)) if hasattr(fast, "encode_batch") else (lambda ts: [fast.encode(t, add_special_tokens=False) for t in ts])
    try:
        cache = _LINE_TOK_CACHE.setdefault(fast, OrderedDict())
    except TypeError:
        return [(np.asarray(e.ids, np.int64), tuple(e.offsets)) for e in encode(texts)]

    out: list[tuple[np.ndarray, tuple[tuple[int, int], ...]] | None] = [None] * len(texts)
    miss_i, miss_t = [], []
    for i, txt in enumerate(texts):
        if (hit := cache.get(txt)) is not None:
            cache.move_to_end(txt)
            out[i] = hit
        else:
            miss_i.append(i)
            miss_t.append(txt)
    if miss_t:
        for i, txt, enc in zip(miss_i, miss_t, encode(miss_t), strict=True):
            out[i] = cache[txt] = (np.asarray(enc.ids, np.int64), tuple(enc.offsets))
        while len(cache) > 2048:
            cache.popitem(last=False)
    return out  # type: ignore[return-value]


def encode_screen_lines(lines: Sequence[OcrLine], screen_w: int, screen_h: int, tokenizer, special_ids: SpecialIds | None = None) -> EncodedScreen:
    fast = unwrap_fast_tokenizer(tokenizer)
    sids = special_ids or resolve_special_ids(fast)
    non_empty = [(idx, ln) for idx, ln in enumerate(lines) if ln.text]
    if not non_empty:
        return EncodedScreen(np.empty((0,), np.int64), np.empty((0, 6), np.int64), np.empty((0,), np.int32), [])
    active = [(li, ln, ids, offs) for (li, ln), (ids, offs) in zip(non_empty, _tokenize_lines_cached(fast, [ln.text for _, ln in non_empty]), strict=True) if len(ids)]
    if not active:
        return EncodedScreen(np.empty((0,), np.int64), np.empty((0, 6), np.int64), np.empty((0,), np.int32), [])

    total = sum(len(ids) for _, _, ids, _ in active) + len(active) - 1
    out_ids, out_boxes, out_li = np.empty((total,), np.int64), np.empty((total, 6), np.int64), np.empty((total,), np.int32)
    out_spans, px0, px1, py0, py1 = [(0, 0)] * total, [0.0] * total, [0.0] * total, [0] * total, [0] * total
    sw_inv, sh_inv, nl_id, pos = 1000.0 / max(1, screen_w), 1000.0 / max(1, screen_h), sids.newline_id, 0

    for idx_a, (line_idx, line, ids, offsets) in enumerate(active):
        r = line.region
        y0, y1 = max(0, min(1000, round(r.y * sh_inv))), max(0, min(1000, round(r.bottom * sh_inv)))
        y1 = max(y0, y1)
        if idx_a > 0:
            out_ids[pos], out_li[pos], px0[pos], px1[pos], py0[pos], py1[pos] = nl_id, -1, r.x, r.right, y0, y1
            pos += 1
        k = len(ids)
        out_ids[pos : pos + k], out_li[pos : pos + k], out_spans[pos : pos + k] = ids, line_idx, offsets
        py0[pos : pos + k], py1[pos : pos + k] = [y0] * k, [y1] * k
        n_c, csp, rx, rr = len(line.text), line.char_spans, r.x, r.right
        if csp and len(csp) == n_c:
            for j, (c0, c1) in enumerate(offsets):
                a, b = (csp[c0].x0, csp[c1 - 1].x1) if 0 <= c0 < c1 <= n_c else (rx, rr)
                px0[pos + j], px1[pos + j] = (a, b) if a <= b else (b, a)
        elif n_c > 0:
            sc = r.w / n_c
            for j, (c0, c1) in enumerate(offsets):
                px0[pos + j], px1[pos + j] = (rx + c0 * sc, rx + c1 * sc) if 0 <= c0 < c1 <= n_c else (rx, rr)
        else:
            px0[pos : pos + k], px1[pos : pos + k] = [rx] * k, [rr] * k
        pos += k

    ax0 = np.clip(np.rint(np.asarray(px0, np.float64) * sw_inv).astype(np.int64), 0, 1000)
    ax1 = np.clip(np.rint(np.asarray(px1, np.float64) * sw_inv).astype(np.int64), ax0, 1000)
    ay0, ay1 = np.asarray(py0, np.int64), np.asarray(py1, np.int64)
    out_boxes[:, 0], out_boxes[:, 1], out_boxes[:, 2], out_boxes[:, 3], out_boxes[:, 4], out_boxes[:, 5] = ax0, ay0, ax1, ay1, ax1 - ax0, ay1 - ay0
    return EncodedScreen(out_ids, out_boxes, out_li, out_spans)


def build_padded_windows(encoded: EncodedScreen, special_ids: SpecialIds, *, buckets: Sequence[int] = DEFAULT_BUCKETS, overlap: int = 256) -> list[PaddedWindow]:
    ordered = sorted(buckets)
    max_len = ordered[-1]
    body_cap = max_len - 2
    if body_cap <= 0:
        raise ValueError("Bucket size must be >= 3")
    n = len(encoded.input_ids)
    if n == 0:
        return []
    ids_arr = encoded.input_ids if isinstance(encoded.input_ids, np.ndarray) else np.asarray(encoded.input_ids, np.int64)
    box_arr = encoded.bboxes if isinstance(encoded.bboxes, np.ndarray) else np.asarray(encoded.bboxes, np.int64)
    stride, windows, start = max(1, body_cap - min(overlap, body_cap // 2)), [], 0
    while start < n:
        end = min(n, start + body_cap)
        clen = end - start
        bucket = next((b for b in ordered if b >= clen + 2), max_len)
        ids, mask, boxes, src = np.full((1, bucket), special_ids.pad_id, np.int64), np.zeros((1, bucket), np.int64), np.zeros((1, bucket, 6), np.int64), np.full((bucket,), -1, np.int64)
        ids[0, 0], ids[0, 1 : 1 + clen], ids[0, 1 + clen] = special_ids.cls_id, ids_arr[start:end], special_ids.sep_id
        mask[0, : clen + 2] = 1
        boxes[0, 0], boxes[0, 1 : 1 + clen], boxes[0, 1 + clen] = _CLS_BOX, box_arr[start:end], _CLS_BOX
        src[1 : 1 + clen] = np.arange(start, end, dtype=np.int64)
        windows.append(PaddedWindow(ids, mask, boxes, src))
        if end >= n:
            break
        start += stride
    return windows


def _expand_word_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    n = len(text)
    s, e = max(0, min(n, start)), max(0, min(n, end))
    e = max(e, s)
    while s > 0 and text[s - 1] not in _STOP_CHARS:
        s -= 1
    while e < n and text[e] not in _STOP_CHARS:
        e += 1
    return s, e


def probs_to_spans(lines: Sequence[OcrLine], encoded: EncodedScreen, probs: np.ndarray, *, threshold: float = 0.5, expand_subwords: bool = True, source: str = "ettin2d") -> list[TextSpan]:
    hot = np.flatnonzero(probs >= threshold)
    if hot.size == 0:
        return []
    per_line: dict[int, list[tuple[int, int, float]]] = {}
    li_seq, cs_seq = encoded.line_indices, encoded.char_spans
    for pos in hot.tolist():
        li = int(li_seq[pos])
        if li < 0:
            continue
        c0, c1 = cs_seq[pos]
        if c0 >= c1:
            continue
        if expand_subwords:
            c0, c1 = _expand_word_bounds(lines[li].text, c0, c1)
        per_line.setdefault(li, []).append((c0, c1, float(probs[pos])))
    spans: list[TextSpan] = []
    for li, raw in sorted(per_line.items()):
        raw.sort(key=lambda item: (item[0], item[1]))
        text = lines[li].text
        cur_s, cur_e, cur_p = raw[0]
        for s, e, p in raw[1:]:
            gap = text[cur_e:s] if s > cur_e else ""
            if s <= cur_e or (len(gap) <= 2 and all(ch in " -./," for ch in gap)):
                cur_e, cur_p = max(cur_e, e), max(cur_p, p)
            else:
                spans.append(TextSpan(li, cur_s, cur_e, source, cur_p))
                cur_s, cur_e, cur_p = s, e, p
        spans.append(TextSpan(li, cur_s, cur_e, source, cur_p))
    return spans
