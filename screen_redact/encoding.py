"""Shared screen-to-token + 2D bounding-box encoder used identically by train and runtime.

Zero PyTorch dependency: relies only on NumPy and `tokenizers` (or a transformers
fast tokenizer wrapping `tokenizers.Tokenizer`). Keeping one canonical encoder here
eliminates train/serve skew.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from weakref import WeakKeyDictionary

import numpy as np

from .types import OcrLine, TextSpan

DEFAULT_BUCKETS = (128, 192, 256, 384, 512, 640, 768, 1024)
_LINE_TOK_CACHE: WeakKeyDictionary[
    object, OrderedDict[str, tuple[tuple[int, ...], tuple[tuple[int, int], ...]]]
] = WeakKeyDictionary()
_LINE_TOK_CACHE_MAX = 2048

# Delimiters that boundary-expansion must never cross (so `API_KEY=secret` masks `secret`, not `API_KEY=`).
_STOP_CHARS = frozenset(" \t\r\n=:;,()[]{}<>\"'`|")


@dataclass(frozen=True, slots=True)
class SpecialIds:
    cls_id: int
    sep_id: int
    pad_id: int
    newline_id: int


@dataclass(slots=True)
class EncodedScreen:
    """Unpadded token stream for an entire screen (already in XY-cut reading order)."""

    input_ids: list[int]
    bboxes: list[tuple[int, int, int, int, int, int]]
    line_indices: list[int]  # -1 for special / separator tokens
    char_spans: list[tuple[int, int]]  # (start_char, end_char) inside OcrLine.text


@dataclass(slots=True)
class PaddedWindow:
    """One fixed-bucket window ready for ONNX or PyTorch forward pass."""

    input_ids: np.ndarray  # (1, L) int64
    attention_mask: np.ndarray  # (1, L) int64
    bboxes: np.ndarray  # (1, L, 6) int64
    # Indices into EncodedScreen for each non-special token slot in [1, real_len - 1); -1 for special/pad.
    source_positions: np.ndarray  # (L,) int64


def unwrap_fast_tokenizer(tokenizer):
    """Accept either `tokenizers.Tokenizer` or `transformers.PreTrainedTokenizerFast`."""
    if hasattr(tokenizer, "backend_tokenizer"):
        return tokenizer.backend_tokenizer
    return tokenizer


def resolve_special_ids(tokenizer) -> SpecialIds:
    fast = unwrap_fast_tokenizer(tokenizer)

    def _pick(candidates: Sequence[str], fallback: int) -> int:
        for tok in candidates:
            tid = fast.token_to_id(tok)
            if tid is not None:
                return int(tid)
        return fallback

    cls_id = _pick(("[CLS]", "<s>", "<|begin_of_text|>"), 0)
    sep_id = _pick(("[SEP]", "</s>", "<|end_of_text|>"), 2)
    pad_id = _pick(("[PAD]", "<pad>"), 1)

    nl_enc = fast.encode("\n", add_special_tokens=False)
    newline_id = int(nl_enc.ids[0]) if nl_enc.ids else sep_id
    return SpecialIds(cls_id=cls_id, sep_id=sep_id, pad_id=pad_id, newline_id=newline_id)


def _token_bbox6(
    line: OcrLine,
    c0: int,
    c1: int,
    screen_w: int,
    screen_h: int,
) -> tuple[int, int, int, int, int, int]:
    """Compute quantized [0..1000] 2D (x0, y0, x1, y1, w, h) box for a single subword token."""
    r = line.region
    n = len(line.text)
    if line.char_spans and len(line.char_spans) == n and 0 <= c0 < c1 <= n:
        px0 = min(sp.x0 for sp in line.char_spans[c0:c1])
        px1 = max(sp.x1 for sp in line.char_spans[c0:c1])
    elif n > 0 and 0 <= c0 < c1 <= n:
        px0 = r.x + round(r.w * c0 / n)
        px1 = r.x + round(r.w * c1 / n)
    else:
        px0 = r.x
        px1 = r.right

    sw = max(1, screen_w)
    sh = max(1, screen_h)
    x0 = max(0, min(1000, round(px0 * 1000 / sw)))
    y0 = max(0, min(1000, round(r.y * 1000 / sh)))
    x1 = max(x0, min(1000, round(px1 * 1000 / sw)))
    y1 = max(y0, min(1000, round(r.bottom * 1000 / sh)))
    return (x0, y0, x1, y1, x1 - x0, y1 - y0)


def encode_screen_lines(
    lines: Sequence[OcrLine],
    screen_w: int,
    screen_h: int,
    tokenizer,
    special_ids: SpecialIds | None = None,
) -> EncodedScreen:
    """Encode XY-cut ordered OcrLines into token IDs + 2D bboxes + char offsets (no [CLS]/[SEP])."""
    fast = unwrap_fast_tokenizer(tokenizer)
    sids = special_ids or resolve_special_ids(fast)

    input_ids: list[int] = []
    bboxes: list[tuple[int, int, int, int, int, int]] = []
    line_indices: list[int] = []
    char_spans: list[tuple[int, int]] = []

    non_empty = [(idx, ln) for idx, ln in enumerate(lines) if ln.text]
    if not non_empty:
        return EncodedScreen(
            input_ids=input_ids,
            bboxes=bboxes,
            line_indices=line_indices,
            char_spans=char_spans,
        )

    texts = [ln.text for _, ln in non_empty]
    tok_cache = None
    try:
        tok_cache = _LINE_TOK_CACHE.get(fast)
        if tok_cache is None:
            tok_cache = OrderedDict()
            _LINE_TOK_CACHE[fast] = tok_cache
    except TypeError:
        tok_cache = None

    if tok_cache is not None:
        encoded_pairs: list[tuple[tuple[int, ...], tuple[tuple[int, int], ...]] | None] = [
            None
        ] * len(texts)
        miss_positions: list[int] = []
        miss_texts: list[str] = []
        for pos_i, txt in enumerate(texts):
            hit = tok_cache.get(txt)
            if hit is not None:
                tok_cache.move_to_end(txt)
                encoded_pairs[pos_i] = hit
            else:
                miss_positions.append(pos_i)
                miss_texts.append(txt)
        if miss_texts:
            if hasattr(fast, "encode_batch"):
                miss_encs = fast.encode_batch(miss_texts, add_special_tokens=False)
            else:
                miss_encs = [fast.encode(t, add_special_tokens=False) for t in miss_texts]
            for pos_i, txt, enc in zip(miss_positions, miss_texts, miss_encs, strict=True):
                pair = (tuple(enc.ids), tuple(enc.offsets))
                encoded_pairs[pos_i] = pair
                tok_cache[txt] = pair
            while len(tok_cache) > _LINE_TOK_CACHE_MAX:
                tok_cache.popitem(last=False)
        enc_seq = encoded_pairs
    else:
        if hasattr(fast, "encode_batch"):
            encs = fast.encode_batch(texts, add_special_tokens=False)
        else:
            encs = [fast.encode(t, add_special_tokens=False) for t in texts]
        enc_seq = [(tuple(e.ids), tuple(e.offsets)) for e in encs]

    sw_inv = 1000.0 / max(1, screen_w)
    sh_inv = 1000.0 / max(1, screen_h)
    nl_id = sids.newline_id
    non_empty_seen = False

    for (line_idx, line), pair in zip(non_empty, enc_seq, strict=True):
        assert pair is not None
        ids, offsets = pair
        if not ids:
            continue

        r = line.region
        y0 = round(r.y * sh_inv)
        if y0 < 0:
            y0 = 0
        elif y0 > 1000:
            y0 = 1000
        y1 = round(r.bottom * sh_inv)
        if y1 < y0:
            y1 = y0
        elif y1 > 1000:
            y1 = 1000
        bh = y1 - y0

        if non_empty_seen:
            lx0 = max(0, min(1000, round(r.x * sw_inv)))
            lx1 = max(lx0, min(1000, round(r.right * sw_inv)))
            input_ids.append(nl_id)
            bboxes.append((lx0, y0, lx1, y1, lx1 - lx0, bh))
            line_indices.append(-1)
            char_spans.append((0, 0))
        non_empty_seen = True

        n_chars = len(line.text)
        cspans = line.char_spans
        has_spans = bool(cspans) and len(cspans) == n_chars
        rx = r.x
        rright = r.right
        rw_div_n = (r.w / n_chars) if n_chars > 0 else 0.0

        for tid, (c0, c1) in zip(ids, offsets, strict=True):
            if has_spans and 0 <= c0 < c1 <= n_chars:
                px0 = cspans[c0].x0
                px1 = cspans[c1 - 1].x1
                if px1 < px0:
                    px0, px1 = px1, px0
            elif n_chars > 0 and 0 <= c0 < c1 <= n_chars:
                px0 = rx + round(rw_div_n * c0)
                px1 = rx + round(rw_div_n * c1)
            else:
                px0 = rx
                px1 = rright

            x0 = round(px0 * sw_inv)
            if x0 < 0:
                x0 = 0
            elif x0 > 1000:
                x0 = 1000
            x1 = round(px1 * sw_inv)
            if x1 < x0:
                x1 = x0
            elif x1 > 1000:
                x1 = 1000

            input_ids.append(tid)
            bboxes.append((x0, y0, x1, y1, x1 - x0, bh))
            line_indices.append(line_idx)
            char_spans.append((c0, c1))

    return EncodedScreen(
        input_ids=input_ids,
        bboxes=bboxes,
        line_indices=line_indices,
        char_spans=char_spans,
    )


def build_padded_windows(
    encoded: EncodedScreen,
    special_ids: SpecialIds,
    *,
    buckets: Sequence[int] = DEFAULT_BUCKETS,
    overlap: int = 256,
) -> list[PaddedWindow]:
    """Pack an EncodedScreen into 1+ bucketed [CLS] ... [SEP] windows without dropping tokens."""
    ordered_buckets = sorted(buckets)
    max_len = ordered_buckets[-1]
    body_cap = max_len - 2
    if body_cap <= 0:
        raise ValueError("Bucket size must be >= 3")

    n = len(encoded.input_ids)
    if n == 0:
        return []

    stride = max(1, body_cap - min(overlap, body_cap // 2))
    windows: list[PaddedWindow] = []

    start = 0
    while start < n:
        end = min(n, start + body_cap)
        chunk_len = end - start
        needed = chunk_len + 2
        bucket = next((b for b in ordered_buckets if b >= needed), max_len)

        ids = np.full((1, bucket), special_ids.pad_id, dtype=np.int64)
        mask = np.zeros((1, bucket), dtype=np.int64)
        boxes = np.zeros((1, bucket, 6), dtype=np.int64)
        src_pos = np.full((bucket,), -1, dtype=np.int64)

        # [CLS]
        ids[0, 0] = special_ids.cls_id
        mask[0, 0] = 1
        boxes[0, 0] = (0, 0, 1000, 1000, 1000, 1000)

        # Body tokens
        ids[0, 1 : 1 + chunk_len] = encoded.input_ids[start:end]
        mask[0, 1 : 1 + chunk_len] = 1
        boxes[0, 1 : 1 + chunk_len] = encoded.bboxes[start:end]
        src_pos[1 : 1 + chunk_len] = np.arange(start, end, dtype=np.int64)

        # [SEP]
        ids[0, 1 + chunk_len] = special_ids.sep_id
        mask[0, 1 + chunk_len] = 1
        boxes[0, 1 + chunk_len] = (0, 0, 1000, 1000, 1000, 1000)

        windows.append(
            PaddedWindow(
                input_ids=ids,
                attention_mask=mask,
                bboxes=boxes,
                source_positions=src_pos,
            )
        )
        if end >= n:
            break
        start += stride

    return windows


def _expand_word_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    """Expand subword span to enclosing non-delimiter token boundaries so partial secrets never leak."""
    n = len(text)
    s = max(0, min(n, start))
    e = max(s, min(n, end))
    while s > 0 and text[s - 1] not in _STOP_CHARS:
        s -= 1
    while e < n and text[e] not in _STOP_CHARS:
        e += 1
    return s, e


def probs_to_spans(
    lines: Sequence[OcrLine],
    encoded: EncodedScreen,
    probs: np.ndarray,
    *,
    threshold: float = 0.5,
    expand_subwords: bool = True,
    source: str = "ettin2d",
) -> list[TextSpan]:
    """Convert per-token sensitivity probabilities back to merged character TextSpans per line."""
    per_line: dict[int, list[tuple[int, int, float]]] = {}
    for pos, p in enumerate(probs):
        score = float(p)
        if score < threshold:
            continue
        li = encoded.line_indices[pos]
        if li < 0:
            continue
        c0, c1 = encoded.char_spans[pos]
        if c0 >= c1:
            continue
        if expand_subwords:
            c0, c1 = _expand_word_bounds(lines[li].text, c0, c1)
        per_line.setdefault(li, []).append((c0, c1, score))

    spans: list[TextSpan] = []
    for li, raw in sorted(per_line.items()):
        raw.sort(key=lambda item: (item[0], item[1]))
        text = lines[li].text
        cur_s, cur_e, cur_p = raw[0]
        for s, e, p in raw[1:]:
            # Merge overlapping, adjacent, or single-space/punctuation-bridged spans on the same line.
            gap = text[cur_e:s] if s > cur_e else ""
            if s <= cur_e or (len(gap) <= 2 and all(ch in " -./," for ch in gap)):
                cur_e = max(cur_e, e)
                cur_p = max(cur_p, p)
            else:
                spans.append(TextSpan(li, cur_s, cur_e, source, cur_p))
                cur_s, cur_e, cur_p = s, e, p
        spans.append(TextSpan(li, cur_s, cur_e, source, cur_p))
    return spans
