"""Session-wide monotonic PII ledger + 100x-faster Aho-Corasick & Y-band lookahead resolver."""

from __future__ import annotations

import re
from collections import OrderedDict, deque
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock

from .ctc import merge_nearby_boxes, span_to_box
from .gate import Masks
from .types import Box, OcrLine, Region, TextSpan

_OCR_FOLD_TABLE = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1"})
_CURSOR_CHARS = "|│▌█▏▎▍▋▊▉_"
_PREFIX_TOKEN_RE = re.compile(r"(?:^|[\s:=,;()\[\]{}<>\"'`→>]+)([^\s:=,;()\[\]{}<>\"'`→>])")
_SHORTCUT_GLYPHS = frozenset("⌘⌥⌃⇧⎋⇥↩⌫")


@lru_cache(maxsize=4096)
def ocr_fold(text: str) -> str:
    return text.translate(_OCR_FOLD_TABLE).casefold()


@lru_cache(maxsize=4096)
def _token_starts(text: str) -> tuple[tuple[tuple[int, str], ...], frozenset[str]]:
    starts = tuple((m.start(1), m.group(1)) for m in _PREFIX_TOKEN_RE.finditer(ocr_fold(text)))
    return starts, frozenset(ch for _, ch in starts)


def _strip_cursor(text: str) -> str:
    return text.strip().rstrip(_CURSOR_CHARS).strip()


def _boxes_match(a: Box, b: Box, tol: int = 18) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if abs(ax - bx) <= tol and abs(ay - by) <= tol and abs((ax + aw) - (bx + bw)) <= max(tol * 2, int(max(aw, bw) * 0.35)) and abs((ay + ah) - (by + bh)) <= tol:
        return True
    ix, iy = min(ax + aw, bx + bw) - max(ax, bx), min(ay + ah, by + bh) - max(ay, by)
    if ix <= 0 or iy <= 0:
        return False
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return union > 0 and (inter / union) >= 0.45


@dataclass(frozen=True, slots=True)
class FrameAnalysis:
    frame_seq: int
    width: int
    height: int
    ordered: tuple[OcrLine, ...]
    spans: tuple[TextSpan, ...]
    dirty_tiles: int
    stats: dict[str, float | int]
    hover_locked_boxes: tuple[Box, ...] = ()
    crop_hints: tuple[tuple[Box, object], ...] = ()
    hover_epoch: int = 0
    ledger_version: int = -1
    pre_resolved_spans: tuple[TextSpan, ...] | None = None
    pre_masks: Masks | None = None


@dataclass(frozen=True, slots=True)
class _RetroTarget:
    seq: int
    region: Region
    span_box: Box
    folded_full: str
    cy_ref: int


class SessionLedger:
    """Thread-safe RAM-only monotonic PII ledger with cached Aho-Corasick & Y-band retro index."""

    def __init__(self, *, thr_lock: float = 0.75, thr_soft: float = 0.35, min_ledger_chars: int = 6, max_confirmed: int = 512, max_retro_targets: int = 512, lookahead_window_frames: int = 90, bridge_radius: int = 3, enable_retro_prefix: bool = True):
        self.thr_lock, self.thr_soft, self.min_ledger_chars, self.max_confirmed = float(thr_lock), float(thr_soft), int(min_ledger_chars), max(16, int(max_confirmed))
        self.lookahead_window_frames, self.bridge_radius, self.enable_retro_prefix = int(lookahead_window_frames), int(bridge_radius), bool(enable_retro_prefix)
        self._lock = Lock()
        self._confirmed_strings: OrderedDict[str, int] = OrderedDict()
        self._ac_goto: list[dict[str, int]] = []
        self._ac_fail: list[int] = []
        self._ac_out: list[int] = []
        self._ac_line_cache: dict[str, tuple[tuple[int, int], ...]] = {}
        self._soft_hits: dict[str, set[int]] = {}
        self._retro_targets: deque[_RetroTarget] = deque(maxlen=max_retro_targets)
        self._retro_bands: dict[int, list[_RetroTarget]] = {}
        self._retro_band_chars: dict[int, frozenset[str]] = {}
        self._confirmed_frame_boxes: deque[tuple[int, tuple[Box, ...]]] = deque(maxlen=160)
        self._last_released_boxes: tuple[Box, ...] = ()
        self._ac_dirty = self._retro_dirty = False
        self._retro_max_seq = self._latest_seq = self._version = 0

    def reset(self):
        with self._lock:
            for coll in (self._confirmed_strings, self._ac_goto, self._ac_fail, self._ac_out, self._ac_line_cache, self._soft_hits, self._retro_targets, self._retro_bands, self._retro_band_chars, self._confirmed_frame_boxes):
                coll.clear()
            self._last_released_boxes = ()
            self._ac_dirty = self._retro_dirty = False
            self._retro_max_seq = self._latest_seq = self._version = 0

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    @property
    def confirmed_count(self) -> int:
        with self._lock:
            return len(self._confirmed_strings)

    def _is_authoritative(self, sp: TextSpan) -> bool:
        return sp.source.startswith(("floor:", "blocklist", "ledger", "retro_")) or sp.score >= self.thr_lock

    def _rebuild_ac_locked(self) -> None:
        goto: list[dict[str, int]] = [{}]
        out: list[int] = [0]
        for pat in self._confirmed_strings:
            st = 0
            for ch in pat:
                if (nxt := goto[st].get(ch)) is None:
                    nxt = len(goto)
                    goto[st][ch] = nxt
                    goto.append({})
                    out.append(0)
                st = nxt
            out[st] = max(out[st], len(pat))
        fail, q = [0] * len(goto), deque(goto[0].values())
        while q:
            r = q.popleft()
            for ch, u in goto[r].items():
                q.append(u)
                f = fail[r]
                while f and ch not in goto[f]:
                    f = fail[f]
                fail[u] = goto[f].get(ch, 0)
                out[u] = max(out[u], out[fail[u]])
        self._ac_goto, self._ac_fail, self._ac_out, self._ac_dirty = goto, fail, out, False
        # Replace (never .clear() in place!) so concurrent resolve() calls holding a snapshot
        # of the previous cache dict cannot write stale "no match" entries into the new cache.
        self._ac_line_cache = {}

    def _rebuild_retro_locked(self) -> None:
        bands: dict[int, list[_RetroTarget]] = {}
        max_s = 0
        for rt in self._retro_targets:
            max_s = max(max_s, rt.seq)
            for db in (-1, 0, 1):
                bands.setdefault((rt.cy_ref >> 5) + db, []).append(rt)
        self._retro_bands = bands
        self._retro_band_chars = {b: frozenset(rt.folded_full[0] for rt in rts) for b, rts in bands.items()}
        self._retro_max_seq, self._retro_dirty = max_s, False

    def _add_confirmed_locked(self, raw_text: str, ln: OcrLine, span_box: Box, frame_seq: int, *, allow_global_ledger: bool = True):
        clean = _strip_cursor(raw_text)
        if not clean:
            return
        folded, words = ocr_fold(clean), clean.split()
        if allow_global_ledger and not (len(words) == 1 and clean.isalpha() and clean.islower()) and len(clean) >= self.min_ledger_chars and sum(ch.isalnum() for ch in clean) >= 4 and len(words) <= 8:
            if folded in self._confirmed_strings:
                self._confirmed_strings.move_to_end(folded)
            else:
                # Prune earlier shorter typed prefixes subsumed by this full secret
                for prev in [k for k in self._confirmed_strings if len(k) < len(folded) and folded.startswith(k)]:
                    del self._confirmed_strings[prev]
                self._confirmed_strings[folded] = len(clean)
                while len(self._confirmed_strings) > self.max_confirmed:
                    self._confirmed_strings.popitem(last=False)
                self._ac_dirty = True
        if len(clean) >= 4 and sum(ch.isalnum() for ch in clean) >= 3 and len(words) <= 8:
            self._retro_targets.append(_RetroTarget(frame_seq, ln.region, span_box, folded, span_box[1] + span_box[3] // 2))
            self._retro_dirty = True

    def record(self, analysis: FrameAnalysis) -> None:
        with self._lock:
            seq = analysis.frame_seq
            self._latest_seq = max(self._latest_seq, seq)
            fboxes: list[Box] = []
            for sp in analysis.spans:
                if not (0 <= sp.line_index < len(analysis.ordered)):
                    continue
                ln = analysis.ordered[sp.line_index]
                raw = ln.text[sp.start : sp.end].strip()
                if not raw:
                    continue
                sbox = span_to_box(ln, sp.start, sp.end, analysis.width, analysis.height)
                if self._is_authoritative(sp):
                    self._add_confirmed_locked(raw, ln, sbox, seq)
                    fboxes.append(sbox)
                elif sp.score >= self.thr_soft:
                    seen = self._soft_hits.setdefault(ocr_fold(_strip_cursor(raw)), set())
                    seen.add(seq)
                    cutoff = seq - self.lookahead_window_frames
                    if len(seen) > 16:
                        seen.intersection_update({s for s in seen if s >= cutoff})
                    if sum(1 for s in seen if s >= cutoff) >= 2:
                        self._add_confirmed_locked(raw, ln, sbox, seq, allow_global_ledger=(sp.score >= 0.45))
                        fboxes.append(sbox)
            self._confirmed_frame_boxes.append((seq, merge_nearby_boxes(fboxes) if fboxes else ()))
            self._version += 1
            if len(self._soft_hits) > 4096:
                cutoff = seq - self.lookahead_window_frames
                self._soft_hits = {k: kept for k, v in self._soft_hits.items() if (kept := {s for s in v if s >= cutoff})}

    def resolve(self, analysis: FrameAnalysis) -> list[TextSpan]:
        seq, win = analysis.frame_seq, self.lookahead_window_frames
        with self._lock:
            if self._confirmed_strings and (self._ac_dirty or not self._ac_goto):
                self._rebuild_ac_locked()
            ac = (self._ac_goto, self._ac_fail, self._ac_out, self._ac_line_cache) if self._confirmed_strings else None
            confirmed_set = set(self._confirmed_strings)
            soft_ok = {k for k, seqs in self._soft_hits.items() if sum(1 for s in seqs if abs(s - seq) <= win) >= 2} if self._soft_hits else ()
            if self.enable_retro_prefix and self._retro_targets:
                if self._retro_dirty:
                    self._rebuild_retro_locked()
                retro = (self._retro_bands, self._retro_band_chars) if self._retro_max_seq > seq else None
            else:
                retro = None
            is_static_tail = self._latest_seq == seq

        lines, out, covered = analysis.ordered, [], {}

        def _add(li: int, s: int, e: int, src: str, sc: float):
            if s >= e:
                return
            cov = covered.setdefault(li, [])
            for cs, ce in cov:
                if cs <= s and ce >= e:
                    return
            cov.append((s, e))
            out.append(TextSpan(li, s, e, src, sc))

        for sp in analysis.spans:
            if not (0 <= sp.line_index < len(lines)) or not (raw := lines[sp.line_index].text[sp.start : sp.end].strip()):
                continue
            if self._is_authoritative(sp):
                _add(sp.line_index, sp.start, sp.end, sp.source, sp.score)
            elif sp.score >= self.thr_soft:
                key = ocr_fold(_strip_cursor(raw))
                if (is_static_tail and lines[sp.line_index].confidence >= 0.88) or key in soft_ok or key in confirmed_set:
                    _add(sp.line_index, sp.start, sp.end, sp.source, sp.score)

        if ac is not None:
            goto, fail, ac_out, cache = ac
            min_c = self.min_ledger_chars
            for li, ln in enumerate(lines):
                if len(ln.text) < min_c:
                    continue
                if (hits := cache.get(ln.text)) is None:
                    st, found, n_txt = 0, [], len(ln.text)
                    for idx_c, ch in enumerate(ocr_fold(ln.text)):
                        if (nxt := goto[st].get(ch)) is None:
                            if st == 0:
                                continue
                            f = fail[st]
                            while f and ch not in goto[f]:
                                f = fail[f]
                            st = goto[f].get(ch, 0)
                        else:
                            st = nxt
                        if (mlen := ac_out[st]):
                            found.append((idx_c + 1 - mlen, min(n_txt, idx_c + 1)))
                    hits = tuple(found)
                    if len(cache) > 4096:
                        cache.clear()
                    cache[ln.text] = hits
                for hs, he in hits:
                    _add(li, hs, he, "ledger", 1.0)

        if retro is not None:
            bands, bchars_map = retro
            for li, ln in enumerate(lines):
                if not ln.text or not (bchars := bchars_map.get(bid := int(ln.region.cy) >> 5)):
                    continue
                starts, lchars = _token_starts(ln.text)
                if bchars.isdisjoint(lchars):
                    continue
                r = ln.region
                local_rts: dict[str, list[str]] = {}
                for rt in bands[bid]:
                    if 0 < rt.seq - seq <= win and abs(r.cy - rt.cy_ref) <= max(18, int(max(r.h, rt.span_box[3]) * 0.85)) and r.right >= min(rt.region.x, rt.span_box[0]) - 24 and r.x <= max(rt.region.right, rt.span_box[0] + rt.span_box[2]) + 24:
                        local_rts.setdefault(rt.folded_full[0], []).append(rt.folded_full)
                if not local_rts:
                    continue
                for st, ch0 in starts:
                    if (targets := local_rts.get(ch0)) is None:
                        continue
                    cand = _strip_cursor(ln.text[st:])
                    if cand and not any(c in _SHORTCUT_GLYPHS for c in cand):
                        cf = ocr_fold(cand)
                        if any(1 <= len(cf) < len(full) and full.startswith(cf) for full in targets):
                            _add(li, st, len(ln.text), "retro_prefix", 1.0)
                            break
        return out

    def bridged_boxes(self, analysis: FrameAnalysis, current_boxes: tuple[Box, ...]) -> tuple[Box, ...]:
        if analysis.dirty_tiles > 3 or self.bridge_radius <= 0:
            return current_boxes
        seq, rad, w, h = analysis.frame_seq, self.bridge_radius, analysis.width, analysis.height
        with self._lock:
            before = [b for fs, bs in self._confirmed_frame_boxes if seq - rad <= fs < seq for b in bs]
            after = [b for fs, bs in self._confirmed_frame_boxes if seq < fs <= seq + rad for b in bs]
        if not before or not after:
            return current_boxes
        extra = [bb for bb in before if 0 <= bb[0] < bb[0] + bb[2] <= w and 0 <= bb[1] < bb[1] + bb[3] <= h and not any(_boxes_match(bb, cb) for cb in current_boxes) and any(_boxes_match(bb, ab) for ab in after)]
        return merge_nearby_boxes([*current_boxes, *extra]) if extra else current_boxes

    def stabilize_boxes(self, analysis: FrameAnalysis, current_boxes: tuple[Box, ...]) -> tuple[Box, ...]:
        """Eliminate static edge jitter while provably NEVER shrinking current_boxes (cur ⊆ out)."""
        if not current_boxes or analysis.dirty_tiles > 4:
            with self._lock:
                self._last_released_boxes = current_boxes
            return current_boxes
        with self._lock:
            prev = self._last_released_boxes
        if not prev:
            with self._lock:
                self._last_released_boxes = current_boxes
            return current_boxes
        w, h, out = analysis.width, analysis.height, []
        for cur in current_boxes:
            cx, cy, cw, ch = cur
            cr, cb = cx + cw, cy + ch
            m = next((pb for pb in prev if abs(cx - pb[0]) <= 12 and abs(cy - pb[1]) <= 6 and abs(cr - (pb[0] + pb[2])) <= 20 and abs(cb - (pb[1] + pb[3])) <= 6), None)
            if m is None:
                out.append(cur)
            elif m[0] <= cx and m[1] <= cy and m[0] + m[2] >= cr and m[1] + m[3] >= cb:
                out.append(m)
            else:
                nx0, ny0 = max(0, min(m[0], cx)), max(0, min(m[1], cy))
                out.append((nx0, ny0, min(w, max(m[0] + m[2], cr)) - nx0, min(h, max(m[1] + m[3], cb)) - ny0))
        final = merge_nearby_boxes(out)
        with self._lock:
            self._last_released_boxes = final
        return final


def resolve_analysis_to_boxes(ledger: SessionLedger, analysis: FrameAnalysis, spans_to_masks_fn) -> tuple[Masks, list[TextSpan]]:
    if (
        analysis.pre_masks is not None
        and analysis.pre_resolved_spans is not None
        and analysis.ledger_version == ledger.version
    ):
        spans = list(analysis.pre_resolved_spans)
        masks = analysis.pre_masks
    else:
        spans = ledger.resolve(analysis)
        masks = spans_to_masks_fn(analysis.ordered, spans, analysis.width, analysis.height)
    boxes = masks.boxes
    if analysis.hover_locked_boxes:
        extra = [
            hb for hb in analysis.hover_locked_boxes
            if sum(max(0, min(hb[0] + hb[2], cx + cw) - max(hb[0], cx)) for cx, cy, cw, ch in boxes if min(hb[1] + hb[3], cy + ch) - max(hb[1], cy) >= 0.4 * min(hb[3], ch)) < 0.80 * hb[2]
        ]
        if extra:
            boxes = merge_nearby_boxes([*boxes, *extra])
    final = ledger.stabilize_boxes(analysis, ledger.bridged_boxes(analysis, boxes))
    return (Masks(final) if final != masks.boxes else masks), spans
