"""Session-wide monotonic PII verdict ledger + retroactive lookahead resolver.

Architectural guarantees (RAM-only, cleared on exit, never written to disk):
  1. Monotonic consistency: once a string (>= 6 chars, 0/O & 1/l OCR-folded) is confirmed
     sensitive anywhere on screen, EVERY occurrence of it — both retroactively inside the
     lookahead buffer and prospectively for the rest of the stream — is masked identically.
  2. Retroactive typing-prefix masking: if a secret is typed keystroke-by-keystroke inside
     the lookahead window (e.g. 's' -> 'sk' -> 'sk-proj-...'), once the full value is
     confirmed, every earlier prefix at that screen position is retroactively masked before
     keystroke #1 ever exits the buffer.
  3. Zero 1-frame flicker (both directions):
     - Strong hits (>= thr_lock, floor, blocklist, ledger) confirm immediately.
     - Weak borderline twitches (thr_soft..thr_lock) require >= 2 frames before firing.
     - Bidirectional detector-miss bridging: if a static secret box is confirmed on frames
       both BEFORE and AFTER frame `t` (within ±3 frames while `dirty_tiles <= 3`), frame `t`
       keeps the box even if OCR dropped the line for 1 frame — with 0 frames of ghost trail
       when scrolling or closing the window.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Lock

from .ctc import merge_nearby_boxes, span_to_box
from .gate import Masks
from .types import Box, OcrLine, Region, TextSpan

_OCR_FOLD_TABLE = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1"})
_CURSOR_CHARS = "|│▌█▏▎▍▋▊▉_"
_PREFIX_DELIMS = " \t:=,;()[]{}<>\"'`→>"
_SHORTCUT_GLYPHS = frozenset("⌘⌥⌃⇧⎋⇥↩⌫")


def ocr_fold(text: str) -> str:
    return text.translate(_OCR_FOLD_TABLE).casefold()


def _strip_cursor(text: str) -> str:
    return text.strip().rstrip(_CURSOR_CHARS).strip()


def _boxes_match(a: Box, b: Box, tol: int = 18) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if (
        abs(ax - bx) <= tol
        and abs(ay - by) <= tol
        and abs((ax + aw) - (bx + bw)) <= max(tol * 2, int(max(aw, bw) * 0.35))
        and abs((ay + ah) - (by + bh)) <= tol
    ):
        return True
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return union > 0 and (inter / union) >= 0.45


@dataclass(frozen=True, slots=True)
class FrameAnalysis:
    """Lightweight OCR + raw span payload retained in the lookahead buffer until release."""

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


@dataclass(frozen=True, slots=True)
class _RetroTarget:
    seq: int
    region: Region
    span_box: Box
    folded_full: str


class SessionLedger:
    """Thread-safe in-memory monotonic PII ledger + lookahead resolver."""

    def __init__(
        self,
        *,
        thr_lock: float = 0.75,
        thr_soft: float = 0.35,
        min_ledger_chars: int = 6,
        max_retro_targets: int = 512,
        lookahead_window_frames: int = 90,
        bridge_radius: int = 3,
        enable_retro_prefix: bool = True,
    ):
        self.thr_lock = float(thr_lock)
        self.thr_soft = float(thr_soft)
        self.min_ledger_chars = int(min_ledger_chars)
        self.lookahead_window_frames = int(lookahead_window_frames)
        self.bridge_radius = int(bridge_radius)
        self.enable_retro_prefix = bool(enable_retro_prefix)
        self._lock = Lock()
        self._confirmed_strings: dict[str, int] = {}  # folded_str -> char_len
        self._soft_hits: dict[str, set[int]] = {}  # folded_key -> set of frame_seqs
        self._retro_targets: deque[_RetroTarget] = deque(maxlen=max_retro_targets)
        self._confirmed_frame_boxes: deque[tuple[int, tuple[Box, ...]]] = deque(maxlen=160)
        self._last_released_boxes: tuple[Box, ...] = ()
        self._latest_seq: int = 0

    def reset(self):
        with self._lock:
            self._confirmed_strings.clear()
            self._soft_hits.clear()
            self._retro_targets.clear()
            self._confirmed_frame_boxes.clear()
            self._last_released_boxes = ()
            self._latest_seq = 0

    @property
    def confirmed_count(self) -> int:
        with self._lock:
            return len(self._confirmed_strings)

    def _is_authoritative(self, sp: TextSpan) -> bool:
        if sp.source.startswith(("floor:", "blocklist", "ledger", "retro_")):
            return True
        return sp.score >= self.thr_lock

    def _add_confirmed_locked(
        self,
        raw_text: str,
        ln: OcrLine,
        span_box: Box,
        frame_seq: int,
        *,
        allow_global_ledger: bool = True,
    ):
        clean = _strip_cursor(raw_text)
        if not clean:
            return
        folded = ocr_fold(clean)
        words = clean.split()
        # Promote secrets, credentials, and multi-word street/city/ZIP addresses (<= 8 words)
        # into global session-wide propagation while blocking long English prose sentences
        # and single plain lowercase dictionary words (e.g. "across", "cleanly").
        is_plain_lower_word = len(words) == 1 and clean.isalpha() and clean.islower()
        if (
            allow_global_ledger
            and not is_plain_lower_word
            and len(clean) >= self.min_ledger_chars
            and sum(ch.isalnum() for ch in clean) >= 4
            and len(words) <= 8
        ):
            self._confirmed_strings[folded] = len(clean)
        if len(clean) >= 4 and sum(ch.isalnum() for ch in clean) >= 3 and len(words) <= 8:
            self._retro_targets.append(_RetroTarget(frame_seq, ln.region, span_box, folded))

    def record(self, analysis: FrameAnalysis) -> None:
        """Ingest a newly analyzed frame into the session ledger (called immediately in worker)."""
        with self._lock:
            seq = analysis.frame_seq
            self._latest_seq = max(self._latest_seq, seq)
            frame_boxes: list[Box] = []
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
                    frame_boxes.append(sbox)
                elif sp.score >= self.thr_soft:
                    key = ocr_fold(_strip_cursor(raw))
                    seen = self._soft_hits.setdefault(key, set())
                    seen.add(seq)
                    cutoff = seq - self.lookahead_window_frames
                    if len(seen) > 16:
                        seen.intersection_update({s for s in seen if s >= cutoff})
                    if sum(1 for s in seen if s >= cutoff) >= 2:
                        self._add_confirmed_locked(
                            raw,
                            ln,
                            sbox,
                            seq,
                            allow_global_ledger=(sp.score >= 0.45),
                        )
                        frame_boxes.append(sbox)

            if frame_boxes:
                self._confirmed_frame_boxes.append((seq, merge_nearby_boxes(frame_boxes)))
            else:
                self._confirmed_frame_boxes.append((seq, ()))

            if len(self._soft_hits) > 4096:
                cutoff = seq - self.lookahead_window_frames
                self._soft_hits = {
                    k: {s for s in v if s >= cutoff}
                    for k, v in self._soft_hits.items()
                    if any(s >= cutoff for s in v)
                }

    def resolve(self, analysis: FrameAnalysis) -> list[TextSpan]:
        """Resolve final spans for an older buffered frame right before painting & OBS release."""
        with self._lock:
            confirmed = list(self._confirmed_strings.items())
            confirmed_set = set(self._confirmed_strings)
            soft_confirmed_keys = {
                k
                for k, seqs in self._soft_hits.items()
                if sum(
                    1 for s in seqs if abs(s - analysis.frame_seq) <= self.lookahead_window_frames
                )
                >= 2
            }
            retro = [
                rt
                for rt in self._retro_targets
                if 0 < (rt.seq - analysis.frame_seq) <= self.lookahead_window_frames
            ]
            # True when no newer distinct frame arrived during the buffer (screen is static-deduped)
            is_static_tail = self._latest_seq == analysis.frame_seq

        lines = analysis.ordered
        final_spans: list[TextSpan] = []
        covered_by_line: dict[int, list[tuple[int, int]]] = {}

        def _add_span(li: int, s: int, e: int, source: str, score: float):
            if s >= e:
                return
            cov = covered_by_line.setdefault(li, [])
            if any(cs <= s and ce >= e for cs, ce in cov):
                return
            cov.append((s, e))
            final_spans.append(TextSpan(li, s, e, source, score))

        # 1. Keep authoritative spans + confirmed soft spans (drop 1-frame transient glitches,
        # while never dropping static-tail hits that were deduplicated across identical frames!)
        for sp in analysis.spans:
            if not (0 <= sp.line_index < len(lines)):
                continue
            ln = lines[sp.line_index]
            raw = ln.text[sp.start : sp.end].strip()
            if not raw:
                continue
            if self._is_authoritative(sp):
                _add_span(sp.line_index, sp.start, sp.end, sp.source, sp.score)
            elif sp.score >= self.thr_soft:
                key = ocr_fold(_strip_cursor(raw))
                if (
                    (is_static_tail and ln.confidence >= 0.88)
                    or key in soft_confirmed_keys
                    or key in confirmed_set
                ):
                    _add_span(sp.line_index, sp.start, sp.end, sp.source, sp.score)

        # 2. Enforce monotonic session-wide consistency across every line on screen!
        if confirmed:
            for li, ln in enumerate(lines):
                if len(ln.text) < self.min_ledger_chars:
                    continue
                hay = ocr_fold(ln.text)
                for needle, raw_len in confirmed:
                    pos = 0
                    while True:
                        idx = hay.find(needle, pos)
                        if idx == -1:
                            break
                        _add_span(li, idx, min(len(ln.text), idx + raw_len), "ledger", 1.0)
                        pos = idx + raw_len

        # 3. Retroactive typing-prefix lookback (catches 's' -> 'sk' -> 'sk-proj-...' from char #1!)
        if self.enable_retro_prefix and retro:
            for li, ln in enumerate(lines):
                r = ln.region
                text = ln.text
                if not text:
                    continue
                # Candidate start offsets: start of line + right after every delimiter
                starts = [0]
                for idx_c, ch in enumerate(text):
                    if ch in _PREFIX_DELIMS and idx_c + 1 < len(text):
                        nxt = idx_c + 1
                        while nxt < len(text) and text[nxt].isspace():
                            nxt += 1
                        if nxt < len(text) and nxt != starts[-1]:
                            starts.append(nxt)

                for rt in retro:
                    tr = rt.region
                    sbx, sby, sbw, sbh = rt.span_box
                    # Vertical alignment with either line region or exact span box
                    cy_ref = sby + sbh // 2
                    if abs(r.cy - cy_ref) > max(18, int(max(r.h, sbh) * 0.85)):
                        continue
                    # Horizontal overlap with line or typing origin
                    if r.right < min(tr.x, sbx) - 24 or r.x > max(tr.right, sbx + sbw) + 24:
                        continue

                    for st in starts:
                        cand_clean = _strip_cursor(text[st:])
                        if not cand_clean or any(ch in _SHORTCUT_GLYPHS for ch in cand_clean):
                            continue
                        cand_folded = ocr_fold(cand_clean)
                        if (
                            1 <= len(cand_folded) < len(rt.folded_full)
                            and rt.folded_full.startswith(cand_folded)
                        ):
                            _add_span(li, st, len(text), "retro_prefix", 1.0)
                            break

        return final_spans

    def bridged_boxes(self, analysis: FrameAnalysis, current_boxes: tuple[Box, ...]) -> tuple[Box, ...]:
        """Bridge 1-frame OCR detector dropouts using bidirectional lookahead (0 ghost trail!).

        Only activates when `dirty_tiles <= 3` (static or tiny local animation) AND a box appears
        both strictly BEFORE `seq` and strictly AFTER `seq` within `bridge_radius` frames.
        """
        if analysis.dirty_tiles > 3 or self.bridge_radius <= 0:
            return current_boxes

        seq = analysis.frame_seq
        rad = self.bridge_radius
        with self._lock:
            before: list[Box] = []
            after: list[Box] = []
            for fseq, fboxes in self._confirmed_frame_boxes:
                if seq - rad <= fseq < seq:
                    before.extend(fboxes)
                elif seq < fseq <= seq + rad:
                    after.extend(fboxes)

        if not before or not after:
            return current_boxes

        w, h = analysis.width, analysis.height
        extra: list[Box] = []
        for bb in before:
            if not (0 <= bb[0] < bb[0] + bb[2] <= w and 0 <= bb[1] < bb[1] + bb[3] <= h):
                continue
            if any(_boxes_match(bb, cb) for cb in current_boxes):
                continue
            if any(_boxes_match(bb, ab) for ab in after):
                extra.append(bb)

        if not extra:
            return current_boxes
        return merge_nearby_boxes([*current_boxes, *extra])


    def stabilize_boxes(self, analysis: FrameAnalysis, current_boxes: tuple[Box, ...]) -> tuple[Box, ...]:
        """Eliminate 1-6px static mask-edge jitter without ever shrinking a box or creating ghost trails."""
        if not current_boxes or analysis.dirty_tiles > 4:
            with self._lock:
                self._last_released_boxes = current_boxes
            return current_boxes

        w, h = analysis.width, analysis.height
        with self._lock:
            prev_boxes = self._last_released_boxes

        if not prev_boxes:
            with self._lock:
                self._last_released_boxes = current_boxes
            return current_boxes

        stabilized: list[Box] = []
        for cur in current_boxes:
            cx, cy, cw, ch = cur
            cr, cb = cx + cw, cy + ch
            matched = None
            for pb in prev_boxes:
                px, py, pw, ph = pb
                pr, pb_bot = px + pw, py + ph
                if (
                    abs(cx - px) <= 12
                    and abs(cy - py) <= 6
                    and abs(cr - pr) <= 20
                    and abs(cb - pb_bot) <= 6
                ):
                    matched = pb
                    break
            if matched is None:
                stabilized.append(cur)
            else:
                px, py, pw, ph = matched
                pr, pb_bot = px + pw, py + ph
                # Lock cleanly to previous box on tiny <=3px edge shimmer so boxes never jitter
                # and never creep vertically onto adjacent lines; expand X if text grew (typing).
                if (
                    px <= cx + 3
                    and py <= cy + 2
                    and pr >= cr - 3
                    and pb_bot >= cb - 2
                ):
                    stabilized.append(matched)
                else:
                    nx0 = max(0, min(px, cx))
                    ny0 = max(0, min(py, cy))
                    nx1 = min(w, max(pr, cr))
                    ny1 = min(h, max(pb_bot, cb))
                    stabilized.append((nx0, ny0, nx1 - nx0, ny1 - ny0))

        final = merge_nearby_boxes(stabilized)
        with self._lock:
            self._last_released_boxes = final
        return final


def resolve_analysis_to_boxes(
    ledger: SessionLedger,
    analysis: FrameAnalysis,
    spans_to_masks_fn,
) -> tuple[Masks, list[TextSpan]]:
    """Helper combining SessionLedger.resolve + bidirectional bridging + hover lock + stabilization."""
    resolved_spans = ledger.resolve(analysis)
    masks = spans_to_masks_fn(
        analysis.ordered,
        resolved_spans,
        analysis.width,
        analysis.height,
    )
    boxes = masks.boxes
    if analysis.hover_locked_boxes:
        extra_hover: list[Box] = []
        for hb in analysis.hover_locked_boxes:
            hx, hy, hw, hh = hb
            hr = hx + hw
            # Keep full hover-locked box unless >= 80% of its width is already covered on this row.
            covered_w = 0
            for cb in boxes:
                cx, cy, cw, ch = cb
                iy = min(hy + hh, cy + ch) - max(hy, cy)
                if iy >= 0.4 * min(hh, ch):
                    ix = min(hr, cx + cw) - max(hx, cx)
                    if ix > 0:
                        covered_w += ix
            if covered_w < 0.80 * hw:
                extra_hover.append(hb)
        if extra_hover:
            boxes = merge_nearby_boxes([*boxes, *extra_hover])
    bridged = ledger.bridged_boxes(analysis, boxes)
    stabilized = ledger.stabilize_boxes(analysis, bridged)
    if stabilized != masks.boxes:
        masks = Masks(stabilized)
    return masks, resolved_spans
