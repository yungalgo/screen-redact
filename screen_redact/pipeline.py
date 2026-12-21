"""Unified real-time ScreenRedactor pipeline:
    Stage 1: PP-OCRv5_det_mobile (4x4 native 1:1 dirty tiles)
    Stage 2: en_PP-OCRv5_rec_mobile (noise-tolerant crop cache + CTC char spans)
    Stage 3: Column-aware XY-cut -> Ettin-32M+2D ONNX unioned with deterministic floor + blocklist
    Stage 4: Surgical char-span pixel masks + unreadable fail-closed + hover-safe hold
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from .classifier import Ettin2DClassifier
from .ctc import merge_nearby_boxes, span_to_box
from .det import DET_MODEL, Detector
from .floor import load_allowlist, load_blocklist, scan_screen_floor
from .gate import Masks
from .ledger import FrameAnalysis, SessionLedger, ocr_fold, resolve_analysis_to_boxes
from .ordering import order_lines
from .rec import REC_MODEL, Recognizer
from .types import Box, OcrLine, TextSpan


def _ocr_fold(text: str) -> str:
    return ocr_fold(text)


def propagate_flagged_spans(
    lines: Sequence[OcrLine],
    spans: Sequence[TextSpan],
    *,
    min_chars: int = 6,
) -> list[TextSpan]:
    """Propagate any flagged sensitive value (>= min_chars) to all duplicate occurrences on screen.

    Guarantees cross-window consistency: if a token/address/secret is redacted in a clipboard list,
    terminal, or browser tab, every identical (or 0/O, 1/l OCR-confusable) copy in a preview
    popover or split pane on the same frame is also redacted.
    """
    if not spans or len(lines) <= 1:
        return list(spans)

    needle_info: dict[str, tuple[int, float]] = {}
    for sp in spans:
        if not (0 <= sp.line_index < len(lines)):
            continue
        raw = lines[sp.line_index].text[sp.start : sp.end].strip()
        if len(raw) < min_chars:
            continue
        # Require at least some alphanumeric content so pure punctuation bars never propagate.
        if sum(ch.isalnum() for ch in raw) < 4:
            continue
        # Never propagate a single plain lowercase dictionary word from a neural hit (e.g. "cleanly")
        # unless explicitly on the user's blocklist.
        if sp.source != "blocklist" and raw.isalpha() and raw.islower():
            continue
        key = _ocr_fold(raw)
        prev = needle_info.get(key)
        if prev is None or sp.score > prev[1]:
            needle_info[key] = (len(raw), sp.score)

    if not needle_info:
        return list(spans)

    existing_by_line: dict[int, list[tuple[int, int]]] = {}
    for sp in spans:
        existing_by_line.setdefault(sp.line_index, []).append((sp.start, sp.end))

    out = list(spans)
    for li, ln in enumerate(lines):
        if len(ln.text) < min_chars:
            continue
        haystack = _ocr_fold(ln.text)
        covered = existing_by_line.get(li, ())
        for needle, (raw_len, src_score) in needle_info.items():
            pos = 0
            while True:
                idx = haystack.find(needle, pos)
                if idx == -1:
                    break
                end = idx + raw_len
                if not any(s <= idx and e >= end for s, e in covered):
                    out.append(TextSpan(li, idx, end, "propagated", src_score))
                pos = idx + raw_len
    return out


def _clamp_box_against_neighbors(
    box: Box,
    line_index: int,
    lines: Sequence[OcrLine],
    flagged_lines: set[int],
    height: int,
) -> Box:
    """Prevent a flagged line's mask from bleeding vertically onto adjacent clean lines above/below."""
    x, y0, w, h = box
    x1 = x + w
    y1 = y0 + h
    src = lines[line_index].region

    for idx, nb in enumerate(lines):
        if idx == line_index or idx in flagged_lines:
            continue
        nr = nb.region
        # Check horizontal overlap with this mask box
        if nr.right <= x + 2 or nr.x >= x1 - 2:
            continue
        # Clean neighbor strictly above this line
        if nr.cy < src.cy and nr.bottom <= src.bottom - 4 and y0 < nr.bottom:
            y0 = max(y0, min(src.bottom - 8, nr.bottom))
        # Clean neighbor strictly below this line
        elif nr.cy > src.cy and nr.y >= src.y + 4 and y1 > nr.y:
            y1 = min(y1, max(src.y + 8, nr.y))

    y0 = max(0, min(height - 1, y0))
    y1 = max(y0 + 1, min(height, y1))
    return (x, y0, w, y1 - y0)


def _extract_ink_mask(crop_bgr: np.ndarray) -> tuple[np.ndarray, int]:
    """Extract foreground glyph stroke mask relative to the crop's top/bottom border background."""
    if crop_bgr.size == 0 or crop_bgr.ndim != 3 or crop_bgr.shape[0] < 2 or crop_bgr.shape[1] < 2:
        return np.zeros((0, 0), dtype=np.bool_), 0
    border = np.concatenate((crop_bgr[0], crop_bgr[-1]), axis=0)
    bg = np.median(border, axis=0).astype(np.int16)
    dist = np.abs(crop_bgr.astype(np.int16) - bg).max(axis=2)
    ink = dist > 26
    return ink, int(ink.sum())


def _box_still_present(
    cur_crop: np.ndarray,
    prev_crop: np.ndarray,
    prev_ink: np.ndarray,
    prev_ink_count: int,
    *,
    noise_tol: int = 12,
) -> bool:
    """Return True if the exact redacted text is still drawn inside this box (e.g., mouse hover).

    Uses per-column ink preservation so a localized mouse cursor or CSS :hover background tint
    keeps the mask locked solidly (>80% untouched columns), while scrolling, replacing text, or
    closing a window drops below 25% immediately on Frame 1 with zero ghost trail.
    """
    if cur_crop.shape != prev_crop.shape or prev_ink_count < 16:
        return False
    ink_cols = prev_ink.any(axis=0)
    n_ink_cols = int(ink_cols.sum())
    if n_ink_cols < 8:
        return False
    diff = cv2.absdiff(cur_crop, prev_crop).max(axis=2)
    tol = max(18, noise_tol + 6)
    unchanged_ink = float((diff[prev_ink] <= tol).mean())
    col_rgb = float((((diff <= tol).mean(axis=0) >= 0.85) & ink_cols).sum()) / n_ink_cols
    if unchanged_ink >= 0.55 and col_rgb >= 0.55:
        return True
    cur_ink, cur_ink_count = _extract_ink_mask(cur_crop)
    if cur_ink_count < 10:
        return False
    both = int((prev_ink & cur_ink).sum())
    union = int((prev_ink | cur_ink).sum())
    iou = both / max(1, union)
    col_iou = (prev_ink & cur_ink).sum(axis=0) / np.maximum(1, (prev_ink | cur_ink).sum(axis=0))
    col_tint = float(((col_iou >= 0.70) & ink_cols).sum()) / n_ink_cols
    return col_tint >= 0.55 and iou >= 0.50


def spans_to_masks(
    lines: Sequence[OcrLine],
    spans: Sequence[TextSpan],
    width: int,
    height: int,
    *,
    unreadable_conf: float = 0.35,
    unreadable_min_chars: int = 8,
) -> Masks:
    """Convert flagged TextSpans + multi-char unreadable OCR lines into clean merged pixel Masks."""
    flagged_lines = {sp.line_index for sp in spans if 0 <= sp.line_index < len(lines)}
    for idx, ln in enumerate(lines):
        if len(ln.text) >= unreadable_min_chars and ln.confidence < unreadable_conf:
            flagged_lines.add(idx)

    raw_boxes: list[Box] = []
    for sp in spans:
        if 0 <= sp.line_index < len(lines):
            box = span_to_box(lines[sp.line_index], sp.start, sp.end, width, height)
            raw_boxes.append(
                _clamp_box_against_neighbors(box, sp.line_index, lines, flagged_lines, height)
            )

    # Fail closed on genuine multi-character text that OCR couldn't read reliably,
    # while ignoring 1-3 char UI icon/glyph artifacts that cause visual flicker.
    for idx, ln in enumerate(lines):
        if len(ln.text) >= unreadable_min_chars and ln.confidence < unreadable_conf:
            box = span_to_box(ln, 0, len(ln.text), width, height)
            raw_boxes.append(
                _clamp_box_against_neighbors(box, idx, lines, flagged_lines, height)
            )

    if not raw_boxes:
        return Masks(())
    return Masks(merge_nearby_boxes(raw_boxes))


class ScreenRedactor:
    """Single-worker screen analyzer behind Gate. Any exception fails closed to black."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "cuda",
        classifier_dir: str | Path | None = None,
        require_classifier: bool = False,
        blocklist_path: str | Path | None = None,
        allowlist_path: str | Path | None = None,
        classifier_threshold: float | None = None,
        redact_home_paths: bool = False,
        retroactive_typing: bool = True,
        hover_lock: bool = True,
        lookahead_window_frames: int = 180,
        fixed_rec: bool = True,
    ):
        root = Path(model_dir)
        self.detector = Detector(root / DET_MODEL, device=device)
        self.recognizer = Recognizer(
            root / REC_MODEL,
            device=device,
            cache_mib=64,
            fixed=(fixed_rec and device == "cuda"),
        )

        cls_root = Path(classifier_dir) if classifier_dir else (root / "ettin_2d")
        if (cls_root / "ettin_2d_fp16.onnx").is_file() or (cls_root / "ettin_2d.onnx").is_file():
            self.classifier: Ettin2DClassifier | None = Ettin2DClassifier(
                cls_root, device=device, threshold=classifier_threshold
            )
        elif require_classifier:
            raise FileNotFoundError(
                f"Ettin2D classifier required but not found under {cls_root}"
            )
        else:
            self.classifier = None

        self.blocklist = load_blocklist(blocklist_path)
        self.allowlist = load_allowlist(allowlist_path)
        self.redact_home_paths = bool(redact_home_paths)
        self.hover_lock = bool(hover_lock)
        cls_thr = self.classifier.threshold if self.classifier is not None else 0.30
        self.ledger = SessionLedger(
            thr_lock=max(0.88, cls_thr + 0.25),
            thr_soft=cls_thr,
            lookahead_window_frames=max(30, int(lookahead_window_frames)),
            bridge_radius=2,
            enable_retro_prefix=retroactive_typing,
        )
        self._frame_seq = 0
        self._hover_lock = Lock()
        self._hover_refs: dict[Box, tuple[np.ndarray, np.ndarray, int]] = {}
        self._hover_epoch = 0
        self.last_stats: dict[str, float | int] = {}
        self.last_ordered: list[OcrLine] = []
        self.last_spans: list[TextSpan] = []
        self._debug_history: OrderedDict[
            tuple[Box, ...],
            tuple[list[OcrLine], list[TextSpan], dict[str, float | int]],
        ] = OrderedDict()

    def reset(self):
        self.detector.reset()
        self.recognizer.reset()
        if self.classifier is not None:
            self.classifier.reset()
        self.ledger.reset()
        self._frame_seq = 0
        with self._hover_lock:
            self._hover_refs.clear()
            self._hover_epoch += 1
        self.last_stats = {}
        self.last_ordered = []
        self.last_spans = []
        self._debug_history.clear()

    def debug_snapshot(self, boxes: tuple[Box, ...]):
        """Return frame-aligned (ordered, spans, stats) for Debug HUD overlay."""
        hit = self._debug_history.get(boxes)
        if hit is not None:
            return hit
        return self.last_ordered, self.last_spans, self.last_stats

    def warm(self):
        """Prime all GPU graphs/sessions and verify synthetic redaction before capture opens."""
        self.detector.prime()
        self.recognizer.prime()
        if self.classifier is not None:
            self.classifier.prime()

        image = np.full((420, 1200, 3), 235, np.uint8)
        for row, line in enumerate(
            (
                "ID",
                "Email",
                "person@example.invalid",
                "Authorization: Bearer trial-12345678",
            )
        ):
            cv2.putText(
                image,
                line,
                (20, 60 + 94 * row),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.3,
                (14, 22, 10),
                2,
                cv2.LINE_AA,
            )

        decision = self(image)
        ink = image[:, :, 0] < 180
        ink[:194] = False
        # Only verify that the email and bearer secret pixels are covered.
        # Note: surgical masking leaves "Authorization: Bearer" clear while covering "trial-12345678"
        # and covers "person@example.invalid" completely.
        email_ink = ink[194:290].copy()
        for x, y, w, h in decision.boxes:
            ey0 = max(194, y) - 194
            ey1 = min(290, y + h) - 194
            if ey1 > ey0:
                email_ink[ey0:ey1, x : x + w] = False
        if email_ink.any():
            raise RuntimeError("Warm-up failed synthetic email redaction check")

        secret_ink = ink[290:, 620:].copy()
        for x, y, w, h in decision.boxes:
            sy0 = max(290, y) - 290
            sy1 = min(420, y + h) - 290
            sx0 = max(620, x) - 620
            sx1 = min(1200, x + w) - 620
            if sy1 > sy0 and sx1 > sx0:
                secret_ink[sy0:sy1, sx0:sx1] = False
        if secret_ink.any():
            raise RuntimeError("Warm-up failed synthetic secret redaction check")

        # Also exercise the full 2560x1440 path (1920x1088 det + multi-bucket rec + classifier +
        # ledger) so OS/GPU allocators are hot before Frame 0 arrives under tight <50ms buffers.
        full_warm = np.full((1440, 2560, 3), 24, np.uint8)
        for row_i in range(6):
            y_pos = 120 + row_i * 60
            cv2.putText(
                full_warm,
                f"WARMUP_LEFT_{row_i} PORT=8080 user{row_i}@example.invalid",
                (80, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (235, 235, 235),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                full_warm,
                f"WARMUP_RIGHT_{row_i} APP_ENV=staging host=127.0.0.1",
                (1400, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (235, 235, 235),
                2,
                cv2.LINE_AA,
            )
        self.resolve_frame(self.analyze_frame(full_warm))
        self.reset()

    def scan_lines(self, frame: np.ndarray) -> tuple[list[OcrLine], list[TextSpan]]:
        """Run Stages 1-3 and return ordered OcrLines and flagged TextSpans."""
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Input must be 8-bit BGR")
        height, width = frame.shape[:2]

        t0 = time.perf_counter()
        regions = self.detector(frame)
        t1 = time.perf_counter()
        lines = self.recognizer(frame, regions, dirty_rects=self.detector.last_dirty_rects)
        t2 = time.perf_counter()
        if len(lines) != len(regions):
            raise ValueError("Incomplete OCR recognition")

        ordered = order_lines(lines, width, height)

        spans = scan_screen_floor(
            ordered,
            blocklist=self.blocklist,
            redact_home_paths=self.redact_home_paths,
        )
        panes_run = 0
        panes_cached = 0
        if self.classifier is not None and ordered:
            cls_spans = self.classifier(ordered, width, height)
            panes_run = self.classifier.last_panes_run
            panes_cached = self.classifier.last_panes_cached
            spans.extend(cls_spans)
        if self.allowlist and spans:
            filtered: list[TextSpan] = []
            for sp in spans:
                # Explicit blocklist always takes precedence over allowlist.
                if sp.source == "blocklist" or not (0 <= sp.line_index < len(ordered)):
                    filtered.append(sp)
                    continue
                frag = ordered[sp.line_index].text[sp.start : sp.end].strip().casefold()
                if frag and any(term == frag or term in frag for term in self.allowlist):
                    continue
                filtered.append(sp)
            spans = filtered
        spans = propagate_flagged_spans(ordered, spans)
        t3 = time.perf_counter()

        self.last_ordered = ordered
        self.last_spans = spans
        # Numeric-only telemetry (zero screen text ever recorded).
        self.last_stats = {
            "dirty_tiles": self.detector.last_dirty_tiles,
            "regions": len(regions),
            "lines": len(ordered),
            "spans": len(spans),
            "panes_run": panes_run,
            "panes_cached": panes_cached,
            "det_ms": round((t1 - t0) * 1000.0, 1),
            "rec_ms": round((t2 - t1) * 1000.0, 1),
            "cls_ms": round((t3 - t2) * 1000.0, 1),
        }
        return ordered, spans

    def __call__(self, frame: np.ndarray) -> Masks:
        height, width = frame.shape[:2]
        ordered, spans = self.scan_lines(frame)

        # Fail closed if the detector found substantial text (>= 5 real text-line regions) yet
        # OCR couldn't read a single line reliably; allow empty wallpapers or blank loading screens
        # that only have tiny toolbar/cursor icon blobs.
        if (
            sum(1 for ln in ordered if ln.region.w >= 48) >= 5
            and not any(ln.text and ln.confidence > 0.5 for ln in ordered)
            and cv2.norm(frame, np.broadcast_to(frame[0, 0], frame.shape), cv2.NORM_INF) != 0
        ):
            raise ValueError("No readable text on a nonuniform image")

        final = spans_to_masks(ordered, spans, width, height)
        self._debug_history[final.boxes] = (ordered, spans, dict(self.last_stats))
        while len(self._debug_history) > 64:
            self._debug_history.popitem(last=False)
        return final

    def analyze_frame(self, frame: np.ndarray) -> FrameAnalysis:
        """Analyze one frame immediately in the worker and record verdicts into SessionLedger.

        Used with `Gate(..., resolve=scanner.resolve_frame)` so painting happens right before
        release using all future lookahead frames captured inside the buffer window.
        """
        height, width = frame.shape[:2]
        ordered, spans = self.scan_lines(frame)

        if (
            sum(1 for ln in ordered if ln.region.w >= 48) >= 5
            and not any(ln.text and ln.confidence > 0.5 for ln in ordered)
            and cv2.norm(frame, np.broadcast_to(frame[0, 0], frame.shape), cv2.NORM_INF) != 0
        ):
            raise ValueError("No readable text on a nonuniform image")

        self._frame_seq += 1
        dirty_tiles = self.detector.last_dirty_tiles
        hover_locked: list[Box] = []
        if self.hover_lock:
            with self._hover_lock:
                if self._hover_refs:
                    surviving: dict[Box, tuple[np.ndarray, np.ndarray, int]] = {}
                    for pb, ref in self._hover_refs.items():
                        px, py, pw, ph = pb
                        if 0 <= px < px + pw <= width and 0 <= py < py + ph <= height:
                            cur_crop = frame[py : py + ph, px : px + pw]
                            if _box_still_present(
                                cur_crop,
                                ref[0],
                                ref[1],
                                ref[2],
                                noise_tol=self.detector.noise_tol,
                            ):
                                surviving[pb] = ref
                                hover_locked.append(pb)
                    self._hover_refs = surviving
                cur_epoch = self._hover_epoch
        else:
            cur_epoch = self._hover_epoch

        # Capture tiny RAM-only crop hints for candidate masked boxes so `resolve_frame`
        # can arm pixel-verified hover locks for newly confirmed boxes (zero extra frame memory).
        crop_hints: list[tuple[Box, np.ndarray]] = []
        if spans or self.ledger.confirmed_count > 0:
            probe = FrameAnalysis(
                frame_seq=self._frame_seq,
                width=width,
                height=height,
                ordered=tuple(ordered),
                spans=tuple(spans),
                dirty_tiles=dirty_tiles,
                stats=dict(self.last_stats),
            )
            self.ledger.record(probe)
            preview_spans = self.ledger.resolve(probe)
            cand_boxes = spans_to_masks(ordered, preview_spans, width, height).boxes
            with self._hover_lock:
                existing_refs = set(self._hover_refs)
            for cb in cand_boxes[:48]:
                if cb in existing_refs:
                    continue
                cx, cy, cw, ch = cb
                if 0 <= cx < cx + cw <= width and 0 <= cy < cy + ch <= height:
                    crop_hints.append((cb, frame[cy : cy + ch, cx : cx + cw].copy()))
            analysis = FrameAnalysis(
                frame_seq=self._frame_seq,
                width=width,
                height=height,
                ordered=probe.ordered,
                spans=probe.spans,
                dirty_tiles=dirty_tiles,
                stats=probe.stats,
                hover_locked_boxes=tuple(hover_locked),
                crop_hints=tuple(crop_hints),
                hover_epoch=cur_epoch,
            )
        else:
            analysis = FrameAnalysis(
                frame_seq=self._frame_seq,
                width=width,
                height=height,
                ordered=tuple(ordered),
                spans=(),
                dirty_tiles=dirty_tiles,
                stats=dict(self.last_stats),
                hover_locked_boxes=tuple(hover_locked),
                hover_epoch=cur_epoch,
            )
            self.ledger.record(analysis)
        return analysis

    def resolve_frame(self, analysis: FrameAnalysis) -> Masks:
        """Resolve final retroactive Masks for an older buffered frame right before OBS release."""
        masks, resolved_spans = resolve_analysis_to_boxes(
            self.ledger, analysis, spans_to_masks
        )
        if self.hover_lock and analysis.crop_hints and masks.boxes:
            hint_map = dict(analysis.crop_hints)
            with self._hover_lock:
                if analysis.hover_epoch == self._hover_epoch:
                    for b in masks.boxes:
                        if b in self._hover_refs or len(self._hover_refs) >= 64:
                            continue
                        crop = hint_map.get(b)
                        if crop is None:
                            # Match close stabilized box within <= 4px if stabilized shifted slightly
                            bx, by, bw, bh = b
                            for hb, hc in analysis.crop_hints:
                                if (
                                    abs(hb[0] - bx) <= 4
                                    and abs(hb[1] - by) <= 4
                                    and abs(hb[2] - bw) <= 8
                                    and abs(hb[3] - bh) <= 4
                                ):
                                    crop = hc
                                    b = hb
                                    break
                        if crop is not None and b not in self._hover_refs:
                            ink, ink_cnt = _extract_ink_mask(crop)
                            if ink_cnt >= 16:
                                self._hover_refs[b] = (crop, ink, ink_cnt)
        stats = {**analysis.stats, "ledger": self.ledger.confirmed_count}
        self._debug_history[masks.boxes] = (list(analysis.ordered), resolved_spans, stats)
        while len(self._debug_history) > 64:
            self._debug_history.popitem(last=False)
        return masks
