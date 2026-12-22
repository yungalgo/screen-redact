"""Unified ScreenRedactor pipeline (PP-OCRv5 det/rec + Ettin-2D + floor/lists + hover lock)."""

from __future__ import annotations

import re
import time
from bisect import bisect_left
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

_EDGE_STRIP = " \t\r\n.,;:()[]{}<>\"'`"


def _apply_allowlist(lines: Sequence[OcrLine], spans: Sequence[TextSpan], allowlist: Sequence[str]) -> list[TextSpan]:
    """Filter non-blocklist spans matching an EXACT allowlisted literal (never substring match!)."""
    if not allowlist or not spans:
        return list(spans)
    allow_set = frozenset(allowlist)
    return [
        sp for sp in spans
        if sp.source == "blocklist"
        or not (0 <= sp.line_index < len(lines))
        or not (frag := lines[sp.line_index].text[sp.start : sp.end].strip(_EDGE_STRIP).casefold())
        or frag not in allow_set
    ]


def propagate_flagged_spans(lines: Sequence[OcrLine], spans: Sequence[TextSpan], *, min_chars: int = 6) -> list[TextSpan]:
    """Propagate any flagged sensitive value (>= min_chars) to all duplicate occurrences on screen."""
    if not spans or len(lines) <= 1:
        return list(spans)
    needles: dict[str, float] = {}
    for sp in spans:
        if 0 <= sp.line_index < len(lines):
            raw = lines[sp.line_index].text[sp.start : sp.end].strip()
            if len(raw) >= min_chars and sum(ch.isalnum() for ch in raw) >= 4 and (sp.source == "blocklist" or not (raw.isalpha() and raw.islower())):
                k = ocr_fold(raw)
                needles[k] = max(needles.get(k, -1.0), sp.score)
    if not needles:
        return list(spans)
    pat = re.compile("|".join(re.escape(k) for k in sorted(needles, key=len, reverse=True)))
    existing: dict[int, list[tuple[int, int]]] = {}
    for sp in spans:
        existing.setdefault(sp.line_index, []).append((sp.start, sp.end))
    out = list(spans)
    for li, ln in enumerate(lines):
        if len(ln.text) < min_chars:
            continue
        cov = existing.get(li, ())
        for m in pat.finditer(ocr_fold(ln.text)):
            s, e = m.start(), m.end()
            if not any(cs <= s and ce >= e for cs, ce in cov):
                out.append(TextSpan(li, s, e, "propagated", needles[m.group(0)]))
    return out


def _clamp_box_against_neighbors(
    box: Box, line_index: int, lines: Sequence[OcrLine], flagged_lines: set[int], height: int,
    *, clean_neighbors: Sequence[tuple[int, int, int, int, float]] | None = None,
) -> Box:
    """Prevent vertical bleed onto clean neighbors while provably preserving >= min(src.h, 8) px."""
    x, y0, w, h = box
    x1, y1, src = x + w, y0 + h, lines[line_index].region
    trim = max(0, (src.h - 8) // 2)
    y0_cap, y1_floor = src.y + trim, src.bottom - trim
    nbs = clean_neighbors if clean_neighbors is not None else [(nb.region.x, nb.region.right, nb.region.y, nb.region.bottom, nb.region.cy) for i, nb in enumerate(lines) if i != line_index and i not in flagged_lines]
    for nx0, nx1, ny0, ny1, ncy in nbs:
        if nx1 <= x + 2 or nx0 >= x1 - 2 or ny1 < y0 - 8 or ny0 > y1 + 8:
            continue
        if ncy < src.cy and ny1 <= src.bottom - 4 and y0 < ny1:
            y0 = max(y0, min(y0_cap, ny1))
        elif ncy > src.cy and ny0 >= src.y + 4 and y1 > ny0:
            y1 = min(y1, max(y1_floor, ny0))
    y0 = max(0, min(height - 1, y0))
    return (x, y0, w, max(y0 + 1, min(height, y1)) - y0)


def _extract_ink_mask(crop_bgr: np.ndarray) -> tuple[np.ndarray, int]:
    if crop_bgr.size == 0 or crop_bgr.ndim != 3 or crop_bgr.shape[0] < 2 or crop_bgr.shape[1] < 2:
        return np.zeros((0, 0), np.bool_), 0
    step = max(1, crop_bgr.shape[1] // 32)
    bg = np.median(np.concatenate((crop_bgr[0, ::step], crop_bgr[-1, ::step]), axis=0), axis=0).astype(np.uint8)
    ink = cv2.absdiff(crop_bgr, np.broadcast_to(bg, crop_bgr.shape)).max(axis=2) > 26
    return ink, int(ink.sum())


def _box_still_present(cur_crop: np.ndarray, prev_crop: np.ndarray, prev_ink: np.ndarray, prev_ink_count: int, *, noise_tol: int = 12) -> bool:
    if cur_crop.shape != prev_crop.shape or prev_ink_count < 16 or int((ink_cols := prev_ink.any(axis=0)).sum()) < 8:
        return False
    ok = cv2.absdiff(cur_crop, prev_crop).max(axis=2) <= max(18, noise_tol + 6)
    if ok[prev_ink].mean() >= 0.55 and (ok.mean(axis=0)[ink_cols] >= 0.85).mean() >= 0.55:
        return True
    cur_ink, cur_cnt = _extract_ink_mask(cur_crop)
    if cur_cnt < 10:
        return False
    inter, union = prev_ink & cur_ink, prev_ink | cur_ink
    if int(inter.sum()) / max(1, int(union.sum())) < 0.50:
        return False
    return float(((inter.sum(axis=0)[ink_cols] / np.maximum(1, union.sum(axis=0)[ink_cols])) >= 0.70).mean()) >= 0.55


def spans_to_masks(lines: Sequence[OcrLine], spans: Sequence[TextSpan], width: int, height: int, *, unreadable_conf: float = 0.35, unreadable_min_chars: int = 8) -> Masks:
    flagged = {sp.line_index for sp in spans if 0 <= sp.line_index < len(lines)}
    unreadable = [i for i, ln in enumerate(lines) if len(ln.text) >= unreadable_min_chars and ln.confidence < unreadable_conf]
    flagged.update(unreadable)
    if not flagged:
        return Masks(())
    clean_nbs = sorted(((ln.region.y, ln.region.bottom, ln.region.x, ln.region.right, ln.region.cy) for i, ln in enumerate(lines) if i not in flagged), key=lambda t: t[0])
    nb_ys = [t[0] for t in clean_nbs]

    def _clamp(li: int, s: int, e: int) -> Box:
        b = span_to_box(lines[li], s, e, width, height)
        lo, hi = bisect_left(nb_ys, b[1] - 80), bisect_left(nb_ys, b[1] + b[3] + 10)
        return _clamp_box_against_neighbors(b, li, lines, flagged, height, clean_neighbors=[(x0, x1, y0, y1, cy) for y0, y1, x0, x1, cy in clean_nbs[lo:hi]])

    raw = [_clamp(sp.line_index, sp.start, sp.end) for sp in spans if 0 <= sp.line_index < len(lines)] + [_clamp(i, 0, len(lines[i].text)) for i in unreadable]
    return Masks(merge_nearby_boxes(raw)) if raw else Masks(())


class ScreenRedactor:
    def __init__(
        self, model_dir: str | Path, *, device: str = "cuda", classifier_dir: str | Path | None = None,
        require_classifier: bool = False, blocklist_path: str | Path | None = None, allowlist_path: str | Path | None = None,
        blocklist_required: bool = False, allowlist_required: bool = False,
        classifier_threshold: float | None = None, redact_home_paths: bool = False, retroactive_typing: bool = True,
        hover_lock: bool = True, lookahead_window_frames: int = 180, fixed_rec: bool = True,
    ):
        root = Path(model_dir)
        self.detector = Detector(root / DET_MODEL, device=device)
        self.recognizer = Recognizer(root / REC_MODEL, device=device, cache_mib=64, fixed=(fixed_rec and device == "cuda"))
        cls_root = Path(classifier_dir) if classifier_dir else (root / "ettin_2d")
        if (cls_root / "ettin_2d_fp16.onnx").is_file() or (cls_root / "ettin_2d.onnx").is_file():
            self.classifier: Ettin2DClassifier | None = Ettin2DClassifier(cls_root, device=device, threshold=classifier_threshold)
        elif require_classifier:
            raise FileNotFoundError(f"Ettin2D classifier required but not found under {cls_root}")
        else:
            self.classifier = None
        self.blocklist = load_blocklist(blocklist_path, required=blocklist_required)
        self.allowlist = load_allowlist(allowlist_path, required=allowlist_required)
        self.redact_home_paths, self.hover_lock = bool(redact_home_paths), bool(hover_lock)
        cls_thr = self.classifier.threshold if self.classifier is not None else 0.30
        self.ledger = SessionLedger(thr_lock=max(0.88, cls_thr + 0.25), thr_soft=cls_thr, lookahead_window_frames=max(30, int(lookahead_window_frames)), bridge_radius=2, enable_retro_prefix=retroactive_typing)
        self._frame_seq, self._hover_lock, self._hover_epoch = 0, Lock(), 0
        self._hover_refs: dict[Box, tuple[np.ndarray, np.ndarray, int]] = {}
        self.last_stats: dict[str, float | int] = {}
        self.last_ordered: list[OcrLine] = []
        self.last_spans: list[TextSpan] = []
        self._debug_history: OrderedDict[tuple[Box, ...], tuple[list[OcrLine], list[TextSpan], dict[str, float | int]]] = OrderedDict()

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
        self.last_stats, self.last_ordered, self.last_spans = {}, [], []
        self._debug_history.clear()

    def debug_snapshot(self, boxes: tuple[Box, ...]):
        return self._debug_history.get(boxes, (self.last_ordered, self.last_spans, self.last_stats))

    def _record_debug(self, boxes: tuple[Box, ...], ordered: list[OcrLine], spans: list[TextSpan], stats: dict[str, float | int]):
        self._debug_history[boxes] = (ordered, spans, stats)
        while len(self._debug_history) > 64:
            self._debug_history.popitem(last=False)

    @staticmethod
    def _check_readable(frame: np.ndarray, ordered: Sequence[OcrLine]) -> None:
        if sum(1 for ln in ordered if ln.region.w >= 48) >= 5 and not any(ln.text and ln.confidence > 0.5 for ln in ordered) and cv2.norm(frame, np.broadcast_to(frame[0, 0], frame.shape), cv2.NORM_INF) != 0:
            raise ValueError("No readable text on a nonuniform image")

    def warm(self):
        self.detector.prime()
        self.recognizer.prime()
        if self.classifier is not None:
            self.classifier.prime()
        img = np.full((420, 1200, 3), 235, np.uint8)
        for row, line in enumerate(("ID", "Email", "person@example.invalid", "Authorization: Bearer trial-12345678")):
            cv2.putText(img, line, (20, 60 + 94 * row), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (14, 22, 10), 2, cv2.LINE_AA)
        boxes, ink = self(img).boxes, img[:, :, 0] < 180
        for label, sy0, sy1, sx0, sx1 in (("email", 194, 290, 0, 1200), ("secret", 290, 420, 620, 1200)):
            sub = ink[sy0:sy1, sx0:sx1].copy()
            for x, y, w, h in boxes:
                ay0, ay1, ax0, ax1 = max(sy0, y) - sy0, min(sy1, y + h) - sy0, max(sx0, x) - sx0, min(sx1, x + w) - sx0
                if ay1 > ay0 and ax1 > ax0:
                    sub[ay0:ay1, ax0:ax1] = False
            if sub.any():
                raise RuntimeError(f"Warm-up failed synthetic {label} redaction check")
        full = np.full((1440, 2560, 3), 24, np.uint8)
        for i in range(6):
            cv2.putText(full, f"WARMUP_L_{i} PORT=8080 user{i}@example.invalid", (80, 120 + i * 60), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 235, 235), 2, cv2.LINE_AA)
            cv2.putText(full, f"WARMUP_R_{i} APP_ENV=staging host=127.0.0.1", (1400, 120 + i * 60), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 235, 235), 2, cv2.LINE_AA)
        self.resolve_frame(self.analyze_frame(full))
        self.reset()

    def scan_lines(self, frame: np.ndarray) -> tuple[list[OcrLine], list[TextSpan]]:
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Input must be 8-bit BGR")
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        regions = self.detector(frame)
        t1 = time.perf_counter()
        lines = self.recognizer(frame, regions, dirty_rects=self.detector.last_dirty_rects)
        t2 = time.perf_counter()
        if len(lines) != len(regions):
            raise ValueError("Incomplete OCR recognition")
        ordered = order_lines(lines, w, h)
        spans = scan_screen_floor(ordered, blocklist=self.blocklist, redact_home_paths=self.redact_home_paths)
        p_run = p_hit = 0
        if self.classifier is not None and ordered:
            spans.extend(self.classifier(ordered, w, h))
            p_run, p_hit = self.classifier.last_panes_run, self.classifier.last_panes_cached
        spans = propagate_flagged_spans(ordered, _apply_allowlist(ordered, spans, self.allowlist))
        t3 = time.perf_counter()
        self.last_ordered, self.last_spans = ordered, spans
        self.last_stats = {"dirty_tiles": self.detector.last_dirty_tiles, "regions": len(regions), "lines": len(ordered), "spans": len(spans), "panes_run": p_run, "panes_cached": p_hit, "det_ms": round((t1 - t0) * 1e3, 1), "rec_ms": round((t2 - t1) * 1e3, 1), "cls_ms": round((t3 - t2) * 1e3, 1)}
        return ordered, spans

    def __call__(self, frame: np.ndarray) -> Masks:
        h, w = frame.shape[:2]
        ordered, spans = self.scan_lines(frame)
        self._check_readable(frame, ordered)
        final = spans_to_masks(ordered, spans, w, h)
        self._record_debug(final.boxes, ordered, spans, dict(self.last_stats))
        return final

    def analyze_frame(self, frame: np.ndarray) -> FrameAnalysis:
        h, w = frame.shape[:2]
        ordered, spans = self.scan_lines(frame)
        self._check_readable(frame, ordered)
        self._frame_seq += 1
        hover_locked: list[Box] = []
        with self._hover_lock:
            cur_epoch = self._hover_epoch
            if self.hover_lock and self._hover_refs:
                self._hover_refs = {
                    pb: ref for pb, ref in self._hover_refs.items()
                    if 0 <= pb[0] < pb[0] + pb[2] <= w and 0 <= pb[1] < pb[1] + pb[3] <= h
                    and _box_still_present(frame[pb[1] : pb[1] + pb[3], pb[0] : pb[0] + pb[2]], ref[0], ref[1], ref[2], noise_tol=self.detector.noise_tol)
                }
                hover_locked = list(self._hover_refs)
            existing = set(self._hover_refs)

        probe = FrameAnalysis(self._frame_seq, w, h, tuple(ordered), tuple(spans), self.detector.last_dirty_tiles, dict(self.last_stats), tuple(hover_locked), (), cur_epoch)
        self.ledger.record(probe)
        ver = self.ledger.version
        if not (self.hover_lock and (spans or self.ledger.confirmed_count > 0)):
            return probe
        pre_spans = self.ledger.resolve(probe)
        pre_masks = spans_to_masks(ordered, pre_spans, w, h)
        hints = tuple((cb, frame[cb[1] : cb[1] + cb[3], cb[0] : cb[0] + cb[2]].copy()) for cb in pre_masks.boxes[:48] if cb not in existing and 0 <= cb[0] < cb[0] + cb[2] <= w and 0 <= cb[1] < cb[1] + cb[3] <= h)
        return FrameAnalysis(probe.frame_seq, w, h, probe.ordered, probe.spans, probe.dirty_tiles, probe.stats, probe.hover_locked_boxes, hints, cur_epoch, ver, tuple(pre_spans), pre_masks)

    def resolve_frame(self, analysis: FrameAnalysis) -> Masks:
        masks, resolved = resolve_analysis_to_boxes(self.ledger, analysis, spans_to_masks)
        if self.hover_lock and analysis.crop_hints and masks.boxes:
            hmap = dict(analysis.crop_hints)
            with self._hover_lock:
                if analysis.hover_epoch == self._hover_epoch:
                    for b in masks.boxes:
                        if b in self._hover_refs or len(self._hover_refs) >= 64:
                            continue
                        crop = hmap.get(b)
                        if crop is None:
                            for hb, hc in analysis.crop_hints:
                                if abs(hb[0] - b[0]) <= 4 and abs(hb[1] - b[1]) <= 4 and abs(hb[2] - b[2]) <= 8 and abs(hb[3] - b[3]) <= 4:
                                    b, crop = hb, hc
                                    break
                        if crop is not None and b not in self._hover_refs:
                            ink, cnt = _extract_ink_mask(crop)
                            if cnt >= 16:
                                self._hover_refs[b] = (crop, ink, cnt)
        self._record_debug(masks.boxes, list(analysis.ordered), resolved, {**analysis.stats, "ledger": self.ledger.confirmed_count})
        return masks
