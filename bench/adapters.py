"""Pluggable open-source redactor adapters for VibeStreamBench.

All OCR-backed adapters share the exact same PaddleOCR v5 detector/recognizer,
static-frame dedup (frames_within_tol), spatial pane splitter, pane-level text
cache, and mask painter so latency and accuracy comparisons are strictly
apples-to-apples on the exact same 2560x1440 frames.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path

import numpy as np

from screen_redact.classifier import Ettin2DClassifier
from screen_redact.det import DET_MODEL, Detector
from screen_redact.floor import scan_screen_floor
from screen_redact.gate import Masks, paint_array
from screen_redact.live import frames_within_tol
from screen_redact.ordering import order_lines, split_spatial_panes
from screen_redact.pipeline import ScreenRedactor, spans_to_masks
from screen_redact.rec import REC_MODEL, Recognizer
from screen_redact.types import OcrLine, TextSpan

from .schema import Box, RedactorAdapter

_FILL_BGR = (34, 30, 26)
_BORDER_BGR = (80, 72, 64)


class ScreenRedactAdapter(RedactorAdapter):
    """Full screen-redact pipeline: PP-OCRv5 + screen-redact-32m + floor + ledger + hover lock."""

    name = "screen-redact"

    def __init__(self, model_dir: str | Path, *, device: str = "cuda"):
        self.scanner = ScreenRedactor(model_dir, device=device, require_classifier=True)
        self._prev_frame: np.ndarray | None = None
        self._prev_masks: Masks = Masks(())

    def warm(self) -> None:
        self.scanner.warm()

    def reset(self) -> None:
        self.scanner.reset()
        self._prev_frame = None
        self._prev_masks = Masks(())

    def redact_frame(self, frame_bgr: np.ndarray) -> list[Box]:
        h, w = frame_bgr.shape[:2]
        if self._prev_frame is not None and frames_within_tol(frame_bgr, self._prev_frame, 12):
            _ = paint_array(frame_bgr, (h, w, 3), self._prev_masks, fill=_FILL_BGR, border=_BORDER_BGR)
            return list(self._prev_masks.boxes)
        analysis = self.scanner.analyze_frame(frame_bgr)
        masks = self.scanner.resolve_frame(analysis)
        _ = paint_array(frame_bgr, (h, w, 3), masks, fill=_FILL_BGR, border=_BORDER_BGR)
        self._prev_frame = frame_bgr
        self._prev_masks = masks
        return list(masks.boxes)


class _SharedOcrAdapter(RedactorAdapter):
    """Base adapter using the exact same PP-OCRv5 front-end, dedup, and pane cache as screen-redact."""

    def __init__(self, model_dir: str | Path, *, device: str = "cuda"):
        root = Path(model_dir)
        self.device = device
        self.detector = Detector(root / DET_MODEL, device=device)
        self.recognizer = Recognizer(root / REC_MODEL, device=device, cache_mib=64, fixed=(device == "cuda"))
        self._prev_frame: np.ndarray | None = None
        self._prev_masks: Masks = Masks(())
        self._pane_cache: OrderedDict[bytes, list[tuple[int, int, int, float]]] = OrderedDict()

    def warm(self) -> None:
        self.detector.prime()
        self.recognizer.prime()

    def reset(self) -> None:
        self.detector.reset()
        self.recognizer.reset()
        self._prev_frame = None
        self._prev_masks = Masks(())
        self._pane_cache.clear()

    def _classify_pane(self, pane_lines: list[OcrLine]) -> list[tuple[int, int, int, float]]:
        """Return list of (local_line_idx, char_start, char_end, score) for one pane."""
        raise NotImplementedError

    def _scan_ordered(self, ordered: list[OcrLine], w: int, h: int) -> list[TextSpan]:
        if not ordered:
            return []
        panes = split_spatial_panes(ordered, w, h)
        spans: list[TextSpan] = []
        for pane_indices in panes:
            pane_lines = [ordered[i] for i in pane_indices]
            sig = hashlib.blake2b("\n".join(ln.text for ln in pane_lines).encode("utf-8"), digest_size=12).digest()
            cached = self._pane_cache.get(sig)
            if cached is not None:
                self._pane_cache.move_to_end(sig)
                hits = cached
            else:
                hits = self._classify_pane(pane_lines)
                self._pane_cache[sig] = hits
                if len(self._pane_cache) > 128:
                    self._pane_cache.popitem(last=False)
            for local_idx, s, e, score in hits:
                if 0 <= local_idx < len(pane_indices):
                    spans.append(TextSpan(pane_indices[local_idx], s, e, self.name, score))
        return spans

    def redact_frame(self, frame_bgr: np.ndarray) -> list[Box]:
        h, w = frame_bgr.shape[:2]
        if self._prev_frame is not None and frames_within_tol(frame_bgr, self._prev_frame, 12):
            _ = paint_array(frame_bgr, (h, w, 3), self._prev_masks, fill=_FILL_BGR, border=_BORDER_BGR)
            return list(self._prev_masks.boxes)
        regions = self.detector(frame_bgr)
        lines = self.recognizer(frame_bgr, regions, dirty_rects=self.detector.last_dirty_rects)
        ordered = order_lines(lines, w, h)
        spans = self._scan_ordered(ordered, w, h)
        masks = spans_to_masks(ordered, spans, w, h)
        _ = paint_array(frame_bgr, (h, w, 3), masks, fill=_FILL_BGR, border=_BORDER_BGR)
        self._prev_frame = frame_bgr
        self._prev_masks = masks
        return list(masks.boxes)


class ScreenRedactModelOnlyAdapter(_SharedOcrAdapter):
    """Ablation / apples-to-apples baseline: PP-OCRv5 + screen-redact-32m only (no floor, no ledger)."""

    name = "screen-redact-32m-only"

    def __init__(self, model_dir: str | Path, *, device: str = "cuda"):
        super().__init__(model_dir, device=device)
        self.classifier = Ettin2DClassifier(Path(model_dir) / "ettin_2d", device=device)

    def warm(self) -> None:
        super().warm()
        self.classifier.prime()

    def reset(self) -> None:
        super().reset()
        self.classifier.reset()

    def _scan_ordered(self, ordered: list[OcrLine], w: int, h: int) -> list[TextSpan]:
        return self.classifier(ordered, w, h) if ordered else []


class RegexFloorAdapter(_SharedOcrAdapter):
    """Ablation baseline: PP-OCRv5 + deterministic regex/Luhn floor only (no ML model)."""

    name = "regex-floor"

    def _scan_ordered(self, ordered: list[OcrLine], w: int, h: int) -> list[TextSpan]:
        return scan_screen_floor(ordered)


def _join_lines_with_offsets(pane_lines: list[OcrLine]) -> tuple[str, list[tuple[int, int, int]]]:
    parts: list[str] = []
    spans: list[tuple[int, int, int]] = []  # (global_start, global_end, local_line_idx)
    pos = 0
    for idx, ln in enumerate(pane_lines):
        if idx > 0:
            parts.append("\n")
            pos += 1
        start = pos
        parts.append(ln.text)
        pos += len(ln.text)
        spans.append((start, pos, idx))
    return "".join(parts), spans


def _map_global_span(
    start: int, end: int, score: float, line_offsets: list[tuple[int, int, int]]
) -> list[tuple[int, int, int, float]]:
    out: list[tuple[int, int, int, float]] = []
    for ls, le, li in line_offsets:
        if le <= start or ls >= end:
            continue
        cs = max(0, start - ls)
        ce = min(le - ls, end - ls)
        if ce > cs:
            out.append((li, cs, ce, score))
    return out


class PresidioAdapter(_SharedOcrAdapter):
    """Open-source baseline: PP-OCRv5 + Microsoft Presidio (policy-matched entities)."""

    name = "presidio"
    # Policy-matched built-in entities (excludes PERSON and DATE_TIME so Presidio
    # is not unfairly penalized on git authors or timestamps).
    ENTITIES: tuple[str, ...] = (
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "CREDIT_CARD",
        "IP_ADDRESS",
        "US_SSN",
        "IBAN_CODE",
        "LOCATION",
        "CRYPTO",
    )

    def __init__(self, model_dir: str | Path, *, device: str = "cuda", score_threshold: float = 0.4, spacy_model: str = "en_core_web_sm"):
        super().__init__(model_dir, device=device)
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        provider = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": spacy_model}],
            }
        )
        self.engine = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
        self.score_threshold = score_threshold

    def warm(self) -> None:
        super().warm()
        self.engine.analyze(text="warmup ops@example.com +1 415 555 0199", entities=list(self.ENTITIES), language="en")

    def _classify_pane(self, pane_lines: list[OcrLine]) -> list[tuple[int, int, int, float]]:
        text, offsets = _join_lines_with_offsets(pane_lines)
        if not text.strip():
            return []
        results = self.engine.analyze(text=text, entities=list(self.ENTITIES), language="en", score_threshold=self.score_threshold)
        out: list[tuple[int, int, int, float]] = []
        for r in results:
            out.extend(_map_global_span(r.start, r.end, float(r.score), offsets))
        return out


class GlinerPiiAdapter(_SharedOcrAdapter):
    """Open-source neural baseline: PP-OCRv5 + GLiNER-PII (GPU accelerated when device=cuda)."""

    name = "gliner-pii"
    LABELS: tuple[str, ...] = (
        "email",
        "phone number",
        "street address",
        "ip address",
        "credit card number",
        "password",
        "api key",
        "secret token",
        "access token",
    )

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "cuda",
        model_id: str = "urchade/gliner_multi_pii-v1",
        threshold: float = 0.45,
        chunk_chars: int = 900,
    ):
        super().__init__(model_dir, device=device)
        import torch
        from gliner import GLiNER

        self._torch = torch
        self.model = GLiNER.from_pretrained(model_id)
        if device == "cuda" and torch.cuda.is_available():
            self.model = self.model.to("cuda")
        self.model.eval()
        self.threshold = threshold
        self.chunk_chars = chunk_chars

    def warm(self) -> None:
        super().warm()
        use_fp16 = self.device == "cuda" and self._torch.cuda.is_available()
        with self._torch.inference_mode(), self._torch.autocast("cuda", dtype=self._torch.float16, enabled=use_fp16):
            self.model.predict_entities("API_KEY=sk-test-123456 email=ops@example.com", list(self.LABELS), threshold=self.threshold)

    def _classify_pane(self, pane_lines: list[OcrLine]) -> list[tuple[int, int, int, float]]:
        # Group lines into <= chunk_chars blocks so DeBERTa's 384-token window never truncates
        chunks: list[list[tuple[int, OcrLine]]] = []
        cur: list[tuple[int, OcrLine]] = []
        cur_len = 0
        for idx, ln in enumerate(pane_lines):
            add = len(ln.text) + 1
            if cur and cur_len + add > self.chunk_chars:
                chunks.append(cur)
                cur = []
                cur_len = 0
            cur.append((idx, ln))
            cur_len += add
        if cur:
            chunks.append(cur)

        out: list[tuple[int, int, int, float]] = []
        use_fp16 = self.device == "cuda" and self._torch.cuda.is_available()
        with self._torch.inference_mode(), self._torch.autocast("cuda", dtype=self._torch.float16, enabled=use_fp16):
            for chunk in chunks:
                local_lines = [ln for _, ln in chunk]
                orig_idxs = [idx for idx, _ in chunk]
                text, offsets = _join_lines_with_offsets(local_lines)
                if not text.strip():
                    continue
                ents = self.model.predict_entities(text, list(self.LABELS), threshold=self.threshold)
                for ent in ents:
                    for sub_li, cs, ce, sc in _map_global_span(int(ent["start"]), int(ent["end"]), float(ent["score"]), offsets):
                        out.append((orig_idxs[sub_li], cs, ce, sc))
        return out


class Gliner2Adapter(_SharedOcrAdapter):
    """Open-source neural baseline: PP-OCRv5 + GLiNER2 (fastino/gliner2-base-v1, GPU FP16)."""

    name = "gliner2"
    LABELS: tuple[str, ...] = GlinerPiiAdapter.LABELS

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "cuda",
        model_id: str = "fastino/gliner2-base-v1",
        threshold: float = 0.45,
        chunk_chars: int = 900,
    ):
        super().__init__(model_dir, device=device)
        import torch
        from gliner2 import AutoExtractor

        self._torch = torch
        loc = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.model = AutoExtractor.from_pretrained(model_id, map_location=loc)
        self.model.eval()
        self.threshold = threshold
        self.chunk_chars = chunk_chars

    def warm(self) -> None:
        super().warm()
        use_fp16 = self.device == "cuda" and self._torch.cuda.is_available()
        with self._torch.inference_mode(), self._torch.autocast("cuda", dtype=self._torch.float16, enabled=use_fp16):
            self.model.extract_entities(
                "API_KEY=sk-test-123456 email=ops@example.com",
                list(self.LABELS),
                threshold=self.threshold,
                include_spans=True,
                include_confidence=True,
            )

    def _classify_pane(self, pane_lines: list[OcrLine]) -> list[tuple[int, int, int, float]]:
        chunks: list[list[tuple[int, OcrLine]]] = []
        cur: list[tuple[int, OcrLine]] = []
        cur_len = 0
        for idx, ln in enumerate(pane_lines):
            add = len(ln.text) + 1
            if cur and cur_len + add > self.chunk_chars:
                chunks.append(cur)
                cur = []
                cur_len = 0
            cur.append((idx, ln))
            cur_len += add
        if cur:
            chunks.append(cur)

        out: list[tuple[int, int, int, float]] = []
        use_fp16 = self.device == "cuda" and self._torch.cuda.is_available()
        with self._torch.inference_mode(), self._torch.autocast("cuda", dtype=self._torch.float16, enabled=use_fp16):
            for chunk in chunks:
                local_lines = [ln for _, ln in chunk]
                orig_idxs = [idx for idx, _ in chunk]
                text, offsets = _join_lines_with_offsets(local_lines)
                if not text.strip():
                    continue
                res = self.model.extract_entities(
                    text,
                    list(self.LABELS),
                    threshold=self.threshold,
                    include_spans=True,
                    include_confidence=True,
                )
                ent_map = res.get("entities", {}) if isinstance(res, dict) else {}
                for items in ent_map.values():
                    for ent in items:
                        if not isinstance(ent, dict) or "start" not in ent or "end" not in ent:
                            continue
                        sc = float(ent.get("confidence", 1.0))
                        for sub_li, cs, ce, score in _map_global_span(int(ent["start"]), int(ent["end"]), sc, offsets):
                            out.append((orig_idxs[sub_li], cs, ce, score))
        return out


def create_adapter(
    name: str,
    model_dir: str | Path,
    *,
    device: str = "cuda",
    gliner_model: str = "urchade/gliner_multi_pii-v1",
    gliner2_model: str = "fastino/gliner2-base-v1",
) -> RedactorAdapter:
    if name == "screen-redact":
        return ScreenRedactAdapter(model_dir, device=device)
    if name == "screen-redact-32m-only":
        return ScreenRedactModelOnlyAdapter(model_dir, device=device)
    if name == "regex-floor":
        return RegexFloorAdapter(model_dir, device=device)
    if name == "presidio":
        return PresidioAdapter(model_dir, device=device)
    if name == "gliner-pii":
        return GlinerPiiAdapter(model_dir, device=device, model_id=gliner_model)
    if name == "gliner2":
        return Gliner2Adapter(model_dir, device=device, model_id=gliner2_model)
    raise ValueError(
        f"Unknown adapter {name!r}. Choose from: screen-redact, screen-redact-32m-only, regex-floor, presidio, gliner-pii, gliner2"
    )
