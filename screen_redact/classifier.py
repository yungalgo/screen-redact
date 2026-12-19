"""Stage 3: Ettin-32M + 2D BBox ONNX Runtime PII span classifier."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .encoding import (
    DEFAULT_BUCKETS,
    SpecialIds,
    build_padded_windows,
    encode_screen_lines,
    probs_to_spans,
    resolve_special_ids,
)
from .ordering import split_spatial_panes
from .types import OcrLine, TextSpan

_METRIC_LITERAL_RE = re.compile(
    r"^\d+(?:\.\d+)?\s*(?:ms|s|fps|hz|ghz|mhz|gb|mb|kb|tb|px|%|x\d+)$",
    re.IGNORECASE,
)
_DIFFSTAT_BAR_RE = re.compile(r"^[|\s\d]*[+\-]{3,}[|\s\d+\-]*$")


def _is_non_pii_ui_artifact(raw: str, full_line: str) -> bool:
    """Reject tiny standalone UI cursor/icon blobs, pure telemetry units, and git diffstat bars.

    Applied ONLY to neural Ettin2D hits (never to deterministic floor/blocklist/retro_prefix).
    """
    clean = raw.strip()
    if not clean:
        return True
    # Standalone 1-2 char OCR blobs (mouse pointer arrows, bullets, checkboxes, corner glyphs).
    # Typed 1-2 char secret prefixes are still caught retroactively by SessionLedger.retro_prefix!
    if len(clean) <= 2 and len(full_line.strip()) <= 2:
        return True
    if _METRIC_LITERAL_RE.fullmatch(clean):
        return True
    return bool(_DIFFSTAT_BAR_RE.fullmatch(clean))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x.astype(np.float32), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class Ettin2DClassifier:
    """Runs exported `ettin_2d.onnx` (+ `tokenizer.json` + `meta.json`) on ordered OcrLines."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "cuda",
        threshold: float | None = None,
    ):
        root = Path(model_dir)
        onnx_path = root / "ettin_2d.onnx"
        if not onnx_path.is_file():
            onnx_path = root / "ettin_2d_fp16.onnx"
        if not onnx_path.is_file():
            raise FileNotFoundError(f"No ettin_2d ONNX model found in {root}")

        tok_path = root / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json in {root}")

        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        meta_path = root / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

        self.threshold = float(
            threshold if threshold is not None else meta.get("threshold", 0.35)
        )
        self.threshold_keep = float(
            max(0.30, self.threshold * 0.85, min(self.threshold, meta.get("threshold_keep", 0.30)))
        )
        self.buckets = tuple(int(b) for b in meta.get("buckets", DEFAULT_BUCKETS))
        self._pane_cache: OrderedDict[tuple, list[tuple[int, int, int, float]]] = OrderedDict()
        self._active_line_keys: set[tuple[int, int, str]] = set()
        self.last_panes_run = 0
        self.last_panes_cached = 0
        if all(k in meta for k in ("cls_id", "sep_id", "pad_id", "newline_id")):
            self.special_ids = SpecialIds(
                cls_id=int(meta["cls_id"]),
                sep_id=int(meta["sep_id"]),
                pad_id=int(meta["pad_id"]),
                newline_id=int(meta["newline_id"]),
            )
        else:
            self.special_ids = resolve_special_ids(self.tokenizer)

        self.device = device
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1 if device == "cuda" else 4
        opts.inter_op_num_threads = 1

        if device == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDA is required for live Ettin2DClassifier")
            providers = ["CUDAExecutionProvider"]
        elif device == "cpu":
            providers = ["CPUExecutionProvider"]
        else:
            raise ValueError(f"Unsupported device: {device}")

        self.session = ort.InferenceSession(str(onnx_path), opts, providers=providers)
        if device == "cuda":
            self.session.disable_fallback()
            if self.session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("GPU session unavailable for Ettin2DClassifier")

        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_name = self.session.get_outputs()[0].name

    def reset(self):
        self._pane_cache.clear()
        self._active_line_keys.clear()
        self.last_panes_run = 0
        self.last_panes_cached = 0

    def prime(self):
        """Warm all bucketed sequence lengths before capture starts."""
        for length in self.buckets:
            ids = np.full((1, length), self.special_ids.pad_id, dtype=np.int64)
            ids[0, 0] = self.special_ids.cls_id
            ids[0, 1] = self.special_ids.sep_id
            mask = np.zeros((1, length), dtype=np.int64)
            mask[0, :2] = 1
            boxes = np.zeros((1, length, 6), dtype=np.int64)
            self.session.run(
                [self.output_name],
                {
                    "input_ids": ids,
                    "attention_mask": mask,
                    "bboxes": boxes,
                },
            )

    def predict_probs(
        self,
        lines: Sequence[OcrLine],
        screen_w: int,
        screen_h: int,
    ):
        encoded = encode_screen_lines(
            lines, screen_w, screen_h, self.tokenizer, self.special_ids
        )
        n = len(encoded.input_ids)
        if n == 0:
            return encoded, np.zeros((0,), dtype=np.float32)

        windows = build_padded_windows(
            encoded, self.special_ids, buckets=self.buckets
        )
        max_probs = np.zeros((n,), dtype=np.float32)

        for win in windows:
            (logits,) = self.session.run(
                [self.output_name],
                {
                    "input_ids": win.input_ids,
                    "attention_mask": win.attention_mask,
                    "bboxes": win.bboxes,
                },
            )
            # Support either binary logit (1, L) / (1, L, 1) or 2-class logits (1, L, 2).
            arr = np.asarray(logits)
            if not np.isfinite(arr).all():
                raise RuntimeError("Non-finite Ettin2D classifier logits")
            if arr.ndim == 3 and arr.shape[-1] == 2:
                diff = np.clip(arr[0, :, 1].astype(np.float32) - arr[0, :, 0].astype(np.float32), -40.0, 40.0)
                win_probs = 1.0 / (1.0 + np.exp(-diff))
            elif arr.ndim == 3 and arr.shape[-1] == 1:
                win_probs = _sigmoid(arr[0, :, 0])
            elif arr.ndim == 2:
                win_probs = _sigmoid(arr[0])
            else:
                raise RuntimeError(f"Unexpected classifier output shape: {arr.shape}")

            valid = win.source_positions >= 0
            src = win.source_positions[valid]
            max_probs[src] = np.maximum(max_probs[src], win_probs[valid])

        return encoded, max_probs

    def classify_panes(
        self,
        lines: Sequence[OcrLine],
        screen_w: int,
        screen_h: int,
    ) -> list[TextSpan]:
        """Classify XY-cut ordered lines per spatial pane with pane caching & Schmitt hysteresis."""
        if not lines:
            self._active_line_keys.clear()
            self.last_panes_run = 0
            self.last_panes_cached = 0
            return []

        panes = split_spatial_panes(lines, screen_w, screen_h)
        all_spans: list[TextSpan] = []
        next_active: set[tuple[int, int, str]] = set()
        panes_run = 0
        panes_cached = 0

        for idx_group in panes:
            sub_lines = [lines[i] for i in idx_group]
            pane_sig = tuple(
                (ln.region.x >> 4, ln.region.y >> 4, ln.text) for ln in sub_lines
            )
            cached = self._pane_cache.get(pane_sig)
            if cached is not None:
                self._pane_cache.move_to_end(pane_sig)
                panes_cached += 1
                raw_local = cached
            else:
                panes_run += 1
                encoded, probs = self.predict_probs(sub_lines, screen_w, screen_h)
                if len(probs) == 0:
                    raw_local = []
                else:
                    cand = probs_to_spans(
                        sub_lines,
                        encoded,
                        probs,
                        threshold=min(self.threshold, self.threshold_keep),
                        expand_subwords=True,
                        source="ettin2d",
                    )
                    raw_local = [(sp.line_index, sp.start, sp.end, sp.score) for sp in cand]
                self._pane_cache[pane_sig] = raw_local
                while len(self._pane_cache) > 64:
                    self._pane_cache.popitem(last=False)

            for local_li, s, e, score in raw_local:
                global_li = idx_group[local_li]
                ln = lines[global_li]
                raw_text = ln.text[s:e]
                if _is_non_pii_ui_artifact(raw_text, ln.text):
                    continue
                lkey = (ln.region.x >> 5, ln.region.y >> 5, ln.text)
                was_active = lkey in self._active_line_keys
                if score >= self.threshold or (was_active and score >= self.threshold_keep):
                    all_spans.append(TextSpan(global_li, s, e, "ettin2d", score))
                    next_active.add(lkey)

        self._active_line_keys = next_active
        self.last_panes_run = panes_run
        self.last_panes_cached = panes_cached
        return all_spans

    def __call__(
        self,
        lines: Sequence[OcrLine],
        screen_w: int,
        screen_h: int,
    ) -> list[TextSpan]:
        return self.classify_panes(lines, screen_w, screen_h)
