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
    r"^\d+(?:\.\d+)?\s*(?:ms|s|fp[s59]|hz|ghz|mhz|gb|mb|kb|tb|px|%|x\d+)$",
    re.IGNORECASE,
)
_PERCENT_CLUSTER_RE = re.compile(r"^(?:\d{1,3}%[\sA-Za-z0-9]{0,3}){2,}$")
_DIFFSTAT_BAR_RE = re.compile(r"^[|\s\d]*[+\-]{3,}[|\s\d+\-]*$")
_TIME_CLOCK_RE = re.compile(
    r"\d{1,2}(?:[:.]\d{2}|\d{2})[\s.]*[AP]M\b", re.IGNORECASE
)
_MENU_DATE_RE = re.compile(
    r"^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+[A-Z][a-z]{2}\s+\d{1,2}\b",
    re.IGNORECASE,
)
_MONTH_DATE_RE = re.compile(
    r"^(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]{0,7}\s+\d{1,2},?\s+20\d{2}$",
    re.IGNORECASE,
)
_MACCY_HINT_RE = re.compile(r"to\s*\(?un\)?pin|to\s+delete", re.IGNORECASE)
_MACCY_HEADER_RE = re.compile(
    r"^(?:maccy(?:\s*q)?|type\s+to\s+search\.{0,3})$", re.IGNORECASE
)
_SHORT_NUM_PAIR_RE = re.compile(r"^(?:\d{1,2}|[A-Za-z])\s+\d{1,2}$")
_UI_COUNTER_ROW_RE = re.compile(
    r"^(?:[|Il1!♡♥★☆•·]{1,4}\s+)?\d{1,4}(?:\.\d+)?[KkMm]?\s*[|♡♥•·/]\s*(?:[|Il1!♡♥★☆•·]{1,3}\s+)?\d{1,4}(?:\.\d+)?[KkMm]?$"
)
_DEV_PORT_RE = re.compile(r"^port\s+\d{2,5}$", re.IGNORECASE)
_SHELL_PROMPT_RE = re.compile(
    r"^[a-z0-9._-]+@[a-z0-9_-]+(?:\s*[~/][^\s$]*)?$", re.IGNORECASE
)
_PUBLIC_CODE_URL_RE = re.compile(
    r"^(?:https?://)?(?:github\.com|gitlab\.com|huggingface\.co|pypi\.org|npmjs\.com)/[^\s@]+$",
    re.IGNORECASE,
)
_SAFE_INT_ENV_RE = re.compile(
    r"^(?!.*(?:PIN|CVV|CVC|OTP|CODE|PASS|AUTH|SECRET|TOKEN|KEY))[A-Z][A-Z0-9_]{2,}=\d{1,4}$"
)
_PASCAL_IDENT_RE = re.compile(r"^(?:[a-z]{2,})?(?:[A-Z][a-z]{1,}){3,}$")
_SECRET_CONTEXT_RE = re.compile(
    r"\b(?:pass(?:word|wd|phrase)?|secret|token|api[_-]?key|auth|cred(?:ential)?s?|private[_-]?key)\b",
    re.IGNORECASE,
)
_CODE_TYPE_KEYWORDS = frozenset(
    {
        "string",
        "number",
        "boolean",
        "void",
        "any",
        "null",
        "undefined",
        "unknown",
        "never",
        "object",
        "bigint",
        "symbol",
        "true",
        "false",
        "const",
        "return",
        "export",
        "import",
        "interface",
        "function",
        "async",
        "await",
        "readonly",
    }
)
_SYSTEM_SIDEBAR_LABELS = frozenset(
    {
        "airdrop",
        "recents",
        "shared",
        "applications",
        "documents",
        "desktop",
        "downloads",
        "icloud",
        "trash",
        "locations",
        "favorites",
        "tags",
    }
)
_CURSOR_STRIP = "|│▌█▏▎▍▋▊▉"


def _is_menu_bar_status_noise(ln: OcrLine) -> bool:
    """Return True for live OS menu-bar status widgets/icons at y <= 40 (CPU%, clock, icon glyphs)."""
    if ln.region.bottom > 40:
        return False
    txt = ln.text.strip()
    if not txt:
        return True
    if (
        _METRIC_LITERAL_RE.fullmatch(txt)
        or _PERCENT_CLUSTER_RE.fullmatch(txt)
        or txt.count("%") >= 2
        or _TIME_CLOCK_RE.search(txt)
        or _MENU_DATE_RE.search(txt)
        or _SHORT_NUM_PAIR_RE.fullmatch(txt)
    ):
        return True
    # Clusters of 1-2 char OS menu-bar status icons/badges (e.g. "N 07 M >", "N 9 7 M", "81% 60% 5%")
    toks = txt.split()
    return bool(
        toks
        and all(
            len(t) <= 2 or _METRIC_LITERAL_RE.fullmatch(t)
            for t in toks
        )
    )


def _is_non_pii_ui_artifact(raw: str, full_line: str, line_conf: float = 1.0) -> bool:
    """Reject tiny UI cursor/icon blobs, code type literals, clock times, and clipped border OCR noise.

    Applied ONLY to neural Ettin2D hits (never to deterministic floor/blocklist/retro_prefix).
    """
    clean = raw.strip()
    if not clean:
        return True
    # Standalone 1-2 char OCR blobs (mouse pointer arrows, bullets, checkboxes, corner glyphs).
    if len(clean) <= 2 and len(full_line.strip()) <= 2:
        return True
    if _METRIC_LITERAL_RE.fullmatch(clean) or _PERCENT_CLUSTER_RE.fullmatch(clean):
        return True
    if _DIFFSTAT_BAR_RE.fullmatch(clean):
        return True
    # Bare programming/TypeScript primitive type keywords (e.g., `title: string;`, `frameRate: number;`)
    bare = clean.rstrip(";,):]}>").lstrip("([{<").lower()
    if bare in _CODE_TYPE_KEYWORDS:
        return True
    # All-zero form placeholders (e.g., empty credit card input "0000 0000 0000 0000" / "0O00 ...")
    if len(clean) >= 4 and set(clean.upper()) <= {"0", "O", " ", "-"}:
        return True
    # Public open-source repo URLs without embedded credentials (`user:pass@`)
    if _PUBLIC_CODE_URL_RE.fullmatch(clean) and "@" not in full_line:
        return True
    # Safe non-secret integer config assignments (e.g., MAX_WORKERS=4, PORT=8080, CACHE_TTL=300)
    if _SAFE_INT_ENV_RE.fullmatch(full_line.strip()):
        return True
    # Pure-alphabetic >=3-hump PascalCase/camelCase code identifiers (e.g. ScreenRedactGpuBoostOn,
    # GetConsoleScreenBufferInfo) when not on a secret/password context line.
    if (
        clean.isalpha()
        and _PASCAL_IDENT_RE.fullmatch(clean)
        and not _SECRET_CONTEXT_RE.search(full_line)
    ):
        return True
    # Clock/timestamp readouts, Maccy hotkey hints, dev port numbers, and tiny status/menu badges
    if (
        _TIME_CLOCK_RE.search(clean)
        or _MONTH_DATE_RE.fullmatch(clean)
        or _MACCY_HINT_RE.search(full_line)
        or _MACCY_HEADER_RE.fullmatch(clean)
        or _SHELL_PROMPT_RE.fullmatch(clean)
        or _UI_COUNTER_ROW_RE.fullmatch(full_line.strip())
        or (_SHORT_NUM_PAIR_RE.fullmatch(clean) and len(full_line.strip()) <= 6)
        or _DEV_PORT_RE.fullmatch(clean)
    ):
        return True
    # OS file-manager sidebar system labels (e.g. Finder "@AirDrop" when icon reads as '@')
    if clean.lstrip("@•·●○ ").lower() in _SYSTEM_SIDEBAR_LABELS and len(full_line.strip()) <= 16:
        return True
    # Short purely alphabetic fragments occluded/clipped along a floating popup border or mid-fade
    return bool(
        clean.isalpha()
        and (
            (len(clean) <= 5 and len(full_line.strip()) <= 5 and line_conf < 0.88)
            or (len(clean) <= 12 and len(full_line.strip()) <= 12 and line_conf < 0.85)
        )
    )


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

        if device == "cuda":
            from .trt import ensure_trt_dll_paths

            ensure_trt_dll_paths()
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        meta_path = root / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

        self.threshold = float(
            threshold if threshold is not None else meta.get("threshold", 0.30)
        )
        self.threshold_keep = float(
            min(self.threshold, meta.get("threshold_keep", round(self.threshold * 0.85, 3)))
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
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if device == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDA is required for live Ettin2DClassifier")
            from .trt import (
                trt_available,
                trt_build_clock_lock,
                trt_cache_dir,
                trt_provider_options,
            )

            if trt_available(ort):
                min_l = min(self.buckets)
                max_l = max(self.buckets)
                opt_l = min(max_l, max(min_l, 512))
                cache = trt_cache_dir(onnx_path, f"ettin_fp16_b6_{min_l}_{max_l}")
                trt_opts = trt_provider_options(
                    cache,
                    min_shapes=f"input_ids:1x{min_l},attention_mask:1x{min_l},bboxes:1x{min_l}x6",
                    opt_shapes=f"input_ids:2x{opt_l},attention_mask:2x{opt_l},bboxes:2x{opt_l}x6",
                    max_shapes=f"input_ids:6x{max_l},attention_mask:6x{max_l},bboxes:6x{max_l}x6",
                    fp16=True,
                    opt_level=2,
                    workspace_mb=4096,
                )
                providers: list = [
                    ("TensorrtExecutionProvider", trt_opts),
                    "CUDAExecutionProvider",
                ]
                with trt_build_clock_lock(cache):
                    self.session = ort.InferenceSession(
                        str(onnx_path), opts, providers=providers
                    )
                if "TensorrtExecutionProvider" not in self.session.get_providers():
                    raise RuntimeError("TensorRT EP unavailable for Ettin2DClassifier")
            else:
                self.session = ort.InferenceSession(
                    str(onnx_path), opts, providers=["CUDAExecutionProvider"]
                )
                self.session.disable_fallback()
                if self.session.get_providers()[0] != "CUDAExecutionProvider":
                    raise RuntimeError("GPU session unavailable for Ettin2DClassifier")
        elif device == "cpu":
            self.session = ort.InferenceSession(
                str(onnx_path), opts, providers=["CPUExecutionProvider"]
            )
        else:
            raise ValueError(f"Unsupported device: {device}")

        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_name = self.session.get_outputs()[0].name

    def reset(self):
        self._pane_cache.clear()
        self._active_line_keys.clear()
        self.last_panes_run = 0
        self.last_panes_cached = 0

    def prime(self):
        """Warm all bucketed sequence lengths (and batched multi-pane shapes) before capture."""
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
        if self.device == "cuda":
            for b, length in ((2, min(512, max(self.buckets))), (4, min(640, max(self.buckets)))):
                ids = np.full((b, length), self.special_ids.pad_id, dtype=np.int64)
                ids[:, 0] = self.special_ids.cls_id
                ids[:, 1] = self.special_ids.sep_id
                mask = np.zeros((b, length), dtype=np.int64)
                mask[:, :2] = 1
                boxes = np.zeros((b, length, 6), dtype=np.int64)
                self.session.run(
                    [self.output_name],
                    {"input_ids": ids, "attention_mask": mask, "bboxes": boxes},
                )

    def _run_windows_batched(self, windows: Sequence, *, max_batch: int = 6) -> list[np.ndarray]:
        """Run one or more PaddedWindows in batched forward passes padded to chunk max length."""
        if not windows:
            return []
        probs_out: list[np.ndarray] = []
        pad_id = self.special_ids.pad_id
        for start in range(0, len(windows), max_batch):
            chunk = windows[start : start + max_batch]
            bsz = len(chunk)
            if bsz == 1:
                w = chunk[0]
                in_ids, in_mask, in_boxes = w.input_ids, w.attention_mask, w.bboxes
            else:
                max_len = max(w.input_ids.shape[1] for w in chunk)
                in_ids = np.full((bsz, max_len), pad_id, dtype=np.int64)
                in_mask = np.zeros((bsz, max_len), dtype=np.int64)
                in_boxes = np.zeros((bsz, max_len, 6), dtype=np.int64)
                for i, w in enumerate(chunk):
                    wl = w.input_ids.shape[1]
                    in_ids[i, :wl] = w.input_ids[0]
                    in_mask[i, :wl] = w.attention_mask[0]
                    in_boxes[i, :wl] = w.bboxes[0]
            (logits,) = self.session.run(
                [self.output_name],
                {
                    "input_ids": in_ids,
                    "attention_mask": in_mask,
                    "bboxes": in_boxes,
                },
            )
            arr = np.asarray(logits)
            if not np.isfinite(arr).all():
                raise RuntimeError("Non-finite Ettin2D classifier logits")
            if arr.ndim == 3 and arr.shape[-1] == 2:
                diff = np.clip(
                    arr[:, :, 1].astype(np.float32) - arr[:, :, 0].astype(np.float32),
                    -40.0,
                    40.0,
                )
                batch_probs = 1.0 / (1.0 + np.exp(-diff))
            elif arr.ndim == 3 and arr.shape[-1] == 1:
                batch_probs = _sigmoid(arr[:, :, 0])
            elif arr.ndim == 2:
                batch_probs = _sigmoid(arr)
            else:
                raise RuntimeError(f"Unexpected classifier output shape: {arr.shape}")
            for i, w in enumerate(chunk):
                wl = w.input_ids.shape[1]
                probs_out.append(batch_probs[i, :wl])
        return probs_out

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
        for win, win_probs in zip(windows, self._run_windows_batched(windows), strict=True):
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
        """Classify XY-cut ordered lines per spatial pane with batched TRT inference & hysteresis."""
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

        use_batched = hasattr(self, "tokenizer") and hasattr(self, "session")
        pane_entries: list[tuple[list[int], list[OcrLine], tuple, list[tuple[int, int, int, float]] | None]] = []
        dirty_jobs: list[tuple[int, object, list, int]] = []  # (entry_idx, encoded, windows, win_offset)
        all_windows: list = []

        for idx_group in panes:
            kept_pairs = [
                (gi, lines[gi])
                for gi in idx_group
                if len(lines[gi].text.strip()) >= 2
                and not _is_menu_bar_status_noise(lines[gi])
            ]
            if not kept_pairs:
                panes_cached += 1
                continue
            kept_global = [gi for gi, _ in kept_pairs]
            sub_lines = [ln for _, ln in kept_pairs]
            pane_sig = tuple(
                (
                    ln.region.x >> 4,
                    ln.region.y >> 4,
                    ln.text.strip(_CURSOR_STRIP) if len(ln.text) >= 6 else ln.text,
                )
                for ln in sub_lines
            )
            cached = self._pane_cache.get(pane_sig)
            if cached is not None:
                self._pane_cache.move_to_end(pane_sig)
                panes_cached += 1
                pane_entries.append((kept_global, sub_lines, pane_sig, cached))
            elif use_batched:
                panes_run += 1
                entry_idx = len(pane_entries)
                pane_entries.append((kept_global, sub_lines, pane_sig, None))
                encoded = encode_screen_lines(
                    sub_lines, screen_w, screen_h, self.tokenizer, self.special_ids
                )
                if len(encoded.input_ids) > 0:
                    wins = build_padded_windows(encoded, self.special_ids, buckets=self.buckets)
                    dirty_jobs.append((entry_idx, encoded, wins, len(all_windows)))
                    all_windows.extend(wins)
                else:
                    dirty_jobs.append((entry_idx, encoded, [], len(all_windows)))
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
                pane_entries.append((kept_global, sub_lines, pane_sig, raw_local))

        if all_windows:
            batch_probs = self._run_windows_batched(all_windows)
        else:
            batch_probs = []

        min_thr = min(self.threshold, self.threshold_keep)
        for entry_idx, encoded, wins, win_off in dirty_jobs:
            kept_global, sub_lines, pane_sig, _ = pane_entries[entry_idx]
            n = len(encoded.input_ids)
            if n == 0 or not wins:
                raw_local: list[tuple[int, int, int, float]] = []
            else:
                max_probs = np.zeros((n,), dtype=np.float32)
                for k, win in enumerate(wins):
                    win_probs = batch_probs[win_off + k]
                    valid = win.source_positions >= 0
                    src = win.source_positions[valid]
                    max_probs[src] = np.maximum(max_probs[src], win_probs[valid])
                cand = probs_to_spans(
                    sub_lines,
                    encoded,
                    max_probs,
                    threshold=min_thr,
                    expand_subwords=True,
                    source="ettin2d",
                )
                raw_local = [(sp.line_index, sp.start, sp.end, sp.score) for sp in cand]
            self._pane_cache[pane_sig] = raw_local
            while len(self._pane_cache) > 64:
                self._pane_cache.popitem(last=False)
            pane_entries[entry_idx] = (kept_global, sub_lines, pane_sig, raw_local)

        for kept_global, _sub_lines, _pane_sig, raw_local in pane_entries:
            assert raw_local is not None
            for local_li, s, e, score in raw_local:
                global_li = kept_global[local_li]
                ln = lines[global_li]
                raw_text = ln.text[s:e]
                if _is_non_pii_ui_artifact(raw_text, ln.text, ln.confidence):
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
