"""Stage 3: Ettin-32M + 2D BBox ONNX Runtime PII span classifier with batched multi-pane inference."""

from __future__ import annotations

import hashlib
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
from .trt import open_ort_session
from .types import OcrLine, TextSpan

_METRIC_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:ms|s|fp[s59]|hz|ghz|mhz|gb|mb|kb|tb|px|%|x\d+)$", re.IGNORECASE)
_PCT_CLUSTER_RE = re.compile(r"^(?:\d{1,3}%[\sA-Za-z0-9]{0,3}){2,}$")
_DIFFSTAT_RE = re.compile(r"^[|\s\d]*[+\-]{3,}[|\s\d+\-]*$")
_TIME_RE = re.compile(r"(?<![A-Za-z])\d{1,2}(?:[:.]\d{2}[\s.]*|\d{2}\s+)[AP]M\b", re.IGNORECASE)
_MENU_DATE_RE = re.compile(r"^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+[A-Z][a-z]{2}\s+\d{1,2}\b", re.IGNORECASE)
_MONTH_DATE_RE = re.compile(r"^(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]{0,7}\s+\d{1,2},?\s+20\d{2}$", re.IGNORECASE)
_MACCY_HINT_RE = re.compile(r"^press\s+.{1,8}\s+to\s+(?:\(?un\)?pin|delete)\.?$", re.IGNORECASE)
_MACCY_HDR_RE = re.compile(r"^(?:maccy(?:\s*q)?|type\s+to\s+search\.{0,3})$", re.IGNORECASE)
_SHORT_NUM_PAIR_RE = re.compile(r"^(?:\d{1,2}|[A-Za-z])\s+\d{1,2}$")
_UI_COUNTER_RE = re.compile(r"^(?:[|Il1!♡♥★☆•·]{1,4}\s+)?\d{1,4}(?:\.\d+)?[KkMm]?\s*[|♡♥•·/]\s*(?:[|Il1!♡♥★☆•·]{1,3}\s+)?\d{1,4}(?:\.\d+)?[KkMm]?$")
_DEV_PORT_RE = re.compile(r"^port\s+\d{2,5}$", re.IGNORECASE)
_SHELL_PROMPT_RE = re.compile(r"^[a-z][a-z0-9._-]{1,24}@[a-z][a-z0-9-]{1,31}(?:(?:\s+|:)[~/][^\s$]*\s*[$%#]?|\s*[$%#])$")
_PUBLIC_URL_RE = re.compile(r"^(?:https?://)?(?:github\.com|gitlab\.com|huggingface\.co|pypi\.org|npmjs\.com)/[^\s@]+$", re.IGNORECASE)
_SAFE_INT_ENV_RE = re.compile(r"^(?!.*(?:PIN|CVV|CVC|OTP|CODE|PASS|AUTH|SECRET|TOKEN|KEY))[A-Z][A-Z0-9_]{2,}=\d{1,4}$")
_LOOPBACK_IPV4_RE = re.compile(r"^(?:127(?:\.\d{1,3}){3}|0\.0\.0\.0|255\.255\.255\.255)$")
_K8S_POD_RE = re.compile(r"^(?:[a-z][a-z0-9-]{1,24}\s+)?[a-z][a-z0-9-]{1,40}-[0-9a-f]{8,10}-[a-z0-9]{5}$")
_HEX_COMMIT_RE = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
_COMMIT_CTX_RE = re.compile(r"(?<![A-Za-z])(?:commit|sha[-_]?1|sha[-_]?256|checksum|digest|git)(?![A-Za-z])", re.IGNORECASE)
_PASCAL_RE = re.compile(r"^(?:[a-z]{2,})?(?:[A-Z][a-z]{1,}){3,}$")
_SECRET_CTX_RE = re.compile(r"(?<![A-Za-z])(?:pass(?:word|wd|phrase)?|secret|token|api[_-]?key|auth|cred(?:ential)?s?|private[_-]?key)(?![A-Za-z])", re.IGNORECASE)
_CODE_TYPES = frozenset(["string", "number", "boolean", "void", "any", "null", "undefined", "unknown", "never", "object", "bigint", "symbol", "true", "false", "const", "return", "export", "import", "interface", "function", "async", "await", "readonly"])
_SIDEBAR_LABELS = frozenset(["airdrop", "recents", "shared", "applications", "documents", "desktop", "downloads", "icloud", "trash", "locations", "favorites", "tags"])
_CURSOR_STRIP = "|│▌█▏▎▍▋▊▉"


def _is_menu_bar_status_noise(ln: OcrLine) -> bool:
    if ln.region.bottom > 40:
        return False
    txt = ln.text.strip()
    if not txt or _METRIC_RE.fullmatch(txt) or _PCT_CLUSTER_RE.fullmatch(txt) or txt.count("%") >= 2 or _TIME_RE.search(txt) or _MENU_DATE_RE.search(txt) or _SHORT_NUM_PAIR_RE.fullmatch(txt):
        return True
    toks = txt.split()
    return bool(toks and all(len(t) <= 2 or _METRIC_RE.fullmatch(t) for t in toks))


def _is_non_pii_ui_artifact(raw: str, full_line: str, line_conf: float = 1.0) -> bool:
    clean, full = raw.strip(), full_line.strip()
    if not clean or (len(clean) <= 2 and len(full) <= 2) or _METRIC_RE.fullmatch(clean) or _PCT_CLUSTER_RE.fullmatch(clean) or _DIFFSTAT_RE.fullmatch(clean):
        return True
    if clean.rstrip(";,):]}>").lstrip("([{<").lower() in _CODE_TYPES or (len(clean) >= 4 and set(clean.upper()) <= {"0", "O", " ", "-"}):
        return True
    if (_PUBLIC_URL_RE.fullmatch(clean) and "@" not in full_line) or _SAFE_INT_ENV_RE.fullmatch(full):
        return True
    if _SECRET_CTX_RE.search(full_line):
        return False
    stripped_lit = clean.strip("'\"`,;:()[]{}")
    if _LOOPBACK_IPV4_RE.fullmatch(stripped_lit) or _K8S_POD_RE.fullmatch(stripped_lit):
        return True
    if _HEX_COMMIT_RE.fullmatch(stripped_lit) and _COMMIT_CTX_RE.search(full_line):
        return True
    if clean.isalpha() and _PASCAL_RE.fullmatch(clean):
        return True
    if (
        _TIME_RE.search(clean) or _MONTH_DATE_RE.fullmatch(clean) or _MACCY_HINT_RE.fullmatch(full)
        or _MACCY_HDR_RE.fullmatch(clean) or _SHELL_PROMPT_RE.fullmatch(clean) or _UI_COUNTER_RE.fullmatch(full)
        or (_SHORT_NUM_PAIR_RE.fullmatch(clean) and len(full) <= 6) or _DEV_PORT_RE.fullmatch(clean)
        or (clean.lstrip("@•·●○ ").lower() in _SIDEBAR_LABELS and len(full) <= 16)
    ):
        return True
    return bool(clean.isalpha() and ((len(clean) <= 5 and len(full) <= 5 and line_conf < 0.88) or (len(clean) <= 12 and len(full) <= 12 and line_conf < 0.85)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x.astype(np.float32), -40.0, 40.0)))


class Ettin2DClassifier:
    def __init__(self, model_dir: str | Path, *, device: str = "cuda", threshold: float | None = None):
        root = Path(model_dir)
        onnx_path = root / "ettin_2d.onnx" if (root / "ettin_2d.onnx").is_file() else (root / "ettin_2d_fp16.onnx")
        if not onnx_path.is_file() or not (tok_path := root / "tokenizer.json").is_file():
            raise FileNotFoundError(f"Missing ettin_2d ONNX or tokenizer.json in {root}")

        model_hash = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
        sums_path = root / "SHA256SUMS"
        if sums_path.is_file():
            expected = {parts[1]: parts[0].lower() for ln in sums_path.read_text(encoding="utf-8").splitlines() if len(parts := ln.strip().split()) == 2}
            if (want := expected.get(onnx_path.name)) and want != model_hash:
                raise RuntimeError(f"SHA-256 mismatch on {onnx_path.name}: expected {want}, got {model_hash}")

        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8")) if (root / "meta.json").is_file() else {}
        self.threshold = float(threshold if threshold is not None else meta.get("threshold", 0.30))
        self.threshold_keep = float(min(self.threshold, meta.get("threshold_keep", round(self.threshold * 0.85, 3))))
        self.buckets = tuple(int(b) for b in meta.get("buckets", DEFAULT_BUCKETS))
        self.special_ids = SpecialIds(*(int(meta[k]) for k in ("cls_id", "sep_id", "pad_id", "newline_id"))) if all(k in meta for k in ("cls_id", "sep_id", "pad_id", "newline_id")) else resolve_special_ids(self.tokenizer)
        self.device = device
        min_l, max_l = min(self.buckets), max(self.buckets)
        opt_l = min(max_l, max(min_l, 512))
        self.session = open_ort_session(
            onnx_path, device=device, label="Ettin2DClassifier",
            trt=(onnx_path, f"ettin_fp16_b6_{model_hash[:12]}_{min_l}_{max_l}", f"input_ids:1x{min_l},attention_mask:1x{min_l},bboxes:1x{min_l}x6", f"input_ids:2x{opt_l},attention_mask:2x{opt_l},bboxes:2x{opt_l}x6", f"input_ids:6x{max_l},attention_mask:6x{max_l},bboxes:6x{max_l}x6", 4096),
        )
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_name = self.session.get_outputs()[0].name
        self._pane_cache: OrderedDict[tuple, list[tuple[int, int, int, float]]] = OrderedDict()
        self._active_line_keys: set[tuple[int, int, str]] = set()
        self.last_panes_run = self.last_panes_cached = 0

    def reset(self):
        self._pane_cache.clear()
        self._active_line_keys.clear()
        self.last_panes_run = self.last_panes_cached = 0

    def prime(self):
        shapes = [(1, L) for L in self.buckets] + ([(2, min(512, max(self.buckets))), (4, min(640, max(self.buckets)))] if self.device == "cuda" else [])
        for b, L in shapes:
            ids = np.full((b, L), self.special_ids.pad_id, np.int64)
            ids[:, 0], ids[:, 1] = self.special_ids.cls_id, self.special_ids.sep_id
            mask = np.zeros((b, L), np.int64)
            mask[:, :2] = 1
            self.session.run([self.output_name], {"input_ids": ids, "attention_mask": mask, "bboxes": np.zeros((b, L, 6), np.int64)})

    def _run_windows_batched(self, windows: Sequence, *, max_batch: int = 6) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        pad_id = self.special_ids.pad_id
        for start in range(0, len(windows), max_batch):
            chunk = windows[start : start + max_batch]
            if len(chunk) == 1:
                w = chunk[0]
                in_ids, in_mask, in_boxes = w.input_ids, w.attention_mask, w.bboxes
            else:
                ml = max(w.input_ids.shape[1] for w in chunk)
                in_ids, in_mask, in_boxes = np.full((len(chunk), ml), pad_id, np.int64), np.zeros((len(chunk), ml), np.int64), np.zeros((len(chunk), ml, 6), np.int64)
                for i, w in enumerate(chunk):
                    wl = w.input_ids.shape[1]
                    in_ids[i, :wl], in_mask[i, :wl], in_boxes[i, :wl] = w.input_ids[0], w.attention_mask[0], w.bboxes[0]
            (logits,) = self.session.run([self.output_name], {"input_ids": in_ids, "attention_mask": in_mask, "bboxes": in_boxes})
            arr = np.asarray(logits)
            if not np.isfinite(arr).all():
                raise RuntimeError("Non-finite Ettin2D classifier logits")
            bp = _sigmoid(arr[:, :, 1].astype(np.float32) - arr[:, :, 0].astype(np.float32)) if (arr.ndim == 3 and arr.shape[-1] == 2) else (_sigmoid(arr[:, :, 0]) if (arr.ndim == 3 and arr.shape[-1] == 1) else _sigmoid(arr))
            out.extend(bp[i, : w.input_ids.shape[1]] for i, w in enumerate(chunk))
        return out

    def predict_probs(self, lines: Sequence[OcrLine], screen_w: int, screen_h: int):
        enc = encode_screen_lines(lines, screen_w, screen_h, self.tokenizer, self.special_ids)
        if not len(enc.input_ids):
            return enc, np.zeros((0,), np.float32)
        wins = build_padded_windows(enc, self.special_ids, buckets=self.buckets)
        mp = np.zeros((len(enc.input_ids),), np.float32)
        for w, wp in zip(wins, self._run_windows_batched(wins), strict=True):
            valid = w.source_positions >= 0
            mp[w.source_positions[valid]] = np.maximum(mp[w.source_positions[valid]], wp[valid])
        return enc, mp

    def classify_panes(self, lines: Sequence[OcrLine], screen_w: int, screen_h: int) -> list[TextSpan]:
        if not lines:
            self._active_line_keys.clear()
            self.last_panes_run = self.last_panes_cached = 0
            return []
        min_thr, use_batched = min(self.threshold, self.threshold_keep), hasattr(self, "tokenizer") and hasattr(self, "session")
        entries, dirty_jobs, all_wins, p_run, p_hit = [], [], [], 0, 0

        for grp in split_spatial_panes(lines, screen_w, screen_h):
            kept = [(gi, lines[gi]) for gi in grp if len(lines[gi].text.strip()) >= 2 and not _is_menu_bar_status_noise(lines[gi])]
            if not kept:
                p_hit += 1
                continue
            kg, sl = [g for g, _ in kept], [ln for _, ln in kept]
            sig = tuple((ln.region.x >> 4, ln.region.y >> 4, ln.text.strip(_CURSOR_STRIP) if len(ln.text) >= 6 else ln.text) for ln in sl)
            if (cached := self._pane_cache.get(sig)) is not None:
                self._pane_cache.move_to_end(sig)
                p_hit += 1
                entries.append((kg, sl, sig, cached))
            elif use_batched:
                p_run += 1
                enc = encode_screen_lines(sl, screen_w, screen_h, self.tokenizer, self.special_ids)
                wins = build_padded_windows(enc, self.special_ids, buckets=self.buckets) if len(enc.input_ids) else []
                dirty_jobs.append((len(entries), enc, wins, len(all_wins)))
                all_wins.extend(wins)
                entries.append((kg, sl, sig, None))
            else:
                p_run += 1
                enc, probs = self.predict_probs(sl, screen_w, screen_h)
                raw = [(sp.line_index, sp.start, sp.end, sp.score) for sp in probs_to_spans(sl, enc, probs, threshold=min_thr)] if len(probs) else []
                self._pane_cache[sig] = raw
                entries.append((kg, sl, sig, raw))

        bprobs = self._run_windows_batched(all_wins) if all_wins else []
        for eidx, enc, wins, off in dirty_jobs:
            kg, sl, sig, _ = entries[eidx]
            if not len(enc.input_ids) or not wins:
                raw = []
            else:
                mp = np.zeros((len(enc.input_ids),), np.float32)
                for k, w in enumerate(wins):
                    v = w.source_positions >= 0
                    mp[w.source_positions[v]] = np.maximum(mp[w.source_positions[v]], bprobs[off + k][v])
                raw = [(sp.line_index, sp.start, sp.end, sp.score) for sp in probs_to_spans(sl, enc, mp, threshold=min_thr)]
            self._pane_cache[sig] = raw
            entries[eidx] = (kg, sl, sig, raw)
        while len(self._pane_cache) > 64:
            self._pane_cache.popitem(last=False)

        spans, next_act = [], set()
        for kg, _sl, _sig, raw_local in entries:
            for li, s, e, sc in raw_local:
                gi = kg[li]
                ln = lines[gi]
                if _is_non_pii_ui_artifact(ln.text[s:e], ln.text, ln.confidence):
                    continue
                lk = (ln.region.x >> 5, ln.region.y >> 5, ln.text)
                if sc >= self.threshold or (lk in self._active_line_keys and sc >= self.threshold_keep):
                    spans.append(TextSpan(gi, s, e, "ettin2d", sc))
                    next_act.add(lk)
        self._active_line_keys, self.last_panes_run, self.last_panes_cached = next_act, p_run, p_hit
        return spans

    def __call__(self, lines: Sequence[OcrLine], screen_w: int, screen_h: int) -> list[TextSpan]:
        return self.classify_panes(lines, screen_w, screen_h)
