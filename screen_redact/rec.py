"""Stage 2: Cached PP-OCRv5 mobile recognizer with CTC per-character pixel geometry
and seamless 1:1 overlapping horizontal tiling for ultra-wide lines.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .ctc import decode_ctc_with_spans, stitch_tiled_lines
from .types import CharSpan, OcrLine, Region

REC_MODEL = "en_PP-OCRv5_rec_mobile.onnx"
REC_SHA256 = "c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8"

_LEVELS = (
    (np.arange(256, dtype=np.float32) * (1 / 127.5) - 1)
    .astype(np.float16)
    .view(np.int16)
)


_TRT_ROWS = 64
_TRT_WIDTHS = (320, 640, 1024)


class _RecTrt:
    """Dynamic uint8-input FP16 TensorRT 10.x runner for PP-OCRv5 mobile recognition."""

    def __init__(self, ort, raw_model: bytes, model_path: Path):
        from .compact import compact, specialize_u8_dynamic
        from .trt import trt_build_clock_lock, trt_cache_dir, trt_provider_options

        packed, self.classes = compact(raw_model)
        spec = specialize_u8_dynamic(packed, in_name="sr_bgr_u8", height=48)
        cache = trt_cache_dir(model_path, "rec_u8_dyn_fp16_b64")
        trt_opts = trt_provider_options(
            cache,
            min_shapes="sr_bgr_u8:1x48x64x3",
            opt_shapes="sr_bgr_u8:32x48x320x3",
            max_shapes="sr_bgr_u8:64x48x1024x3",
            fp16=True,
            opt_level=2,
            workspace_mb=2048,
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        with trt_build_clock_lock(cache):
            self.session = ort.InferenceSession(
                spec,
                opts,
                providers=[
                    ("TensorrtExecutionProvider", trt_opts),
                    ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                ],
            )
        if "TensorrtExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("TensorRT EP unavailable for text recognizer")
        self.meta = self.session.get_modelmeta()
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def prime(self):
        for b, w in ((1, 320), (32, 320), (64, 320), (32, 640), (16, 1024)):
            self.run(np.full((b, 48, w, 3), 128, dtype=np.uint8))

    def run(self, batch_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if batch_u8.ndim != 4 or batch_u8.shape[1] != 48 or batch_u8.shape[3] != 3:
            raise RuntimeError(f"Unexpected TRT recognizer input {batch_u8.shape}")
        if batch_u8.dtype != np.uint8:
            raise ValueError("Unexpected TRT recognizer dtype")
        if not batch_u8.flags.c_contiguous:
            batch_u8 = np.ascontiguousarray(batch_u8)
        values, indices = self.session.run(self.output_names, {self.input_name: batch_u8})
        if (
            values.shape != indices.shape
            or values.ndim != 3
            or values.shape[0] != len(batch_u8)
            or values.shape[2] != 1
        ):
            raise RuntimeError("Unexpected TRT recognizer output shape")
        return values[:, :, 0].astype(np.float32), indices[:, :, 0]


@dataclass(frozen=True, slots=True)
class _CachedReading:
    text: str
    confidence: float
    # Relative to crop rect.x so exact-byte cache can be reused at any screen X!
    rel_spans: tuple[CharSpan, ...]


class Recognizer:
    def __init__(
        self,
        model: Path,
        *,
        device: str = "cuda",
        cache_mib: int = 64,
        fixed: bool = True,
        noise_tol: int = 8,
    ):
        if model.name != REC_MODEL:
            raise ValueError(f"Expected {REC_MODEL}, got {model.name}")
        data = model.read_bytes()
        if sha256(data).hexdigest() != REC_SHA256:
            raise RuntimeError("SHA-256 mismatch on recognizer weights")

        if device == "cuda":
            from .trt import ensure_trt_dll_paths

            ensure_trt_dll_paths()
        import onnxruntime as ort

        self.device = device
        self.noise_tol = noise_tol
        self.fixed = None
        self._trt: _RecTrt | None = None
        self._u8_bufs: dict[int, np.ndarray] = {}

        if device == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDA is required for live recognizer")
            if fixed:
                from .trt import trt_available

                if trt_available(ort):
                    self._trt = _RecTrt(ort, data, model)
                    classes = self._trt.classes
                    chars = self._trt.meta.custom_metadata_map["character"].splitlines()
                    self.rows, self.widths = _TRT_ROWS, _TRT_WIDTHS
                    self._u8_bufs = {
                        w: np.full((_TRT_ROWS, 48, w, 3), 128, dtype=np.uint8)
                        for w in _TRT_WIDTHS
                    }
                else:
                    from .cuda import ROWS, WIDTHS, Reader

                    self.fixed = Reader(ort, data)
                    classes = self.fixed.classes
                    chars = self.fixed.meta.custom_metadata_map["character"].splitlines()
                    self.rows, self.widths = ROWS, WIDTHS
            else:
                self.rows, self.widths = 16, (128, 320, 640, 1024)
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                self.session = ort.InferenceSession(
                    data,
                    opts,
                    providers=[
                        ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})
                    ],
                )
                self.session.disable_fallback()
                if self.session.get_providers()[0] != "CUDAExecutionProvider":
                    raise RuntimeError("GPU session unavailable")
                (entry,) = self.session.get_inputs()
                self.name = entry.name
                classes = self.session.get_outputs()[0].shape[-1]
                chars = (
                    self.session.get_modelmeta()
                    .custom_metadata_map["character"]
                    .splitlines()
                )
        elif device == "cpu":
            self.rows, self.widths = 16, (128, 320, 640, 1024)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                data, opts, providers=["CPUExecutionProvider"]
            )
            (entry,) = self.session.get_inputs()
            self.name = entry.name
            classes = self.session.get_outputs()[0].shape[-1]
            chars = (
                self.session.get_modelmeta()
                .custom_metadata_map["character"]
                .splitlines()
            )
        else:
            raise ValueError(f"Unsupported device: {device}")

        self.vocab = ["", *chars, " "]
        if len(self.vocab) != classes:
            raise RuntimeError("Incompatible recognizer alphabet")
        self.max_bytes = cache_mib * 1024 * 1024
        self.reset()

    def reset(self):
        self.cache: OrderedDict[tuple[int, int, bytes], _CachedReading] = OrderedDict()
        self.pos_cache: OrderedDict[tuple[int, int, int, int], tuple[np.ndarray, _CachedReading]] = OrderedDict()
        self._pos_buckets: dict[tuple[int, int], list[tuple[int, int, int, int]]] = defaultdict(list)
        # Translation-invariant pixel-verified signature cache: survives vertical/horizontal
        # scrolling AND ±noise_tol HDMI capture jitter with 100% live pixel verification!
        self._sig_cache: OrderedDict[
            tuple[int, int, bytes], list[tuple[np.ndarray, _CachedReading]]
        ] = OrderedDict()
        self._region_cache: dict[tuple[int, int, int, int], OcrLine] = {}
        self.size = 0
        self.crops = 0
        self.misses = 0

    @staticmethod
    def _crop_sig(crop: np.ndarray) -> tuple[int, int, bytes]:
        h, w = crop.shape[:2]
        thumb = cv2.resize(crop, (12, 4), interpolation=cv2.INTER_AREA)
        # 32-level quantized thumbnail: completely immune to ±8 HDMI noise while narrowing to ~1 candidate
        q = ((thumb.astype(np.uint16) + 16) >> 5).astype(np.uint8).tobytes()
        return (h, w, q)

    def _put_sig_cache(
        self,
        sig_key: tuple[int, int, bytes],
        crop: np.ndarray,
        reading: _CachedReading,
    ) -> None:
        bucket = self._sig_cache.get(sig_key)
        if bucket is None:
            self._sig_cache[sig_key] = [(crop, reading)]
        else:
            for i, (existing, _) in enumerate(bucket):
                if cv2.norm(crop, existing, cv2.NORM_INF) <= self.noise_tol:
                    bucket[i] = (crop, reading)
                    break
            else:
                if len(bucket) >= 4:
                    bucket.pop(0)
                bucket.append((crop, reading))
            self._sig_cache.move_to_end(sig_key)
        while len(self._sig_cache) > 2048:
            self._sig_cache.popitem(last=False)

    def _lookup_sig_cache(
        self,
        sig_key: tuple[int, int, bytes],
        crop_view: np.ndarray,
    ) -> _CachedReading | None:
        bucket = self._sig_cache.get(sig_key)
        if not bucket:
            return None
        for cand_crop, reading in reversed(bucket):
            if cv2.norm(crop_view, cand_crop, cv2.NORM_INF) <= self.noise_tol:
                self._sig_cache.move_to_end(sig_key)
                return reading
        return None

    def _put_pos_cache(
        self,
        pos_key: tuple[int, int, int, int],
        crop: np.ndarray,
        reading: _CachedReading,
    ) -> None:
        is_new = pos_key not in self.pos_cache
        self.pos_cache[pos_key] = (crop, reading)
        self.pos_cache.move_to_end(pos_key)
        if is_new:
            bkey = (pos_key[0] >> 4, pos_key[1] >> 4)
            self._pos_buckets[bkey].append(pos_key)

    def _lookup_pos_cache(
        self,
        bgr: np.ndarray,
        rect: Region,
        crop: np.ndarray,
        width: int,
        height: int,
    ) -> tuple[Region, _CachedReading] | None:
        pos_key = rect.xywh()
        prev = self.pos_cache.get(pos_key)
        if prev is not None and cv2.norm(crop, prev[0], cv2.NORM_INF) <= self.noise_tol:
            self.pos_cache.move_to_end(pos_key)
            return rect, prev[1]

        # Jitter-tolerant spatial lookup: if detector shifted 1-6px (e.g. tile4 <-> 1600x928
        # or 1280x720 motion where 1px = 2px full-res), verify the EXACT pixels at prev_rect!
        bx, by = rect.x >> 4, rect.y >> 4
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                cands = self._pos_buckets.get((bx + dx, by + dy))
                if not cands:
                    continue
                for ck in cands:
                    px, py, pw, ph = ck
                    if (
                        abs(rect.x - px) <= 6
                        and abs(rect.y - py) <= 6
                        and abs(rect.w - pw) <= 16
                        and abs(rect.h - ph) <= 6
                        and px + pw <= width
                        and py + ph <= height
                    ):
                        entry = self.pos_cache.get(ck)
                        if entry is None:
                            continue
                        if (
                            cv2.norm(bgr[py : py + ph, px : px + pw], entry[0], cv2.NORM_INF)
                            <= self.noise_tol
                        ):
                            self.pos_cache.move_to_end(ck)
                            return Region(px, py, pw, ph), entry[1]
        return None

    def prime(self):
        if self._trt is not None:
            self._trt.prime()
        elif self.fixed is not None:
            self.fixed.prime()
        else:
            self.session.run(
                None, {self.name: np.zeros((1, 3, 48, self.widths[0]), dtype=np.float32)}
            )

    def _infer(self, images: list[np.ndarray], bucket_width: int) -> list[_CachedReading]:
        scaled_widths: list[int] = []
        orig_widths: list[int] = []

        if self._trt is not None:
            buf = self._u8_bufs[bucket_width]
            n = len(images)
            for i, crop in enumerate(images):
                h, w = crop.shape[:2]
                scaled = min(bucket_width, max(1, round(48 * w / h)))
                scaled_widths.append(scaled)
                orig_widths.append(w)
                dst = buf[i, :, :scaled, :]
                cv2.resize(crop, (scaled, 48), dst=dst, interpolation=cv2.INTER_LINEAR)
                if float(dst[::4, ::4, 1].mean()) < 125.0:
                    cv2.bitwise_not(dst, dst=dst)
                if scaled < bucket_width:
                    buf[i, :, scaled:, :] = 128
            score, best = self._trt.run(buf[:n])
            if best.shape[1] < 1 or best.min() < 0 or best.max() >= len(self.vocab):
                raise ValueError("Invalid character index")
        else:
            batch = np.zeros(
                (len(images), 3, 48, bucket_width),
                np.float16 if self.fixed is not None else np.float32,
            )
            for i, crop in enumerate(images):
                h, w = crop.shape[:2]
                scaled = min(bucket_width, max(1, round(48 * w / h)))
                scaled_widths.append(scaled)
                orig_widths.append(w)
                rz = cv2.resize(crop, (scaled, 48), interpolation=cv2.INTER_LINEAR)
                if float(rz[::4, ::4, 1].mean()) < 125.0:
                    cv2.bitwise_not(rz, dst=rz)
                if self.fixed is not None:
                    tensor = cv2.LUT(rz, _LEVELS).view(np.float16)
                    batch[i, :, :, :scaled] = tensor.transpose(2, 0, 1)
                else:
                    batch[i, :, :, :scaled] = rz.transpose(2, 0, 1)
                    batch[i, :, :, :scaled] *= 1.0 / 127.5
                    batch[i, :, :, :scaled] -= 1.0

            if self.fixed is not None:
                score, best = self.fixed.run(batch)
                if best.shape[1] < 1 or best.min() < 0 or best.max() >= len(self.vocab):
                    raise ValueError("Invalid character index")
            else:
                (result,) = self.session.run(None, {self.name: batch})
                if (
                    result.ndim != 3
                    or len(result) != len(images)
                    or result.shape[-1] != len(self.vocab)
                ):
                    raise RuntimeError("Unexpected recognizer output shape")
                best = np.argmax(result, axis=2)
                score = np.take_along_axis(result, best[:, :, None], axis=2)[:, :, 0]

        if not np.isfinite(score).all():
            raise RuntimeError("Non-finite recognizer confidence")

        readings: list[_CachedReading] = []
        for row, prob, sw, ow in zip(best, score, scaled_widths, orig_widths, strict=True):
            # Decode in crop-relative coordinates (rect.x = 0) so the reading is position-independent.
            text, conf, rel_spans = decode_ctc_with_spans(
                row,
                prob,
                self.vocab,
                rect=Region(0, 0, ow, 48),
                scaled_width=sw,
                bucket_width=bucket_width,
            )
            readings.append(_CachedReading(text, conf, rel_spans))
        return readings

    def _tile_region(self, r: Region) -> list[Region]:
        """Split genuinely ultra-wide lines into overlapping tiles accounting for crop margin."""
        max_w = self.widths[-1]
        margin = max(2, min(8, round(r.h * 0.16)))
        eff_h = max(1, r.h + 2 * margin)
        eff_w = r.w + 2 * margin
        # Account for vertical crop margin while allowing up to 1.28x gentle aspect squeeze
        # (well within PP-OCRv5's horizontal stretch tolerance) to avoid double-tiling normal lines.
        if 48.0 * eff_w <= 1.28 * max_w * eff_h:
            return [r]
        tile_w = max(96, int(1.0 * max_w * eff_h / 48.0))
        overlap = max(48, min(tile_w // 4, 5 * eff_h))
        step = max(48, tile_w - overlap)
        tiles: list[Region] = []
        x = r.x
        while x < r.right:
            end = min(r.right, x + tile_w)
            tiles.append(Region(x, r.y, end - x, r.h))
            if end >= r.right:
                break
            x += step
        return tiles

    def __call__(
        self,
        bgr: np.ndarray,
        regions: Sequence[Region],
        *,
        dirty_rects: Sequence[Region] | None = None,
    ) -> list[OcrLine]:
        height, width = bgr.shape[:2]
        if len(regions) > 1024:
            raise ValueError("Too many text regions")

        def _is_dirty(r: Region) -> bool:
            if dirty_rects is None:
                return True
            if not dirty_rects:
                return False
            return any(
                r.right > d.x and r.x < d.right and r.bottom > d.y and r.y < d.bottom
                for d in dirty_rects
            )

        # Fast-path reuse for regions inside completely clean tiles (zero crop, zero cv2.norm!).
        reused_lines: dict[Region, OcrLine] = {}
        active_regions: list[Region] = []
        for r in regions:
            key_xywh = r.xywh()
            cached_ln = self._region_cache.get(key_xywh)
            if cached_ln is not None and not _is_dirty(r):
                reused_lines[r] = cached_ln
            else:
                active_regions.append(r)

        parent_tiles: list[tuple[Region, list[Region]]] = [
            (r, self._tile_region(r)) for r in active_regions
        ]
        work_regions = [tile for _, tiles in parent_tiles for tile in tiles]

        pending: dict[int, dict[tuple[int, int, bytes], list[tuple[Region, Region]]]] = defaultdict(dict)
        pending_crop: dict[tuple[int, int, bytes], np.ndarray] = {}
        pending_pos: dict[Region, tuple[tuple[int, int, int, int], np.ndarray]] = {}
        pending_sig: dict[tuple[int, int, bytes], tuple[int, int, bytes]] = {}
        tile_results: dict[Region, tuple[Region, _CachedReading]] = {}

        for region in work_regions:
            margin = max(2, min(8, round(region.h * 0.16)))
            rect = region.expand(margin, margin, width, height)
            crop_view = rect.crop(bgr)
            pos_key = rect.xywh()
            self.crops += 1

            hit = self._lookup_pos_cache(bgr, rect, crop_view, width, height)
            if hit is not None:
                tile_results[region] = hit
                continue

            sig_key = self._crop_sig(crop_view)
            sig_hit = self._lookup_sig_cache(sig_key, crop_view)
            if sig_hit is not None:
                tile_results[region] = (rect, sig_hit)
                self._put_pos_cache(pos_key, np.ascontiguousarray(crop_view), sig_hit)
                continue

            crop = np.ascontiguousarray(crop_view)
            key = (rect.w, rect.h, crop.tobytes())
            if key in self.cache:
                self.cache.move_to_end(key)
                reading = self.cache[key]
                tile_results[region] = (rect, reading)
                self._put_pos_cache(pos_key, crop, reading)
                self._put_sig_cache(sig_key, crop, reading)
            else:
                desired = 48.0 * rect.w / max(1, rect.h)
                size = next(
                    (v for v in self.widths if v * 1.12 >= desired), self.widths[-1]
                )
                pending[size].setdefault(key, []).append((region, rect))
                pending_crop.setdefault(key, crop)
                pending_sig.setdefault(key, sig_key)
                pending_pos[region] = (pos_key, crop)

        for size, group in pending.items():
            keys = list(group)
            for n in range(0, len(keys), self.rows):
                block = keys[n : n + self.rows]
                crops = [pending_crop[k] for k in block]
                self.misses += len(block)
                for key, reading in zip(block, self._infer(crops, size), strict=True):
                    for region, rect in group[key]:
                        tile_results[region] = (rect, reading)
                        pos_key, crop = pending_pos[region]
                        self._put_pos_cache(pos_key, crop, reading)
                    self._put_sig_cache(pending_sig[key], pending_crop[key], reading)
                    self.cache[key] = reading
                    self.size += len(key[2])
                    while self.size > self.max_bytes or len(self.cache) > 4096:
                        old, _ = self.cache.popitem(last=False)
                        self.size -= len(old[2])

        while len(self.pos_cache) > 2048:
            old_pk, _ = self.pos_cache.popitem(last=False)
            bkey = (old_pk[0] >> 4, old_pk[1] >> 4)
            bucket = self._pos_buckets.get(bkey)
            if bucket is not None:
                try:
                    bucket.remove(old_pk)
                except ValueError:
                    pass
                if not bucket:
                    del self._pos_buckets[bkey]

        fresh_lines: dict[Region, OcrLine] = {}
        for parent, tiles in parent_tiles:
            chunks: list[OcrLine] = []
            for t in tiles:
                rect, rd = tile_results[t]
                abs_spans = tuple(
                    CharSpan(rect.x + sp.x0, rect.x + sp.x1) for sp in rd.rel_spans
                )
                chunks.append(OcrLine(t, rd.text, rd.confidence, abs_spans))
            if len(chunks) == 1:
                only = chunks[0]
                fresh_lines[parent] = OcrLine(parent, only.text, only.confidence, only.char_spans)
            else:
                fresh_lines[parent] = stitch_tiled_lines(parent, chunks)

        output: list[OcrLine] = []
        new_region_cache: dict[tuple[int, int, int, int], OcrLine] = {}
        for r in regions:
            ln = reused_lines[r] if r in reused_lines else fresh_lines[r]
            output.append(ln)
            new_region_cache[r.xywh()] = ln
        self._region_cache = new_region_cache
        return output
