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

        import onnxruntime as ort

        self.device = device
        self.noise_tol = noise_tol
        self.fixed = None

        if device == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDA is required for live recognizer")
            if fixed:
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
        self._region_cache: dict[tuple[int, int, int, int], OcrLine] = {}
        self.size = 0
        self.crops = 0
        self.misses = 0

    def prime(self):
        if self.fixed is not None:
            self.fixed.prime()
        else:
            self.session.run(
                None, {self.name: np.zeros((1, 3, 48, self.widths[0]), dtype=np.float32)}
            )

    def _infer(self, images: list[np.ndarray], bucket_width: int) -> list[_CachedReading]:
        batch = np.zeros(
            (len(images), 3, 48, bucket_width),
            np.float16 if self.fixed is not None else np.float32,
        )
        scaled_widths: list[int] = []
        orig_widths: list[int] = []
        for i, crop in enumerate(images):
            h, w = crop.shape[:2]
            scaled = min(bucket_width, max(1, round(48 * w / h)))
            scaled_widths.append(scaled)
            orig_widths.append(w)
            rz = cv2.resize(crop, (scaled, 48), interpolation=cv2.INTER_LINEAR)
            if cv2.mean(rz)[1] < 125:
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
        """Split ultra-wide lines (>1024px at h=48) into overlapping 1:1 tiles."""
        max_w = self.widths[-1]
        if 48 * r.w <= max_w * max(1, r.h):
            return [r]
        tile_w = max(64, int(max_w * r.h / 48))
        overlap = max(48, min(tile_w // 3, 6 * r.h))
        step = max(32, tile_w - overlap)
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
        pending_pos: dict[Region, tuple[tuple[int, int, int, int], np.ndarray]] = {}
        tile_results: dict[Region, tuple[Region, _CachedReading]] = {}

        for region in work_regions:
            margin = max(2, min(8, round(region.h * 0.16)))
            rect = region.expand(margin, margin, width, height)
            crop = np.ascontiguousarray(rect.crop(bgr))
            pos_key = rect.xywh()
            self.crops += 1

            prev = self.pos_cache.get(pos_key)
            if prev is not None and cv2.norm(crop, prev[0], cv2.NORM_INF) <= self.noise_tol:
                self.pos_cache.move_to_end(pos_key)
                tile_results[region] = (rect, prev[1])
                continue

            key = (rect.w, rect.h, crop.tobytes())
            if key in self.cache:
                self.cache.move_to_end(key)
                reading = self.cache[key]
                tile_results[region] = (rect, reading)
                self.pos_cache[pos_key] = (crop.copy(), reading)
                self.pos_cache.move_to_end(pos_key)
            else:
                desired = 48.0 * rect.w / max(1, rect.h)
                size = next((v for v in self.widths if v >= desired), self.widths[-1])
                pending[size].setdefault(key, []).append((region, rect))
                pending_pos[region] = (pos_key, crop)

        for size, group in pending.items():
            keys = list(group)
            for n in range(0, len(keys), self.rows):
                block = keys[n : n + self.rows]
                crops = [
                    np.frombuffer(data, np.uint8).reshape(h, w, 3)
                    for w, h, data in block
                ]
                self.misses += len(block)
                for key, reading in zip(block, self._infer(crops, size), strict=True):
                    for region, rect in group[key]:
                        tile_results[region] = (rect, reading)
                        pos_key, crop = pending_pos[region]
                        self.pos_cache[pos_key] = (crop.copy(), reading)
                        self.pos_cache.move_to_end(pos_key)
                    self.cache[key] = reading
                    self.size += len(key[2])
                    while self.size > self.max_bytes or len(self.cache) > 4096:
                        old, _ = self.cache.popitem(last=False)
                        self.size -= len(old[2])

        while len(self.pos_cache) > 1024:
            self.pos_cache.popitem(last=False)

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
