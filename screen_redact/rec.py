"""Stage 2: Cached PP-OCRv5 mobile recognizer with CTC pixel geometry & wide-line tiling."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .ctc import decode_ctc_with_spans, stitch_tiled_lines
from .trt import open_ort_session, trt_available
from .types import CharSpan, OcrLine, Region

REC_MODEL = "en_PP-OCRv5_rec_mobile.onnx"
REC_SHA256 = "c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8"
_TRT_ROWS = 64
_TRT_WIDTHS = (160, 320, 640, 1024)
_QUANT_LUT = ((np.arange(256, dtype=np.uint16) + 16) >> 5).astype(np.uint8)


@dataclass(frozen=True, slots=True)
class _CachedReading:
    text: str
    confidence: float
    rel_spans: tuple[CharSpan, ...]


class Recognizer:
    def __init__(self, model: Path, *, device: str = "cuda", cache_mib: int = 64, fixed: bool = True, noise_tol: int = 8):
        if model.name != REC_MODEL:
            raise ValueError(f"Expected {REC_MODEL}, got {model.name}")
        data = model.read_bytes()
        if sha256(data).hexdigest() != REC_SHA256:
            raise RuntimeError("SHA-256 mismatch on recognizer weights")

        self.device, self.noise_tol, self._is_trt = device, noise_tol, False
        self._u8_bufs: dict[int, np.ndarray] = {}
        if device == "cuda" and fixed:
            import onnxruntime as ort

            if trt_available(ort):
                from .compact import compact, specialize_u8_dynamic

                packed, classes = compact(data)
                self.session = open_ort_session(
                    specialize_u8_dynamic(packed, in_name="sr_bgr_u8", height=48),
                    device="cuda", label="text recognizer", cuda_heuristic=True,
                    trt=(model, "rec_u8_dyn_fp16_b64", "sr_bgr_u8:1x48x64x3", "sr_bgr_u8:32x48x320x3", "sr_bgr_u8:64x48x1024x3", 2048),
                )
                self._is_trt, self.rows, self.widths = True, _TRT_ROWS, _TRT_WIDTHS
                self._u8_bufs = {w: np.full((_TRT_ROWS, 48, w, 3), 128, np.uint8) for w in _TRT_WIDTHS}
                self._out_names = [o.name for o in self.session.get_outputs()]
        if not self._is_trt:
            self.session = open_ort_session(data, device=device, label="text recognizer", cuda_heuristic=(device == "cuda"))
            self.rows, self.widths = 16, ((160, 320, 640, 1024) if device == "cuda" else (128, 320, 640, 1024))
            classes = self.session.get_outputs()[0].shape[-1]

        self.name = self.session.get_inputs()[0].name
        self.vocab = ["", *self.session.get_modelmeta().custom_metadata_map["character"].splitlines(), " "]
        if len(self.vocab) != classes:
            raise RuntimeError("Incompatible recognizer alphabet")
        self.reset()

    def reset(self):
        self.pos_cache: OrderedDict[tuple[int, int, int, int], tuple[np.ndarray, _CachedReading]] = OrderedDict()
        self._pos_buckets: dict[tuple[int, int], list[tuple[int, int, int, int]]] = defaultdict(list)
        self._sig_cache: OrderedDict[tuple[int, int, bytes], list[tuple[np.ndarray, _CachedReading]]] = OrderedDict()
        self._region_cache: dict[tuple[int, int, int, int], OcrLine] = {}
        self.crops = self.misses = 0

    @staticmethod
    def _crop_sig(crop: np.ndarray) -> tuple[int, int, bytes]:
        h, w = crop.shape[:2]
        return (h, w, cv2.LUT(cv2.resize(crop, (12, 4), interpolation=cv2.INTER_AREA), _QUANT_LUT).tobytes())

    def _put_sig_cache(self, sig_key: tuple[int, int, bytes], crop: np.ndarray, reading: _CachedReading) -> None:
        bucket = self._sig_cache.get(sig_key)
        if bucket is None:
            self._sig_cache[sig_key] = [(crop, reading)]
        else:
            for i, (ex, _) in enumerate(bucket):
                if cv2.norm(crop, ex, cv2.NORM_INF) <= self.noise_tol:
                    bucket[i] = (crop, reading)
                    break
            else:
                if len(bucket) >= 4:
                    bucket.pop(0)
                bucket.append((crop, reading))
            self._sig_cache.move_to_end(sig_key)
        while len(self._sig_cache) > 4096:
            self._sig_cache.popitem(last=False)

    def _lookup_sig_cache(self, sig_key: tuple[int, int, bytes], view: np.ndarray) -> _CachedReading | None:
        for cand, rd in reversed(self._sig_cache.get(sig_key, ())):
            if cv2.norm(view, cand, cv2.NORM_INF) <= self.noise_tol:
                self._sig_cache.move_to_end(sig_key)
                return rd
        return None

    def _put_pos_cache(self, pk: tuple[int, int, int, int], crop: np.ndarray, rd: _CachedReading) -> None:
        is_new = pk not in self.pos_cache
        self.pos_cache[pk] = (crop, rd)
        self.pos_cache.move_to_end(pk)
        if is_new:
            self._pos_buckets[(pk[0] >> 4, pk[1] >> 4)].append(pk)

    def _lookup_pos_cache(self, bgr: np.ndarray, rect: Region, crop: np.ndarray, width: int, height: int) -> tuple[Region, _CachedReading] | None:
        pk = rect.xywh()
        if (prev := self.pos_cache.get(pk)) is not None and cv2.norm(crop, prev[0], cv2.NORM_INF) <= self.noise_tol:
            self.pos_cache.move_to_end(pk)
            return rect, prev[1]
        bx, by = rect.x >> 4, rect.y >> 4
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for ck in self._pos_buckets.get((bx + dx, by + dy), ()):
                    px, py, pw, ph = ck
                    if (
                        px - 3 <= rect.x and rect.right <= px + pw + 3
                        and abs(rect.x - px) <= 6 and abs(rect.y - py) <= 6 and abs(rect.w - pw) <= 16 and abs(rect.h - ph) <= 6
                        and px + pw <= width and py + ph <= height
                        and (entry := self.pos_cache.get(ck)) is not None
                        and cv2.norm(bgr[py : py + ph, px : px + pw], entry[0], cv2.NORM_INF) <= self.noise_tol
                    ):
                        self.pos_cache.move_to_end(ck)
                        return Region(px, py, pw, ph), entry[1]
        return None

    def prime(self):
        if self._is_trt:
            for b, w in ((1, 160), (32, 160), (1, 320), (32, 320), (64, 320), (32, 640), (16, 1024)):
                self.session.run(self._out_names, {self.name: np.full((b, 48, w, 3), 128, np.uint8)})
        else:
            self.session.run(None, {self.name: np.zeros((1, 3, 48, self.widths[0]), np.float32)})

    def _infer(self, images: list[np.ndarray], bucket_w: int) -> list[_CachedReading]:
        sws, ows = [], []
        if self._is_trt:
            buf = self._u8_bufs[bucket_w]
            for i, crop in enumerate(images):
                h, w = crop.shape[:2]
                sw = min(bucket_w, max(1, round(48 * w / h)))
                sws.append(sw)
                ows.append(w)
                dst = buf[i, :, :sw, :]
                cv2.resize(crop, (sw, 48), dst=dst, interpolation=cv2.INTER_LINEAR)
                if float(dst[::4, ::4, 1].mean()) < 125.0:
                    cv2.bitwise_not(dst, dst=dst)
                if sw < bucket_w:
                    buf[i, :, sw:, :] = 128
            vals, idxs = self.session.run(self._out_names, {self.name: buf[: len(images)]})
            score, best = vals[:, :, 0].astype(np.float32), idxs[:, :, 0]
            if best.shape[1] < 1 or best.min() < 0 or best.max() >= len(self.vocab):
                raise ValueError("Invalid character index")
        else:
            batch = np.zeros((len(images), 3, 48, bucket_w), np.float32)
            for i, crop in enumerate(images):
                h, w = crop.shape[:2]
                sw = min(bucket_w, max(1, round(48 * w / h)))
                sws.append(sw)
                ows.append(w)
                rz = cv2.resize(crop, (sw, 48), interpolation=cv2.INTER_LINEAR)
                if float(rz[::4, ::4, 1].mean()) < 125.0:
                    cv2.bitwise_not(rz, dst=rz)
                batch[i, :, :, :sw] = rz.transpose(2, 0, 1) * (1.0 / 127.5) - 1.0
            (res,) = self.session.run(None, {self.name: batch})
            if res.ndim != 3 or len(res) != len(images) or res.shape[-1] != len(self.vocab):
                raise RuntimeError("Unexpected recognizer output shape")
            best = np.argmax(res, axis=2)
            score = np.take_along_axis(res, best[:, :, None], axis=2)[:, :, 0]
        if not np.isfinite(score).all():
            raise RuntimeError("Non-finite recognizer confidence")
        return [_CachedReading(*decode_ctc_with_spans(r, p, self.vocab, rect=Region(0, 0, ow, 48), scaled_width=sw, bucket_width=bucket_w)) for r, p, sw, ow in zip(best, score, sws, ows, strict=True)]

    def _tile_region(self, r: Region) -> list[Region]:
        max_w, m = self.widths[-1], max(2, min(8, round(r.h * 0.16)))
        eff_h = max(1, r.h + 2 * m)
        if 48.0 * (r.w + 2 * m) <= 1.28 * max_w * eff_h:
            return [r]
        tw = max(96, int(max_w * eff_h / 48.0))
        step = max(48, tw - max(48, min(tw // 4, 5 * eff_h)))
        tiles, x = [], r.x
        while x < r.right:
            end = min(r.right, x + tw)
            tiles.append(Region(x, r.y, end - x, r.h))
            if end >= r.right:
                break
            x += step
        return tiles

    def __call__(self, bgr: np.ndarray, regions: Sequence[Region], *, dirty_rects: Sequence[Region] | None = None) -> list[OcrLine]:
        height, width = bgr.shape[:2]
        if len(regions) > 1024:
            raise ValueError("Too many text regions")
        reused: dict[Region, OcrLine] = {}
        active: list[Region] = []
        for r in regions:
            c = self._region_cache.get(r.xywh())
            if c is not None and dirty_rects is not None and (not dirty_rects or not any(r.right > d.x and r.x < d.right and r.bottom > d.y and r.y < d.bottom for d in dirty_rects)):
                reused[r] = c
            else:
                active.append(r)

        parent_tiles = [(r, self._tile_region(r)) for r in active]
        pending: dict[int, list[tuple[Region, Region, tuple[int, int, bytes], np.ndarray]]] = defaultdict(list)
        tile_res: dict[Region, tuple[Region, _CachedReading]] = {}

        for _, tiles in parent_tiles:
            for region in tiles:
                m = max(2, min(8, round(region.h * 0.16)))
                rect = region.expand(m, m, width, height)
                view = rect.crop(bgr)
                self.crops += 1
                if (hit := self._lookup_pos_cache(bgr, rect, view, width, height)) is not None:
                    tile_res[region] = hit
                    continue
                sig_key = self._crop_sig(view)
                if (sh := self._lookup_sig_cache(sig_key, view)) is not None:
                    tile_res[region] = (rect, sh)
                    self._put_pos_cache(rect.xywh(), np.ascontiguousarray(view), sh)
                    continue
                crop = np.ascontiguousarray(view)
                size = next((v for v in self.widths if v * 1.22 >= 48.0 * rect.w / max(1, rect.h)), self.widths[-1])
                pending[size].append((region, rect, sig_key, crop))

        # Coalesce tiny buckets (<= 4 crops) into the next wider non-empty bucket to avoid
        # redundant GPU launch/sync overhead while preserving exact per-crop scaled widths.
        if self._is_trt and len(pending) > 1:
            active_sizes = sorted(pending)
            for idx_s in range(len(active_sizes) - 1):
                s_lo, s_hi = active_sizes[idx_s], active_sizes[idx_s + 1]
                if len(pending[s_lo]) <= 4 and len(pending[s_lo]) + len(pending[s_hi]) <= self.rows:
                    pending[s_hi].extend(pending.pop(s_lo))

        for size, items in pending.items():
            for n in range(0, len(items), self.rows):
                block = items[n : n + self.rows]
                self.misses += len(block)
                for (region, rect, sig_key, crop), rd in zip(block, self._infer([it[3] for it in block], size), strict=True):
                    tile_res[region] = (rect, rd)
                    self._put_pos_cache(rect.xywh(), crop, rd)
                    self._put_sig_cache(sig_key, crop, rd)

        while len(self.pos_cache) > 2048:
            old_pk, _ = self.pos_cache.popitem(last=False)
            bkey = (old_pk[0] >> 4, old_pk[1] >> 4)
            if (b := self._pos_buckets.get(bkey)) is not None:
                if old_pk in b:
                    b.remove(old_pk)
                if not b:
                    del self._pos_buckets[bkey]

        fresh: dict[Region, OcrLine] = {}
        for parent, tiles in parent_tiles:
            chunks = [OcrLine(t, rd.text, rd.confidence, tuple(CharSpan(rect.x + sp.x0, rect.x + sp.x1) for sp in rd.rel_spans)) for t in tiles for rect, rd in (tile_res[t],)]
            fresh[parent] = OcrLine(parent, chunks[0].text, chunks[0].confidence, chunks[0].char_spans) if len(chunks) == 1 else stitch_tiled_lines(parent, chunks)

        out = [reused.get(r, fresh.get(r)) for r in regions]
        self._region_cache = {r.xywh(): ln for r, ln in zip(regions, out, strict=True)}  # type: ignore[misc]
        return out  # type: ignore[return-value]
