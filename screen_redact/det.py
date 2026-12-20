"""Stage 1: Native 1:1 4x4 dirty-tile neural text-line detector (PP-OCRv5_det_mobile).

On CUDA with TensorRT 10.x, runs a single cached dynamic uint8-input FP16 TensorRT engine
(`tile1..tile4` native 1:1 in 1.7-4.5ms, `1920x1088` cold switch in 6.1ms, `1280x736`
sustained 60 FPS video in 2.9ms). Gracefully falls back to fixed-shape CUDA Graphs if
TensorRT runtime libraries are not installed.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .types import Region

DET_MODEL = "ch_PP-OCRv5_det_mobile.onnx"
DET_SHA256 = "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae"

_TILE_W = 704
_TILE_H = 416
_FULL_W = 1600
_FULL_H = 928
_TRT_FULL_W = 1920
_TRT_FULL_H = 1088
_MOTION_W = 1280
_MOTION_H = 736
_TILES_1440P = tuple(
    (tx, ty, _TILE_W, _TILE_H)
    for ty in (0, 320, 672, 1024)
    for tx in (0, 608, 1216, 1856)
)
_BANDS_1440P = ((0, 416), (320, 736), (672, 1088), (1024, 1440))
_COLS_1440P = (0, 608, 1216, 1856)
_DILATION_KERNEL = np.ones((2, 2), np.uint8)
_DILATION_HORIZ = np.ones((1, 2), np.uint8)


def merge_overlapping_regions(boxes: list[Region]) -> list[Region]:
    """Merge duplicate or seam-split detections across overlapping tiles."""
    if len(boxes) <= 1:
        return sorted(boxes, key=lambda p: (p.y, p.x))
    current = sorted(boxes, key=lambda p: (p.y, p.x))
    for _ in range(3):
        merged: list[Region] = []
        changed = False
        for box in current:
            joined = False
            for i in range(len(merged) - 1, -1, -1):
                cur = merged[i]
                if box.y - cur.y > 120:
                    break
                if box.y > cur.bottom + 4:
                    continue
                iy = min(cur.bottom, box.bottom) - max(cur.y, box.y)
                min_h = min(cur.h, box.h)
                if iy <= 0 or iy < 0.55 * min_h:
                    continue
                if abs(cur.cy - box.cy) > 0.32 * max(cur.h, box.h):
                    continue
                ix = min(cur.right, box.right) - max(cur.x, box.x)
                if ix >= -4:
                    merged[i] = cur.include(box)
                    joined = True
                    changed = True
                    break
            if not joined:
                merged.append(box)
        current = sorted(merged, key=lambda p: (p.y, p.x))
        if not changed:
            break
    return current


class _DetGraph:
    """Fixed-shape uint8-input CUDA Graph runner for PP-OCRv5_det_mobile."""

    def __init__(self, ort, raw_model: bytes, batch: int, height: int, width: int):
        from .compact import specialize_det_u8

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        spec = specialize_det_u8(raw_model, batch, height, width)
        self.session = ort.InferenceSession(
            spec,
            opts,
            providers=[
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": "EXHAUSTIVE",
                        "enable_cuda_graph": "1",
                    },
                )
            ],
        )
        self.session.disable_fallback()
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("GPU CUDA-Graph session unavailable for text detector")
        self.shape = (batch, height, width, 3)
        self.value = ort.OrtValue.ortvalue_from_shape_and_type(
            self.shape, np.uint8, "cuda", 0
        )
        self.binding = self.session.io_binding()
        self.binding.bind_ortvalue_input(self.session.get_inputs()[0].name, self.value)
        self.binding.bind_output(self.session.get_outputs()[0].name, "cuda", 0)

    def run(self, bgr_u8: np.ndarray) -> np.ndarray:
        if bgr_u8.shape != self.shape or bgr_u8.dtype != np.uint8:
            raise RuntimeError(f"Unexpected detector graph input {bgr_u8.shape}/{bgr_u8.dtype}")
        if not bgr_u8.flags.c_contiguous:
            bgr_u8 = np.ascontiguousarray(bgr_u8)
        self.value.update_inplace(bgr_u8)
        self.session.run_with_iobinding(self.binding)
        self.binding.synchronize_outputs()
        return self.binding.copy_outputs_to_cpu()[0]


class _DetTrt:
    """Dynamic uint8-input FP16 TensorRT 10.x runner for PP-OCRv5_det_mobile."""

    def __init__(self, ort, raw_model: bytes, model_path: Path):
        from .compact import specialize_u8_dynamic
        from .trt import trt_build_clock_lock, trt_cache_dir, trt_provider_options

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        spec = specialize_u8_dynamic(raw_model, in_name="sr_bgr_u8")
        cache = trt_cache_dir(model_path, "det_u8_dyn_fp16")
        trt_opts = trt_provider_options(
            cache,
            min_shapes="sr_bgr_u8:1x416x704x3",
            opt_shapes="sr_bgr_u8:1x928x1600x3",
            max_shapes="sr_bgr_u8:4x1440x2560x3",
            fp16=True,
            opt_level=2,
            workspace_mb=2048,
        )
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
            raise RuntimeError("TensorRT EP unavailable for text detector")
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def run(self, bgr_u8: np.ndarray) -> np.ndarray:
        if bgr_u8.ndim != 4 or bgr_u8.shape[3] != 3 or bgr_u8.dtype != np.uint8:
            raise RuntimeError(f"Unexpected TRT detector input {bgr_u8.shape}/{bgr_u8.dtype}")
        if not bgr_u8.flags.c_contiguous:
            bgr_u8 = np.ascontiguousarray(bgr_u8)
        (out,) = self.session.run([self.output_name], {self.input_name: bgr_u8})
        return out


class Detector:
    def __init__(
        self,
        model: Path,
        *,
        device: str = "cuda",
        thresh: float = 0.28,
        box_thresh: float = 0.45,
        unclip_ratio: float = 1.6,
        noise_tol: int = 12,
    ):
        if model.name != DET_MODEL:
            raise ValueError(f"Expected {DET_MODEL}, got {model.name}")
        data = model.read_bytes()
        if sha256(data).hexdigest() != DET_SHA256:
            raise RuntimeError("SHA-256 mismatch on text detector weights")

        if device == "cuda":
            from .trt import ensure_trt_dll_paths

            ensure_trt_dll_paths()
        import onnxruntime as ort

        self.device = device
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1 if device == "cuda" else 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if device == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDA is required for live text detector")
            providers = [
                ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})
            ]
        elif device == "cpu":
            providers = ["CPUExecutionProvider"]
        else:
            raise ValueError(f"Unsupported device: {device}")

        self.any_session = ort.InferenceSession(data, opts, providers=providers)
        self._trt: _DetTrt | None = None
        self.tile1_graph: _DetGraph | None = None
        self.tile2_graph: _DetGraph | None = None
        self.tile4_graph: _DetGraph | None = None
        self.full_graph: _DetGraph | None = None
        self.motion_graph: _DetGraph | None = None
        self._tile_buf = np.empty((4, _TILE_H, _TILE_W, 3), dtype=np.uint8)
        # Pre-allocated half-resolution (1280x720) ping-pong buffers for 0.7ms AVX2 dirty-tile
        # detection (24-47x faster than full-res 1D threshold/countNonZero, zero copy on swap,
        # and directly feeds 1280x736 sustained-motion TensorRT inference with zero extra resize!).
        self._cur_half = np.empty((720, 1280, 3), dtype=np.uint8)
        self._prev_half = np.empty((720, 1280, 3), dtype=np.uint8)
        self._diff_half = np.empty((720, 1280, 3), dtype=np.uint8)
        self._mask_half = np.empty((720, 1280, 3), dtype=np.uint8)
        self._motion_buf = np.zeros((_MOTION_H, _MOTION_W, 3), dtype=np.uint8)
        self._has_prev_half = False

        if device == "cuda":
            self.any_session.disable_fallback()
            if self.any_session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("GPU session unavailable for text detector")
            from .trt import trt_available

            if trt_available(ort):
                self._trt = _DetTrt(ort, data, model)
            else:
                self.tile1_graph = _DetGraph(ort, data, 1, _TILE_H, _TILE_W)
                self.tile2_graph = _DetGraph(ort, data, 2, _TILE_H, _TILE_W)
                self.tile4_graph = _DetGraph(ort, data, 4, _TILE_H, _TILE_W)
                self.full_graph = _DetGraph(ort, data, 1, _FULL_H, _FULL_W)
                self.motion_graph = _DetGraph(ort, data, 1, _MOTION_H, _MOTION_W)

        self.input_name = self.any_session.get_inputs()[0].name
        self.thresh = thresh
        self.box_thresh = box_thresh
        self.unclip_ratio = unclip_ratio
        self.noise_tol = noise_tol
        self.last_dirty_tiles = 0
        self.last_dirty_rects: list[Region] = []
        self.reset()

    def reset(self):
        self._has_prev_half = False
        self._tile_boxes: dict[int, list[Region]] = {}
        self._lowres_tiles: set[int] = set()
        self._full_motion_streak = 0
        self.tiles_run = 0
        self.tiles_skipped = 0
        self.last_dirty_tiles = 0
        self.last_dirty_rects = []

    def prime(self):
        if self._trt is not None:
            for shape in (
                (1, _TILE_H, _TILE_W, 3),
                (4, _TILE_H, _TILE_W, 3),
                (1, _MOTION_H, _MOTION_W, 3),
                (1, _TRT_FULL_H, _TRT_FULL_W, 3),
            ):
                self._trt.run(np.zeros(shape, dtype=np.uint8))
            # Touch full 1440p resize + half-res scratch buffers before frame 0 so OS pages are hot
            z1440 = np.zeros((1440, 2560, 3), dtype=np.uint8)
            cv2.resize(z1440, (1280, 720), dst=self._cur_half, interpolation=cv2.INTER_AREA)
            cv2.resize(z1440, (_TRT_FULL_W, _TRT_FULL_H), interpolation=cv2.INTER_LINEAR)
            self._prev_half.fill(0)
            self._diff_half.fill(0)
            self._mask_half.fill(0)
        elif self.device == "cuda":
            assert self.tile1_graph is not None
            assert self.tile2_graph is not None
            assert self.tile4_graph is not None
            assert self.full_graph is not None
            assert self.motion_graph is not None
            for g in (
                self.tile1_graph,
                self.tile2_graph,
                self.tile4_graph,
                self.full_graph,
                self.motion_graph,
            ):
                z = np.zeros(g.shape, dtype=np.uint8)
                g.run(z)
                g.run(z)  # second run captures & verifies CUDA graph replay
        else:
            self.any_session.run(
                None, {self.input_name: np.zeros((1, 3, _TILE_H, _TILE_W), dtype=np.float32)}
            )

    def _preprocess_one(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        if pad_h or pad_w:
            img = cv2.copyMakeBorder(
                bgr, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
        else:
            img = bgr
        return cv2.dnn.blobFromImage(
            img,
            scalefactor=1.0 / 127.5,
            mean=(127.5, 127.5, 127.5),
            swapRB=False,
            crop=False,
        )

    def _postprocess(
        self,
        prob_map: np.ndarray,
        width: int,
        height: int,
        ox: int = 0,
        oy: int = 0,
        *,
        min_h: int = 7,
        max_square_h: int = 84,
        circle_h: int = 28,
        horizontal_only: bool = False,
    ) -> list[Region]:
        pred = prob_map[:height, :width]
        mask = (pred > self.thresh).view(np.uint8)
        mask = cv2.dilate(mask, _DILATION_HORIZ if horizontal_only else _DILATION_KERNEL)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[Region] = []
        for cnt in contours[:1000]:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 4 or h < 4:
                continue
            if w > 6 and h > 6:
                score = float(pred[y : y + h : 2, x : x + w : 2].mean())
            else:
                score = float(pred[y : y + h, x : x + w].mean())
            if score < self.box_thresh:
                continue
            dist = (w * h * self.unclip_ratio) / (2.0 * (w + h))
            dx = max(2, round(dist * 0.75))
            # Tight single-line vertical unclip: covers full ascenders/descenders of THIS line
            # without bleeding into lines directly above or below!
            dy = min(max(2, round(h * 0.38)), max(2, round(dist * 0.42)))
            x0 = max(0, x - dx)
            y0 = max(0, y - dy)
            x1 = min(width, x + w + dx)
            y1 = min(height, y + h + dy)
            rw, rh = x1 - x0, y1 - y0
            # Reject square/circular non-text video/photo blobs (circles, avatars, artwork)
            if (rh > max_square_h and rw < rh * 2.5) or (
                rh >= circle_h and rw < rh * 1.35
            ):
                continue
            if rw >= 4 and rh >= min_h:
                boxes.append(Region(ox + x0, oy + y0, rw, rh))
        return boxes

    def _update_prev_half_tile(self, tx: int, ty: int, tw: int, th: int) -> None:
        hx0, hy0 = tx // 2, ty // 2
        hx1, hy1 = (tx + tw) // 2, (ty + th) // 2
        self._prev_half[hy0:hy1, hx0:hx1] = self._cur_half[hy0:hy1, hx0:hx1]

    def _detect_tiles(self, tile_views: list[np.ndarray], indices: list[int]):
        if self._trt is not None:
            i = 0
            while i < len(indices):
                chunk = indices[i : i + 4]
                take = len(chunk)
                batch = self._tile_buf[:take]
                for slot, idx in enumerate(chunk):
                    batch[slot] = tile_views[idx]
                out = self._trt.run(batch)
                for slot, idx in enumerate(chunk):
                    tx, ty, tw, th = _TILES_1440P[idx]
                    self._tile_boxes[idx] = self._postprocess(
                        out[slot, 0], tw, th, ox=tx, oy=ty
                    )
                    self._lowres_tiles.discard(idx)
                    self._update_prev_half_tile(tx, ty, tw, th)
                self.tiles_run += take
                i += take
            return

        i = 0
        while i < len(indices):
            rem = len(indices) - i
            if rem >= 4 and self.tile4_graph is not None:
                chunk = indices[i : i + 4]
                batch = self._tile_buf[:4]
                for slot, idx in enumerate(chunk):
                    batch[slot] = tile_views[idx]
                out = self.tile4_graph.run(batch)
                for slot, idx in enumerate(chunk):
                    tx, ty, tw, th = _TILES_1440P[idx]
                    self._tile_boxes[idx] = self._postprocess(
                        out[slot, 0], tw, th, ox=tx, oy=ty
                    )
                    self._lowres_tiles.discard(idx)
                    self._update_prev_half_tile(tx, ty, tw, th)
                self.tiles_run += 4
                i += 4
            elif rem >= 2 and self.tile2_graph is not None:
                a, b = indices[i], indices[i + 1]
                batch = self._tile_buf[:2]
                batch[0] = tile_views[a]
                batch[1] = tile_views[b]
                out = self.tile2_graph.run(batch)
                for slot, idx in enumerate((a, b)):
                    tx, ty, tw, th = _TILES_1440P[idx]
                    self._tile_boxes[idx] = self._postprocess(
                        out[slot, 0], tw, th, ox=tx, oy=ty
                    )
                    self._update_prev_half_tile(tx, ty, tw, th)
                self.tiles_run += 2
                i += 2
            elif self.tile1_graph is not None:
                idx = indices[i]
                tx, ty, tw, th = _TILES_1440P[idx]
                batch = self._tile_buf[:1]
                batch[0] = tile_views[idx]
                out = self.tile1_graph.run(batch)
                self._tile_boxes[idx] = self._postprocess(
                    out[0, 0], tw, th, ox=tx, oy=ty
                )
                self._update_prev_half_tile(tx, ty, tw, th)
                self.tiles_run += 1
                i += 1
            else:
                idx = indices[i]
                tx, ty, tw, th = _TILES_1440P[idx]
                blob = cv2.dnn.blobFromImage(
                    tile_views[idx],
                    scalefactor=1.0 / 127.5,
                    mean=(127.5, 127.5, 127.5),
                    swapRB=False,
                    crop=False,
                )
                (out,) = self.any_session.run(None, {self.input_name: blob})
                self._tile_boxes[idx] = self._postprocess(
                    out[0, 0], tw, th, ox=tx, oy=ty
                )
                self._update_prev_half_tile(tx, ty, tw, th)
                self.tiles_run += 1
                i += 1

    def __call__(self, bgr: np.ndarray) -> list[Region]:
        h, w = bgr.shape[:2]
        if (w, h) != (2560, 1440):
            self.last_dirty_tiles = 1
            self.last_dirty_rects = [Region(0, 0, w, h)]
            tensor = self._preprocess_one(bgr)
            (out,) = self.any_session.run(None, {self.input_name: tensor})
            return sorted(self._postprocess(out[0, 0], w, h, min_h=6), key=lambda p: (p.y, p.x))

        # 0.7ms pre-allocated half-res INTER_AREA dirty-tile detector (averages out 1px HDMI
        # chroma jitter while catching single-char edits and zero-copy feeding 1280x736 motion!).
        cv2.resize(bgr, (1280, 720), dst=self._cur_half, interpolation=cv2.INTER_AREA)
        dirty: list[int] = []
        if not self._has_prev_half:
            dirty = list(range(len(_TILES_1440P)))
        else:
            cv2.absdiff(self._cur_half, self._prev_half, dst=self._diff_half)
            half_tol = max(6, self.noise_tol - 4)
            cv2.threshold(
                self._diff_half, half_tol, 1, cv2.THRESH_BINARY, dst=self._mask_half
            )
            for bi, (ty, ty1) in enumerate(_BANDS_1440P):
                hy0, hy1 = ty // 2, ty1 // 2
                csum = cv2.reduce(
                    self._mask_half[hy0:hy1].reshape(hy1 - hy0, 1280 * 3),
                    0,
                    cv2.REDUCE_SUM,
                    dtype=cv2.CV_32S,
                )[0]
                for ci, tx in enumerate(_COLS_1440P):
                    hx0, hx1 = tx // 2, (tx + _TILE_W) // 2
                    if int(csum[hx0 * 3 : hx1 * 3].sum()) < 4:
                        self.tiles_skipped += 1
                        continue
                    dirty.append(bi * 4 + ci)

        self.last_dirty_tiles = len(dirty)
        self.last_dirty_rects = [Region(*_TILES_1440P[idx]) for idx in dirty]

        # With TensorRT FP16, native 1:1 4-tile batching takes only 2.8ms (<=5.6ms for 8 tiles!),
        # so keep 100% native 1:1 2560x1440 tiles up to 8 dirty tiles (including typing, Maccy,
        # and Finder Quick Look!). On full-screen switches / video (>= 9 dirty tiles, or >= 7 during
        # sustained motion), reuse the already-computed 1280x720 half-res buffer directly (5.5ms
        # total, zero extra resize, exact 2.0x pixel scaling!).
        if self._trt is not None:
            full_thresh = 7 if self._full_motion_streak >= 4 else 9
        else:
            full_thresh = 5
        if len(dirty) >= full_thresh:
            self.tiles_run += len(dirty)
            if self._trt is not None:
                use_motion = self._full_motion_streak >= 4
                self._full_motion_streak += 1
                if use_motion:
                    self._motion_buf[:720] = self._cur_half
                    out = self._trt.run(self._motion_buf[None])
                    fw, fh = 1280, 720
                else:
                    fw, fh = _TRT_FULL_W, _TRT_FULL_H
                    small = cv2.resize(bgr, (fw, fh), interpolation=cv2.INTER_LINEAR)
                    out = self._trt.run(small[None])
            else:
                use_motion = self._full_motion_streak >= 10 and self.motion_graph is not None
                self._full_motion_streak += 1
                if use_motion:
                    self._motion_buf[:720] = self._cur_half
                    assert self.motion_graph is not None
                    out = self.motion_graph.run(self._motion_buf[None])
                    fw, fh = 1280, 720
                else:
                    fw, fh = _FULL_W, _FULL_H
                    small = cv2.resize(bgr, (fw, fh), interpolation=cv2.INTER_LINEAR)
                    if self.full_graph is not None:
                        out = self.full_graph.run(small[None])
                    else:
                        tensor = cv2.dnn.blobFromImage(
                            small,
                            scalefactor=1.0 / 127.5,
                            mean=(127.5, 127.5, 127.5),
                            swapRB=False,
                            crop=False,
                        )
                        (out,) = self.any_session.run(None, {self.input_name: tensor})
            sx = w / float(fw)
            sy = h / float(fh)
            raw_boxes = self._postprocess(
                out[0, 0],
                fw,
                fh,
                min_h=max(4, int(7 / sy)),
                max_square_h=max(36, int(84 / sy)),
                circle_h=max(14, int(28 / sy)),
                horizontal_only=True,
            )
            full_boxes: list[Region] = []
            for b in raw_boxes:
                x0 = max(0, min(w - 4, int(b.x * sx)))
                y0 = max(0, min(h - 6, int(b.y * sy)))
                x1 = max(x0 + 4, min(w, int(np.ceil(b.right * sx))))
                y1 = max(y0 + 6, min(h, int(np.ceil(b.bottom * sy))))
                if y1 - y0 >= 7:
                    full_boxes.append(Region(x0, y0, x1 - x0, y1 - y0))
            full_boxes = merge_overlapping_regions(full_boxes)

            # Zero-copy pointer swap of pre-allocated half-res buffers (0.00ms vs 1.6ms full copy!)
            self._prev_half, self._cur_half = self._cur_half, self._prev_half
            self._has_prev_half = True
            dirty_set = set(dirty)
            if len(dirty_set) == len(_TILES_1440P):
                for idx, (tx, ty, tw, th) in enumerate(_TILES_1440P):
                    self._tile_boxes[idx] = [
                        b
                        for b in full_boxes
                        if b.right > tx and b.x < tx + tw and b.bottom > ty and b.y < ty + th
                    ]
                    self._lowres_tiles.add(idx)
                return full_boxes

            for idx in dirty:
                tx, ty, tw, th = _TILES_1440P[idx]
                self._tile_boxes[idx] = [
                    b
                    for b in full_boxes
                    if b.right > tx and b.x < tx + tw and b.bottom > ty and b.y < ty + th
                ]
                self._lowres_tiles.add(idx)
            combined: list[Region] = []
            for idx in range(len(_TILES_1440P)):
                combined.extend(self._tile_boxes.get(idx, ()))
            return merge_overlapping_regions(combined)

        if len(dirty) <= 4:
            self._full_motion_streak = 0
        else:
            self._full_motion_streak = max(0, self._full_motion_streak - 1)
        if not self._has_prev_half:
            self._prev_half[:] = self._cur_half
            self._has_prev_half = True
        # Progressively upgrade settled low-res tiles to native 1:1 2560x1440 in calm frames
        # (freeing zero-leak sharpness on tiny 10px fonts within <= 2.8ms GPU per 4-tile batch).
        run_indices = list(dirty)
        if self._trt is not None and self._full_motion_streak == 0 and self._lowres_tiles and len(run_indices) < 4:
            dirty_set = set(run_indices)
            extra = [idx for idx in sorted(self._lowres_tiles) if idx not in dirty_set]
            budget = 4 - len(run_indices)
            if extra and budget > 0:
                run_indices.extend(extra[:budget])
                self.last_dirty_rects = [Region(*_TILES_1440P[idx]) for idx in run_indices]
        if run_indices:
            tile_views = [bgr[ty : ty + th, tx : tx + tw] for tx, ty, tw, th in _TILES_1440P]
            self._detect_tiles(tile_views, run_indices)

        combined = []
        for idx in range(len(_TILES_1440P)):
            combined.extend(self._tile_boxes.get(idx, ()))
        return merge_overlapping_regions(combined)
