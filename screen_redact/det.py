"""Stage 1: Native 1:1 4x4 dirty-tile neural text-line detector (PP-OCRv5_det_mobile)."""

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
_FULL_W = 1920
_FULL_H = 1088
_TILES_1440P = tuple(
    (tx, ty, _TILE_W, _TILE_H)
    for ty in (0, 320, 672, 1024)
    for tx in (0, 608, 1216, 1856)
)
_DILATION_KERNEL = np.ones((2, 2), np.uint8)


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
                if box.y > cur.bottom + 4:
                    continue
                iy = min(cur.bottom, box.bottom) - max(cur.y, box.y)
                min_h = min(cur.h, box.h)
                if iy <= 0 or iy < 0.5 * min_h:
                    continue
                if abs(cur.cy - box.cy) > 0.35 * max(cur.h, box.h):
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

        import onnxruntime as ort

        self.device = device
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1 if device == "cuda" else 4
        opts.inter_op_num_threads = 1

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

        def _make_session():
            s = ort.InferenceSession(data, opts, providers=providers)
            if device == "cuda":
                s.disable_fallback()
                if s.get_providers()[0] != "CUDAExecutionProvider":
                    raise RuntimeError("GPU session unavailable for text detector")
            return s

        # Dedicated sessions per fixed shape so cuDNN never re-searches on shape switches.
        self.tile1_session = _make_session()
        self.tile2_session = _make_session() if device == "cuda" else self.tile1_session
        self.tile4_session = _make_session() if device == "cuda" else self.tile1_session
        self.full_session = _make_session() if device == "cuda" else self.tile1_session
        self.input_name = self.tile1_session.get_inputs()[0].name
        self.thresh = thresh
        self.box_thresh = box_thresh
        self.unclip_ratio = unclip_ratio
        self.noise_tol = noise_tol
        self.last_dirty_tiles = 0
        self.last_dirty_rects: list[Region] = []
        self.reset()

    def reset(self):
        self._tile_pixels: dict[int, np.ndarray] = {}
        self._tile_boxes: dict[int, list[Region]] = {}
        self.tiles_run = 0
        self.tiles_skipped = 0
        self.last_dirty_tiles = 0
        self.last_dirty_rects = []

    def prime(self):
        self.tile1_session.run(
            None, {self.input_name: np.zeros((1, 3, _TILE_H, _TILE_W), dtype=np.float32)}
        )
        if self.device == "cuda":
            self.tile2_session.run(
                None, {self.input_name: np.zeros((2, 3, _TILE_H, _TILE_W), dtype=np.float32)}
            )
            self.tile4_session.run(
                None, {self.input_name: np.zeros((4, 3, _TILE_H, _TILE_W), dtype=np.float32)}
            )
            self.full_session.run(
                None, {self.input_name: np.zeros((1, 3, _FULL_H, _FULL_W), dtype=np.float32)}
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
        self, prob_map: np.ndarray, width: int, height: int, ox: int = 0, oy: int = 0
    ) -> list[Region]:
        pred = prob_map[:height, :width]
        mask = (pred > self.thresh).astype(np.uint8)
        mask = cv2.dilate(mask, _DILATION_KERNEL)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[Region] = []
        for cnt in contours[:1000]:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 4 or h < 4:
                continue
            score = float(pred[y : y + h, x : x + w].mean())
            if score < self.box_thresh:
                continue
            dist = (w * h * self.unclip_ratio) / (2.0 * (w + h))
            dx = max(2, round(dist))
            dy = max(2, round(dist * 0.9))
            x0 = max(0, x - dx)
            y0 = max(0, y - dy)
            x1 = min(width, x + w + dx)
            y1 = min(height, y + h + dy)
            rw, rh = x1 - x0, y1 - y0
            if rw >= 4 and rh >= 6:
                boxes.append(Region(ox + x0, oy + y0, rw, rh))
        return boxes

    def _detect_tiles(self, tile_views: list[np.ndarray], indices: list[int]):
        i = 0
        while i < len(indices):
            rem = len(indices) - i
            if rem >= 4 and self.device == "cuda":
                chunk = indices[i : i + 4]
                blob = cv2.dnn.blobFromImages(
                    [tile_views[idx] for idx in chunk],
                    scalefactor=1.0 / 127.5,
                    mean=(127.5, 127.5, 127.5),
                    swapRB=False,
                    crop=False,
                )
                (out,) = self.tile4_session.run(None, {self.input_name: blob})
                for slot, idx in enumerate(chunk):
                    tx, ty, tw, th = _TILES_1440P[idx]
                    self._tile_boxes[idx] = self._postprocess(
                        out[slot, 0], tw, th, ox=tx, oy=ty
                    )
                    self._tile_pixels[idx] = tile_views[idx].copy()
                self.tiles_run += 4
                i += 4
            elif rem >= 2 and self.device == "cuda":
                a, b = indices[i], indices[i + 1]
                blob = cv2.dnn.blobFromImages(
                    [tile_views[a], tile_views[b]],
                    scalefactor=1.0 / 127.5,
                    mean=(127.5, 127.5, 127.5),
                    swapRB=False,
                    crop=False,
                )
                (out,) = self.tile2_session.run(None, {self.input_name: blob})
                for slot, idx in enumerate((a, b)):
                    tx, ty, tw, th = _TILES_1440P[idx]
                    self._tile_boxes[idx] = self._postprocess(
                        out[slot, 0], tw, th, ox=tx, oy=ty
                    )
                    self._tile_pixels[idx] = tile_views[idx].copy()
                self.tiles_run += 2
                i += 2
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
                (out,) = self.tile1_session.run(None, {self.input_name: blob})
                self._tile_boxes[idx] = self._postprocess(
                    out[0, 0], tw, th, ox=tx, oy=ty
                )
                self._tile_pixels[idx] = tile_views[idx].copy()
                self.tiles_run += 1
                i += 1

    def __call__(self, bgr: np.ndarray) -> list[Region]:
        h, w = bgr.shape[:2]
        if (w, h) != (2560, 1440):
            self.last_dirty_tiles = 1
            self.last_dirty_rects = [Region(0, 0, w, h)]
            tensor = self._preprocess_one(bgr)
            (out,) = self.tile1_session.run(None, {self.input_name: tensor})
            return sorted(self._postprocess(out[0, 0], w, h), key=lambda p: (p.y, p.x))

        dirty: list[int] = []
        tile_views: list[np.ndarray] = []
        for idx, (tx, ty, tw, th) in enumerate(_TILES_1440P):
            view = bgr[ty : ty + th, tx : tx + tw]
            tile_views.append(view)
            prev = self._tile_pixels.get(idx)
            if prev is not None:
                max_diff = cv2.norm(view, prev, cv2.NORM_INF)
                if max_diff <= self.noise_tol:
                    self.tiles_skipped += 1
                    continue
                if max_diff <= 32:
                    # Reject 1-5 pixel HDMI 4:2:2 chroma/quantization twinkles while immediately
                    # catching any real text stroke or UI edit (>= 6 changed pixels or diff > 32).
                    diff = cv2.absdiff(view, prev)
                    if int(np.count_nonzero(diff.max(axis=2) > self.noise_tol)) < 6:
                        self.tiles_skipped += 1
                        continue
            dirty.append(idx)

        self.last_dirty_tiles = len(dirty)
        if len(dirty) >= 10:
            self.tiles_run += 16
            self.last_dirty_rects = [Region(0, 0, w, h)]
            # Detect at 1920x1088 (0.75x) for ~2x faster full-screen scrolling while rec crops
            # from native 2560x1440 pixels.
            small = cv2.resize(bgr, (_FULL_W, _FULL_H), interpolation=cv2.INTER_LINEAR)
            tensor = cv2.dnn.blobFromImage(
                small,
                scalefactor=1.0 / 127.5,
                mean=(127.5, 127.5, 127.5),
                swapRB=False,
                crop=False,
            )
            (out,) = self.full_session.run(None, {self.input_name: tensor})
            sx = w / float(_FULL_W)
            sy = h / float(_FULL_H)
            raw_boxes = self._postprocess(out[0, 0], _FULL_W, _FULL_H)
            full_boxes: list[Region] = []
            for b in raw_boxes:
                x0 = max(0, min(w - 4, int(b.x * sx)))
                y0 = max(0, min(h - 6, int(b.y * sy)))
                x1 = max(x0 + 4, min(w, int(np.ceil(b.right * sx))))
                y1 = max(y0 + 6, min(h, int(np.ceil(b.bottom * sy))))
                full_boxes.append(Region(x0, y0, x1 - x0, y1 - y0))
            full_boxes = merge_overlapping_regions(full_boxes)
            for idx, (tx, ty, tw, th) in enumerate(_TILES_1440P):
                self._tile_pixels[idx] = tile_views[idx].copy()
                self._tile_boxes[idx] = [
                    b
                    for b in full_boxes
                    if b.right > tx and b.x < tx + tw and b.bottom > ty and b.y < ty + th
                ]
            return full_boxes

        self.last_dirty_rects = [
            Region(*_TILES_1440P[idx]) for idx in dirty
        ]
        if dirty:
            self._detect_tiles(tile_views, dirty)

        combined: list[Region] = []
        for idx in range(len(_TILES_1440P)):
            combined.extend(self._tile_boxes.get(idx, ()))
        return merge_overlapping_regions(combined)
