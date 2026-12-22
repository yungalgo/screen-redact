"""Stage 1: Native 1:1 4x4 dirty-tile neural text-line detector (PP-OCRv5_det_mobile)."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .trt import open_ort_session, trt_available
from .types import Region

DET_MODEL = "ch_PP-OCRv5_det_mobile.onnx"
DET_SHA256 = "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae"

_TILE_W, _TILE_H = 704, 416
_FULL_W, _FULL_H = 1600, 928
_TRT_FULL_W, _TRT_FULL_H = 1920, 1088
_BANDS_1440P = ((0, 416), (320, 736), (672, 1088), (1024, 1440))
_COLS_1440P = (0, 608, 1216, 1856)
_TILES_1440P = tuple((tx, ty, _TILE_W, _TILE_H) for ty, _ in _BANDS_1440P for tx in _COLS_1440P)
# Exact disjoint 4x4 ownership partition of 2560x1440 (each 640x360 cell lies strictly inside its 704x416 tile).
_CELLS_1440P = tuple((ci * 640, bi * 360, 640, 360) for bi in range(4) for ci in range(4))
_DIL_K = np.ones((2, 2), np.uint8)
_DIL_H = np.ones((1, 2), np.uint8)


def _intersects_cell(b: Region, cell: tuple[int, int, int, int]) -> bool:
    cx, cy, cw, ch = cell
    return b.right > cx and b.x < cx + cw and b.bottom > cy and b.y < cy + ch


def _intersects_any_cell(b: Region, cells: list[tuple[int, int, int, int]]) -> bool:
    return any(_intersects_cell(b, c) for c in cells)


def merge_overlapping_regions(boxes: list[Region]) -> list[Region]:
    """Merge duplicate or seam-split detections across overlapping tiles via flat tuple sweep."""
    if len(boxes) <= 1:
        return sorted(boxes, key=lambda p: (p.y, p.x))
    cur = sorted(((b.x, b.y, b.right, b.bottom, b.h, b.cy) for b in boxes), key=lambda t: (t[1], t[0]))
    for _ in range(3):
        merged: list[list[float]] = []
        changed, max_h = False, 0
        for bx, by, br, bb, bh, bcy in cur:
            joined, lim = False, max_h + 4
            for m in reversed(merged):
                my = m[1]
                if by - my > lim:
                    break
                mb = m[3]
                if by > mb + 4:
                    continue
                iy = (min(bb, mb)) - (max(by, my))
                mh = m[4]
                if iy <= 0 or iy < 0.55 * (min(bh, mh)) or abs(m[5] - bcy) > 0.32 * (max(bh, mh)):
                    continue
                if (min(br, m[2])) - (max(bx, m[0])) >= -4:
                    nx0, ny0, nx1, ny1 = (min(bx, m[0])), (min(by, my)), (max(br, m[2])), (max(bb, mb))
                    nh = ny1 - ny0
                    m[:] = [nx0, ny0, nx1, ny1, nh, ny0 + nh * 0.5]
                    max_h = max(max_h, int(nh))
                    joined = changed = True
                    break
            if not joined:
                merged.append([bx, by, br, bb, bh, bcy])
                max_h = max(max_h, bh)
        if not changed:
            return [Region(int(m[0]), int(m[1]), int(m[2] - m[0]), int(m[3] - m[1])) for m in merged]
        cur = sorted(((int(m[0]), int(m[1]), int(m[2]), int(m[3]), int(m[4]), m[5]) for m in merged), key=lambda t: (t[1], t[0]))
    return [Region(x, y, r - x, b - y) for x, y, r, b, _, _ in cur]


class Detector:
    def __init__(self, model: Path, *, device: str = "cuda", thresh: float = 0.28, box_thresh: float = 0.45, unclip_ratio: float = 1.6, noise_tol: int = 12):
        if model.name != DET_MODEL:
            raise ValueError(f"Expected {DET_MODEL}, got {model.name}")
        data = model.read_bytes()
        if sha256(data).hexdigest() != DET_SHA256:
            raise RuntimeError("SHA-256 mismatch on text detector weights")

        self.device = device
        self.any_session = open_ort_session(data, device=device, label="text detector", cuda_heuristic=True)
        self._trt_sess = None
        if device == "cuda":
            import onnxruntime as ort

            if trt_available(ort):
                from .compact import specialize_u8_dynamic

                self._trt_sess = open_ort_session(
                    specialize_u8_dynamic(data, in_name="sr_bgr_u8"),
                    device="cuda", label="text detector", cuda_heuristic=True,
                    trt=(model, "det_u8_dyn_fp16", "sr_bgr_u8:1x416x704x3", "sr_bgr_u8:1x928x1600x3", "sr_bgr_u8:4x1440x2560x3", 2048),
                )
                self._trt_in = self._trt_sess.get_inputs()[0].name
                self._trt_out = self._trt_sess.get_outputs()[0].name

        self._tile_buf = np.empty((4, _TILE_H, _TILE_W, 3), dtype=np.uint8)
        self._full_buf = np.empty((1, _TRT_FULL_H, _TRT_FULL_W, 3), dtype=np.uint8)
        self._cur_half, self._prev_half = np.empty((720, 1280, 3), np.uint8), np.empty((720, 1280, 3), np.uint8)
        self._diff_half, self._mask_half = np.empty((720, 1280, 3), np.uint8), np.empty((720, 1280, 3), np.uint8)
        self.input_name = self.any_session.get_inputs()[0].name
        self.thresh, self.box_thresh, self.unclip_ratio, self.noise_tol = thresh, box_thresh, unclip_ratio, noise_tol
        self.reset()

    def reset(self):
        self._has_prev_half = False
        self._tile_boxes: dict[int, list[Region]] = {}
        self._lowres_tiles: set[int] = set()
        self.tiles_run = self.tiles_skipped = self.last_dirty_tiles = 0
        self.last_dirty_rects: list[Region] = []

    def _run_trt(self, u8: np.ndarray) -> np.ndarray:
        assert self._trt_sess is not None
        if not u8.flags.c_contiguous:
            u8 = np.ascontiguousarray(u8)
        return self._trt_sess.run([self._trt_out], {self._trt_in: u8})[0]

    def prime(self):
        if self._trt_sess is not None:
            for sh in ((1, _TILE_H, _TILE_W, 3), (4, _TILE_H, _TILE_W, 3), (1, _TRT_FULL_H, _TRT_FULL_W, 3)):
                self._run_trt(np.zeros(sh, np.uint8))
            z = np.zeros((1440, 2560, 3), np.uint8)
            cv2.resize(z, (1280, 720), dst=self._cur_half, interpolation=cv2.INTER_LINEAR)
            cv2.resize(z, (_TRT_FULL_W, _TRT_FULL_H), dst=self._full_buf[0], interpolation=cv2.INTER_LINEAR)
            for b in (self._prev_half, self._diff_half, self._mask_half):
                b.fill(0)
        else:
            self.any_session.run(None, {self.input_name: np.zeros((1, 3, _TILE_H, _TILE_W), np.float32)})

    @staticmethod
    def _blob(bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
        img = cv2.copyMakeBorder(bgr, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(0, 0, 0)) if (ph or pw) else bgr
        return cv2.dnn.blobFromImage(img, 1.0 / 127.5, mean=(127.5, 127.5, 127.5), swapRB=False, crop=False)

    def _postprocess(self, prob_map: np.ndarray, width: int, height: int, ox: int = 0, oy: int = 0, *, min_h: int = 7, max_square_h: int = 84, circle_h: int = 28, horizontal_only: bool = False) -> list[Region]:
        pred = prob_map[:height, :width]
        mask = (pred > self.thresh).view(np.uint8)
        rx0, ry0, rw0, rh0 = cv2.boundingRect(mask)
        if rw0 == 0 or rh0 == 0:
            return []
        ax0, ay0, ax1, ay1 = max(0, rx0 - 2), max(0, ry0 - 2), min(width, rx0 + rw0 + 2), min(height, ry0 + rh0 + 2)
        contours, _ = cv2.findContours(cv2.dilate(mask[ay0:ay1, ax0:ax1], _DIL_H if horizontal_only else _DIL_K), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[Region] = []
        for cnt in contours[:1000]:
            cx, cy, w, h = cv2.boundingRect(cnt)
            if w < 4 or h < 4:
                continue
            x, y = ax0 + cx, ay0 + cy
            if float((pred[y : y + h : 2, x : x + w : 2] if (w > 6 and h > 6) else pred[y : y + h, x : x + w]).mean()) < self.box_thresh:
                continue
            dist = (w * h * self.unclip_ratio) / (2.0 * (w + h))
            dx, dy = max(2, round(dist * 0.75)), min(max(2, round(h * 0.38)), max(2, round(dist * 0.42)))
            x0, y0, x1, y1 = max(0, x - dx), max(0, y - dy), min(width, x + w + dx), min(height, y + h + dy)
            rw, rh = x1 - x0, y1 - y0
            if rw >= 4 and rh >= min_h and not ((rh > max_square_h and rw < rh * 2.5) or (rh >= circle_h and rw < rh * 1.35)):
                boxes.append(Region(ox + x0, oy + y0, rw, rh))
        return boxes

    def _commit_tile(self, idx: int, prob_map: np.ndarray) -> None:
        tx, ty, tw, th = _TILES_1440P[idx]
        cell = _CELLS_1440P[idx]
        # Ownership invariant: only retain detections intersecting this tile's disjoint 640x360 cell
        # so margin slivers from neighboring panes can never leave stale ghost boxes behind.
        self._tile_boxes[idx] = [b for b in self._postprocess(prob_map, tw, th, ox=tx, oy=ty) if _intersects_cell(b, cell)]
        self._lowres_tiles.discard(idx)
        self._prev_half[ty // 2 : (ty + th) // 2, tx // 2 : (tx + tw) // 2] = self._cur_half[ty // 2 : (ty + th) // 2, tx // 2 : (tx + tw) // 2]

    def _detect_tiles(self, bgr: np.ndarray, indices: list[int]):
        if self._trt_sess is not None:
            for i in range(0, len(indices), 4):
                chunk = indices[i : i + 4]
                batch = self._tile_buf[: len(chunk)]
                for slot, idx in enumerate(chunk):
                    tx, ty, tw, th = _TILES_1440P[idx]
                    batch[slot] = bgr[ty : ty + th, tx : tx + tw]
                out = self._run_trt(batch)
                for slot, idx in enumerate(chunk):
                    self._commit_tile(idx, out[slot, 0])
                self.tiles_run += len(chunk)
        else:
            for idx in indices:
                tx, ty, tw, th = _TILES_1440P[idx]
                self._commit_tile(idx, self.any_session.run(None, {self.input_name: self._blob(bgr[ty : ty + th, tx : tx + tw])})[0][0, 0])
                self.tiles_run += 1

    def __call__(self, bgr: np.ndarray) -> list[Region]:
        h, w = bgr.shape[:2]
        if (w, h) != (2560, 1440):
            self.last_dirty_tiles, self.last_dirty_rects = 1, [Region(0, 0, w, h)]
            out = self.any_session.run(None, {self.input_name: self._blob(bgr)})[0]
            return sorted(self._postprocess(out[0, 0], w, h, min_h=6), key=lambda p: (p.y, p.x))

        cv2.resize(bgr, (1280, 720), dst=self._cur_half, interpolation=cv2.INTER_LINEAR)
        dirty: list[int] = list(range(len(_TILES_1440P))) if not self._has_prev_half else []
        if self._has_prev_half:
            cv2.absdiff(self._cur_half, self._prev_half, dst=self._diff_half)
            cv2.threshold(self._diff_half, max(6, self.noise_tol - 4), 1, cv2.THRESH_BINARY, dst=self._mask_half)
            for bi, (ty, ty1) in enumerate(_BANDS_1440P):
                csum = cv2.reduce(self._mask_half[ty // 2 : ty1 // 2].reshape((ty1 - ty) // 2, 1280 * 3), 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S)[0]
                for ci, tx in enumerate(_COLS_1440P):
                    if int(csum[(tx // 2) * 3 : ((tx + _TILE_W) // 2) * 3].sum()) < 4:
                        self.tiles_skipped += 1
                    else:
                        dirty.append(bi * 4 + ci)
        self.last_dirty_tiles, self.last_dirty_rects = len(dirty), [Region(*_TILES_1440P[i]) for i in dirty]

        if len(dirty) >= 5:
            self.tiles_run += len(dirty)
            if self._trt_sess is not None:
                # Keep crisp 1920x1088 (75% native) during continuous scrolling instead of dropping
                # to half-res 1280x720, preventing adjacent-line vertical merges on 1440p UIs.
                fw, fh = _TRT_FULL_W, _TRT_FULL_H
                cv2.resize(bgr, (fw, fh), dst=self._full_buf[0], interpolation=cv2.INTER_LINEAR)
                out = self._run_trt(self._full_buf)
            else:
                fw, fh = _FULL_W, _FULL_H
                out = self.any_session.run(None, {self.input_name: self._blob(cv2.resize(bgr, (fw, fh), interpolation=cv2.INTER_LINEAR))})[0]
            sx, sy = w / float(fw), h / float(fh)
            raw = self._postprocess(out[0, 0], fw, fh, min_h=max(4, int(7 / sy)), max_square_h=max(36, int(84 / sy)), circle_h=max(14, int(28 / sy)), horizontal_only=True)
            full_boxes = merge_overlapping_regions([
                Region(x0, y0, x1 - x0, y1 - y0)
                for b in raw
                if (y1 := max((y0 := max(0, min(h - 6, int(b.y * sy)))) + 6, min(h, int(np.ceil(b.bottom * sy))))) - y0 >= 7
                and (x1 := max((x0 := max(0, min(w - 4, int(b.x * sx)))) + 4, min(w, int(np.ceil(b.right * sx))))) > x0
            ])
            self._prev_half, self._cur_half, self._has_prev_half = self._cur_half, self._prev_half, True
            dirty_set = set(dirty)
            dirty_cells = [_CELLS_1440P[i] for i in dirty]
            for idx in dirty:
                cell = _CELLS_1440P[idx]
                self._tile_boxes[idx] = [b for b in full_boxes if _intersects_cell(b, cell)]
                self._lowres_tiles.add(idx)
            # Evict any stale cross-boundary box from clean tiles that extends into a dirty cell,
            # replacing it cleanly with any fresh cross-boundary box from full_boxes.
            if len(dirty) < len(_TILES_1440P):
                for j in range(len(_TILES_1440P)):
                    if j in dirty_set:
                        continue
                    cell_j = _CELLS_1440P[j]
                    kept = [b for b in self._tile_boxes.get(j, ()) if not _intersects_any_cell(b, dirty_cells)]
                    fresh_cross = [b for b in full_boxes if _intersects_cell(b, cell_j) and _intersects_any_cell(b, dirty_cells)]
                    self._tile_boxes[j] = kept + fresh_cross
            return full_boxes if len(dirty) == len(_TILES_1440P) else merge_overlapping_regions([b for i in range(len(_TILES_1440P)) for b in self._tile_boxes.get(i, ())])

        if not self._has_prev_half:
            self._prev_half[:], self._has_prev_half = self._cur_half, True
        run_idx = list(dirty)
        # If a clean tile holds a cached box spanning into a dirty cell, include that tile in the
        # native refresh batch so cross-seam typing/edits never leave a stale half-line behind.
        if run_idx:
            run_set = set(run_idx)
            run_cells = [_CELLS_1440P[i] for i in run_idx]
            for j in range(len(_TILES_1440P)):
                if j not in run_set and any(_intersects_any_cell(b, run_cells) for b in self._tile_boxes.get(j, ())):
                    run_idx.append(j)
                    run_set.add(j)
        if self._trt_sess is not None and self._lowres_tiles and len(run_idx) <= 1:
            extra = [idx for idx in sorted(self._lowres_tiles) if idx not in set(run_idx)][: min(2, 3 - len(run_idx))]
            if extra:
                run_idx.extend(extra)
        if run_idx:
            self.last_dirty_rects = [Region(*_TILES_1440P[i]) for i in run_idx]
            self._detect_tiles(bgr, run_idx)
        return merge_overlapping_regions([b for i in range(len(_TILES_1440P)) for b in self._tile_boxes.get(i, ())])
