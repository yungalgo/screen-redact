"""Optional numeric/label Debug HUD overlay for OBS preview (`--debug-overlay`)."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from .types import Box, OcrLine, TextSpan


def render_debug_overlay(
    bgr: np.ndarray,
    *,
    lines: Sequence[OcrLine],
    spans: Sequence[TextSpan],
    mask_boxes: Sequence[Box],
    stats: dict[str, float | int],
    total_ms: float,
    late_count: int = 0,
    held_repeats: int = 0,
) -> np.ndarray:
    out = bgr.copy()
    w = out.shape[1]
    for ln in lines:
        cv2.rectangle(out, (ln.region.x, ln.region.y), (ln.region.right, ln.region.bottom), (60, 180, 90), 1)
    for x, y, bw, bh in mask_boxes:
        out[y : y + bh, x : x + bw] = (48, 32, 155)
        cv2.rectangle(out, (x, y), (x + bw - 1, y + bh - 1), (105, 90, 235), 2)
    tagged: set[tuple[int, int]] = set()
    for sp in spans:
        if not (0 <= sp.line_index < len(lines)):
            continue
        r = lines[sp.line_index].region
        key = (r.x >> 5, r.y >> 4)
        if key in tagged:
            continue
        tagged.add(key)
        src = sp.source.replace("ettin2d", "ai").replace("floor:", "f:").replace("propagated", "dup")
        lbl = f"{src} {sp.score:.2f}" if sp.source == "ettin2d" else src
        ty, tx = max(16, r.y - 4), max(2, min(w - 140, r.x))
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (tx - 2, ty - th - 4), (tx + tw + 4, ty + 2), (24, 18, 80), -1)
        cv2.putText(out, lbl, (tx, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 255), 1, cv2.LINE_AA)
    hud = (
        f"DEBUG | {total_ms:4.1f}ms (det {stats.get('det_ms', 0.0)} / rec {stats.get('rec_ms', 0.0)} / ai {stats.get('cls_ms', 0.0)}) | "
        f"tiles:{stats.get('dirty_tiles', 0)} panes:{stats.get('panes_run', 0)}r/{stats.get('panes_cached', 0)}c | "
        f"masks:{len(mask_boxes)} | late:{late_count} hold:{held_repeats}"
    )
    (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
    cv2.rectangle(out, (8, 8), (min(w - 8, 22 + tw), 22 + th), (18, 20, 26), -1)
    cv2.rectangle(out, (8, 8), (min(w - 8, 22 + tw), 22 + th), (90, 100, 125), 1)
    cv2.putText(out, hud, (15, 16 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 240, 255), 1, cv2.LINE_AA)
    return out
