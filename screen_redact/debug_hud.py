"""Optional visual Debug HUD overlay for diagnosing detections, scores, and latency in OBS.

ONLY enabled when `--debug-overlay` is explicitly passed (Debug launcher).
Never enabled in production streaming mode (`Start Screen Redact`).
Draws strictly numeric/label telemetry + box reasons — never prints screen text.
"""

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
    """Return a copy of `bgr` annotated with green det outlines, red mask tags, and top-left HUD."""
    out = bgr.copy()
    _h, w = out.shape[:2]

    # 1. Subtle green outline around every detected OCR line so missed detections are obvious.
    for ln in lines:
        r = ln.region
        cv2.rectangle(out, (r.x, r.y), (r.right, r.bottom), (60, 180, 90), 1)

    # 2. Opaque red fill + bright border on masked boxes.
    for x, y, bw, bh in mask_boxes:
        out[y : y + bh, x : x + bw] = (48, 32, 155)
        cv2.rectangle(out, (x, y), (x + bw - 1, y + bh - 1), (105, 90, 235), 2)

    # 3. Compact reason+score tag right above each flagged span (no screen text!).
    tagged_rows: set[tuple[int, int]] = set()
    for sp in spans:
        if not (0 <= sp.line_index < len(lines)):
            continue
        r = lines[sp.line_index].region
        key = (r.x >> 5, r.y >> 4)
        if key in tagged_rows:
            continue
        tagged_rows.add(key)
        short_src = sp.source.replace("ettin2d", "ai").replace("floor:", "f:").replace("propagated", "dup")
        label = f"{short_src} {sp.score:.2f}" if sp.source == "ettin2d" else short_src
        ty = max(16, r.y - 4)
        tx = max(2, min(w - 140, r.x))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (tx - 2, ty - th - 4), (tx + tw + 4, ty + 2), (24, 18, 80), -1)
        cv2.putText(out, label, (tx, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 255), 1, cv2.LINE_AA)

    # 4. Compact top-left numeric performance HUD bar.
    det_ms = stats.get("det_ms", 0.0)
    rec_ms = stats.get("rec_ms", 0.0)
    cls_ms = stats.get("cls_ms", 0.0)
    dirty = stats.get("dirty_tiles", 0)
    p_run = stats.get("panes_run", 0)
    p_hit = stats.get("panes_cached", 0)
    hud = (
        f"DEBUG | {total_ms:4.1f}ms (det {det_ms} / rec {rec_ms} / ai {cls_ms}) | "
        f"tiles:{dirty} panes:{p_run}r/{p_hit}c | masks:{len(mask_boxes)} | "
        f"late:{late_count} hold:{held_repeats}"
    )
    (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
    cv2.rectangle(out, (8, 8), (min(w - 8, 22 + tw), 22 + th), (18, 20, 26), -1)
    cv2.rectangle(out, (8, 8), (min(w - 8, 22 + tw), 22 + th), (90, 100, 125), 1)
    cv2.putText(out, hud, (15, 16 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 240, 255), 1, cv2.LINE_AA)
    return out
