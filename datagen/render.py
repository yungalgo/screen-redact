"""Pillow desktop PNG renderer + optional real PaddleOCR v5 GPU alignment helper."""

from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .screens import LabeledSpan, SyntheticLine, SyntheticScreen

_MONO_CANDIDATES = (
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "C:/Windows/Fonts/consola.ttf",
)

_SANS_CANDIDATES = (
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
)


@lru_cache(maxsize=64)
def _load_font(size: int, monospace: bool) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _MONO_CANDIDATES if monospace else _SANS_CANDIDATES
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _draw_photo_distractor(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, seed: int):
    """Draw high-contrast abstract art/photo stripes so OCR detectors are tested on non-text imagery."""
    rng = random.Random(seed)
    c1 = (rng.randint(30, 220), rng.randint(30, 220), rng.randint(30, 220))
    c2 = (rng.randint(30, 220), rng.randint(30, 220), rng.randint(30, 220))
    draw.rectangle([x, y, x + w, y + h], fill=c1, outline=(220, 220, 220), width=2)
    for _ in range(14):
        rx0 = x + rng.randint(0, max(1, w - 30))
        ry0 = y + rng.randint(0, max(1, h - 30))
        rx1 = min(x + w, rx0 + rng.randint(18, max(24, w // 3)))
        ry1 = min(y + h, ry0 + rng.randint(18, max(24, h // 3)))
        col = (rng.randint(20, 245), rng.randint(20, 245), rng.randint(20, 245))
        if rng.random() < 0.5:
            draw.ellipse([rx0, ry0, rx1, ry1], fill=col)
        else:
            draw.rectangle([rx0, ry0, rx1, ry1], fill=col)
    draw.line([x, y, x + w, y + h], fill=c2, width=4)
    draw.line([x + w, y, x, y + h], fill=(255, 240, 120), width=3)


def render_screen_image(
    screen: SyntheticScreen,
    *,
    draw_gt_boxes: bool = False,
) -> tuple[Image.Image, list[tuple[int, int, int, int, str]]]:
    """Render a SyntheticScreen to an RGB PIL Image and return exact pixel boxes for sensitive spans."""
    img = Image.new("RGB", (screen.width, screen.height), screen.bg_color)
    draw = ImageDraw.Draw(img)

    for idx, panel in enumerate(screen.panels):
        if panel.kind == "photo_distractor":
            _draw_photo_distractor(draw, panel.x, panel.y, panel.w, panel.h, hash(screen.screen_id) + idx)
        else:
            draw.rectangle(
                [panel.x, panel.y, panel.x + panel.w, panel.y + panel.h],
                fill=panel.fill,
                outline=panel.border,
                width=1 if panel.border is not None else 0,
            )

    sensitive_pixel_boxes: list[tuple[int, int, int, int, str]] = []

    for ln in screen.lines:
        font = _load_font(ln.font_size, ln.monospace)
        draw.text((ln.x, ln.y), ln.text, fill=ln.fg, font=font)
        # Measure actual rendered bounding box for exact alignment
        tb = draw.textbbox((ln.x, ln.y), ln.text, font=font)
        ln.x = max(0, int(tb[0]))
        ln.y = max(0, int(tb[1]))
        ln.w = max(4, min(screen.width - ln.x, int(tb[2] - tb[0])))
        ln.h = max(8, min(screen.height - ln.y, int(tb[3] - tb[1])))

        for sp in ln.spans:
            prefix = ln.text[: sp.start]
            sub = ln.text[sp.start : sp.end]
            if not sub:
                continue
            px0 = ln.x + int(draw.textlength(prefix, font=font))
            px1 = px0 + max(4, int(draw.textlength(sub, font=font)))
            box = (
                max(0, px0),
                ln.y,
                max(4, min(screen.width - max(0, px0), px1 - max(0, px0))),
                ln.h,
                sp.category,
            )
            sensitive_pixel_boxes.append(box)

    if draw_gt_boxes:
        for ln in screen.lines:
            draw.rectangle([ln.x, ln.y, ln.x + ln.w, ln.y + ln.h], outline=(60, 175, 95), width=1)
        for bx, by, bw, bh, _ in sensitive_pixel_boxes:
            draw.rectangle([bx - 2, by - 2, bx + bw + 2, by + bh + 2], outline=(245, 55, 55), width=2)

    return img, sensitive_pixel_boxes


def align_ocr_to_ground_truth(
    screen: SyntheticScreen,
    ocr_lines,
    sensitive_pixel_boxes: list[tuple[int, int, int, int, str]],
) -> SyntheticScreen:
    """Project exact rendered ground-truth sensitive pixel boxes onto real PaddleOCR lines + char_spans.

    Used on GPU VMs (`--ocr-align`) so Ettin-32M trains on real PP-OCRv5_det + PP-OCRv5_rec outputs
    rather than only clean synthetic strings.
    """
    aligned_lines: list[SyntheticLine] = []
    for ol in ocr_lines:
        if not ol.text:
            continue
        r = ol.region
        spans: list[LabeledSpan] = []

        for gx, gy, gw, gh, cat in sensitive_pixel_boxes:
            gx1, gy1 = gx + gw, gy + gh
            iy = min(r.bottom, gy1) - max(r.y, gy)
            if iy <= 0 or iy < 0.4 * min(r.h, gh):
                continue
            ix = min(r.right, gx1) - max(r.x, gx)
            if ix <= 0:
                continue

            # Map overlapping horizontal pixel band to exact character indices via CTC char_spans.
            if ol.char_spans and len(ol.char_spans) == len(ol.text):
                hit_chars = [
                    ci
                    for ci, cs in enumerate(ol.char_spans)
                    if (min(cs.x1, gx1) - max(cs.x0, gx)) > 0.35 * max(1, cs.x1 - cs.x0)
                ]
                if hit_chars:
                    spans.append(LabeledSpan(hit_chars[0], hit_chars[-1] + 1, cat))
            else:
                # Fallback linear projection if char_spans absent
                n = len(ol.text)
                s = max(0, min(n - 1, int((gx - r.x) * n / max(1, r.w))))
                e = max(s + 1, min(n, int(np.ceil((gx1 - r.x) * n / max(1, r.w)))))
                spans.append(LabeledSpan(s, e, cat))

        # Merge overlapping spans on the same OCR line
        spans.sort(key=lambda sp: (sp.start, -sp.end))
        merged: list[LabeledSpan] = []
        for sp in spans:
            if merged and sp.start <= merged[-1].end:
                merged[-1] = LabeledSpan(merged[-1].start, max(merged[-1].end, sp.end), merged[-1].category)
            else:
                merged.append(sp)

        aligned_lines.append(
            SyntheticLine(r.x, r.y, r.w, r.h, ol.text, merged)
        )

    return SyntheticScreen(
        screen_id=screen.screen_id,
        split=screen.split,
        layout=screen.layout,
        width=screen.width,
        height=screen.height,
        theme=screen.theme,
        bg_color=screen.bg_color,
        panels=[],
        lines=aligned_lines,
    )
