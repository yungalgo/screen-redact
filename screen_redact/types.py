"""Core geometry and OCR data types shared across runtime, datagen, and training."""

from __future__ import annotations

from dataclasses import dataclass, field

Box = tuple[int, int, int, int]  # (x, y, w, h) in screen pixels


@dataclass(frozen=True, slots=True, order=True)
class Region:
    """Axis-aligned pixel bounding box (x, y, w, h)."""

    x: int
    y: int
    w: int
    h: int

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    def include(self, other: Region) -> Region:
        x0 = min(self.x, other.x)
        y0 = min(self.y, other.y)
        x1 = max(self.right, other.right)
        y1 = max(self.bottom, other.bottom)
        return Region(x0, y0, x1 - x0, y1 - y0)

    def expand(self, dx: int, dy: int, width: int, height: int) -> Region:
        x0 = max(self.x - dx, 0)
        y0 = max(self.y - dy, 0)
        x1 = min(width, self.right + dx)
        y1 = min(height, self.bottom + dy)
        return Region(x0, y0, max(1, x1 - x0), max(1, y1 - y0))

    def xywh(self) -> Box:
        return (self.x, self.y, self.w, self.h)

    def xyxy(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.right, self.bottom)

    def normalized_bbox(self, screen_w: int, screen_h: int) -> tuple[int, int, int, int, int, int]:
        """Quantize (x0, y0, x1, y1, w, h) onto [0, 1000] for 2D layout embeddings."""
        sw = max(1, screen_w)
        sh = max(1, screen_h)
        x0 = max(0, min(1000, round(self.x * 1000 / sw)))
        y0 = max(0, min(1000, round(self.y * 1000 / sh)))
        x1 = max(x0, min(1000, round(self.right * 1000 / sw)))
        y1 = max(y0, min(1000, round(self.bottom * 1000 / sh)))
        bw = max(0, min(1000, x1 - x0))
        bh = max(0, min(1000, y1 - y0))
        return (x0, y0, x1, y1, bw, bh)

    def crop(self, image):
        return image[self.y : self.bottom, self.x : self.right]


@dataclass(frozen=True, slots=True)
class CharSpan:
    """Horizontal pixel bounds [x0, x1) in screen coordinates for one decoded character."""

    x0: int
    x1: int


@dataclass(frozen=True, slots=True)
class OcrLine:
    """One recognized text line with optional per-character pixel geometry."""

    region: Region
    text: str = field(repr=False)
    confidence: float
    char_spans: tuple[CharSpan, ...] = field(default=(), repr=False)


@dataclass(frozen=True, slots=True)
class TextSpan:
    """A flagged sensitive character range [start, end) within an OcrLine."""

    line_index: int
    start: int
    end: int
    source: str
    score: float = 1.0
