"""Real-time, fail-closed PII redaction for programming livestreams and OBS."""

from .gate import Gate, Masks, Output, paint
from .types import Box, CharSpan, OcrLine, Region, TextSpan

__all__ = [
    "Box",
    "CharSpan",
    "Gate",
    "Masks",
    "OcrLine",
    "Output",
    "Region",
    "TextSpan",
    "paint",
]
