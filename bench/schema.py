"""Core data structures and adapter interface for VibeStreamBench."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

Box = tuple[int, int, int, int]  # (x, y, w, h)


@dataclass(frozen=True, slots=True)
class SpanGT:
    """Ground-truth sensitive span that MUST be redacted on this frame."""

    track_id: str
    category: str  # api_key | password | token | db_uri | email | phone | address | ip | card
    text: str
    box: Box
    bg_bgr: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class CleanWordGT:
    """Ground-truth innocent code/UI span that MUST remain visible."""

    track_id: str
    text: str
    box: Box
    bg_bgr: tuple[int, int, int]


@dataclass(slots=True)
class BenchFrame:
    """Single 2560x1440 BGR frame with exact pixel-level ground truth."""

    frame_idx: int
    bgr: np.ndarray
    secrets: tuple[SpanGT, ...]
    clean_words: tuple[CleanWordGT, ...]


@dataclass(slots=True)
class BenchClip:
    """Multi-frame streaming clip representing one vibecoding scenario."""

    name: str
    description: str
    is_clean_only: bool
    frames: list[BenchFrame]


class RedactorAdapter(ABC):
    """Minimal interface for benchmarking any screen redaction system on VibeStreamBench."""

    name: str = "unnamed"

    def warm(self) -> None:
        """Optional one-time model warmup before timing starts."""

    def reset(self) -> None:
        """Reset per-clip temporal state between clips."""

    @abstractmethod
    def redact_frame(self, frame_bgr: np.ndarray) -> list[Box]:
        """Return list of (x, y, w, h) pixel boxes to redact on this 2560x1440 BGR frame."""

    def close(self) -> None:
        """Optional resource cleanup."""


@dataclass(slots=True)
class ClipScore:
    clip_name: str
    is_clean_only: bool
    n_frames: int
    secret_instances: int
    secret_leaked: int
    unique_secrets: int
    unique_secrets_ever_leaked: int
    clean_words_total: int
    clean_words_lost: int
    clean_area_masked_pct: float
    secret_flickers: int
    secret_tracked_pairs: int
    clean_flickers: int
    p50_ms: float
    p95_ms: float
    max_ms: float
    deadline_pass_pct: float
    leaked_examples: list[dict] = field(default_factory=list)
    fp_examples: list[dict] = field(default_factory=list)
