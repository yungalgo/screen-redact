"""Typed runtime settings loader (`settings.json` + optional environment overrides)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SETTINGS_PATH = Path(__file__).with_name("settings.json")


@dataclass(frozen=True, slots=True)
class Settings:
    """All user-configurable runtime knobs with safe low-latency defaults."""

    delay_ms: int = 49
    fps: int = 60
    hold_last_safe_ms: int = 500
    retroactive_typing: bool = True
    hover_lock: bool = True
    threshold: float | None = None
    redact_home_paths: bool = False
    blocklist_path: str | None = "blocklist.txt"
    allowlist_path: str | None = "allowlist.txt"
    mask_fill_rgb: tuple[int, int, int] = (26, 30, 34)
    mask_border_rgb: tuple[int, int, int] | None = (64, 72, 80)

    @property
    def mask_fill_bgr(self) -> tuple[int, int, int]:
        r, g, b = self.mask_fill_rgb
        return (b, g, r)

    @property
    def mask_border_bgr(self) -> tuple[int, int, int] | None:
        if self.mask_border_rgb is None:
            return None
        r, g, b = self.mask_border_rgb
        return (b, g, r)


def _validate_rgb(val, name: str, *, allow_none: bool = False) -> tuple[int, int, int] | None:
    if val is None and allow_none:
        return None
    if isinstance(val, str):
        parts = [int(x.strip()) for x in val.split(",")]
    elif isinstance(val, (list, tuple)):
        parts = [int(x) for x in val]
    else:
        raise TypeError(f"Invalid RGB value for {name}")
    if len(parts) != 3 or not all(0 <= v <= 255 for v in parts):
        raise ValueError(f"Invalid RGB triplet for {name}: {val!r}")
    return (parts[0], parts[1], parts[2])


def load_settings(path: str | Path | None = None) -> Settings:
    """Load and validate runtime settings from JSON, applying optional env overrides."""
    env_path = os.environ.get("SCREEN_REDACT_SETTINGS", "").strip()
    cfg_path = Path(path) if path is not None else (Path(env_path) if env_path else DEFAULT_SETTINGS_PATH)
    raw = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    if not isinstance(raw, dict):
        raise TypeError("settings.json must be a JSON object")

    delay_ms = int(raw.get("delay_ms", 49))
    if not 1 <= delay_ms <= 10_000:
        raise ValueError("delay_ms must be between 1 and 10000")

    fps = int(raw.get("fps", 60))
    if not 1 <= fps <= 120:
        raise ValueError("fps must be between 1 and 120")

    hold_last_safe_ms = int(raw.get("hold_last_safe_ms", 500))
    if not 0 <= hold_last_safe_ms <= 5_000:
        raise ValueError("hold_last_safe_ms must be between 0 and 5000")

    retroactive_typing = bool(raw.get("retroactive_typing", True))
    hover_lock = bool(raw.get("hover_lock", True))

    thr_raw = raw.get("threshold", None)
    threshold: float | None = None if thr_raw is None else float(thr_raw)
    if threshold is not None and not 0.01 <= threshold <= 0.99:
        raise ValueError("threshold must be between 0.01 and 0.99")

    redact_home_paths = bool(raw.get("redact_home_paths", False))

    blocklist_path = raw.get("blocklist_path", "blocklist.txt")
    env_bl = os.environ.get("SCREEN_REDACT_BLOCKLIST", "").strip()
    if env_bl:
        blocklist_path = env_bl
    blocklist_path = str(blocklist_path).strip() or None if blocklist_path else None

    allowlist_path = raw.get("allowlist_path", "allowlist.txt")
    env_al = os.environ.get("SCREEN_REDACT_ALLOWLIST", "").strip()
    if env_al:
        allowlist_path = env_al
    allowlist_path = str(allowlist_path).strip() or None if allowlist_path else None

    env_fill = os.environ.get("SCREEN_REDACT_MASK_RGB", "").strip()
    fill_rgb = _validate_rgb(
        env_fill if env_fill else raw.get("mask_fill_rgb", (26, 30, 34)),
        "mask_fill_rgb",
    )
    assert fill_rgb is not None

    env_border = os.environ.get("SCREEN_REDACT_MASK_BORDER_RGB", "").strip()
    border_rgb = _validate_rgb(
        env_border if env_border else raw.get("mask_border_rgb", (64, 72, 80)),
        "mask_border_rgb",
        allow_none=True,
    )

    return Settings(
        delay_ms=delay_ms,
        fps=fps,
        hold_last_safe_ms=hold_last_safe_ms,
        retroactive_typing=retroactive_typing,
        hover_lock=hover_lock,
        threshold=threshold,
        redact_home_paths=redact_home_paths,
        blocklist_path=blocklist_path,
        allowlist_path=allowlist_path,
        mask_fill_rgb=fill_rgb,
        mask_border_rgb=border_rgb,
    )
