"""Typed runtime settings loader (`settings.json` + optional environment overrides)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SETTINGS_PATH = Path(__file__).with_name("settings.json")


@dataclass(frozen=True, slots=True)
class Settings:
    delay_ms: int = 49
    fps: int = 60
    hold_last_safe_ms: int = 500
    retroactive_typing: bool = True
    hover_lock: bool = True
    threshold: float | None = None
    redact_home_paths: bool = False
    blocklist_path: str | None = "blocklist.txt"
    allowlist_path: str | None = "allowlist.txt"
    blocklist_required: bool = False
    allowlist_required: bool = False
    mask_fill_rgb: tuple[int, int, int] = (26, 30, 34)
    mask_border_rgb: tuple[int, int, int] | None = (64, 72, 80)

    @property
    def mask_fill_bgr(self) -> tuple[int, int, int]:
        return (self.mask_fill_rgb[2], self.mask_fill_rgb[1], self.mask_fill_rgb[0])

    @property
    def mask_border_bgr(self) -> tuple[int, int, int] | None:
        return None if self.mask_border_rgb is None else (self.mask_border_rgb[2], self.mask_border_rgb[1], self.mask_border_rgb[0])


def _rgb(val, name: str, *, allow_none: bool = False) -> tuple[int, int, int] | None:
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
    env_p = os.environ.get("SCREEN_REDACT_SETTINGS", "").strip()
    explicit = path is not None or bool(env_p)
    cfg_p = Path(path) if path is not None else (Path(env_p) if env_p else DEFAULT_SETTINGS_PATH)
    if explicit and not cfg_p.is_file():
        raise FileNotFoundError(f"Settings file not found: {cfg_p}")
    raw = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    if not isinstance(raw, dict):
        raise TypeError("settings.json must be a JSON object")

    delay_ms, fps, hold_ms = int(raw.get("delay_ms", 49)), int(raw.get("fps", 60)), int(raw.get("hold_last_safe_ms", 500))
    if not 1 <= delay_ms <= 10_000 or not 1 <= fps <= 120 or not 0 <= hold_ms <= 5_000:
        raise ValueError("delay_ms/fps/hold_last_safe_ms out of range")
    thr = None if (tr := raw.get("threshold")) is None else float(tr)
    if thr is not None and not 0.01 <= thr <= 0.99:
        raise ValueError("threshold must be between 0.01 and 0.99")

    env_bl = os.environ.get("SCREEN_REDACT_BLOCKLIST", "").strip()
    env_al = os.environ.get("SCREEN_REDACT_ALLOWLIST", "").strip()
    raw_bl, raw_al = raw.get("blocklist_path", "blocklist.txt"), raw.get("allowlist_path", "allowlist.txt")
    bl = env_bl or raw_bl
    al = env_al or raw_al
    bl_req = bool(env_bl) or (bool(raw_bl) and str(raw_bl).strip() != "blocklist.txt")
    al_req = bool(env_al) or (bool(raw_al) and str(raw_al).strip() != "allowlist.txt")
    fill = _rgb(os.environ.get("SCREEN_REDACT_MASK_RGB", "").strip() or raw.get("mask_fill_rgb", (26, 30, 34)), "mask_fill_rgb")
    border = _rgb(os.environ.get("SCREEN_REDACT_MASK_BORDER_RGB", "").strip() or raw.get("mask_border_rgb", (64, 72, 80)), "mask_border_rgb", allow_none=True)
    assert fill is not None
    return Settings(
        delay_ms=delay_ms,
        fps=fps,
        hold_last_safe_ms=hold_ms,
        retroactive_typing=bool(raw.get("retroactive_typing", True)),
        hover_lock=bool(raw.get("hover_lock", True)),
        threshold=thr,
        redact_home_paths=bool(raw.get("redact_home_paths", False)),
        blocklist_path=str(bl).strip() or None if bl else None,
        allowlist_path=str(al).strip() or None if al else None,
        blocklist_required=bl_req,
        allowlist_required=al_req,
        mask_fill_rgb=fill,
        mask_border_rgb=border,
    )
