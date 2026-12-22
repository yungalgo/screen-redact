"""Shared utilities for real-UI macOS capture (cmux, Safari, Maccy, Finder)."""

from __future__ import annotations

import json
import random
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from datagen.hard_negatives import (
    MACCY_CLEAN_ENTRIES,
    pick_code_lines,
    pick_terminal_lines,
    random_build_tag,
    random_git_diffstat_lines,
    random_git_sha,
    random_test_pass_lines,
    random_uuid,
)
from datagen.identities import IdentityPool, SyntheticPerson

MAIN_W, MAIN_H = 2560, 1440


@dataclass
class InjectedItem:
    text: str
    category: str


@dataclass
class CaptureManifestEntry:
    image: str
    app: str
    subapp: str
    split: str
    mode: str
    injected: list[dict[str, str]] = field(default_factory=list)
    clean_anchors: list[str] = field(default_factory=list)
    meta: dict[str, object] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class ManifestWriter:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.images_dir = out_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = out_dir / "manifest.jsonl"
        self._counter = sum(1 for ln in self.manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()) if self.manifest_path.is_file() else 0

    def next_image_path(self, app: str, split: str, subapp: str) -> tuple[Path, str]:
        self._counter += 1
        rel = f"images/{split}_{app}_{subapp}_{self._counter:05d}.png"
        return self.out_dir / rel, rel

    def record(self, entry: CaptureManifestEntry) -> None:
        with self.manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(entry.to_json() + "\n")


def run_applescript(script: str, *, timeout: float = 15.0, check: bool = False) -> str:
    return subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=timeout, check=check).stdout.strip()


def capture_main_display(out_path: Path, *, settle_sec: float = 0.28) -> Path:
    if settle_sec > 0:
        time.sleep(settle_sec)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["screencapture", "-x", "-D", "1", "-t", "png", str(out_path)], check=True, timeout=15)
    if not out_path.is_file() or out_path.stat().st_size < 10_000:
        raise RuntimeError(f"Invalid capture produced at {out_path}")
    return out_path


def make_split_pool(split: str, seed: int) -> tuple[IdentityPool, random.Random]:
    if split == "hil":
        return IdentityPool("test", seed=seed + 777_777), random.Random(seed + 777_777)
    off = {"train": 1000, "val": 20000, "test": 40000}[split]
    return IdentityPool(split, seed=seed + off), random.Random(seed + off)


def make_secret_bundle(pool: IdentityPool, rng: random.Random) -> dict[str, tuple[str, str]]:
    p: SyntheticPerson = pool.person()
    sec = lambda k: pool.secret(k)[0]
    return {
        "person_name": (p.full_name, "clean_name"),
        "email": (p.email, "email"), "phone": (p.phone, "phone_number"),
        "street": (p.street, "street_address"), "unit": (p.unit, "street_address"),
        "full_address": (f"{p.street}, {p.city_state_zip}", "street_address"),
        "public_ip": (p.public_ip, "ipv4"),
        "lan_ip": (f"192.168.{rng.randint(1, 250)}.{rng.randint(2, 250)}", "ipv4"),
        "card": (p.card_number, "credit_debit_card"), "ssn": (p.ssn, "ssn"),
        "openai": (sec("openai"), "api_key"), "anthropic": (sec("anthropic"), "api_key"),
        "github": (sec("github"), "api_key"), "stripe": (sec("stripe"), "api_key"),
        "aws_key": (sec("aws_key"), "api_key"), "aws_secret": (sec("aws_secret"), "secret_token"),
        "jwt": (sec("jwt"), "jwt"), "hex32": (sec("hex32"), "hex_secret"),
        "random_hyphen": (sec("random_hyphen"), "secret_token"), "password": (sec("password"), "password"),
        "otp": (sec("otp"), "otp"), "db_uri": (sec("db_uri"), "db_uri"),
        "account_num": (p.account_num, "account_number"),
    }


HARMLESS_ENV_LINES = ("APP_ENV=staging", "NODE_ENV=development", "LOG_LEVEL=info", "PORT=8080", "HOST=127.0.0.1", "WORKERS=4", "DEBUG=false", "MODEL_BUCKET=1024", "FPS=30", "CACHE_TTL=300")
CLEAN_PROSE_SNIPPETS = (
    "across", "Still the angles are a little weird, let's keep the flat layout.",
    "Worked for 2m 56s • 3:57 PM", "Thought for 1m 15s (ctrl+o to expand)",
    "All 37 unit tests passed in 2.28s.", "Render pipeline: 2560x1440 @ 30fps | VRAM 1.4 GB | Status: READY",
    "https://github.com/yungalgo/stream-shield", "https://huggingface.co/jhu-clsp/ettin-encoder-32m",
    "http://127.0.0.1:8765/health", "Saved output to /Users/alex/repos/stream-shield/README.md",
    "Hey Alex, can you check HeroSection.tsx before we merge main?", "Let's push the branch once ruff and pytest pass cleanly.",
)

__all__ = [
    "CLEAN_PROSE_SNIPPETS", "HARMLESS_ENV_LINES", "MACCY_CLEAN_ENTRIES", "MAIN_H", "MAIN_W",
    "CaptureManifestEntry", "InjectedItem", "ManifestWriter", "capture_main_display",
    "make_secret_bundle", "make_split_pool", "pick_code_lines", "pick_terminal_lines",
    "random_build_tag", "random_git_diffstat_lines", "random_git_sha", "random_test_pass_lines",
    "random_uuid", "run_applescript",
]
