"""Shared utilities for real-UI macOS capture (cmux, Safari, Maccy, Finder).

Strict privacy & policy rules:
  - 100% synthetic/public content only (zero real personal data).
  - Strict split-disjoint identity pools (`train`, `val`, `test`, `hil`).
  - Locked 2-category positive policy:
      1. Secrets & credentials (API keys, bearer/JWT, passwords, DB URIs, PEMs,
         32-char hex channel IDs, random passcodes/OTPs, cards/SSNs/bank IDs,
         non-localhost IPs).
      2. Personal location & contact (emails, phone numbers, street addresses,
         suite/apt numbers, city/state/ZIP attached to street).
    Everything else (file paths, names alone, DMs/prose, code, git diffs,
    sha256 digests, localhost, harmless .env vars like PORT=8080/LOG_LEVEL=info,
    public URLs, timestamps/timers, app chrome, images) is NEGATIVE (0).
"""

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

MAIN_W = 2560
MAIN_H = 1440


@dataclass
class InjectedItem:
    text: str
    category: str


@dataclass
class CaptureManifestEntry:
    image: str
    app: str  # cmux | safari | maccy | finder
    subapp: str  # agy | codex | claude_code | omp | public_web | saas | quicklook | ...
    split: str  # train | val | test | hil
    mode: str  # clean | mixed | positive
    injected: list[dict[str, str]] = field(default_factory=list)
    clean_anchors: list[str] = field(default_factory=list)
    meta: dict[str, object] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class ManifestWriter:
    """Append-only JSONL manifest writer for real-UI captures."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.images_dir = out_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = out_dir / "manifest.jsonl"
        self._counter = 0
        if self.manifest_path.is_file():
            self._counter = sum(
                1 for ln in self.manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()
            )

    def next_image_path(self, app: str, split: str, subapp: str) -> tuple[Path, str]:
        self._counter += 1
        rel = f"images/{split}_{app}_{subapp}_{self._counter:05d}.png"
        return self.out_dir / rel, rel

    def record(self, entry: CaptureManifestEntry) -> None:
        with self.manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(entry.to_json() + "\n")


def run_applescript(script: str, *, timeout: float = 15.0, check: bool = False) -> str:
    proc = subprocess.run(
        ["osascript", "-e", script],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )
    return proc.stdout.strip()


def capture_main_display(out_path: Path, *, settle_sec: float = 0.28) -> Path:
    """Silently capture the main 2560x1440 Odyssey G5 display to PNG."""
    if settle_sec > 0:
        time.sleep(settle_sec)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["screencapture", "-x", "-D", "1", "-t", "png", str(out_path)],
        check=True,
        timeout=15,
    )
    if not out_path.is_file() or out_path.stat().st_size < 10_000:
        raise RuntimeError(f"Invalid capture produced at {out_path}")
    return out_path


def make_split_pool(split: str, seed: int) -> tuple[IdentityPool, random.Random]:
    """Return a strictly split-disjoint IdentityPool + RNG (supports train/val/test/hil)."""
    if split == "hil":
        # Use test partition with an independent high seed so HIL never overlaps train!
        return IdentityPool("test", seed=seed + 777_777), random.Random(seed + 777_777)
    offset = {"train": 1000, "val": 20000, "test": 40000}[split]
    return IdentityPool(split, seed=seed + offset), random.Random(seed + offset)


def make_secret_bundle(pool: IdentityPool, rng: random.Random) -> dict[str, tuple[str, str]]:
    """Generate a diverse set of synthetic 2-category secrets for a single scenario."""
    p: SyntheticPerson = pool.person()
    openai_k, _ = pool.secret("openai")
    anth_k, _ = pool.secret("anthropic")
    gh_k, _ = pool.secret("github")
    stripe_k, _ = pool.secret("stripe")
    aws_k, _ = pool.secret("aws_key")
    aws_sec, _ = pool.secret("aws_secret")
    jwt_k, _ = pool.secret("jwt")
    hex32, _ = pool.secret("hex32")
    rand_h, _ = pool.secret("random_hyphen")
    pw, _ = pool.secret("password")
    otp, _ = pool.secret("otp")
    db_uri, _ = pool.secret("db_uri")
    lan_ip = f"192.168.{rng.randint(1, 250)}.{rng.randint(2, 250)}"

    return {
        "person_name": (p.full_name, "clean_name"),  # Explicitly NOT redacted under 2-category policy!
        "email": (p.email, "email"),
        "phone": (p.phone, "phone_number"),
        "street": (p.street, "street_address"),
        "unit": (p.unit, "street_address"),
        "full_address": (f"{p.street}, {p.city_state_zip}", "street_address"),
        "public_ip": (p.public_ip, "ipv4"),
        "lan_ip": (lan_ip, "ipv4"),
        "card": (p.card_number, "credit_debit_card"),
        "ssn": (p.ssn, "ssn"),
        "openai": (openai_k, "api_key"),
        "anthropic": (anth_k, "api_key"),
        "github": (gh_k, "api_key"),
        "stripe": (stripe_k, "api_key"),
        "aws_key": (aws_k, "api_key"),
        "aws_secret": (aws_sec, "secret_token"),
        "jwt": (jwt_k, "jwt"),
        "hex32": (hex32, "hex_secret"),
        "random_hyphen": (rand_h, "secret_token"),
        "password": (pw, "password"),
        "otp": (otp, "otp"),
        "db_uri": (db_uri, "db_uri"),
        "account_num": (p.account_num, "account_number"),
    }


HARMLESS_ENV_LINES: tuple[str, ...] = (
    "APP_ENV=staging",
    "NODE_ENV=development",
    "LOG_LEVEL=info",
    "PORT=8080",
    "HOST=127.0.0.1",
    "WORKERS=4",
    "DEBUG=false",
    "MODEL_BUCKET=1024",
    "FPS=30",
    "CACHE_TTL=300",
)

CLEAN_PROSE_SNIPPETS: tuple[str, ...] = (
    "across",
    "Still the angles are a little weird, let's keep the flat layout.",
    "Worked for 2m 56s • 3:57 PM",
    "Thought for 1m 15s (ctrl+o to expand)",
    "All 37 unit tests passed in 2.28s.",
    "Render pipeline: 2560x1440 @ 30fps | VRAM 1.4 GB | Status: READY",
    "https://github.com/yungalgo/screen-redact",
    "https://huggingface.co/jhu-clsp/ettin-encoder-32m",
    "http://127.0.0.1:8765/health",
    "Saved output to /Users/yungalgo/Desktop/repos/screen-redact/README.md",
    "Hey Gabe, can you check HeroSection.tsx before we merge main?",
    "Let's push the branch once ruff and pytest pass cleanly.",
)

__all__ = [
    "CLEAN_PROSE_SNIPPETS",
    "HARMLESS_ENV_LINES",
    "MACCY_CLEAN_ENTRIES",
    "MAIN_H",
    "MAIN_W",
    "CaptureManifestEntry",
    "InjectedItem",
    "ManifestWriter",
    "capture_main_display",
    "make_secret_bundle",
    "make_split_pool",
    "pick_code_lines",
    "pick_terminal_lines",
    "random_build_tag",
    "random_git_diffstat_lines",
    "random_git_sha",
    "random_test_pass_lines",
    "random_uuid",
    "run_applescript",
]
