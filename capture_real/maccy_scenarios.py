"""Real `Maccy` scenario driver with crash-safe atomic WAL DB swap."""

from __future__ import annotations

import json
import os
import random
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Self

from datagen.identities import IdentityPool

from .common import (
    CLEAN_PROSE_SNIPPETS,
    MACCY_CLEAN_ENTRIES,
    CaptureManifestEntry,
    ManifestWriter,
    capture_main_display,
    make_secret_bundle,
    run_applescript,
)

MACCY_APP_SUPPORT = Path.home() / "Library/Containers/org.p0deje.Maccy/Data/Library/Application Support"
MACCY_DIR = MACCY_APP_SUPPORT / "Maccy"
MACCY_BACKUP_DIR = MACCY_APP_SUPPORT / "Maccy.bak_screen_redact"


def _is_maccy_running() -> bool:
    return subprocess.run(["pgrep", "-x", "Maccy"], capture_output=True, check=False).returncode == 0


def _quit_maccy(timeout: float = 15.0) -> None:
    if not _is_maccy_running():
        return
    run_applescript('tell application "Maccy" to quit')
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _is_maccy_running():
            time.sleep(0.3)
            return
        time.sleep(0.25)
    subprocess.run(["killall", "Maccy"], capture_output=True, check=False)
    time.sleep(0.5)
    if _is_maccy_running():
        raise RuntimeError("Maccy did not exit cleanly; refusing to touch DB")


def _launch_maccy() -> None:
    subprocess.run(["open", "-a", "Maccy"], check=True, timeout=10)
    time.sleep(2.4)


def recover_orphan_maccy_backup(maccy_dir: Path = MACCY_DIR, backup_dir: Path = MACCY_BACKUP_DIR) -> bool:
    if not backup_dir.exists():
        return False
    _quit_maccy()
    if maccy_dir.exists():
        shutil.rmtree(maccy_dir)
    os.rename(backup_dir, maccy_dir)
    _launch_maccy()
    return True


class MaccySwapGuard:
    """Atomic, crash-safe context manager swapping real Maccy DB out during synthetic capture."""

    def __init__(self, *, maccy_dir: Path = MACCY_DIR, backup_dir: Path = MACCY_BACKUP_DIR, manage_process: bool = True):
        self.maccy_dir, self.backup_dir, self.manage_process = maccy_dir, backup_dir, manage_process
        self._swapped = False
        self._old_sigint = self._old_sigterm = None

    def _restore(self) -> None:
        if not self._swapped:
            return
        self._swapped = False
        if self.manage_process:
            _quit_maccy()
        if self.maccy_dir.exists():
            shutil.rmtree(self.maccy_dir)
        if self.backup_dir.exists():
            os.rename(self.backup_dir, self.maccy_dir)
        if self.manage_process:
            subprocess.run(["pbcopy"], input=b"", check=False)
            _launch_maccy()

    def __enter__(self) -> Self:
        if self.backup_dir.exists():
            raise RuntimeError(f"Existing Maccy backup found at {self.backup_dir}; recover first.")
        if self.manage_process:
            _quit_maccy()
        if not self.maccy_dir.exists():
            raise FileNotFoundError(f"Maccy dir not found: {self.maccy_dir}")
        os.rename(self.maccy_dir, self.backup_dir)
        self.maccy_dir.mkdir(parents=True, exist_ok=True)
        self._swapped = True

        def _sig(signum, _frame):
            self._restore()
            raise KeyboardInterrupt(f"Restored Maccy DB after signal {signum}")

        self._old_sigint, self._old_sigterm = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _sig)
        signal.signal(signal.SIGTERM, _sig)
        if self.manage_process:
            _launch_maccy()
        return self

    def __exit__(self, *_):
        try:
            self._restore()
        finally:
            if self._old_sigint is not None:
                signal.signal(signal.SIGINT, self._old_sigint)
            if self._old_sigterm is not None:
                signal.signal(signal.SIGTERM, self._old_sigterm)


def open_maccy_popup() -> None:
    proc = subprocess.run(["defaults", "read", "org.p0deje.Maccy", "KeyboardShortcuts_popup"], capture_output=True, text=True, check=False)
    kc, mods = 9, ["control down", "command down"]
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            cfg = json.loads(proc.stdout.strip())
            kc, mask = int(cfg.get("carbonKeyCode", 9)), int(cfg.get("carbonModifiers", 4352))
            parsed = [m for bit, m in ((256, "command down"), (512, "shift down"), (2048, "option down"), (4096, "control down")) if mask & bit]
            if parsed:
                mods = parsed
        except (ValueError, TypeError):
            pass
    run_applescript(f'tell application "System Events" to key code {kc} using {{{", ".join(mods)}}}')
    time.sleep(0.55)
    if run_applescript('tell application "System Events"\n if exists process "Maccy" then return count of windows of process "Maccy"\n return 0\nend tell') in ("", "0"):
        run_applescript('tell application "System Events" to tell process "Maccy"\n try\n click menu bar item 1 of menu bar 2\n end try\nend tell')
        time.sleep(0.55)


def build_maccy_batch_items(pool: IdentityPool, rng: random.Random, *, mode: str) -> tuple[list[str], list[dict[str, str]], list[str]]:
    clean_pool = [*MACCY_CLEAN_ENTRIES, *CLEAN_PROSE_SNIPPETS]
    if mode == "clean":
        items = [*rng.sample(clean_pool, k=11), rng.choice(("across", "status", "main", "git status --short"))]
        rng.shuffle(items)
        return items, [], ["across", "git status --short"]

    b = make_secret_bundle(pool, rng)
    hex32, st, unit, rh, em, oai, otp, ip = (b[k][0] for k in ("hex32", "street", "unit", "random_hyphen", "email", "openai", "otp", "public_ip"))
    inj = [{"text": t, "category": c} for t, c in ((hex32, "hex_secret"), (st, "street_address"), (unit, "street_address"), (rh, "secret_token"), (em, "email"), (otp, "otp"))]
    items = [*rng.sample(clean_pool, k=6), rng.choice(("across", "main", "http://127.0.0.1:8765/")), f"Local Channel ID: {hex32}\nStarting live filtered capture...", hex32, st, unit, rh, em, otp]
    if rng.random() < 0.5:
        items.append(oai)
        inj.append({"text": oai, "category": "api_key"})
    else:
        items.append(f"ssh ops@{ip}")
        inj.append({"text": ip, "category": "ipv4"})
    rng.shuffle(items)
    return items, inj, ["across", "127.0.0.1:8765"]


def capture_maccy_batch(writer: ManifestWriter, pool: IdentityPool, rng: random.Random, *, split: str, batches: int = 12, rows_per_batch: int = 6, batch_offset: int = 0, on_before_open=None, dry_run: bool = False) -> list[CaptureManifestEntry]:
    entries: list[CaptureManifestEntry] = []
    if dry_run:
        for b in range(batches):
            mode = "clean" if ((b + batch_offset) % 2 == 0) else "mixed"
            items, inj, anc = build_maccy_batch_items(pool, rng, mode=mode)
            for r in range(rows_per_batch):
                _, rel = writer.next_image_path("maccy", split, f"{mode}_row")
                entries.append(CaptureManifestEntry(rel, "maccy", f"{mode}_row", split, mode, inj, anc, {"row": r, "items": len(items)}))
        return entries

    with MaccySwapGuard():
        for b in range(batches):
            if b > 0:
                _quit_maccy()
                if MACCY_DIR.exists():
                    shutil.rmtree(MACCY_DIR)
                MACCY_DIR.mkdir(parents=True, exist_ok=True)
                _launch_maccy()
            mode = "clean" if ((b + batch_offset) % 2 == 0) else "mixed"
            items, inj, anc = build_maccy_batch_items(pool, rng, mode=mode)
            for text in items:
                subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True, timeout=5)
                time.sleep(0.58)
            time.sleep(0.6)
            if on_before_open is not None:
                on_before_open()
                time.sleep(0.35)
            open_maccy_popup()
            try:
                time.sleep(1.5)
                for r in range(rows_per_batch):
                    if r > 0:
                        run_applescript('tell application "System Events" to key code 125')
                        time.sleep(1.9 if r % 2 == 1 else 0.25)
                    ip, rel = writer.next_image_path("maccy", split, f"{mode}_row")
                    capture_main_display(ip, settle_sec=0.25)
                    e = CaptureManifestEntry(rel, "maccy", f"{mode}_row", split, mode, inj, anc, {"batch": b + batch_offset, "row_index": r})
                    writer.record(e)
                    entries.append(e)
            finally:
                run_applescript('tell application "System Events" to key code 53')
                time.sleep(0.25)
    return entries
