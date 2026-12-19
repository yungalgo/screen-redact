"""Real `Maccy` scenario driver with crash-safe atomic 1.3 GB WAL DB swap.

Safety guarantee:
  - Maccy stores its live clipboard history in a WAL-mode SQLite directory:
      ~/Library/Containers/org.p0deje.Maccy/Data/Library/Application Support/Maccy
  - `MaccySwapGuard` NEVER copies the 1.3 GB file:
      1. Quits Maccy cleanly and waits until the process exits (so SQLite flushes -wal).
      2. Atomically renames the entire folder -> `Maccy.bak_screen_redact` (O(1) on APFS).
      3. Creates an empty `Maccy` folder and launches Maccy fresh with synthetic items.
      4. On exit (or SIGINT/SIGTERM, or next startup if a crash occurred), quits Maccy,
         removes the synthetic temp folder, atomically renames `Maccy.bak_screen_redact`
         back to `Maccy`, clears pasteboard, and relaunches Maccy!
"""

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

MACCY_APP_SUPPORT = (
    Path.home()
    / "Library"
    / "Containers"
    / "org.p0deje.Maccy"
    / "Data"
    / "Library"
    / "Application Support"
)
MACCY_DIR = MACCY_APP_SUPPORT / "Maccy"
MACCY_BACKUP_DIR = MACCY_APP_SUPPORT / "Maccy.bak_screen_redact"


def _is_maccy_running() -> bool:
    res = subprocess.run(["pgrep", "-x", "Maccy"], capture_output=True, check=False)
    return res.returncode == 0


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


def recover_orphan_maccy_backup(
    maccy_dir: Path = MACCY_DIR,
    backup_dir: Path = MACCY_BACKUP_DIR,
) -> bool:
    """If a prior crashed run left `Maccy.bak_screen_redact`, restore it cleanly."""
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

    def __init__(
        self,
        *,
        maccy_dir: Path = MACCY_DIR,
        backup_dir: Path = MACCY_BACKUP_DIR,
        manage_process: bool = True,
    ):
        self.maccy_dir = maccy_dir
        self.backup_dir = backup_dir
        self.manage_process = manage_process
        self._swapped = False
        self._old_sigint = None
        self._old_sigterm = None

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
            raise RuntimeError(
                f"Existing Maccy backup found at {self.backup_dir}; run recovery before starting."
            )
        if self.manage_process:
            _quit_maccy()
        if not self.maccy_dir.exists():
            raise FileNotFoundError(f"Maccy Application Support dir not found: {self.maccy_dir}")

        os.rename(self.maccy_dir, self.backup_dir)
        self.maccy_dir.mkdir(parents=True, exist_ok=True)
        self._swapped = True

        def _handle_signal(signum, frame):
            self._restore()
            raise KeyboardInterrupt(f"Restored Maccy DB after signal {signum}")

        self._old_sigint = signal.getsignal(signal.SIGINT)
        self._old_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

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


def _pbcopy(text: str) -> None:
    subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True, timeout=5)
    # Maccy's default pasteboard poll interval is 0.5s; sleep slightly above it so every item lands!
    time.sleep(0.58)


def _read_maccy_popup_shortcut() -> tuple[int, list[str]]:
    """Read Maccy's configured Carbon popup shortcut dynamically from macOS defaults."""
    proc = subprocess.run(
        ["defaults", "read", "org.p0deje.Maccy", "KeyboardShortcuts_popup"],
        capture_output=True,
        text=True,
        check=False,
    )
    keycode = 9  # 'V'
    mods = ["control down", "command down"]
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            cfg = json.loads(proc.stdout.strip())
            keycode = int(cfg.get("carbonKeyCode", 9))
            mask = int(cfg.get("carbonModifiers", 4352))
            parsed_mods: list[str] = []
            if mask & 256:
                parsed_mods.append("command down")
            if mask & 512:
                parsed_mods.append("shift down")
            if mask & 2048:
                parsed_mods.append("option down")
            if mask & 4096:
                parsed_mods.append("control down")
            if parsed_mods:
                mods = parsed_mods
        except (ValueError, TypeError):
            pass
    return keycode, mods


def open_maccy_popup() -> None:
    keycode, mods = _read_maccy_popup_shortcut()
    mod_clause = ", ".join(mods)
    run_applescript(
        f'tell application "System Events" to key code {keycode} using {{{mod_clause}}}'
    )
    time.sleep(0.55)
    # Fallback: if the frontmost app (e.g. cmux) swallowed the shortcut, click Maccy's menu-bar item!
    n_win = run_applescript(
        'tell application "System Events"\n'
        '  if exists process "Maccy" then\n'
        '    return count of windows of process "Maccy"\n'
        '  end if\n'
        '  return 0\n'
        'end tell'
    )
    if n_win in ("", "0"):
        run_applescript(
            'tell application "System Events" to tell process "Maccy"\n'
            '  try\n'
            '    click menu bar item 1 of menu bar 2\n'
            '  end try\n'
            'end tell'
        )
        time.sleep(0.55)


def close_maccy_popup() -> None:
    run_applescript('tell application "System Events" to key code 53')  # Escape
    time.sleep(0.25)


def arrow_down_maccy(steps: int = 1, *, wait_preview: bool = True) -> None:
    for _ in range(steps):
        run_applescript('tell application "System Events" to key code 125')  # Down arrow
        time.sleep(0.25)
    if wait_preview:
        # Allow Maccy's native floating preview popover (~1.5s default hover delay) to appear!
        time.sleep(1.65)


def build_maccy_batch_items(
    pool: IdentityPool,
    rng: random.Random,
    *,
    mode: str,  # "clean" | "mixed"
) -> tuple[list[str], list[dict[str, str]], list[str]]:
    """Return `(clipboard_items_oldest_to_newest, injected_secrets, clean_anchors)`."""
    clean_pool = list(MACCY_CLEAN_ENTRIES) + list(CLEAN_PROSE_SNIPPETS)
    if mode == "clean":
        items = rng.sample(clean_pool, k=11)
        items.append(rng.choice(("across", "status", "main", "git status --short")))
        rng.shuffle(items)
        return items, [], ["across", "git status --short"]

    bundle = make_secret_bundle(pool, rng)
    injected: list[dict[str, str]] = []

    def add(txt: str, cat: str):
        injected.append({"text": txt, "category": cat})

    items = rng.sample(clean_pool, k=6)
    items.append(rng.choice(("across", "main", "http://127.0.0.1:8765/")))

    hex32, _ = bundle["hex32"]
    street, _ = bundle["street"]
    unit, _ = bundle["unit"]
    rand_h, _ = bundle["random_hyphen"]
    em, _ = bundle["email"]
    oai, _ = bundle["openai"]
    otp, _ = bundle["otp"]
    ip, _ = bundle["public_ip"]

    # Match real Maccy layout: both labeled (`Local Channel ID: <hex>`) AND naked `<hex>`,
    # plus street, suite, random passcode, OTP, email, API key!
    items.append(f"Local Channel ID: {hex32}\nStarting live filtered capture...")
    items.append(hex32)
    items.append(street)
    items.append(unit)
    items.append(rand_h)
    items.append(em)
    if rng.random() < 0.5:
        items.append(oai)
        add(oai, "api_key")
    else:
        items.append(f"ssh algo@{ip}")
        add(ip, "ipv4")
    items.append(otp)

    add(hex32, "hex_secret")
    add(street, "street_address")
    add(unit, "street_address")
    add(rand_h, "secret_token")
    add(em, "email")
    add(otp, "otp")

    rng.shuffle(items)
    return items, injected, ["across", "127.0.0.1:8765"]


def capture_maccy_batch(
    writer: ManifestWriter,
    pool: IdentityPool,
    rng: random.Random,
    *,
    split: str,
    batches: int = 12,
    rows_per_batch: int = 6,
    batch_offset: int = 0,
    on_before_open=None,
    dry_run: bool = False,
) -> list[CaptureManifestEntry]:
    """Capture real Maccy screenshots (floated over active background app) with atomic DB swap."""
    entries: list[CaptureManifestEntry] = []

    if dry_run:
        for b in range(batches):
            mode = "clean" if ((b + batch_offset) % 2 == 0) else "mixed"
            items, inj, anc = build_maccy_batch_items(pool, rng, mode=mode)
            for r in range(rows_per_batch):
                _, rel = writer.next_image_path("maccy", split, f"{mode}_row")
                entries.append(
                    CaptureManifestEntry(
                        rel, "maccy", f"{mode}_row", split, mode, inj, anc, {"row": r, "items": len(items)}
                    )
                )
        return entries

    with MaccySwapGuard():
        for b in range(batches):
            # Re-open a fresh empty Maccy DB every batch so previous batch's secrets never leak into clean batches!
            if b > 0:
                _quit_maccy()
                if MACCY_DIR.exists():
                    shutil.rmtree(MACCY_DIR)
                MACCY_DIR.mkdir(parents=True, exist_ok=True)
                _launch_maccy()

            mode = "clean" if ((b + batch_offset) % 2 == 0) else "mixed"
            items, inj, anc = build_maccy_batch_items(pool, rng, mode=mode)
            for text in items:
                _pbcopy(text)
            time.sleep(0.6)

            if on_before_open is not None:
                on_before_open()
                time.sleep(0.35)

            open_maccy_popup()
            try:
                # Wait for initial selection's preview popover on row 0 too
                time.sleep(1.5)
                for r in range(rows_per_batch):
                    if r > 0:
                        arrow_down_maccy(1, wait_preview=(r % 2 == 1))
                    img_path, rel = writer.next_image_path("maccy", split, f"{mode}_row")
                    capture_main_display(img_path, settle_sec=0.25)
                    entry = CaptureManifestEntry(
                        image=rel,
                        app="maccy",
                        subapp=f"{mode}_row",
                        split=split,
                        mode=mode,
                        injected=inj,
                        clean_anchors=anc,
                        meta={"batch": b + batch_offset, "row_index": r},
                    )
                    writer.record(entry)
                    entries.append(entry)
            finally:
                close_maccy_popup()

    return entries
