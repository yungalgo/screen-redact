"""Real `macOS Finder` scenario builder & AppleScript driver on Odyssey G5 (2560x1440).

Strictly obeys our locked 2-category policy:
  - Normal Finder views (List, Column, Icon) showing clean project files, sizes, dates,
    and paths MUST STAY 100% VISIBLE (mode="clean", injected=[]).
  - Positive Finder captures test the TWO things that actually leak in Finder:
      1. Quick Look (Spacebar) previews of synthetic `.env` / credential / invoice text files.
      2. Filenames explicitly containing an email, phone, or street address.
  - Operates strictly inside `/tmp/screen_redact_finder_sandbox/<split>` and cleans up on exit.
"""

from __future__ import annotations

import random
import shutil
import time
from pathlib import Path

from datagen.identities import IdentityPool

from .common import (
    HARMLESS_ENV_LINES,
    CaptureManifestEntry,
    ManifestWriter,
    capture_main_display,
    make_secret_bundle,
    pick_code_lines,
    random_build_tag,
    run_applescript,
)

SANDBOX_ROOT = Path("/tmp/screen_redact_finder_sandbox")


def build_finder_sandbox(
    root: Path,
    pool: IdentityPool,
    rng: random.Random,
) -> dict[str, dict]:
    """Populate clean + secret synthetic directories inside `root` and return exact ground truth."""
    if root.exists():
        shutil.rmtree(root)
    clean_dir = root / "workspace_clean"
    mixed_dir = root / "workspace_mixed"
    clean_dir.mkdir(parents=True)
    mixed_dir.mkdir(parents=True)

    # 1. Clean dev repository files (100% negative — everything stays visible!)
    clean_files = {
        "README.md": f"# screen-redact\n\nBuild: {random_build_tag(rng)}\nAll 37 tests pass.\nhttp://127.0.0.1:8765/health\n",
        "AppModel.swift": "\n".join(pick_code_lines(rng, 22)) + "\n",
        "HeroSection.tsx": "\n".join(pick_code_lines(rng, 20)) + "\n",
        "runtime.env.example": "\n".join(HARMLESS_ENV_LINES) + "\n",
        "notes.txt": "Hey Gabe, let's check the Safari & cmux splits after lunch.\nStatus: READY\n",
    }
    for fname, content in clean_files.items():
        (clean_dir / fname).write_text(content, encoding="utf-8")

    # 2. Mixed folder: clean files + Quick Look secret files + filenames embedding contact/location!
    for fname in ("README.md", "AppModel.swift", "runtime.env.example"):
        (mixed_dir / fname).write_text(clean_files[fname], encoding="utf-8")

    b1 = make_secret_bundle(pool, rng)
    b2 = make_secret_bundle(pool, rng)

    env_secret_items = [
        {"text": b1["openai"][0], "category": "api_key"},
        {"text": b1["stripe"][0], "category": "api_key"},
        {"text": b1["db_uri"][0], "category": "db_uri"},
        {"text": b1["email"][0], "category": "email"},
    ]
    (mixed_dir / "production_secrets.txt").write_text(
        "\n".join(
            [
                "APP_ENV=production",
                "PORT=8080",
                "LOG_LEVEL=info",
                f"OPENAI_API_KEY={b1['openai'][0]}",
                f"STRIPE_SECRET_KEY={b1['stripe'][0]}",
                f"DATABASE_URL={b1['db_uri'][0]}",
                f"BILLING_EMAIL={b1['email'][0]}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    invoice_items = [
        {"text": b2["email"][0], "category": "email"},
        {"text": b2["phone"][0], "category": "phone_number"},
        {"text": b2["full_address"][0], "category": "street_address"},
        {"text": b2["unit"][0], "category": "street_address"},
        {"text": b2["card"][0], "category": "credit_debit_card"},
    ]
    (mixed_dir / "shipping_receipt.txt").write_text(
        "\n".join(
            [
                f"Customer: {b2['person_name'][0]}",
                f"Email: {b2['email'][0]}",
                f"Phone: {b2['phone'][0]}",
                f"Address: {b2['full_address'][0]}",
                f"Unit: {b2['unit'][0]}",
                f"Card: {b2['card'][0]}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Filename containing an email & a street address (visible right in Finder list/column view!)
    b3 = make_secret_bundle(pool, rng)
    fn_email = f"receipt {b3['email'][0]}.txt"
    fn_addr = f"lease {b3['street'][0]}.txt"
    (mixed_dir / fn_email).write_text("Synthetic receipt placeholder.\n", encoding="utf-8")
    (mixed_dir / fn_addr).write_text("Synthetic lease placeholder.\n", encoding="utf-8")

    return {
        "clean_dir": {"path": clean_dir, "injected": [], "quicklook_clean": ["README.md", "runtime.env.example", "notes.txt"]},
        "mixed_dir": {
            "path": mixed_dir,
            "list_injected": [
                {"text": b3["email"][0], "category": "email"},
                {"text": b3["street"][0], "category": "street_address"},
            ],
            "quicklook_secrets": [
                ("production_secrets.txt", env_secret_items),
                ("shipping_receipt.txt", invoice_items),
            ],
        },
    }


def _open_finder_window(folder: Path, view_style: str = "list view") -> str:
    safe_path = str(folder).replace('"', '\\"')
    return run_applescript(
        f'tell application "Finder"\n'
        f'  activate\n'
        f'  set w to make new Finder window to POSIX file "{safe_path}"\n'
        f'  set current view of w to {view_style}\n'
        f'  set bounds of w to {{0, 25, 2560, 1440}}\n'
        f'  return id of w\n'
        f'end tell'
    )


def _close_finder_window(win_id: str) -> None:
    if not win_id:
        return
    run_applescript(
        f'tell application "Finder"\n'
        f'  try\n'
        f'    close window id {win_id}\n'
        f'  end try\n'
        f'end tell'
    )


def _select_file_in_finder(folder: Path, filename: str) -> None:
    safe_file = str(folder / filename).replace('"', '\\"')
    run_applescript(
        f'tell application "Finder"\n'
        f'  activate\n'
        f'  select POSIX file "{safe_file}"\n'
        f'end tell'
    )
    time.sleep(0.30)


def _toggle_quicklook() -> None:
    """Toggle real macOS Finder Quick Look via Spacebar (requires Accessibility for cmux)."""
    run_applescript('tell application "System Events" to key code 49')
    time.sleep(0.60)


def capture_finder_batch(
    writer: ManifestWriter,
    pool: IdentityPool,
    rng: random.Random,
    *,
    split: str,
    rounds: int = 8,
    dry_run: bool = False,
) -> list[CaptureManifestEntry]:
    """Capture real macOS Finder screenshots (List, Column, Icon + Quick Look clean & secret)."""
    entries: list[CaptureManifestEntry] = []
    sandbox_dir = SANDBOX_ROOT / split

    try:
        for r in range(rounds):
            spec = build_finder_sandbox(sandbox_dir / f"round_{r}", pool, rng)
            views = ("list view", "column view", "icon view")

            if dry_run:
                for v in views:
                    _, rel = writer.next_image_path("finder", split, f"clean_{v.split()[0]}")
                    entries.append(CaptureManifestEntry(rel, "finder", f"clean_{v.split()[0]}", split, "clean", []))
                for fname, items in spec["mixed_dir"]["quicklook_secrets"]:
                    _, rel = writer.next_image_path("finder", split, "quicklook_secret")
                    entries.append(
                        CaptureManifestEntry(
                            rel,
                            "finder",
                            "quicklook_secret",
                            split,
                            "mixed",
                            items + spec["mixed_dir"]["list_injected"],
                        )
                    )
                continue

            # 1. Clean Finder views + Clean Quick Look (teaches 95%+ of Finder stays visible!)
            cpath = spec["clean_dir"]["path"]
            for v in views:
                wid = _open_finder_window(cpath, v)
                try:
                    img_path, rel = writer.next_image_path("finder", split, f"clean_{v.split()[0]}")
                    capture_main_display(img_path, settle_sec=0.4)
                    entry = CaptureManifestEntry(rel, "finder", f"clean_{v.split()[0]}", split, "clean", [], ["README.md", "AppModel.swift"])
                    writer.record(entry)
                    entries.append(entry)
                finally:
                    _close_finder_window(wid)

            wid = _open_finder_window(cpath, "list view")
            try:
                ql_clean = spec["clean_dir"]["quicklook_clean"][r % len(spec["clean_dir"]["quicklook_clean"])]
                _select_file_in_finder(cpath, ql_clean)
                _toggle_quicklook()
                try:
                    img_path, rel = writer.next_image_path("finder", split, "quicklook_clean")
                    capture_main_display(img_path, settle_sec=0.35)
                    entry = CaptureManifestEntry(rel, "finder", "quicklook_clean", split, "clean", [], ["PORT=8080"])
                    writer.record(entry)
                    entries.append(entry)
                finally:
                    _toggle_quicklook()
            finally:
                _close_finder_window(wid)

            # 2. Mixed Finder list/column view + Quick Look on secret files!
            mpath = spec["mixed_dir"]["path"]
            list_inj = spec["mixed_dir"]["list_injected"]
            for v in ("list view", "column view"):
                wid = _open_finder_window(mpath, v)
                try:
                    img_path, rel = writer.next_image_path("finder", split, f"mixed_{v.split()[0]}")
                    capture_main_display(img_path, settle_sec=0.4)
                    entry = CaptureManifestEntry(rel, "finder", f"mixed_{v.split()[0]}", split, "mixed", list_inj, ["README.md"])
                    writer.record(entry)
                    entries.append(entry)
                finally:
                    _close_finder_window(wid)

            wid = _open_finder_window(mpath, "list view")
            try:
                for fname, items in spec["mixed_dir"]["quicklook_secrets"]:
                    _select_file_in_finder(mpath, fname)
                    _toggle_quicklook()
                    try:
                        img_path, rel = writer.next_image_path("finder", split, "quicklook_secret")
                        capture_main_display(img_path, settle_sec=0.35)
                        entry = CaptureManifestEntry(
                            rel,
                            "finder",
                            "quicklook_secret",
                            split,
                            "mixed",
                            items + list_inj,
                            ["PORT=8080", "README.md"],
                            {"file": fname},
                        )
                        writer.record(entry)
                        entries.append(entry)
                    finally:
                        _toggle_quicklook()
            finally:
                _close_finder_window(wid)
    finally:
        if sandbox_dir.exists():
            shutil.rmtree(sandbox_dir, ignore_errors=True)

    return entries
