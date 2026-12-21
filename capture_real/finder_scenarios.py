"""Real `macOS Finder` scenario builder & AppleScript driver on 2560x1440 display."""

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


def build_finder_sandbox(root: Path, pool: IdentityPool, rng: random.Random) -> dict[str, dict]:
    if root.exists():
        shutil.rmtree(root)
    clean_dir, mixed_dir = root / "workspace_clean", root / "workspace_mixed"
    clean_dir.mkdir(parents=True)
    mixed_dir.mkdir(parents=True)

    clean_files = {
        "README.md": f"# screen-redact\n\nBuild: {random_build_tag(rng)}\nAll 37 tests pass.\nhttp://127.0.0.1:8765/health\n",
        "AppModel.swift": "\n".join(pick_code_lines(rng, 22)) + "\n",
        "HeroSection.tsx": "\n".join(pick_code_lines(rng, 20)) + "\n",
        "runtime.env.example": "\n".join(HARMLESS_ENV_LINES) + "\n",
        "notes.txt": "Hey Alex, let's check the Safari & cmux splits after lunch.\nStatus: READY\n",
    }
    for fn, txt in clean_files.items():
        (clean_dir / fn).write_text(txt, encoding="utf-8")
    for fn in ("README.md", "AppModel.swift", "runtime.env.example"):
        (mixed_dir / fn).write_text(clean_files[fn], encoding="utf-8")

    b1, b2, b3 = make_secret_bundle(pool, rng), make_secret_bundle(pool, rng), make_secret_bundle(pool, rng)
    env_items = [{"text": b1[k][0], "category": c} for k, c in (("openai", "api_key"), ("stripe", "api_key"), ("db_uri", "db_uri"), ("email", "email"))]
    (mixed_dir / "production_secrets.txt").write_text(
        f"APP_ENV=production\nPORT=8080\nLOG_LEVEL=info\nOPENAI_API_KEY={b1['openai'][0]}\nSTRIPE_SECRET_KEY={b1['stripe'][0]}\nDATABASE_URL={b1['db_uri'][0]}\nBILLING_EMAIL={b1['email'][0]}\n",
        encoding="utf-8",
    )
    inv_items = [{"text": b2[k][0], "category": c} for k, c in (("email", "email"), ("phone", "phone_number"), ("full_address", "street_address"), ("unit", "street_address"), ("card", "credit_debit_card"))]
    (mixed_dir / "shipping_receipt.txt").write_text(
        f"Customer: {b2['person_name'][0]}\nEmail: {b2['email'][0]}\nPhone: {b2['phone'][0]}\nAddress: {b2['full_address'][0]}\nUnit: {b2['unit'][0]}\nCard: {b2['card'][0]}\n",
        encoding="utf-8",
    )
    (mixed_dir / f"receipt {b3['email'][0]}.txt").write_text("Synthetic receipt.\n", encoding="utf-8")
    (mixed_dir / f"lease {b3['street'][0]}.txt").write_text("Synthetic lease.\n", encoding="utf-8")
    return {
        "clean_dir": {"path": clean_dir, "injected": [], "quicklook_clean": ["README.md", "runtime.env.example", "notes.txt"]},
        "mixed_dir": {
            "path": mixed_dir,
            "list_injected": [{"text": b3["email"][0], "category": "email"}, {"text": b3["street"][0], "category": "street_address"}],
            "quicklook_secrets": [("production_secrets.txt", env_items), ("shipping_receipt.txt", inv_items)],
        },
    }


def _open_finder_window(folder: Path, view: str = "list view") -> str:
    sp = str(folder).replace('"', '\\"')
    return run_applescript(f'tell application "Finder"\n activate\n set w to make new Finder window to POSIX file "{sp}"\n set current view of w to {view}\n set bounds of w to {{0, 25, 2560, 1440}}\n return id of w\nend tell')


def _close_finder_window(wid: str) -> None:
    if wid:
        run_applescript(f'tell application "Finder"\n try\n close window id {wid}\n end try\nend tell')


def _select_and_ql(folder: Path, fname: str, action):
    sp = str(folder / fname).replace('"', '\\"')
    run_applescript(f'tell application "Finder"\n activate\n select POSIX file "{sp}"\nend tell')
    time.sleep(0.30)
    run_applescript('tell application "System Events" to key code 49')
    time.sleep(0.60)
    try:
        action()
    finally:
        run_applescript('tell application "System Events" to key code 49')
        time.sleep(0.60)


def capture_finder_batch(writer: ManifestWriter, pool: IdentityPool, rng: random.Random, *, split: str, rounds: int = 8, dry_run: bool = False) -> list[CaptureManifestEntry]:
    entries: list[CaptureManifestEntry] = []
    sb = SANDBOX_ROOT / split
    views = ("list view", "column view", "icon view")
    try:
        for r in range(rounds):
            spec = build_finder_sandbox(sb / f"round_{r}", pool, rng)
            if dry_run:
                for v in views:
                    _, rel = writer.next_image_path("finder", split, f"clean_{v.split()[0]}")
                    entries.append(CaptureManifestEntry(rel, "finder", f"clean_{v.split()[0]}", split, "clean", []))
                for _, items in spec["mixed_dir"]["quicklook_secrets"]:
                    _, rel = writer.next_image_path("finder", split, "quicklook_secret")
                    entries.append(CaptureManifestEntry(rel, "finder", "quicklook_secret", split, "mixed", items + spec["mixed_dir"]["list_injected"]))
                continue

            def _snap(sub: str, mode: str, inj: list, anc: list, settle: float = 0.4, meta: dict | None = None):
                ip, rel = writer.next_image_path("finder", split, sub)
                capture_main_display(ip, settle_sec=settle)
                e = CaptureManifestEntry(rel, "finder", sub, split, mode, inj, anc, meta or {})
                writer.record(e)
                entries.append(e)

            cpath, mpath, linj = spec["clean_dir"]["path"], spec["mixed_dir"]["path"], spec["mixed_dir"]["list_injected"]
            for v in views:
                wid = _open_finder_window(cpath, v)
                try:
                    _snap(f"clean_{v.split()[0]}", "clean", [], ["README.md", "AppModel.swift"])
                finally:
                    _close_finder_window(wid)
            wid = _open_finder_window(cpath, "list view")
            try:
                _select_and_ql(cpath, spec["clean_dir"]["quicklook_clean"][r % 3], lambda: _snap("quicklook_clean", "clean", [], ["PORT=8080"], 0.35))
            finally:
                _close_finder_window(wid)
            for v in ("list view", "column view"):
                wid = _open_finder_window(mpath, v)
                try:
                    _snap(f"mixed_{v.split()[0]}", "mixed", linj, ["README.md"])
                finally:
                    _close_finder_window(wid)
            wid = _open_finder_window(mpath, "list view")
            try:
                for fn, items in spec["mixed_dir"]["quicklook_secrets"]:
                    _select_and_ql(mpath, fn, lambda fn=fn, items=items, linj=linj: _snap("quicklook_secret", "mixed", items + linj, ["PORT=8080", "README.md"], 0.35, {"file": fn}))
            finally:
                _close_finder_window(wid)
    finally:
        if sb.exists():
            shutil.rmtree(sb, ignore_errors=True)
    return entries
