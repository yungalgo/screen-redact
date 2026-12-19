"""Phase D Live Real-App Hardware-in-the-Loop (HIL) Runner.

Drives the 4 REAL macOS apps (`cmux`, `Safari`, `Maccy`, `Finder`) on Odyssey G5 -> HDMI ->
Windows RTX 3090 live 3-model `screen-redact` pipeline (ZERO fake HTML clones!) while Windows
captures, redacts, and independently OCR-audits every output frame for:
  - 0 leaked secrets/credentials/contact/location PII
  - 0 blackouts (`late` / `overload` / `scan_error`)
  - 0 static flicker
  - Clean hard negatives (file paths, code, `"across"`, `PORT=8080`, public sites) stay visible!
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time

from .cmux_scenarios import CmuxWindowSession, render_agent_transcript
from .common import make_split_pool
from .finder_scenarios import (
    SANDBOX_ROOT,
    _close_finder_window,
    _open_finder_window,
    _select_file_in_finder,
    _toggle_quicklook,
    build_finder_sandbox,
)
from .maccy_scenarios import (
    MaccySwapGuard,
    _pbcopy,
    arrow_down_maccy,
    build_maccy_batch_items,
    close_maccy_popup,
    open_maccy_popup,
)
from .safari_scenarios import (
    SafariWindowSession,
    _LocalSafariServer,
    render_safari_page,
)


def build_real_hil_plan(seed: int = 9999) -> dict:
    """Deterministic split-disjoint (`hil`) ground-truth specification for the 4 real apps."""
    pool, rng = make_split_pool("hil", seed)
    cmux_clean_ansi, _, cmux_clean_anc = render_agent_transcript("claude_code", pool, rng, mode="clean", width_cols=68)
    cmux_mixed_ansi, cmux_mixed_inj, _ = render_agent_transcript("agy", pool, rng, mode="mixed", width_cols=68)
    saf_clean_html, _, _, _, saf_clean_anc = render_safari_page("empty_or_filled_form", pool, rng, mode="clean", dark=True)
    saf_mixed_html, _, saf_mixed_q, saf_mixed_inj, _ = render_safari_page("cloud_console", pool, rng, mode="mixed", dark=True)
    maccy_items, maccy_inj, maccy_anc = build_maccy_batch_items(pool, rng, mode="mixed")

    return {
        "cmux": {
            "clean_ansi": cmux_clean_ansi,
            "mixed_ansi": cmux_mixed_ansi,
            "secrets": [x["text"] for x in cmux_mixed_inj],
            "clean": cmux_clean_anc,
        },
        "safari": {
            "clean_html": saf_clean_html,
            "mixed_html": saf_mixed_html,
            "mixed_query": saf_mixed_q,
            "secrets": [x["text"] for x in saf_mixed_inj],
            "clean": saf_clean_anc,
        },
        "maccy": {
            "items": maccy_items,
            "secrets": [x["text"] for x in maccy_inj],
            "clean": maccy_anc,
        },
    }


def play_real_apps_sequence(plan: dict, *, hold_sec: float = 5.0) -> dict:
    """Drive all 4 real macOS apps in sequence on Odyssey G5 for live HDMI capture."""
    pool, rng = make_split_pool("hil", 19999)
    finder_secrets: list[str] = []

    # 1. Real cmux (2-pane split: left clean Claude Code, right mixed agy with secrets)
    with CmuxWindowSession() as cmux:
        surfaces = cmux.make_split_layout("hsplit2")
        if len(surfaces) >= 2:
            cmux.display_ansi_in_surface(surfaces[0], plan["cmux"]["clean_ansi"], 0)
            cmux.display_ansi_in_surface(surfaces[1], plan["cmux"]["mixed_ansi"], 1)
        time.sleep(hold_sec)

        # 2. Real Maccy popped right ON TOP OF real cmux (tests translucent dual-pane consistency!)
        with MaccySwapGuard():
            for txt in plan["maccy"]["items"]:
                _pbcopy(txt)
            time.sleep(0.5)
            open_maccy_popup()
            try:
                for step in range(6):
                    if step > 0:
                        arrow_down_maccy(1)
                    time.sleep(0.85)
            finally:
                close_maccy_popup()

    # 3. Real Safari (clean empty form -> mixed API keys console)
    with _LocalSafariServer() as srv, SafariWindowSession() as safari:
        srv.set_page("/clean.html", plan["safari"]["clean_html"])
        srv.set_page("/mixed.html", plan["safari"]["mixed_html"])
        safari.navigate(f"http://127.0.0.1:{srv.port}/clean.html", wait_sec=0.8)
        time.sleep(hold_sec * 0.7)
        safari.navigate(f"http://127.0.0.1:{srv.port}/mixed.html?{plan['safari']['mixed_query']}", wait_sec=0.8)
        time.sleep(hold_sec)

    # 4. Real macOS Finder (clean list view -> Quick Look secret .env)
    sandbox = SANDBOX_ROOT / "hil_live"
    try:
        spec = build_finder_sandbox(sandbox, pool, rng)
        cpath = spec["clean_dir"]["path"]
        wid = _open_finder_window(cpath, "list view")
        try:
            time.sleep(hold_sec * 0.7)
        finally:
            _close_finder_window(wid)

        mpath = spec["mixed_dir"]["path"]
        wid2 = _open_finder_window(mpath, "list view")
        try:
            fname, items = spec["mixed_dir"]["quicklook_secrets"][0]
            finder_secrets = [x["text"] for x in items]
            _select_file_in_finder(mpath, fname)
            _toggle_quicklook()
            try:
                time.sleep(hold_sec)
            finally:
                _toggle_quicklook()
        finally:
            _close_finder_window(wid2)
    finally:
        if sandbox.exists():
            subprocess.run(["rm", "-rf", str(sandbox)], check=False)

    return {
        "all_secrets": plan["cmux"]["secrets"] + plan["maccy"]["secrets"] + plan["safari"]["secrets"] + finder_secrets,
        "finder_secrets": finder_secrets,
    }


def main():
    parser = argparse.ArgumentParser(description="Drive 4 real macOS apps for live HDMI HIL check")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--hold-sec", type=float, default=5.0)
    args = parser.parse_args()

    plan = build_real_hil_plan()
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "cmux_secrets": len(plan["cmux"]["secrets"]),
                    "safari_secrets": len(plan["safari"]["secrets"]),
                    "maccy_secrets": len(plan["maccy"]["secrets"]),
                },
                indent=2,
            )
        )
        return

    res = play_real_apps_sequence(plan, hold_sec=args.hold_sec)
    print(json.dumps({"played": True, "total_secrets": len(res["all_secrets"])}, indent=2))


if __name__ == "__main__":
    main()
