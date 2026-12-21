"""Unified real-UI 4-app macOS capture orchestrator (`cmux`, `Safari`, `Maccy`, `Finder`)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .cmux_scenarios import (
    CmuxWindowSession,
    _cmux_cmd,
    capture_cmux_batch,
    render_agent_transcript,
)
from .common import ManifestWriter, make_split_pool, run_applescript
from .finder_scenarios import capture_finder_batch
from .maccy_scenarios import capture_maccy_batch, recover_orphan_maccy_backup
from .safari_scenarios import (
    SafariWindowSession,
    _LocalSafariServer,
    capture_safari_batch,
    render_safari_page,
)

DEFAULT_PLAN: dict[str, dict[str, int]] = {
    "train": {"cmux": 180, "safari": 140, "maccy_batches": 16, "maccy_rows": 6, "finder_rounds": 10},
    "val":   {"cmux": 36,  "safari": 28,  "maccy_batches": 4,  "maccy_rows": 5, "finder_rounds": 3},
    "test":  {"cmux": 36,  "safari": 28,  "maccy_batches": 4,  "maccy_rows": 5, "finder_rounds": 3},
}


def run_split(out_dir: Path, split: str, apps: set[str], *, plan: dict[str, int], seed: int = 2026, dry_run: bool = False) -> dict[str, int]:
    writer = ManifestWriter(out_dir)
    pool, rng = make_split_pool(split, seed)
    counts: dict[str, int] = {}

    if "cmux" in apps and plan["cmux"] > 0:
        counts["cmux"] = len(capture_cmux_batch(writer, pool, rng, split=split, count=plan["cmux"], dry_run=dry_run))
    if "safari" in apps and plan["safari"] > 0:
        counts["safari"] = len(capture_safari_batch(writer, pool, rng, split=split, count=plan["safari"], dry_run=dry_run))
    if "finder" in apps and plan["finder_rounds"] > 0:
        counts["finder"] = len(capture_finder_batch(writer, pool, rng, split=split, rounds=plan["finder_rounds"], dry_run=dry_run))
    if "maccy" in apps and plan["maccy_batches"] > 0:
        if dry_run:
            counts["maccy"] = len(capture_maccy_batch(writer, pool, rng, split=split, batches=plan["maccy_batches"], rows_per_batch=plan["maccy_rows"], dry_run=True))
        else:
            half_a = max(1, plan["maccy_batches"] // 2)
            half_b = max(0, plan["maccy_batches"] - half_a)
            total = 0
            with CmuxWindowSession() as cmux_bg:
                for i, sref in enumerate(cmux_bg.make_split_layout("hsplit2")):
                    cmux_bg.display_ansi_in_surface(sref, render_agent_transcript(("agy", "claude_code")[i % 2], pool, rng, mode="clean", width_cols=68)[0], i)
                time.sleep(0.5)
                focus_c = lambda: ((_cmux_cmd("focus-window", "--window", cmux_bg.window_ref, check=False) if cmux_bg.window_ref else None), run_applescript('tell application "cmux" to activate'))
                total += len(capture_maccy_batch(writer, pool, rng, split=split, batches=half_a, rows_per_batch=plan["maccy_rows"], batch_offset=0, on_before_open=focus_c, dry_run=False))
            if half_b > 0:
                with _LocalSafariServer() as srv, SafariWindowSession() as saf_bg:
                    srv.set_page("/bg.html", render_safari_page("cloud_console", pool, rng, mode="clean", dark=True)[0])
                    saf_bg.navigate(f"http://127.0.0.1:{srv.port}/bg.html", wait_sec=0.7)
                    focus_s = lambda: run_applescript(f'tell application "Safari"\n activate\n set index of window id {saf_bg.win_id} to 1\n set bounds of window id {saf_bg.win_id} to {{0, 25, 2560, 1440}}\nend tell') if saf_bg.win_id else None
                    total += len(capture_maccy_batch(writer, pool, rng, split=split, batches=half_b, rows_per_batch=plan["maccy_rows"], batch_offset=half_a, on_before_open=focus_s, dry_run=False))
            counts["maccy"] = total
    return counts


def main():
    p = argparse.ArgumentParser(description="Real 4-app macOS UI capture orchestrator")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--splits", type=str, default="train,val,test")
    p.add_argument("--apps", type=str, default="cmux,safari,finder,maccy")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--recover-maccy", action="store_true")
    a = p.parse_args()
    if a.recover_maccy:
        print(f"Maccy orphan backup recovered: {recover_orphan_maccy_backup()}")
        return
    t0 = time.monotonic()
    apps = {x.strip() for x in a.apps.split(",") if x.strip()}
    summary = {
        sp: run_split(a.out, sp, apps, plan={k: max(1, round(v * a.scale)) if v > 0 else 0 for k, v in DEFAULT_PLAN[sp].items()}, seed=a.seed, dry_run=a.dry_run)
        for sp in (s.strip() for s in a.splits.split(",") if s.strip())
    }
    rep = {"elapsed_sec": round(time.monotonic() - t0, 1), "dry_run": a.dry_run, "counts": summary}
    if not a.dry_run:
        (a.out / "capture_summary.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
