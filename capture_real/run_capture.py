"""Phase B unified real-UI 4-app macOS capture orchestrator (`cmux`, `Safari`, `Maccy`, `Finder`).

Captures ~1,100-1,300 real 2560x1440 screenshots directly from the 4 real macOS apps on Odyssey G5
across strictly identity-disjoint `train` / `val` / `test` splits with 0 real PII:
  - `cmux`: real cmux windows/splits running authentic `agy`, `codex`, `claude_code`, `omp` TUIs
  - `Safari`: real Safari window with real public websites + realistic local SaaS/billing/inbox apps
  - `Finder`: real macOS Finder (List/Column/Icon + Quick Look) on synthetic `/tmp` folder trees
  - `Maccy`: real Maccy (atomic crash-safe WAL DB swap!) floated over clean real cmux/Safari/Finder

NEVER run without the user stepping away from the keyboard/mouse (unless `--dry-run` is set!).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .cmux_scenarios import (
    CmuxWindowSession,
    capture_cmux_batch,
    render_agent_transcript,
)
from .common import ManifestWriter, make_split_pool
from .finder_scenarios import capture_finder_batch
from .maccy_scenarios import capture_maccy_batch, recover_orphan_maccy_backup
from .safari_scenarios import (
    SafariWindowSession,
    _LocalSafariServer,
    capture_safari_batch,
    render_safari_page,
)

# Default ~712 real 2560x1440 frames (~9-11 min total unattended macOS capture):
#   train: ~496 frames (expands 12x -> ~5,500+ real-geometry Stage B graphs!)
#   val:   ~108 frames | test: ~108 frames (strictly identity-disjoint)
DEFAULT_PLAN: dict[str, dict[str, int]] = {
    "train": {"cmux": 180, "safari": 140, "maccy_batches": 16, "maccy_rows": 6, "finder_rounds": 10},
    "val":   {"cmux": 36,  "safari": 28,  "maccy_batches": 4,  "maccy_rows": 5, "finder_rounds": 3},
    "test":  {"cmux": 36,  "safari": 28,  "maccy_batches": 4,  "maccy_rows": 5, "finder_rounds": 3},
}


def run_split(
    out_dir: Path,
    split: str,
    apps: set[str],
    *,
    plan: dict[str, int],
    seed: int = 2026,
    dry_run: bool = False,
) -> dict[str, int]:
    writer = ManifestWriter(out_dir)
    pool, rng = make_split_pool(split, seed)
    counts: dict[str, int] = {}

    if "cmux" in apps and plan["cmux"] > 0:
        print(f"[Phase B] {split}/cmux ({plan['cmux']} frames, dry_run={dry_run})...", flush=True)
        res = capture_cmux_batch(writer, pool, rng, split=split, count=plan["cmux"], dry_run=dry_run)
        counts["cmux"] = len(res)

    if "safari" in apps and plan["safari"] > 0:
        print(f"[Phase B] {split}/safari ({plan['safari']} frames, dry_run={dry_run})...", flush=True)
        res = capture_safari_batch(writer, pool, rng, split=split, count=plan["safari"], dry_run=dry_run)
        counts["safari"] = len(res)

    if "finder" in apps and plan["finder_rounds"] > 0:
        print(f"[Phase B] {split}/finder ({plan['finder_rounds']} rounds, dry_run={dry_run})...", flush=True)
        res = capture_finder_batch(writer, pool, rng, split=split, rounds=plan["finder_rounds"], dry_run=dry_run)
        counts["finder"] = len(res)

    if "maccy" in apps and plan["maccy_batches"] > 0:
        print(
            f"[Phase B] {split}/maccy ({plan['maccy_batches']} batches x {plan['maccy_rows']} rows, dry_run={dry_run})...",
            flush=True,
        )
        if dry_run:
            res = capture_maccy_batch(
                writer, pool, rng, split=split,
                batches=plan["maccy_batches"], rows_per_batch=plan["maccy_rows"], dry_run=True,
            )
            counts["maccy"] = len(res)
        else:
            # Float real Maccy over CLEAN real cmux (half) and CLEAN real Safari (half) so Maccy's
            # real translucency always overlaps authentic app chrome with zero personal pixels behind it!
            half_a = max(1, plan["maccy_batches"] // 2)
            half_b = max(0, plan["maccy_batches"] - half_a)
            total_maccy = 0

            with CmuxWindowSession() as cmux_bg:
                surfaces = cmux_bg.make_split_layout("hsplit2")
                for idx_s, sref in enumerate(surfaces):
                    ansi, _, _ = render_agent_transcript(
                        ("agy", "claude_code")[idx_s % 2], pool, rng, mode="clean", width_cols=68
                    )
                    cmux_bg.display_ansi_in_surface(sref, ansi, idx_s)
                time.sleep(0.5)

                def _focus_cmux_bg():
                    from .cmux_scenarios import _cmux_cmd
                    from .common import run_applescript

                    if cmux_bg.window_ref:
                        _cmux_cmd("focus-window", "--window", cmux_bg.window_ref, check=False)
                    run_applescript('tell application "cmux" to activate')

                res_a = capture_maccy_batch(
                    writer, pool, rng, split=split,
                    batches=half_a, rows_per_batch=plan["maccy_rows"], batch_offset=0,
                    on_before_open=_focus_cmux_bg, dry_run=False,
                )
                total_maccy += len(res_a)

            if half_b > 0:
                with _LocalSafariServer() as srv, SafariWindowSession() as saf_bg:
                    doc, _, _, _, _ = render_safari_page("cloud_console", pool, rng, mode="clean", dark=True)
                    srv.set_page("/bg.html", doc)
                    url = f"http://127.0.0.1:{srv.port}/bg.html"
                    saf_bg.navigate(url, wait_sec=0.7)

                    def _focus_safari_bg():
                        from .common import run_applescript

                        if saf_bg.win_id:
                            run_applescript(
                                f'tell application "Safari"\n'
                                f'  activate\n'
                                f'  set index of window id {saf_bg.win_id} to 1\n'
                                f'  set bounds of window id {saf_bg.win_id} to {{0, 25, 2560, 1440}}\n'
                                f'end tell'
                            )

                    res_b = capture_maccy_batch(
                        writer, pool, rng, split=split,
                        batches=half_b, rows_per_batch=plan["maccy_rows"], batch_offset=half_a,
                        on_before_open=_focus_safari_bg, dry_run=False,
                    )
                    total_maccy += len(res_b)

            counts["maccy"] = total_maccy

    return counts


def main():
    parser = argparse.ArgumentParser(description="Real 4-app macOS UI capture orchestrator (Phase B)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for PNGs + manifest.jsonl")
    parser.add_argument("--splits", type=str, default="train,val,test", help="Comma-separated splits")
    parser.add_argument("--apps", type=str, default="cmux,safari,finder,maccy", help="Comma-separated apps")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale frame counts (e.g. 0.5 for faster test)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dry-run", action="store_true", help="Validate generators/manifests with ZERO GUI touch")
    parser.add_argument("--recover-maccy", action="store_true", help="Recover orphaned Maccy backup DB if present")
    args = parser.parse_args()

    if args.recover_maccy:
        recovered = recover_orphan_maccy_backup()
        print(f"Maccy orphan backup recovered: {recovered}")
        return

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    apps = {a.strip() for a in args.apps.split(",") if a.strip()}
    t0 = time.monotonic()
    summary: dict[str, dict[str, int]] = {}

    for sp in splits:
        base = DEFAULT_PLAN[sp]
        scaled = {k: max(1, round(v * args.scale)) if v > 0 else 0 for k, v in base.items()}
        summary[sp] = run_split(args.out, sp, apps, plan=scaled, seed=args.seed, dry_run=args.dry_run)

    elapsed = round(time.monotonic() - t0, 1)
    report = {"elapsed_sec": elapsed, "dry_run": args.dry_run, "counts": summary}
    if not args.dry_run:
        (args.out / "capture_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
