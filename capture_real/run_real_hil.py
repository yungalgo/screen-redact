"""Autonomous 4-App + 60 FPS Video Live Real-UI Hardware-in-the-Loop (HIL) Runner.

Drives the 4 REAL macOS apps (`cmux`, `Maccy`, `Safari` [clean, mixed+scroll, 60fps video],
`Finder`) on Odyssey G5 -> HDMI 60 Hz -> Windows RTX 3090 live 3-model `screen-redact`
pipeline (ZERO fake HTML app clones!).

Privacy guarantee:
  - Opens the dedicated synthetic `cmux` window FIRST so Odyssey G5 is 100% covered before
    Windows capture begins (`--wait-flag`), and focuses synthetic backdrops before Maccy opens.
  - Uses `MaccySwapGuard` atomic APFS folder swap so the user's 1.3 GB Maccy DB is untouched.
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess
import time
from pathlib import Path

from .cmux_scenarios import CmuxWindowSession, _cmux_cmd, render_agent_transcript
from .common import make_split_pool, run_applescript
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


def build_safari_video_page(secret_token: str, secret_email: str) -> str:
    """Real Safari page with a smooth 60 FPS animated video canvas + adjacent clean text & secrets.

    Tests simultaneous:
      - 60 FPS video playback smoothness (effective distinct FPS through Gate)
      - 0 false positives inside moving video pixels/shapes
      - 0 flicker / 0 box edge jitter on static secrets sitting right beside 60 FPS motion
      - 0 vertical bleed onto tightly-spaced clean lines directly above/below each secret
    """
    tok = html.escape(secret_token)
    eml = html.escape(secret_email)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Stream Deck — Live Video + Docs</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #101218; color: #e6eaf2;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
    display: flex; height: 100vh; width: 100vw; overflow: hidden;
  }}
  .video-col {{
    flex: 0 0 60vw; padding: 24px; display: flex; flex-direction: column; gap: 12px;
  }}
  canvas {{
    width: 100%; height: 76vh; border-radius: 12px; background: #0a0c12;
    border: 1px solid #262c3a; display: block;
  }}
  .meta {{ font-size: 15px; color: #9aa4b8; line-height: 1.45; }}
  .side-col {{
    flex: 1; background: #161a24; border-left: 1px solid #262c3a;
    padding: 28px 24px; font-family: "SF Mono", Menlo, monospace; font-size: 14px;
    line-height: 24px; min-width: 0;
  }}
  .side-col h2 {{
    font-family: -apple-system, sans-serif; font-size: 18px; margin-bottom: 18px; color: #f4f6fb;
  }}
  .line {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .muted {{ color: #8c96aa; }}
</style>
</head>
<body>
  <div class="video-col">
    <canvas id="vid" width="1500" height="844"></canvas>
    <div class="meta">
      <div><strong>60 FPS Hardware Pipeline Benchmark</strong> — smooth motion video playback (no text inside video frame)</div>
      <div>Build target: release/v2.4.1 | Host: http://127.0.0.1:8080/health | Status: OK</div>
    </div>
  </div>
  <div class="side-col">
    <h2>Deployment Notes</h2>
    <div class="line muted"># Environment configuration</div>
    <div class="line">PORT=8080</div>
    <div class="line">LOG_LEVEL=info</div>
    <div class="line">APP_ENV=staging</div>
    <div class="line">export CUDA_VISIBLE_DEVICES=0</div>
    <div class="line">API_TOKEN={tok}</div>
    <div class="line">MAX_WORKERS=4</div>
    <div class="line">CACHE_TTL_SEC=300</div>
    <div class="line muted"># Owner contact</div>
    <div class="line">Maintainer: Alex Rivera</div>
    <div class="line">Billing Email: {eml}</div>
    <div class="line">Repo: https://github.com/yungalgo/screen-redact</div>
    <div class="line">Branch: main (commit 9f41c2b8)</div>
    <div class="line">across every frame without flicker</div>
  </div>
<script>
const c = document.getElementById("vid");
const ctx = c.getContext("2d");
let t = 0;
function draw(now) {{
  t = now * 0.001;
  const g = ctx.createLinearGradient(0, 0, c.width, c.height);
  g.addColorStop(0, `hsl(${{(t * 38) % 360}}, 55%, 18%)`);
  g.addColorStop(1, `hsl(${{(t * 38 + 110) % 360}}, 55%, 12%)`);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, c.width, c.height);

  // Smooth moving geometric scene (simulates 60 FPS video motion across ~60% of the 1440p screen)
  for (let i = 0; i < 14; i++) {{
    const phase = t * (1.2 + i * 0.17) + i * 0.9;
    const x = 140 + ((Math.sin(phase) * 0.5 + 0.5) * (c.width - 280));
    const y = 120 + ((Math.cos(phase * 0.83 + i) * 0.5 + 0.5) * (c.height - 240));
    const r = 42 + 24 * Math.sin(t * 2.1 + i);
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = `hsla(${{(i * 29 + t * 60) % 360}}, 75%, 58%, 0.72)`;
    ctx.fill();
  }}

  // Sweeping progress bar along bottom of video so every single frame has crisp 60 FPS motion
  const bx = (t * 480) % (c.width - 120);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(bx, c.height - 24, 120, 8);
  requestAnimationFrame(draw);
}}
requestAnimationFrame(draw);
</script>
</body>
</html>"""


def build_real_hil_plan(seed: int = 9999) -> dict:
    """Deterministic split-disjoint (`hil`) ground-truth specification for all 4 real apps + 60fps video."""
    pool, rng = make_split_pool("hil", seed)
    cmux_clean_ansi, _, cmux_clean_anc = render_agent_transcript(
        "claude_code", pool, rng, mode="clean", width_cols=68
    )
    cmux_mixed_ansi, cmux_mixed_inj, _ = render_agent_transcript(
        "agy", pool, rng, mode="mixed", width_cols=68
    )
    saf_clean_html, _, _, _, saf_clean_anc = render_safari_page(
        "empty_or_filled_form", pool, rng, mode="clean", dark=True
    )
    saf_mixed_html, _, saf_mixed_q, saf_mixed_inj, _ = render_safari_page(
        "cloud_console", pool, rng, mode="mixed", dark=True
    )
    maccy_items, maccy_inj, maccy_anc = build_maccy_batch_items(pool, rng, mode="mixed")

    vid_token, _ = pool.secret("openai")
    vid_email = pool.person().email
    saf_video_html = build_safari_video_page(vid_token, vid_email)

    # Pre-compute deterministic Finder secrets using same seed!
    f_pool, f_rng = make_split_pool("hil", seed + 10000)
    tmp_sb = SANDBOX_ROOT / "_plan_preview"
    try:
        f_spec = build_finder_sandbox(tmp_sb, f_pool, f_rng)
        finder_secrets = [x["text"] for x in f_spec["mixed_dir"]["list_injected"]] + [
            x["text"] for x in f_spec["mixed_dir"]["quicklook_secrets"][0][1]
        ]
    finally:
        if tmp_sb.exists():
            subprocess.run(["rm", "-rf", str(tmp_sb)], check=False)

    all_secrets = list(
        dict.fromkeys(
            [x["text"] for x in cmux_mixed_inj]
            + [x["text"] for x in maccy_inj]
            + [x["text"] for x in saf_mixed_inj]
            + [vid_token, vid_email]
            + finder_secrets
        )
    )

    return {
        "seed": seed,
        "all_secrets": all_secrets,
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
            "video_html": saf_video_html,
            "secrets": [x["text"] for x in saf_mixed_inj],
            "video_secrets": [vid_token, vid_email],
            "clean": saf_clean_anc,
        },
        "maccy": {
            "items": maccy_items,
            "secrets": [x["text"] for x in maccy_inj],
            "clean": maccy_anc,
        },
        "finder": {
            "secrets": finder_secrets,
        },
    }


def play_real_apps_sequence(
    plan: dict,
    *,
    hold_sec: float = 4.0,
    video_sec: float = 6.0,
    wait_flag: Path | None = None,
    timeline_path: Path | None = None,
) -> dict:
    """Drive all 4 real macOS apps + 60fps Safari video in sequence on Odyssey G5."""
    seed = int(plan.get("seed", 9999))
    f_pool, f_rng = make_split_pool("hil", seed + 10000)
    segments: list[dict] = []
    t_origin: float | None = None

    def mark_start(name: str, kind: str) -> dict:
        nonlocal t_origin
        now = time.monotonic()
        if t_origin is None:
            t_origin = now
        seg = {"name": name, "kind": kind, "t_start": round(now - t_origin, 2), "t_end": 0.0}
        segments.append(seg)
        return seg

    def mark_end(seg: dict) -> None:
        assert t_origin is not None
        seg["t_end"] = round(time.monotonic() - t_origin, 2)

    # 1. Real cmux (2-pane split: left clean Claude Code, right mixed agy with secrets)
    with CmuxWindowSession() as cmux:
        surfaces = cmux.make_split_layout("hsplit2")
        if len(surfaces) >= 2:
            cmux.display_ansi_in_surface(surfaces[0], plan["cmux"]["clean_ansi"], 0)
            cmux.display_ansi_in_surface(surfaces[1], plan["cmux"]["mixed_ansi"], 1)
        if cmux.window_ref:
            _cmux_cmd("focus-window", "--window", cmux.window_ref, check=False)
        run_applescript('tell application "cmux" to activate')

        # Wait until Windows prints CAPTURE_READY while Odyssey G5 is already 100% covered!
        if wait_flag is not None:
            deadline = time.monotonic() + 60.0
            while not wait_flag.exists() and time.monotonic() < deadline:
                time.sleep(0.10)

        seg = mark_start("cmux_split", "static")
        time.sleep(hold_sec * 0.75)
        mark_end(seg)

        # 1b. Live typing + rapid streaming output/scroll + bottom waveform animation in left pane
        # while secrets stay live & masked in right pane (directly stress-tests real-world flicker!).
        if len(surfaces) >= 2:
            stress_py = cmux.temp_dir / "typing_scroll_stress.py"
            stress_py.write_text(
                "import sys, time\n"
                "sys.stdout.write('\\n> ')\n"
                "sys.stdout.flush()\n"
                "msg = 'uv run pytest -v && python -m screen_redact.live --capture --require-classifier'\n"
                "for ch in msg:\n"
                "    sys.stdout.write(ch); sys.stdout.flush(); time.sleep(0.032)\n"
                "sys.stdout.write('\\n')\n"
                "for i in range(36):\n"
                "    sys.stdout.write(f'[{i:02d}] pass test_stage_{i%6} latency={8.2 + (i%5)*0.4:.1f}ms PORT=8080\\n')\n"
                "    sys.stdout.flush(); time.sleep(0.065)\n"
                "bars = ['▁▂▃▅▆▇█▇▆▅▃▂▁', '▂▄▆█▇▅▃▂▃▅▇█▆▄', '▃▆█▆▃▁▂▄▆█▆▄▂▁', '▅▇▅▃▂▄▆█▆▄▂▃▅▇']\n"
                "for k in range(36):\n"
                "    sys.stdout.write('\\r  listening ' + bars[k % 4] + f'  {k*50:4d}ms  ')\n"
                "    sys.stdout.flush(); time.sleep(0.050)\n"
                "sys.stdout.write('\\n')\n",
                encoding="utf-8",
            )
            seg = mark_start("cmux_typing_scroll_waveform", "dynamic")
            _cmux_cmd(
                "send",
                "--window",
                cmux.window_ref or "",
                "--surface",
                surfaces[0],
                f"python3 {stress_py}\n",
                check=False,
            )
            time.sleep(7.5)
            mark_end(seg)

        # 2. Real Maccy popped right ON TOP OF clean cmux
        if len(surfaces) >= 2:
            cmux.display_ansi_in_surface(surfaces[1], plan["cmux"]["clean_ansi"], 1)
        with MaccySwapGuard():
            for txt in plan["maccy"]["items"]:
                _pbcopy(txt)
            time.sleep(0.5)
            if cmux.window_ref:
                _cmux_cmd("focus-window", "--window", cmux.window_ref, check=False)
            run_applescript('tell application "cmux" to activate')
            time.sleep(0.3)
            seg = mark_start("maccy_popup", "interactive")
            open_maccy_popup()
            try:
                time.sleep(1.5)
                for step in range(4):
                    if step > 0:
                        arrow_down_maccy(1, wait_preview=(step % 2 == 1))
                    time.sleep(0.9)
            finally:
                close_maccy_popup()
            mark_end(seg)

        # 3. Real Safari (clean form -> mixed console + scroll -> 60 FPS video + side secrets)
        # Keeping the clean synthetic cmux window underneath guarantees 100% synthetic backdrop behind Finder too!
        with _LocalSafariServer() as srv, SafariWindowSession() as safari:
            srv.set_page("/clean.html", plan["safari"]["clean_html"])
            srv.set_page("/mixed.html", plan["safari"]["mixed_html"])
            srv.set_page("/video.html", plan["safari"]["video_html"])

            safari.navigate(f"http://127.0.0.1:{srv.port}/clean.html", wait_sec=0.7)
            seg = mark_start("safari_clean", "static")
            time.sleep(hold_sec * 0.75)
            mark_end(seg)

            safari.navigate(
                f"http://127.0.0.1:{srv.port}/mixed.html?{plan['safari']['mixed_query']}",
                wait_sec=0.7,
            )
            seg = mark_start("safari_mixed", "static")
            time.sleep(hold_sec * 0.85)
            mark_end(seg)

            # Smooth scroll on Safari mixed page to test scroll tracking & 0 blackouts
            seg = mark_start("safari_scroll", "scroll")
            for _ in range(5):
                run_applescript(
                    'tell application "Safari" to do JavaScript "window.scrollBy({top: 140, behavior: \'smooth\'});" in front document'
                )
                time.sleep(0.35)
            mark_end(seg)

            # 60 FPS animated video playback beside static clean text + secrets!
            safari.navigate(f"http://127.0.0.1:{srv.port}/video.html", wait_sec=0.7)
            seg = mark_start("safari_60fps_video", "video")
            time.sleep(video_sec)
            mark_end(seg)

        # 4. Real macOS Finder (clean list view -> mixed list + Quick Look secret .env)
        sandbox = SANDBOX_ROOT / "hil_live"
        try:
            spec = build_finder_sandbox(sandbox, f_pool, f_rng)
            cpath = spec["clean_dir"]["path"]
            wid = _open_finder_window(cpath, "list view")
            try:
                seg = mark_start("finder_clean", "static")
                time.sleep(hold_sec * 0.75)
                mark_end(seg)
            finally:
                _close_finder_window(wid)

            mpath = spec["mixed_dir"]["path"]
            wid2 = _open_finder_window(mpath, "list view")
            try:
                fname, _items = spec["mixed_dir"]["quicklook_secrets"][0]
                _select_file_in_finder(mpath, fname)
                _toggle_quicklook()
                try:
                    seg = mark_start("finder_quicklook", "static")
                    time.sleep(hold_sec)
                    mark_end(seg)
                finally:
                    _toggle_quicklook()
            finally:
                _close_finder_window(wid2)
        finally:
            if sandbox.exists():
                subprocess.run(["rm", "-rf", str(sandbox)], check=False)

    result = {
        "played": True,
        "total_secrets": len(plan["all_secrets"]),
        "segments": segments,
    }
    if timeline_path is not None:
        timeline_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description="Drive 4 real macOS apps + 60fps video for live HDMI HIL audit")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-plan", type=Path, default=None, help="Write JSON secret plan for Windows auditor")
    parser.add_argument("--write-timeline", type=Path, default=None, help="Write executed scene timestamps JSON")
    parser.add_argument("--wait-flag", type=Path, default=None, help="Hold cmux cover until this file appears")
    parser.add_argument("--hold-sec", type=float, default=4.0)
    parser.add_argument("--video-sec", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=9999)
    args = parser.parse_args()

    plan = build_real_hil_plan(seed=args.seed)
    if args.write_plan is not None:
        args.write_plan.write_text(
            json.dumps(
                {
                    "all_secrets": plan["all_secrets"],
                    "video_secrets": plan["safari"]["video_secrets"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "cmux_secrets": len(plan["cmux"]["secrets"]),
                    "safari_secrets": len(plan["safari"]["secrets"]),
                    "video_secrets": len(plan["safari"]["video_secrets"]),
                    "maccy_secrets": len(plan["maccy"]["secrets"]),
                    "finder_secrets": len(plan["finder"]["secrets"]),
                    "total_unique_secrets": len(plan["all_secrets"]),
                },
                indent=2,
            )
        )
        return

    res = play_real_apps_sequence(
        plan,
        hold_sec=args.hold_sec,
        video_sec=args.video_sec,
        wait_flag=args.wait_flag,
        timeline_path=args.write_timeline,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
