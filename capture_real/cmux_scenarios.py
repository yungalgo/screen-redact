"""Real `cmux` scenario generator & native CLI driver (`agy`, `codex`, `claude_code`, `omp`)."""

from __future__ import annotations

import random
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Self

from datagen.identities import IdentityPool

from .common import (
    CLEAN_PROSE_SNIPPETS,
    HARMLESS_ENV_LINES,
    CaptureManifestEntry,
    ManifestWriter,
    capture_main_display,
    make_secret_bundle,
    pick_code_lines,
    pick_terminal_lines,
    random_build_tag,
    random_git_diffstat_lines,
    random_git_sha,
    random_test_pass_lines,
    random_uuid,
    run_applescript,
)

CMUX_BIN = "/Applications/cmux.app/Contents/Resources/bin/cmux"
AGENT_STYLES = ("agy", "codex", "claude_code", "omp")
RST, BOLD, RED, GRN, YLW, BLU, CYN, MAG, GRY, WHT, BG_BAR, BG_ADD = (
    "\x1b[0m", "\x1b[1m", "\x1b[38;5;203m", "\x1b[38;5;114m", "\x1b[38;5;221m", "\x1b[38;5;75m",
    "\x1b[38;5;81m", "\x1b[38;5;177m", "\x1b[38;5;244m", "\x1b[38;5;252m", "\x1b[48;5;236m", "\x1b[48;5;22m",
)


def render_agent_transcript(agent: str, pool: IdentityPool, rng: random.Random, *, mode: str, width_cols: int = 110) -> tuple[str, list[dict[str, str]], list[str]]:
    inj: list[dict[str, str]] = []
    b = make_secret_bundle(pool, rng)
    sha, uuid, btag = random_git_sha(rng, 40), random_uuid(rng), random_build_tag(rng)
    anc, rule = [btag, "PORT=8080"], "─" * min(96, width_cols)
    add = lambda t, c: inj.append({"text": t, "category": c})

    headers = {
        "agy": [f"{BG_BAR}{WHT} antigravity-cli {GRY}│{CYN} /Users/alex/repos/stream-shield {GRY}│{YLW} auto · xhigh {RST}", "", f"{GRY}○ Thought for {rng.randint(12, 95)}s{RST}", f"{BLU}▸ Running:{RST} {WHT}uv run pytest -v{RST}"],
        "codex": [f"{BOLD}{WHT}OpenAI Codex{RST} {GRY}v0.21 • main{RST}", f"{GRY}{rule}{RST}", f"{GRN}• Worked for 2m 18s{RST}", f"{WHT}• Ran{RST} {CYN}git diff --stat && pytest -q{RST}"],
        "claude_code": [f"{MAG}╭─ Claude Code{RST} {GRY}opus-4.6 · /Users/alex/repos/stream-shield (main){RST}", f"{GRY}○ Thought for 1m 20s{RST}", f"{GRN}●{RST} {BOLD}Bash{RST}({CYN}git status --short{RST})"],
        "omp": [f"{CYN}◆ omp{RST} {GRY}session:{sha[:8]} │ cwd:~/repos/stream{RST}", f"{GRY}{rule}{RST}", f"{YLW}[tool:shell]{RST} {WHT}Inspecting deployment logs{RST}"],
    }
    out = [*headers.get(agent, headers["omp"]), ""]

    if mode == "clean":
        sub = rng.choice(("code", "term", "prose"))
        if sub == "code":
            out.extend(f"  {GRN}{ln}{RST}" for ln in random_git_diffstat_lines(rng, 5))
            out.extend((f"{BG_ADD}{GRN}+ {ln}{RST}" if ln.startswith(("def ", "class ", "export ", "pub ")) else f"  {WHT}{ln}{RST}") for ln in pick_code_lines(rng, 14))
            out.append(f"{GRY}commit {sha} | trace={uuid} | PORT=8080 | {btag}{RST}")
        elif sub == "term":
            out.extend(f"{WHT}{ln}{RST}" for ln in pick_terminal_lines(rng, 12))
            out.extend(f"  {CYN}{ln}{RST}" for ln in rng.sample(HARMLESS_ENV_LINES, k=6))
            out.append(f"  {GRY}sha256:{sha[:32]}  AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE{RST}")
        else:
            out.extend(f"  {GRN}{ln}{RST}" for ln in random_test_pass_lines(rng, 7))
            out.extend(f"  {WHT}{ln}{RST}" for ln in rng.sample(CLEAN_PROSE_SNIPPETS, k=6))
    else:
        out.extend([f"{GRY}# Build {btag} | sha256:{sha[:24]} | http://127.0.0.1:8765/{RST}", *(f"  {WHT}{ln}{RST}" for ln in rng.sample(HARMLESS_ENV_LINES, k=4)), ""])
        sc = rng.choice(("env", "ssh", "curl", "contact", "wrap", "pem"))
        if sc == "env":
            emaps = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "github": "GITHUB_TOKEN", "stripe": "STRIPE_SECRET_KEY", "aws_key": "AWS_ACCESS_KEY_ID", "aws_secret": "AWS_SECRET_ACCESS_KEY", "password": "ADMIN_PASSWORD", "db_uri": "DATABASE_URL"}
            for k in rng.sample(tuple(emaps), k=rng.randint(3, 5)):
                v, c = b[k]
                out.append(f"  {YLW}{emaps[k]}{RST}={WHT}{v}{RST}")
                add(v, c)
            out.append(f"  {YLW}BILLING_EMAIL{RST}={WHT}{b['email'][0]}{RST}")
            add(b["email"][0], "email")
        elif sc == "ssh":
            for ln, val, cat in ((f"{GRN}$ ssh -i ~/.ssh/id_ed25519 deploy@{b['public_ip'][0]}{RST}", b["public_ip"][0], "ipv4"), (f"{WHT}ping -n 1 {b['lan_ip'][0]}{RST}", b["lan_ip"][0], "ipv4"), (f"{CYN}Local Channel ID: {b['hex32'][0]}{RST}", b["hex32"][0], "hex_secret"), (f"{WHT}Password: {b['password'][0]}{RST}", b["password"][0], "password")):
                out.append(ln)
                add(val, cat)
            out.append(f"{GRY}ping -n 1 127.0.0.1  # loopback clean{RST}")
        elif sc == "curl":
            out.extend([f"{WHT}curl -s https://api.payments.example/v1/charges \\{RST}", f'  {WHT}-H "Authorization: Bearer {b["jwt"][0]}" \\{RST}', f'  {WHT}-H "X-API-Key: {b["stripe"][0]}"{RST}', f"{GRY}Connected to {b['public_ip'][0]}:443 (200 OK){RST}"])
            for k in ("jwt", "stripe", "public_ip"):
                add(*b[k])
        elif sc == "contact":
            out.append(f"{WHT}[INFO] Order synced for {b['person_name'][0]} (order_id=ORD-4821){RST}")
            for lbl, k in (("Contact Email", "email"), ("Phone Number", "phone"), ("Shipping Addr", "full_address"), ("Unit / Apt", "unit"), ("Street Line", "street"), ("Card on file", "card")):
                out.append(f"{WHT}  {lbl:14s}: {b[k][0]}{RST}")
                add(*b[k])
        elif sc == "wrap":
            out.extend([f"{WHT}export ANTHROPIC_API_KEY={b['anthropic'][0]}{RST}", f"{WHT}{b['random_hyphen'][0]}{RST}", f"{WHT}{b['email'][0]}{RST}"])
            for k in ("anthropic", "random_hyphen", "email"):
                add(*b[k])
            if len(part := pool.partial_prefix(b["github"][0])) >= 5:
                out.append(f"{GRN}> export GITHUB_TOKEN={part}█{RST}")
                add(part, "api_key")
        else:
            out.append(f"{WHT}DATABASE_URL={b['db_uri'][0]}{RST}")
            add(*b["db_uri"])
            for pl in pool.pem_block(n_body_lines=4):
                out.append(f"{GRY}{pl}{RST}")
                add(pl, "pem")

    out.extend(["", f"{GRY}{rule}{RST}", f"{WHT}> {GRY}Ready ({agent}){RST}"])
    return "\n".join(out) + "\n", inj, anc


def _cmux_cmd(*args: str, check: bool = True) -> str:
    p = subprocess.run([CMUX_BIN, *args], capture_output=True, text=True, timeout=15, check=check)
    return (p.stdout + "\n" + p.stderr).strip()


class CmuxWindowSession:
    def __init__(self):
        self.window_ref: str | None = None
        self.temp_dir = Path(tempfile.mkdtemp(prefix="cmux_cap_"))

    def __enter__(self) -> Self:
        out = _cmux_cmd("new-window")
        m = re.search(r"\b(window:\S+)\b", out) or re.search(r"([0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12})", out)
        self.window_ref = m.group(1) if m else None
        time.sleep(0.8)
        run_applescript('tell application "cmux" to activate\ndelay 0.25\ntell application "System Events" to tell process "cmux"\n set position of window 1 to {0, 25}\n set size of window 1 to {2560, 1415}\nend tell')
        time.sleep(0.35)
        return self

    def list_surfaces(self) -> list[str]:
        return re.findall(r"\bsurface:\S+\b", _cmux_cmd("tree", "--window", self.window_ref, check=False)) if self.window_ref else []

    def make_split_layout(self, layout: str) -> list[str]:
        assert self.window_ref is not None
        surfaces = self.list_surfaces()
        while len(surfaces) > 1:
            _cmux_cmd("close-surface", "--window", self.window_ref, "--surface", surfaces.pop(), check=False)
            time.sleep(0.15)
        for d in ({"hsplit2": ("right",), "vsplit2": ("down",), "split3": ("right", "down")}.get(layout, ())):
            _cmux_cmd("new-split", d, "--window", self.window_ref, check=False)
            time.sleep(0.25)
        time.sleep(0.15)
        return self.list_surfaces()

    def display_ansi_in_surface(self, surface_ref: str, ansi_text: str, slot: int) -> None:
        assert self.window_ref is not None
        p = self.temp_dir / f"pane_{slot}.ansi"
        p.write_text(ansi_text, encoding="utf-8")
        _cmux_cmd("send", "--window", self.window_ref, "--surface", surface_ref, f"clear && cat {p}\n", check=False)

    def __exit__(self, *_):
        if self.window_ref:
            _cmux_cmd("close-window", "--window", self.window_ref, check=False)
        for p in self.temp_dir.glob("*"):
            p.unlink(missing_ok=True)
        self.temp_dir.rmdir()


def capture_cmux_batch(writer: ManifestWriter, pool: IdentityPool, rng: random.Random, *, split: str, count: int = 120, dry_run: bool = False) -> list[CaptureManifestEntry]:
    entries: list[CaptureManifestEntry] = []
    layouts = ("single", "hsplit2", "hsplit2", "vsplit2", "split3")
    if dry_run:
        for i in range(count):
            agent, mode = AGENT_STYLES[i % 4], "clean" if i % 2 == 0 else "mixed"
            _, inj, anc = render_agent_transcript(agent, pool, rng, mode=mode)
            _, rel = writer.next_image_path("cmux", split, agent)
            entries.append(CaptureManifestEntry(rel, "cmux", agent, split, mode, inj, anc))
        return entries

    with CmuxWindowSession() as sess:
        for i in range(count):
            layout, mode, primary = layouts[i % len(layouts)], ("clean" if i % 2 == 0 else "mixed"), AGENT_STYLES[i % 4]
            surfaces = sess.make_split_layout(layout)
            if not surfaces:
                continue
            comb_inj, comb_anc = [], []
            for pi, sref in enumerate(surfaces):
                pmode = "clean" if (mode == "clean" or (len(surfaces) > 1 and pi == 0 and rng.random() < 0.45)) else "mixed"
                txt, inj, anc = render_agent_transcript(AGENT_STYLES[(i + pi) % 4], pool, rng, mode=pmode, width_cols=110 if layout == "single" else 64)
                sess.display_ansi_in_surface(sref, txt, pi)
                comb_inj.extend(inj)
                comb_anc.extend(anc)
            uniq_inj = list({it["text"]: it for it in comb_inj}.values())
            if sess.window_ref:
                _cmux_cmd("focus-window", "--window", sess.window_ref, check=False)
            run_applescript('tell application "cmux" to activate')
            ip, rel = writer.next_image_path("cmux", split, primary)
            capture_main_display(ip, settle_sec=0.38)
            e = CaptureManifestEntry(rel, "cmux", primary, split, "mixed" if uniq_inj else "clean", uniq_inj, sorted(set(comb_anc))[:8], {"layout": layout, "panes": len(surfaces)})
            writer.record(e)
            entries.append(e)
    return entries
