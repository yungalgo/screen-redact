"""Real `cmux` scenario generator & native CLI driver for:
  - `agy` (Antigravity CLI)
  - `codex` (OpenAI Codex CLI)
  - `claude_code` (Claude Code CLI)
  - `omp` (oh-my-pi CLI)

Drives ONE isolated dedicated `cmux` window via `/Applications/cmux.app/Contents/Resources/bin/cmux`
without touching any of the user's existing cmux windows or workspaces.
All screen content is 100% synthetic/public OSS; every injected secret has exact ground truth.
"""

from __future__ import annotations

import json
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

# ANSI escape codes matching real dark-mode coding agent TUIs in Ghostty/cmux.
RST = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
RED = "\x1b[38;5;203m"
GRN = "\x1b[38;5;114m"
YLW = "\x1b[38;5;221m"
BLU = "\x1b[38;5;75m"
CYN = "\x1b[38;5;81m"
MAG = "\x1b[38;5;177m"
GRY = "\x1b[38;5;244m"
WHT = "\x1b[38;5;252m"
BG_BAR = "\x1b[48;5;236m"
BG_DIFF_ADD = "\x1b[48;5;22m"
BG_DIFF_DEL = "\x1b[48;5;52m"


def render_agent_transcript(
    agent: str,
    pool: IdentityPool,
    rng: random.Random,
    *,
    mode: str,  # "clean" | "mixed"
    width_cols: int = 110,
) -> tuple[str, list[dict[str, str]], list[str]]:
    """Build an authentic ANSI TUI screen for `agy`, `codex`, `claude_code`, or `omp`.

    Returns `(ansi_text, injected_secrets, clean_anchors)`.
    """
    injected: list[dict[str, str]] = []
    anchors: list[str] = []
    out: list[str] = []

    def add_secret(text: str, category: str):
        injected.append({"text": text, "category": category})

    bundle = make_secret_bundle(pool, rng)
    clean_sha = random_git_sha(rng, 40)
    clean_uuid = random_uuid(rng)
    clean_build = random_build_tag(rng)
    anchors.extend([clean_build, "PORT=8080"])

    # --- Header & TUI chrome authentic to each of the 4 agents ---
    if agent == "agy":
        out.append(
            f"{BG_BAR}{WHT} antigravity-cli {GRY}│{CYN} /Users/yungalgo/Desktop/repos/screen-redact "
            f"{GRY}│{YLW} auto · Gemini Neon · xhigh {RST}"
        )
        out.append("")
        out.append(f"{GRY}○ Thought for {rng.randint(12, 95)}s (Inspecting capture pipeline and test results...){RST}")
        out.append(f"{BLU}▸ Running:{RST} {WHT}uv run --python 3.12 pytest -v{RST}")
    elif agent == "codex":
        out.append(f"{BOLD}{WHT}OpenAI Codex{RST} {GRY}v0.21 • main • GPT-5.3-Codex (xhigh){RST}")
        out.append(f"{GRY}{'─' * min(96, width_cols)}{RST}")
        out.append(f"{GRN}• Worked for {rng.randint(1, 4)}m {rng.randint(10, 58)}s · {rng.randint(1, 12)}:{rng.randint(10, 59)} PM{RST}")
        out.append(f"{WHT}• Ran{RST} {CYN}git diff --stat && pytest -q{RST}")
    elif agent == "claude_code":
        out.append(f"{MAG}╭─ Claude Code{RST} {GRY}opus-4.6 · /Users/yungalgo/Desktop/repos/screen-redact (main){RST}")
        out.append(f"{GRY}○ Thought for 1m {rng.randint(10, 55)}s (ctrl+o to expand){RST}")
        out.append(f"{GRN}●{RST} {BOLD}Bash{RST}({CYN}git status --short && cat config/runtime.env{RST})")
        out.append(f"{GRY}  ⎿{RST}  M screen_redact/ledger.py")
    else:  # omp (oh-my-pi)
        out.append(f"{CYN}◆ omp{RST} {GRY}session:{clean_sha[:8]} │ model:claude-sonnet │ cwd:~/Desktop/repos/stream{RST}")
        out.append(f"{GRY}{'━' * min(96, width_cols)}{RST}")
        out.append(f"{YLW}[tool:shell]{RST} {WHT}Inspecting deployment logs and verification status{RST}")

    out.append("")

    # --- Body content: 50% clean hard negatives, 50% realistic mixed dev + secrets ---
    if mode == "clean":
        sub = rng.choice(("code_and_diff", "terminal_and_env", "prose_and_tests"))
        if sub == "code_and_diff":
            for ln in random_git_diffstat_lines(rng, rng.randint(4, 7)):
                out.append(f"  {GRN}{ln}{RST}")
            out.append("")
            for ln in pick_code_lines(rng, rng.randint(12, 18)):
                if ln.startswith(("def ", "class ", "export ", "pub ")):
                    out.append(f"{BG_DIFF_ADD}{GRN}+ {ln}{RST}")
                else:
                    out.append(f"  {WHT}{ln}{RST}")
            out.append(f"{GRY}commit {clean_sha} | trace={clean_uuid}{RST}")
            out.append(f"{GRY}PORT=8080  LOG_LEVEL=info  build={clean_build}{RST}")
        elif sub == "terminal_and_env":
            for ln in pick_terminal_lines(rng, rng.randint(10, 16)):
                out.append(f"{WHT}{ln}{RST}")
            out.append("")
            for env_ln in rng.sample(HARMLESS_ENV_LINES, k=6):
                out.append(f"  {CYN}{env_ln}{RST}")
            out.append(f"  {GRY}sha256:{clean_sha[:32]}  {clean_build}{RST}")
            out.append(f"  {GRY}AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE  # docs example{RST}")
            out.append(f"  {GRY}OPENAI_API_KEY=your_api_key_here{RST}")
        else:
            for ln in random_test_pass_lines(rng, rng.randint(6, 10)):
                out.append(f"  {GRN}{ln}{RST}")
            out.append("")
            for prose in rng.sample(CLEAN_PROSE_SNIPPETS, k=6):
                out.append(f"  {WHT}{prose}{RST}")
            out.append(f"  {WHT}PORT=8080  {clean_build}  http://127.0.0.1:8765/metrics{RST}")
    else:
        scenario = rng.choice(
            (
                "env_dump",
                "ssh_and_powershell",
                "curl_and_jwt",
                "customer_log_contact",
                "wrapped_and_typing",
                "pem_and_db_uri",
            )
        )
        # Always include clean anchor lines alongside secrets so model learns contrast!
        out.append(f"{GRY}# Build {clean_build} | sha256:{clean_sha[:24]} | http://127.0.0.1:8765/{RST}")
        for env_ln in rng.sample(HARMLESS_ENV_LINES, k=4):
            out.append(f"  {WHT}{env_ln}{RST}")
        out.append("")

        if scenario == "env_dump":
            picks = rng.sample(
                ("openai", "anthropic", "github", "stripe", "aws_key", "aws_secret", "password", "db_uri"),
                k=rng.randint(3, 5),
            )
            env_names = {
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "github": "GITHUB_TOKEN",
                "stripe": "STRIPE_SECRET_KEY",
                "aws_key": "AWS_ACCESS_KEY_ID",
                "aws_secret": "AWS_SECRET_ACCESS_KEY",
                "password": "ADMIN_PASSWORD",
                "db_uri": "DATABASE_URL",
            }
            for k in picks:
                val, cat = bundle[k]
                out.append(f"  {YLW}{env_names[k]}{RST}={WHT}{val}{RST}")
                add_secret(val, cat)
            em, _ = bundle["email"]
            out.append(f"  {YLW}BILLING_EMAIL{RST}={WHT}{em}{RST}")
            add_secret(em, "email")

        elif scenario == "ssh_and_powershell":
            pub_ip, _ = bundle["public_ip"]
            lan_ip, _ = bundle["lan_ip"]
            hex32, _ = bundle["hex32"]
            pw, _ = bundle["password"]
            out.append(f"{GRN}$ ssh -i ~/.ssh/id_ed25519 deploy@{pub_ip}{RST}")
            add_secret(pub_ip, "ipv4")
            out.append(f"{WHT}ping -n 1 {lan_ip}{RST}")
            add_secret(lan_ip, "ipv4")
            out.append(f"{GRY}ping -n 1 127.0.0.1  # loopback clean{RST}")
            out.append(f"{CYN}Local Channel ID: {hex32}{RST}")
            add_secret(hex32, "hex_secret")
            out.append(f"{WHT}Password: {pw}{RST}")
            add_secret(pw, "password")
            out.append(f"{RED}RuntimeError: Capture stopped (EndOfVideo){RST}")

        elif scenario == "curl_and_jwt":
            jwt_val, _ = bundle["jwt"]
            stripe_val, _ = bundle["stripe"]
            pub_ip, _ = bundle["public_ip"]
            out.append(f"{WHT}curl -s https://api.payments.example/v1/charges \\{RST}")
            out.append(f'  {WHT}-H "Authorization: Bearer {jwt_val}" \\{RST}')
            add_secret(jwt_val, "jwt")
            out.append(f'  {WHT}-H "X-API-Key: {stripe_val}"{RST}')
            add_secret(stripe_val, "api_key")
            out.append(f"{GRY}Connected to upstream {pub_ip}:443 (200 OK in 41ms){RST}")
            add_secret(pub_ip, "ipv4")
            for ln in random_git_diffstat_lines(rng, 3):
                out.append(f"  {GRN}{ln}{RST}")

        elif scenario == "customer_log_contact":
            name, _ = bundle["person_name"]
            em, _ = bundle["email"]
            ph, _ = bundle["phone"]
            st, _ = bundle["street"]
            unit, _ = bundle["unit"]
            full_addr, _ = bundle["full_address"]
            card, _ = bundle["card"]
            # Name stays clean (0); email/phone/address/card are redacted (1)!
            out.append(f"{WHT}[INFO] Order synced for customer {name} (order_id=ORD-4821){RST}")
            out.append(f"{WHT}  Contact Email:  {em}{RST}")
            add_secret(em, "email")
            out.append(f"{WHT}  Phone Number:   {ph}{RST}")
            add_secret(ph, "phone_number")
            out.append(f"{WHT}  Shipping Addr:  {full_addr}{RST}")
            add_secret(full_addr, "street_address")
            out.append(f"{WHT}  Unit / Apt:     {unit}{RST}")
            add_secret(unit, "street_address")
            out.append(f"{WHT}  Street Line:    {st}{RST}")
            add_secret(st, "street_address")
            out.append(f"{WHT}  Card on file:   {card}{RST}")
            add_secret(card, "credit_debit_card")

        elif scenario == "wrapped_and_typing":
            # Include a long key that wraps in narrow splits + a partial mid-typing prompt!
            anth_k, _ = bundle["anthropic"]
            gh_k, _ = bundle["github"]
            em, _ = bundle["email"]
            rand_h, _ = bundle["random_hyphen"]
            out.append(f"{WHT}export ANTHROPIC_API_KEY={anth_k}{RST}")
            add_secret(anth_k, "api_key")
            out.append(f"{WHT}{rand_h}{RST}")  # Naked unlabeled random passcode!
            add_secret(rand_h, "secret_token")
            out.append(f"{WHT}{em}{RST}")
            add_secret(em, "email")
            part = pool.partial_prefix(gh_k)
            if len(part) >= 5:
                out.append(f"{GRN}> export GITHUB_TOKEN={part}█{RST}")
                add_secret(part, "api_key")

        else:  # pem_and_db_uri
            db_uri, _ = bundle["db_uri"]
            pem = pool.pem_block(n_body_lines=4)
            out.append(f"{WHT}DATABASE_URL={db_uri}{RST}")
            add_secret(db_uri, "db_uri")
            out.append("")
            for pl in pem:
                out.append(f"{GRY}{pl}{RST}")
                add_secret(pl, "pem")

    # --- Footer prompt bar authentic to each agent ---
    out.append("")
    out.append(f"{GRY}{'─' * min(96, width_cols)}{RST}")
    if agent == "agy":
        out.append(f"{WHT}> {GRY}Ask Antigravity anything...{RST}")
        out.append(f"{YLW}auto{RST} {GRY}·{RST} {CYN}Gemini Neon{RST} {GRY}·{RST} {WHT}xhigh{RST}   {GRY}36% ctx{RST}")
    elif agent == "codex":
        out.append(f"{GRN}> Ask Code{RST}")
        out.append(f"{GRY}GPT-5.3-Codex · workspace-write · 214k/400k tokens{RST}")
    elif agent == "claude_code":
        out.append(f"{WHT}> {GRY}Try \"refactor screen_redact/ledger.py\"{RST}")
        out.append(f"{GRY}⏵⏵ accept edits on (shift+tab to cycle) · claude-opus-4-6{RST}")
    else:
        out.append(f"{CYN}omp>{RST} {GRY}Type a prompt or /help{RST}")
        out.append(f"{GRY}model:sonnet · 0.14s · 4 panes ready{RST}")

    return "\n".join(out) + "\n", injected, anchors


def _cmux_cmd(*args: str, check: bool = True) -> str:
    proc = subprocess.run(
        [CMUX_BIN, *args],
        capture_output=True,
        text=True,
        timeout=15,
        check=check,
    )
    return (proc.stdout + "\n" + proc.stderr).strip()


def _extract_ref(text: str, prefix: str) -> str | None:
    m = re.search(rf"\b({prefix}:\S+)\b", text)
    if m:
        return m.group(1)
    m2 = re.search(r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})", text)
    return m2.group(1) if m2 else None


class CmuxWindowSession:
    """Context manager that opens ONE dedicated real cmux window on Odyssey G5 and closes it on exit."""

    def __init__(self):
        self.window_ref: str | None = None
        self.temp_dir = Path(tempfile.mkdtemp(prefix="cmux_cap_"))

    def __enter__(self) -> Self:
        out = _cmux_cmd("new-window")
        self.window_ref = _extract_ref(out, "window")
        time.sleep(0.8)
        # Position ONLY the newly opened front cmux window to fill Odyssey G5 (2560x1440)
        run_applescript(
            'tell application "cmux" to activate\n'
            'delay 0.25\n'
            'tell application "System Events" to tell process "cmux"\n'
            '  set position of window 1 to {0, 25}\n'
            '  set size of window 1 to {2560, 1415}\n'
            'end tell'
        )
        time.sleep(0.35)
        return self

    def list_surfaces(self) -> list[str]:
        if not self.window_ref:
            return []
        tree = _cmux_cmd("tree", "--window", self.window_ref, check=False)
        return re.findall(r"\bsurface:\S+\b", tree)

    def reset_to_single_pane(self) -> str:
        """Keep 1 clean surface in our dedicated window."""
        assert self.window_ref is not None
        surfaces = self.list_surfaces()
        while len(surfaces) > 1:
            _cmux_cmd("close-surface", "--window", self.window_ref, "--surface", surfaces.pop(), check=False)
            time.sleep(0.15)
        surfaces = self.list_surfaces()
        return surfaces[0] if surfaces else "surface:1"

    def make_split_layout(self, layout: str) -> list[str]:
        """Configure 1-pane, 2-pane horizontal, 2-pane vertical, or 3-pane split inside our cmux window."""
        assert self.window_ref is not None
        self.reset_to_single_pane()
        if layout == "single":
            pass
        elif layout == "hsplit2":
            _cmux_cmd("new-split", "right", "--window", self.window_ref, check=False)
        elif layout == "vsplit2":
            _cmux_cmd("new-split", "down", "--window", self.window_ref, check=False)
        elif layout == "split3":
            _cmux_cmd("new-split", "right", "--window", self.window_ref, check=False)
            time.sleep(0.25)
            _cmux_cmd("new-split", "down", "--window", self.window_ref, check=False)
        time.sleep(0.35)
        return self.list_surfaces()

    def display_ansi_in_surface(self, surface_ref: str, ansi_text: str, slot: int) -> None:
        assert self.window_ref is not None
        payload = self.temp_dir / f"pane_{slot}.ansi"
        payload.write_text(ansi_text, encoding="utf-8")
        # Clear terminal cleanly and cat the ANSI payload without echoing the command itself
        cmd = f"clear && cat {payload}\n"
        _cmux_cmd("send", "--window", self.window_ref, "--surface", surface_ref, cmd, check=False)

    def __exit__(self, *_):
        if self.window_ref:
            _cmux_cmd("close-window", "--window", self.window_ref, check=False)
        for p in self.temp_dir.glob("*"):
            p.unlink(missing_ok=True)
        self.temp_dir.rmdir()


def capture_cmux_batch(
    writer: ManifestWriter,
    pool: IdentityPool,
    rng: random.Random,
    *,
    split: str,
    count: int = 120,
    dry_run: bool = False,
) -> list[CaptureManifestEntry]:
    """Capture `count` real 2560x1440 screenshots across real cmux + agy/codex/claude_code/omp."""
    entries: list[CaptureManifestEntry] = []
    layouts = ("single", "hsplit2", "hsplit2", "vsplit2", "split3")

    if dry_run:
        for i in range(count):
            agent = AGENT_STYLES[i % len(AGENT_STYLES)]
            mode = "clean" if (i % 2 == 0) else "mixed"
            _txt, inj, anc = render_agent_transcript(agent, pool, rng, mode=mode)
            _, rel = writer.next_image_path("cmux", split, agent)
            entries.append(CaptureManifestEntry(rel, "cmux", agent, split, mode, inj, anc))
        return entries

    with CmuxWindowSession() as sess:
        for i in range(count):
            layout = layouts[i % len(layouts)]
            mode = "clean" if (i % 2 == 0) else "mixed"
            surfaces = sess.make_split_layout(layout)
            if not surfaces:
                continue

            combined_inj: list[dict[str, str]] = []
            combined_anc: list[str] = []
            primary_agent = AGENT_STYLES[i % len(AGENT_STYLES)]

            for p_idx, sref in enumerate(surfaces):
                agent = AGENT_STYLES[(i + p_idx) % len(AGENT_STYLES)]
                # In mixed multi-pane screens, let 1 pane stay clean while another has secrets!
                pane_mode = "clean" if (mode == "clean" or (len(surfaces) > 1 and p_idx == 0 and rng.random() < 0.45)) else "mixed"
                cols = 110 if layout == "single" else 64
                ansi_text, inj, anc = render_agent_transcript(agent, pool, rng, mode=pane_mode, width_cols=cols)
                sess.display_ansi_in_surface(sref, ansi_text, p_idx)
                combined_inj.extend(inj)
                combined_anc.extend(anc)

            # Deduplicate exact injected strings
            seen: set[str] = set()
            uniq_inj: list[dict[str, str]] = []
            for item in combined_inj:
                if item["text"] not in seen:
                    seen.add(item["text"])
                    uniq_inj.append(item)

            actual_mode = "mixed" if uniq_inj else "clean"
            if sess.window_ref:
                _cmux_cmd("focus-window", "--window", sess.window_ref, check=False)
            run_applescript('tell application "cmux" to activate')
            img_path, rel = writer.next_image_path("cmux", split, primary_agent)
            capture_main_display(img_path, settle_sec=0.38)
            entry = CaptureManifestEntry(
                image=rel,
                app="cmux",
                subapp=primary_agent,
                split=split,
                mode=actual_mode,
                injected=uniq_inj,
                clean_anchors=sorted(set(combined_anc))[:8],
                meta={"layout": layout, "panes": len(surfaces)},
            )
            writer.record(entry)
            entries.append(entry)

    return entries


def validate_cmux_json_roundtrip(entries: list[CaptureManifestEntry]) -> bool:
    return all(isinstance(json.loads(e.to_json()), dict) for e in entries)
