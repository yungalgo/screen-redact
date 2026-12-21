"""Synthetic semantic PII & developer hard-negative corpus builder.

Combines:
  1. `nvidia/Nemotron-PII` filtered strictly to our 2-category redaction policy:
       - Category 1: Secrets & Credentials (keys, passwords, pins, CVVs, cards, bank/SSN,
         cookies, non-localhost IPs, MAC addresses).
       - Category 2: Personal Location & Contact (emails, phones, faxes, street addresses,
         coordinates, plus postcodes directly attached to a street address).
       - Everything else (names, dates, URLs, companies, cities/states alone, prose) -> 0!
  2. Developer Secrets + Hard-Negative Bank:
       - Real OSS source files, git diffs, sha256 digests, UUIDs, localhost, placeholders,
         harmless `.env` vars (`PORT=8080`, `LOG_LEVEL=info`), timers/metrics, empty form
         labels, UI counter rows, PascalCase identifiers, clipboard items, and Finder lists.
       - Mixed dev `.env` / shell / SSH / curl / JSON / clipboard / browser / Quick-Look
         text layouts with exact character spans, cue-word dropout, and partial typing prefixes.

Produces ScreenPIIDataset-compatible JSONL (`train.jsonl`, `val.jsonl`, `test.jsonl`) with zero
personal screenshots so anyone can train a general-purpose model or adapt it to their own desktop.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
from pathlib import Path

from .hard_negatives import (
    EMPTY_FORM_PLACEHOLDERS,
    MACCY_CLEAN_ENTRIES,
    pick_code_lines,
    pick_terminal_lines,
    random_build_tag,
    random_git_diffstat_lines,
    random_git_sha,
    random_test_pass_lines,
    random_uuid,
)
from .identities import IdentityPool

# Strict 2-category positive label set for nvidia/Nemotron-PII.
# All other labels (first_name, last_name, date, company_name, url, city, state, country, ...)
# are deliberately kept as NEGATIVE (0) to match our tightened policy.
NEMOTRON_KEEP_LABELS: frozenset[str] = frozenset(
    {
        # Secrets, credentials & financial identifiers
        "api_key",
        "password",
        "pin",
        "cvv",
        "credit_debit_card",
        "bank_routing_number",
        "account_number",
        "ssn",
        "tax_id",
        "swift_bic",
        "http_cookie",
        "ipv4",
        "ipv6",
        "mac_address",
        # Personal location & contact
        "email",
        "phone_number",
        "fax_number",
        "street_address",
        "coordinate",
    }
)

_HARMLESS_ENV_PAIRS: tuple[tuple[str, str], ...] = (
    ("APP_ENV", "staging"),
    ("NODE_ENV", "development"),
    ("LOG_LEVEL", "info"),
    ("PORT", "8080"),
    ("HOST", "127.0.0.1"),
    ("WORKERS", "4"),
    ("DEBUG", "false"),
    ("TZ", "UTC"),
    ("RUST_LOG", "warn"),
    ("NEXT_TELEMETRY_DISABLED", "1"),
    ("MODEL_BUCKET", "1024"),
    ("BATCH_SIZE", "16"),
    ("FPS", "30"),
    ("CACHE_TTL", "300"),
    ("MAX_RETRIES", "3"),
)

_TRUFFLEHOG_HARD_NEGATIVES: tuple[str, ...] = (
    "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE",
    "OPENAI_API_KEY=your_api_key_here",
    "STRIPE_SECRET_KEY=" + "sk_" + "test_example_placeholder",
    "DATABASE_URL=postgres://localhost:5432/dev_db",
    "PASSWORD=CHANGEME",
    "API_TOKEN=<paste-your-token-here>",
    "SECRET_KEY=os.environ.get('SECRET_KEY', '')",
    "token = process.env.GITHUB_TOKEN ?? ''",
    "Render pipeline: 2560x1440 @ 30fps | VRAM 1.4 GB | Status: READY",
    "Worked for 2m 56s • 3:57 PM • Sat Dec 19",
    "Timer: 6.7s | p50: 40.9ms | p95: 89.2ms | 144Hz",
    "across",
    "main",
    "status",
    "Clear all",
    "Preferences...",
    "Application: cmux",
    "First copy time: December 19, 2026 3:49 PM",
    "Last copy time: December 19, 2026 3:49 PM",
    "Number of copies: 2",
    "Press Option+P to (un)pin.",
    "HeroSection.tsx   4.2 KB   Today at 3:49 PM",
    "CaptureCoordinator.swift   18.4 KB   Yesterday at 11:12 AM",
    "README.md   6.1 KB   Dec 19, 2026",
    "||| 683 | 2",
    "1.6K | 11",
    "457 | 4",
    "Commercial · gobridge1",
    "Studio Voice Sample #14 · creator_demo_14",
    "Damnnnnnnnnnnnnnn! · voice_actor_92",
    "English · Male · Old · +7",
    "ScreenRedactGpuBoostOn",
    "ScreenRedactGpuBoostOff",
    "GetConsoleScreenBufferInfo",
    "TensorrtExecutionProvider",
    "NewScheduledTaskPrincipal",
    "P2, 1680 MHz, 9501 MHz, 4 %, 104.05 W",
    "CPU: 0.7%   60.00 / 60.00 FPS",
    "dev@workstation ~/repos/screen-redact",
    "MAX_WORKERS=4 PORT=8080 latency=12.4ms 60fps",
)


def _is_localhost_ip(text: str) -> bool:
    t = text.strip()
    return t.startswith("127.") or t in ("0.0.0.0", "::1", "localhost")


def _wrap_text_with_spans(
    text: str,
    spans: list[tuple[int, int, str]],
    rng: random.Random,
    *,
    width: int = 2560,
    height: int = 1440,
) -> dict:
    """Project plain text + character spans onto realistic multi-line pseudo-screen boxes."""
    # Split on existing newlines first, then soft-wrap long lines to 65..115 chars.
    raw_lines: list[tuple[str, int]] = []
    pos = 0
    for chunk in text.split("\n"):
        if not chunk:
            pos += 1
            continue
        limit = rng.randint(68, 118)
        sub_pos = 0
        while sub_pos < len(chunk):
            if len(chunk) - sub_pos <= limit:
                raw_lines.append((chunk[sub_pos:], pos + sub_pos))
                break
            cut = chunk.rfind(" ", sub_pos, sub_pos + limit)
            if cut <= sub_pos + 12:
                cut = sub_pos + limit
            raw_lines.append((chunk[sub_pos:cut], pos + sub_pos))
            sub_pos = cut + (1 if cut < len(chunk) and chunk[cut] == " " else 0)
        pos += len(chunk) + 1

    # Place lines in a realistic random pane column on a 2560x1440 screen.
    x0 = rng.choice((48, 80, 160, 420, 960, 1320))
    y = rng.randint(70, 260)
    line_h = rng.choice((22, 24, 26, 28))
    step_y = line_h + rng.randint(8, 14)

    out_lines: list[dict] = []
    for line_text, base_off in raw_lines:
        clean_line = line_text.rstrip()
        if not clean_line:
            y += step_y
            continue
        l_start = base_off
        l_end = base_off + len(clean_line)
        line_spans: list[dict] = []
        for s0, s1, cat in spans:
            ov0 = max(s0, l_start)
            ov1 = min(s1, l_end)
            if ov0 < ov1:
                line_spans.append(
                    {"start": ov0 - l_start, "end": ov1 - l_start, "category": cat}
                )
        box_w = min(width - x0 - 24, max(24, int(len(clean_line) * rng.uniform(10.5, 13.5))))
        if y + line_h >= height - 20:
            break
        out_lines.append(
            {
                "text": clean_line,
                "bbox": [x0, y, box_w, line_h],
                "spans": line_spans,
            }
        )
        y += step_y

    return {
        "width": width,
        "height": height,
        "source": "synthetic_nemotron",
        "lines": out_lines,
    }


def convert_nemotron_record(row: dict, rng: random.Random) -> dict | None:
    """Convert one `nvidia/Nemotron-PII` row into a policy-filtered ScreenPIIDataset record."""
    text = str(row.get("text", "") or "")
    if not text.strip():
        return None

    raw_spans = row.get("spans", [])
    if isinstance(raw_spans, str):
        try:
            raw_spans = ast.literal_eval(raw_spans)
        except (ValueError, SyntaxError):
            return None

    # Keep ONLY policy-approved categories; attach adjacent postcode to street_address.
    parsed: list[tuple[int, int, str]] = []
    street_ranges: list[tuple[int, int]] = []
    postcodes: list[tuple[int, int]] = []

    for sp in raw_spans:
        lbl = str(sp.get("label", ""))
        s0 = int(sp.get("start", 0))
        s1 = int(sp.get("end", 0))
        if not (0 <= s0 < s1 <= len(text)):
            continue
        sub = text[s0:s1]
        if lbl in ("ipv4", "ipv6") and _is_localhost_ip(sub):
            continue
        if lbl == "street_address":
            street_ranges.append((s0, s1))
            parsed.append((s0, s1, lbl))
        elif lbl == "postcode":
            postcodes.append((s0, s1))
        elif lbl in NEMOTRON_KEEP_LABELS:
            parsed.append((s0, s1, lbl))

    for p0, p1 in postcodes:
        if any(0 <= (p0 - sr1) <= 28 for _, sr1 in street_ranges):
            parsed.append((p0, p1, "postcode"))

    rec = _wrap_text_with_spans(text, parsed, rng)
    if not rec["lines"]:
        return None
    rec["source"] = "nemotron_pii"
    rec["domain"] = str(row.get("domain", ""))
    return rec


def _line_entry(
    text: str,
    spans: list[tuple[int, int, str]],
    x: int,
    y: int,
    h: int,
    rng: random.Random,
    *,
    width: int = 2560,
) -> dict:
    bw = min(width - x - 20, max(20, int(len(text) * rng.uniform(10.5, 13.5))))
    return {
        "text": text,
        "bbox": [x, y, bw, h],
        "spans": [{"start": s, "end": e, "category": c} for s, e, c in spans],
    }


def build_dev_hardneg_record(
    pool: IdentityPool,
    rng: random.Random,
    *,
    oss_chunks: list[list[str]] | None = None,
) -> dict:
    """Build one synthetic developer/desktop record (50% 100%-clean hard negative, 50% mixed)."""
    width, height = 2560, 1440
    mode = rng.choice(
        (
            "clean_oss",
            "clean_hardneg_bank",
            "clean_maccy",
            "clean_empty_form",
            "mixed_env_and_cli",
            "mixed_maccy",
            "mixed_naked_and_partial",
            "mixed_ssh_and_contact",
        )
    )

    lines: list[dict] = []
    x = rng.choice((48, 90, 220, 920))
    y = rng.randint(60, 180)
    h = rng.choice((22, 24, 26))
    step = h + rng.randint(8, 14)

    def push(text: str, spans: list[tuple[int, int, str]] = ()):
        nonlocal y
        if not text or y + h >= height - 24:
            return
        lines.append(_line_entry(text, list(spans), x, y, h, rng, width=width))
        y += step

    if mode == "clean_oss":
        if oss_chunks and rng.random() < 0.65:
            for ln in rng.choice(oss_chunks):
                push(ln[:140])
        else:
            for ln in pick_code_lines(rng, rng.randint(14, 24)):
                push(ln)
            for ln in random_git_diffstat_lines(rng, rng.randint(3, 6)):
                push(ln)
    elif mode == "clean_hardneg_bank":
        for ln in pick_terminal_lines(rng, rng.randint(8, 14)):
            push(ln)
        for ln in rng.sample(_TRUFFLEHOG_HARD_NEGATIVES, k=rng.randint(6, 12)):
            push(ln)
        for ln in random_test_pass_lines(rng, rng.randint(3, 6)):
            push(ln)
        for _ in range(4):
            push(random_build_tag(rng))
    elif mode == "clean_maccy":
        push("Maccy   Search clipboard history...")
        sample_clean = list(rng.sample(MACCY_CLEAN_ENTRIES, k=rng.randint(6, 10)))
        sample_clean.extend(
            rng.sample(
                ("across", "main", "git diff --stat", "127.0.0.1:8765", "build-483092", "README.md"),
                k=3,
            )
        )
        rng.shuffle(sample_clean)
        for item in sample_clean:
            push(item)
        push("Application: cmux")
        push("First copy time: December 19, 2026 3:49 PM")
        push("Number of copies: 2")
        push("Clear all")
    elif mode == "clean_empty_form":
        push("Account & Billing Settings")
        for label, placeholder in rng.sample(EMPTY_FORM_PLACEHOLDERS, k=rng.randint(5, 8)):
            push(label)
            if rng.random() < 0.7:
                push(placeholder)
        push("Save Changes")
    elif mode == "mixed_env_and_cli":
        push("$ cat .env.production")
        harmless = list(rng.sample(_HARMLESS_ENV_PAIRS, k=rng.randint(4, 7)))
        secrets: list[tuple[str, str, str]] = []
        for env_key, kind in rng.sample(
            (
                ("OPENAI_API_KEY", "openai"),
                ("ANTHROPIC_API_KEY", "anthropic"),
                ("STRIPE_SECRET_KEY", "stripe"),
                ("GITHUB_TOKEN", "github"),
                ("AWS_SECRET_ACCESS_KEY", "aws_secret"),
                ("DATABASE_URL", "db_uri"),
                ("WEBHOOK_SECRET", "webhook"),
                ("SESSION_PASSWORD", "password"),
            ),
            k=rng.randint(2, 4),
        ):
            val, cat = pool.secret(kind)
            secrets.append((env_key, val, cat))
        rows = [(k, v, None) for k, v in harmless] + secrets
        rng.shuffle(rows)
        for k, v, cat in rows:
            line_text = f"{k}={v}"
            if cat is None:
                push(line_text)
            else:
                push(line_text, [(len(k) + 1, len(line_text), cat)])
        push(f"sha256:{random_git_sha(rng, 32)}")
        push(f"trace_id={random_uuid(rng)}")
    elif mode == "mixed_maccy":
        push("Maccy   Search clipboard history...")
        p = pool.person()
        entries: list[tuple[str, list[tuple[int, int, str]]]] = [
            (item, []) for item in rng.sample(MACCY_CLEAN_ENTRIES, k=rng.randint(4, 6))
        ]
        entries.append((rng.choice(("across", "status", "git status --short")), []))
        ch_id, _ = pool.secret("hex32")
        if rng.random() < 0.5:
            txt = f"Local Channel ID: {ch_id}"
            entries.append((txt, [(18, len(txt), "hex_secret")]))
        entries.append((ch_id, [(0, len(ch_id), "hex_secret")]))
        entries.append((p.street, [(0, len(p.street), "street_address")]))
        entries.append((p.unit, [(0, len(p.unit), "street_address")]))
        rand_tok, _ = pool.secret(rng.choice(("random_hyphen", "otp", "openai", "password")))
        entries.append((rand_tok, [(0, len(rand_tok), "secret_token")]))
        if rng.random() < 0.6:
            entries.append((p.email, [(0, len(p.email), "email")]))
        rng.shuffle(entries)
        for txt, sp in entries:
            push(txt, sp)
        push("Application: cmux")
        push("First copy time: December 19, 2026 3:49 PM")
    elif mode == "mixed_naked_and_partial":
        # Cue-word-free standalone values + partial mid-typing prefixes!
        p = pool.person()
        sec, cat = pool.secret()
        # Clean anchor lines so model sees contrast on the same screen
        push(f"const BUILD = '{random_build_tag(rng)}';")
        push("PORT=8080")
        push(sec, [(0, len(sec), cat)])
        if rng.random() < 0.5:
            part = pool.partial_prefix(sec)
            if len(part) >= 4:
                push(part + "|", [(0, len(part), cat)])
        full_addr = f"{p.street}, {p.city_state_zip}"
        push(full_addr, [(0, len(full_addr), "street_address")])
        push(p.phone, [(0, len(p.phone), "phone_number")])
        push(p.email, [(0, len(p.email), "email")])
    else:  # mixed_ssh_and_contact
        p = pool.person()
        ssh_cmd = f"ssh -i ~/.ssh/id_ed25519 deploy@{p.public_ip}"
        ip_idx = ssh_cmd.index(p.public_ip)
        push(ssh_cmd, [(ip_idx, ip_idx + len(p.public_ip), "ipv4")])
        push("ping -n 1 127.0.0.1")
        lan_ip = f"192.168.{rng.randint(1, 250)}.{rng.randint(2, 250)}"
        ping_lan = f"ping -n 1 {lan_ip}"
        push(ping_lan, [(10, 10 + len(lan_ip), "ipv4")])
        mail_line = f"Billing contact: {p.full_name} <{p.email}> | {p.phone}"
        e0 = mail_line.index(p.email)
        ph0 = mail_line.index(p.phone)
        # Note: p.full_name stays 0 under our tightened 2-category policy!
        push(
            mail_line,
            [
                (e0, e0 + len(p.email), "email"),
                (ph0, ph0 + len(p.phone), "phone_number"),
            ],
        )
        addr_line = f"Ship to: {p.street}, {p.unit}, {p.city_state_zip}"
        push(addr_line, [(9, len(addr_line), "street_address")])

    return {
        "width": width,
        "height": height,
        "source": f"synthetic_{mode}",
        "lines": lines,
    }


def collect_oss_code_chunks(repo_dirs: list[Path], *, lines_per_chunk: int = 24) -> list[list[str]]:
    """Harvest 100%-clean real source code chunks from local OSS repositories."""
    chunks: list[list[str]] = []
    exts = {".py", ".ts", ".tsx", ".js", ".rs", ".swift", ".cpp", ".h", ".md", ".toml"}
    for root in repo_dirs:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            if any(part in p.parts for part in (".venv", ".git", "node_modules", "__pycache__", "data", "models")):
                continue
            try:
                raw_lines = [
                    ln.rstrip()
                    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines()
                    if ln.strip()
                ]
            except OSError:
                continue
            # Skip files containing test fixture secrets/emails to keep OSS pool 100% clean.
            joined_low = "\n".join(raw_lines).lower()
            if any(tok in joined_low for tok in ("@example", "@synthetic", "sk-proj-", "ghp_", "akia", "continental dr")):
                continue
            for i in range(0, len(raw_lines) - 6, lines_per_chunk):
                chunks.append(raw_lines[i : i + lines_per_chunk])
    return chunks


def build_synthetic_corpus(
    out_dir: Path,
    *,
    nemotron_train: int = 40_000,
    nemotron_val: int = 2_000,
    nemotron_test: int = 2_000,
    dev_train: int = 12_000,
    dev_val: int = 1_000,
    dev_test: int = 1_000,
    oss_dirs: list[Path] | None = None,
    skip_nemotron: bool = False,
    seed: int = 2026,
) -> dict[str, int]:
    """Build synthetic semantic corpus (`train.jsonl`, `val.jsonl`, `test.jsonl`) on disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    oss_chunks = collect_oss_code_chunks(oss_dirs or [])
    counts: dict[str, int] = {}

    nem_splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    if not skip_nemotron:
        from datasets import load_dataset

        rng_n = random.Random(seed)
        ds_train = load_dataset("nvidia/Nemotron-PII", split="train", streaming=True)
        for row in ds_train:
            if len(nem_splits["train"]) >= nemotron_train:
                break
            rec = convert_nemotron_record(row, rng_n)
            if rec is not None:
                nem_splits["train"].append(rec)

        ds_test = load_dataset("nvidia/Nemotron-PII", split="test", streaming=True)
        for row in ds_test:
            if len(nem_splits["val"]) >= nemotron_val and len(nem_splits["test"]) >= nemotron_test:
                break
            rec = convert_nemotron_record(row, rng_n)
            if rec is None:
                continue
            if len(nem_splits["val"]) < nemotron_val:
                nem_splits["val"].append(rec)
            else:
                nem_splits["test"].append(rec)

    dev_targets = {"train": dev_train, "val": dev_val, "test": dev_test}
    for split_idx, split in enumerate(("train", "val", "test")):
        rng = random.Random(seed + split_idx * 10_000)
        pool = IdentityPool(split, seed=seed + split_idx * 1_000)
        records = list(nem_splits[split])
        for _ in range(dev_targets[split]):
            records.append(build_dev_hardneg_record(pool, rng, oss_chunks=oss_chunks))
        rng.shuffle(records)
        out_path = out_dir / f"{split}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        counts[split] = len(records)

    return counts


def main():
    parser = argparse.ArgumentParser(description="Build synthetic semantic PII corpus")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--nemotron-train", type=int, default=40_000)
    parser.add_argument("--nemotron-val", type=int, default=2_000)
    parser.add_argument("--nemotron-test", type=int, default=2_000)
    parser.add_argument("--dev-train", type=int, default=12_000)
    parser.add_argument("--dev-val", type=int, default=1_000)
    parser.add_argument("--dev-test", type=int, default=1_000)
    parser.add_argument("--oss-dir", type=Path, action="append", default=[])
    parser.add_argument("--skip-nemotron", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    counts = build_synthetic_corpus(
        args.out,
        nemotron_train=args.nemotron_train,
        nemotron_val=args.nemotron_val,
        nemotron_test=args.nemotron_test,
        dev_train=args.dev_train,
        dev_val=args.dev_val,
        dev_test=args.dev_test,
        oss_dirs=args.oss_dir,
        skip_nemotron=args.skip_nemotron,
        seed=args.seed,
    )
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
