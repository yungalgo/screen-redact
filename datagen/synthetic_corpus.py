"""Synthetic semantic PII & developer hard-negative corpus builder (2-category policy)."""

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

NEMOTRON_KEEP_LABELS: frozenset[str] = frozenset({
    "api_key", "password", "pin", "cvv", "credit_debit_card", "bank_routing_number",
    "account_number", "ssn", "tax_id", "swift_bic", "http_cookie", "ipv4", "ipv6", "mac_address",
    "email", "phone_number", "fax_number", "street_address", "coordinate",
})

_HARMLESS_ENV = (
    ("APP_ENV", "staging"), ("NODE_ENV", "development"), ("LOG_LEVEL", "info"), ("PORT", "8080"),
    ("HOST", "127.0.0.1"), ("WORKERS", "4"), ("DEBUG", "false"), ("TZ", "UTC"),
    ("RUST_LOG", "warn"), ("MODEL_BUCKET", "1024"), ("BATCH_SIZE", "16"), ("FPS", "30"), ("CACHE_TTL", "300"),
)
_HARD_NEGS = (
    "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE", "OPENAI_API_KEY=your_api_key_here",
    "STRIPE_SECRET_KEY=sk_" + "test_example_placeholder", "DATABASE_URL=postgres://localhost:5432/dev_db",
    "PASSWORD=CHANGEME", "API_TOKEN=<paste-your-token-here>", "SECRET_KEY=os.environ.get('SECRET_KEY', '')",
    "Render pipeline: 2560x1440 @ 30fps | VRAM 1.4 GB | Status: READY", "Worked for 2m 56s • 3:57 PM • Sat Dec 19",
    "Timer: 6.7s | p50: 40.9ms | p95: 89.2ms | 144Hz", "across", "main", "Clear all", "Preferences...",
    "Application: cmux", "First copy time: December 19, 2026 3:49 PM", "Press Option+P to (un)pin.",
    "HeroSection.tsx   4.2 KB   Today at 3:49 PM", "README.md   6.1 KB   Dec 19, 2026",
    "||| 683 | 2", "1.6K | 11", "457 | 4", "Commercial · gobridge1", "Studio Voice Sample #14 · creator_demo_14",
    "English · Male · Old · +7", "ScreenRedactGpuBoostOn", "GetConsoleScreenBufferInfo",
    "TensorrtExecutionProvider", "P2, 1680 MHz, 9501 MHz, 4 %, 104.05 W", "CPU: 0.7%   60.00 / 60.00 FPS",
    "dev@workstation ~/repos/screen-redact", "MAX_WORKERS=4 PORT=8080 latency=12.4ms 60fps",
)


def _is_localhost_ip(text: str) -> bool:
    t = text.strip()
    return t.startswith("127.") or t in ("0.0.0.0", "::1", "localhost")


def _wrap_text_with_spans(text: str, spans: list[tuple[int, int, str]], rng: random.Random, *, width: int = 2560, height: int = 1440) -> dict:
    raw_lines: list[tuple[str, int]] = []
    pos = 0
    for chunk in text.split("\n"):
        if chunk:
            limit, sub = rng.randint(68, 118), 0
            while sub < len(chunk):
                if len(chunk) - sub <= limit:
                    raw_lines.append((chunk[sub:], pos + sub))
                    break
                cut = chunk.rfind(" ", sub, sub + limit)
                if cut <= sub + 12:
                    cut = sub + limit
                raw_lines.append((chunk[sub:cut], pos + sub))
                sub = cut + (1 if cut < len(chunk) and chunk[cut] == " " else 0)
        pos += len(chunk) + 1

    x0, y, lh = rng.choice((48, 80, 160, 420, 960, 1320)), rng.randint(70, 260), rng.choice((22, 24, 26, 28))
    step_y, out = lh + rng.randint(8, 14), []
    for lt, off in raw_lines:
        clean = lt.rstrip()
        if not clean:
            y += step_y
            continue
        if y + lh >= height - 20:
            break
        le = off + len(clean)
        lsp = [{"start": ov0 - off, "end": ov1 - off, "category": cat} for s0, s1, cat in spans if (ov0 := max(s0, off)) < (ov1 := min(s1, le))]
        out.append({"text": clean, "bbox": [x0, y, min(width - x0 - 24, max(24, int(len(clean) * rng.uniform(10.5, 13.5)))), lh], "spans": lsp})
        y += step_y
    return {"width": width, "height": height, "source": "synthetic_nemotron", "lines": out}


def convert_nemotron_record(row: dict, rng: random.Random) -> dict | None:
    text = str(row.get("text", "") or "")
    if not text.strip():
        return None
    raw_spans = row.get("spans", [])
    if isinstance(raw_spans, str):
        try:
            raw_spans = ast.literal_eval(raw_spans)
        except (ValueError, SyntaxError):
            return None

    parsed, streets, postcodes = [], [], []
    for sp in raw_spans:
        lbl, s0, s1 = str(sp.get("label", "")), int(sp.get("start", 0)), int(sp.get("end", 0))
        if not (0 <= s0 < s1 <= len(text)) or (lbl in ("ipv4", "ipv6") and _is_localhost_ip(text[s0:s1])):
            continue
        if lbl == "street_address":
            streets.append((s0, s1))
            parsed.append((s0, s1, lbl))
        elif lbl == "postcode":
            postcodes.append((s0, s1))
        elif lbl in NEMOTRON_KEEP_LABELS:
            parsed.append((s0, s1, lbl))
    parsed.extend((p0, p1, "postcode") for p0, p1 in postcodes if any(0 <= p0 - sr1 <= 28 for _, sr1 in streets))
    rec = _wrap_text_with_spans(text, parsed, rng)
    if not rec["lines"]:
        return None
    rec["source"], rec["domain"] = "nemotron_pii", str(row.get("domain", ""))
    return rec


def build_dev_hardneg_record(pool: IdentityPool, rng: random.Random, *, oss_chunks: list[list[str]] | None = None) -> dict:
    width, height = 2560, 1440
    mode = rng.choice(("clean_oss", "clean_hardneg_bank", "clean_maccy", "clean_empty_form", "mixed_env_and_cli", "mixed_maccy", "mixed_naked_and_partial", "mixed_ssh_and_contact"))
    lines, x, y, h = [], rng.choice((48, 90, 220, 920)), rng.randint(60, 180), rng.choice((22, 24, 26))
    step = h + rng.randint(8, 14)

    def push(text: str, spans: list[tuple[int, int, str]] = ()):
        nonlocal y
        if not text or y + h >= height - 24:
            return
        bw = min(width - x - 20, max(20, int(len(text) * rng.uniform(10.5, 13.5))))
        lines.append({"text": text, "bbox": [x, y, bw, h], "spans": [{"start": s, "end": e, "category": c} for s, e, c in spans]})
        y += step

    if mode == "clean_oss":
        for ln in (rng.choice(oss_chunks) if (oss_chunks and rng.random() < 0.65) else pick_code_lines(rng, rng.randint(14, 24)) + random_git_diffstat_lines(rng, rng.randint(3, 6))):
            push(ln[:140])
    elif mode == "clean_hardneg_bank":
        for ln in pick_terminal_lines(rng, rng.randint(8, 14)) + rng.sample(_HARD_NEGS, k=rng.randint(6, 12)) + random_test_pass_lines(rng, rng.randint(3, 6)) + [random_build_tag(rng) for _ in range(4)]:
            push(ln)
    elif mode == "clean_maccy":
        push("Maccy   Search clipboard history...")
        items = list(rng.sample(MACCY_CLEAN_ENTRIES, k=rng.randint(6, 10))) + list(rng.sample(("across", "main", "git diff --stat", "127.0.0.1:8765", "README.md"), k=3))
        rng.shuffle(items)
        for it in (*items, "Application: cmux", "First copy time: December 19, 2026 3:49 PM", "Clear all"):
            push(it)
    elif mode == "clean_empty_form":
        push("Account & Billing Settings")
        for lbl, ph in rng.sample(EMPTY_FORM_PLACEHOLDERS, k=rng.randint(5, 8)):
            push(lbl)
            if rng.random() < 0.7:
                push(ph)
        push("Save Changes")
    elif mode == "mixed_env_and_cli":
        push("$ cat .env.production")
        rows: list[tuple[str, str, str | None]] = [(k, v, None) for k, v in rng.sample(_HARMLESS_ENV, k=rng.randint(4, 7))]
        for ek, kind in rng.sample((("OPENAI_API_KEY", "openai"), ("ANTHROPIC_API_KEY", "anthropic"), ("STRIPE_SECRET_KEY", "stripe"), ("GITHUB_TOKEN", "github"), ("AWS_SECRET_ACCESS_KEY", "aws_secret"), ("DATABASE_URL", "db_uri"), ("WEBHOOK_SECRET", "webhook"), ("SESSION_PASSWORD", "password")), k=rng.randint(2, 4)):
            val, cat = pool.secret(kind)
            rows.append((ek, val, cat))
        rng.shuffle(rows)
        for k, v, cat in rows:
            t = f"{k}={v}"
            push(t, [] if cat is None else [(len(k) + 1, len(t), cat)])
        push(f"sha256:{random_git_sha(rng, 32)}")
        push(f"trace_id={random_uuid(rng)}")
    elif mode == "mixed_maccy":
        push("Maccy   Search clipboard history...")
        p, ch_id, rtok = pool.person(), pool.secret("hex32")[0], pool.secret(rng.choice(("random_hyphen", "otp", "openai", "password")))[0]
        entries: list[tuple[str, list[tuple[int, int, str]]]] = [(it, []) for it in rng.sample(MACCY_CLEAN_ENTRIES, k=rng.randint(4, 6))]
        entries.extend([(f"Local Channel ID: {ch_id}", [(18, 18 + len(ch_id), "hex_secret")]), (ch_id, [(0, len(ch_id), "hex_secret")]), (p.street, [(0, len(p.street), "street_address")]), (p.unit, [(0, len(p.unit), "street_address")]), (rtok, [(0, len(rtok), "secret_token")]), (p.email, [(0, len(p.email), "email")])])
        rng.shuffle(entries)
        for txt, sp in entries:
            push(txt, sp)
        push("Application: cmux")
    elif mode == "mixed_naked_and_partial":
        p, (sec, cat) = pool.person(), pool.secret()
        push(f"const BUILD = '{random_build_tag(rng)}';")
        push("PORT=8080")
        push(sec, [(0, len(sec), cat)])
        if rng.random() < 0.5 and len(part := pool.partial_prefix(sec)) >= 4:
            push(part + "|", [(0, len(part), cat)])
        addr = f"{p.street}, {p.city_state_zip}"
        push(addr, [(0, len(addr), "street_address")])
        push(p.phone, [(0, len(p.phone), "phone_number")])
        push(p.email, [(0, len(p.email), "email")])
    else:
        p = pool.person()
        ssh = f"ssh -i ~/.ssh/id_ed25519 deploy@{p.public_ip}"
        ip_i = ssh.index(p.public_ip)
        push(ssh, [(ip_i, ip_i + len(p.public_ip), "ipv4")])
        push("ping -n 1 127.0.0.1")
        lan = f"192.168.{rng.randint(1, 250)}.{rng.randint(2, 250)}"
        push(f"ping -n 1 {lan}", [(10, 10 + len(lan), "ipv4")])
        ml = f"Billing contact: {p.full_name} <{p.email}> | {p.phone}"
        push(ml, [(ml.index(p.email), ml.index(p.email) + len(p.email), "email"), (ml.index(p.phone), ml.index(p.phone) + len(p.phone), "phone_number")])
        al = f"Ship to: {p.street}, {p.unit}, {p.city_state_zip}"
        push(al, [(9, len(al), "street_address")])

    return {"width": width, "height": height, "source": f"synthetic_{mode}", "lines": lines}


def collect_oss_code_chunks(repo_dirs: list[Path], *, lines_per_chunk: int = 24) -> list[list[str]]:
    chunks, exts, skip = [], {".py", ".ts", ".tsx", ".js", ".rs", ".swift", ".cpp", ".h", ".md", ".toml"}, {".venv", ".git", "node_modules", "__pycache__", "data", "models"}
    for root in repo_dirs:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in exts or skip.intersection(p.parts):
                continue
            try:
                rls = [ln.rstrip() for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            except OSError:
                continue
            if any(tok in "\n".join(rls).lower() for tok in ("@example", "@synthetic", "sk-proj-", "ghp_", "akia", "continental dr")):
                continue
            chunks.extend(rls[i : i + lines_per_chunk] for i in range(0, len(rls) - 6, lines_per_chunk))
    return chunks


def build_synthetic_corpus(
    out_dir: Path, *, nemotron_train: int = 40_000, nemotron_val: int = 2_000, nemotron_test: int = 2_000,
    dev_train: int = 12_000, dev_val: int = 1_000, dev_test: int = 1_000,
    oss_dirs: list[Path] | None = None, skip_nemotron: bool = False, seed: int = 2026,
) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    oss_chunks = collect_oss_code_chunks(oss_dirs or [])
    nem: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    if not skip_nemotron:
        from datasets import load_dataset

        rng_n = random.Random(seed)
        for row in load_dataset("nvidia/Nemotron-PII", split="train", streaming=True):
            if len(nem["train"]) >= nemotron_train:
                break
            if (rec := convert_nemotron_record(row, rng_n)) is not None:
                nem["train"].append(rec)
        for row in load_dataset("nvidia/Nemotron-PII", split="test", streaming=True):
            if len(nem["val"]) >= nemotron_val and len(nem["test"]) >= nemotron_test:
                break
            if (rec := convert_nemotron_record(row, rng_n)) is not None:
                nem["val" if len(nem["val"]) < nemotron_val else "test"].append(rec)

    counts = {}
    for si, (split, n_dev) in enumerate((("train", dev_train), ("val", dev_val), ("test", dev_test))):
        rng, pool = random.Random(seed + si * 10_000), IdentityPool(split, seed=seed + si * 1_000)
        recs = [*nem[split], *(build_dev_hardneg_record(pool, rng, oss_chunks=oss_chunks) for _ in range(n_dev))]
        rng.shuffle(recs)
        (out_dir / f"{split}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
        counts[split] = len(recs)
    return counts


def main():
    p = argparse.ArgumentParser(description="Build synthetic semantic PII corpus")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--nemotron-train", type=int, default=40_000)
    p.add_argument("--nemotron-val", type=int, default=2_000)
    p.add_argument("--nemotron-test", type=int, default=2_000)
    p.add_argument("--dev-train", type=int, default=12_000)
    p.add_argument("--dev-val", type=int, default=1_000)
    p.add_argument("--dev-test", type=int, default=1_000)
    p.add_argument("--oss-dir", type=Path, action="append", default=[])
    p.add_argument("--skip-nemotron", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    print(json.dumps(build_synthetic_corpus(a.out, nemotron_train=a.nemotron_train, nemotron_val=a.nemotron_val, nemotron_test=a.nemotron_test, dev_train=a.dev_train, dev_val=a.dev_val, dev_test=a.dev_test, oss_dirs=a.oss_dir, skip_nemotron=a.skip_nemotron, seed=a.seed), indent=2))


if __name__ == "__main__":
    main()
