"""OCR-graph augmentation anchored to real 2D desktop layouts (value-swap, cue-drop, scroll)."""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from pathlib import Path

from .identities import IdentityPool

_CUE_PREFIX_RE = re.compile(
    r"^(?:[A-Z0-9_]{3,28}\s*[:=]\s*|(?:Local\s+Channel\s+ID|Email|Contact\s+Email|Phone(?:\s+Number)?|Address|Shipping\s+Addr|Street\s+Line|Unit\s*/\s*Apt|Password|Card\s+on\s+file|Authorization:\s*Bearer|X-API-Key)\s*[:=]\s*)",
    re.IGNORECASE,
)


def _fresh_value_for_category(category: str, pool: IdentityPool, rng: random.Random) -> str:
    p = pool.person()
    table = {
        "email": lambda: p.email,
        "phone_number": lambda: p.phone,
        "street_address": lambda: rng.choice((p.street, p.unit, f"{p.street}, {p.city_state_zip}")),
        "ipv4": lambda: p.public_ip if rng.random() < 0.6 else f"192.168.{rng.randint(1, 250)}.{rng.randint(2, 250)}",
        "credit_debit_card": lambda: p.card_number,
        "ssn": lambda: p.ssn,
        "hex_secret": lambda: pool.secret("hex32")[0],
        "jwt": lambda: pool.secret("jwt")[0],
        "db_uri": lambda: pool.secret("db_uri")[0],
        "password": lambda: pool.secret("password")[0],
        "otp": lambda: pool.secret("otp")[0],
        "secret_token": lambda: pool.secret(rng.choice(("random_hyphen", "aws_secret")))[0],
    }
    fn = table.get(category)
    return fn() if fn is not None else pool.secret(rng.choice(("openai", "anthropic", "github", "stripe", "aws_key")))[0]


def augment_ocr_record(rec: dict, pool: IdentityPool, rng: random.Random, *, cue_drop_prob: float = 0.25, typing_prob: float = 0.15, scroll_prob: float = 0.20) -> dict:
    out = copy.deepcopy(rec)
    width, height = int(out["width"]), int(out["height"])
    swap_map: dict[str, str] = {}
    dy = rng.choice((-180, -110, -55, 55, 110, 180)) if rng.random() < scroll_prob else 0
    new_lines: list[dict] = []

    for item in out["lines"]:
        x, y, w, h = (int(v) for v in item["bbox"])
        ny = y + dy
        if ny < 0 or ny + h > height:
            continue
        text, spans, ignores = str(item["text"]), [dict(s) for s in item.get("spans", ())], [dict(g) for g in item.get("ignore_spans", ())]
        if spans and not ignores:
            spans.sort(key=lambda s: int(s["start"]))
            pieces, updated, cursor, orig_len = [], [], 0, max(1, len(text))
            for sp in spans:
                s0, s1, cat = int(sp["start"]), int(sp["end"]), str(sp["category"])
                if s0 < cursor or s1 > len(text) or s0 >= s1:
                    continue
                pieces.append(text[cursor:s0])
                orig = text[s0:s1]
                rep = orig if cat == "pem" else swap_map.setdefault(orig, _fresh_value_for_category(cat, pool, rng))
                if cat != "pem" and len(spans) == 1 and s1 >= len(text) - 2 and len(rep) >= 8 and rng.random() < typing_prob:
                    rep = pool.partial_prefix(rep)
                ns0 = sum(len(p) for p in pieces)
                pieces.append(rep)
                updated.append({"start": ns0, "end": ns0 + len(rep), "category": cat})
                cursor = s1
            pieces.append(text[cursor:])
            new_text = "".join(pieces)
            if updated and rng.random() < cue_drop_prob and (m := _CUE_PREFIX_RE.match(new_text)) and m.end() <= updated[0]["start"]:
                cut = m.end()
                px_shift = int(w * (cut / max(1, len(new_text))))
                new_text, x, w = new_text[cut:], min(width - 20, x + px_shift), max(16, w - px_shift)
                updated = [{"start": sp["start"] - cut, "end": sp["end"] - cut, "category": sp["category"]} for sp in updated]
            new_lines.append({"text": new_text, "bbox": [x, ny, max(16, min(width - x, round(w * len(new_text) / orig_len))), h], "spans": updated})
        else:
            new_lines.append({"text": text, "bbox": [x, ny, w, h], "spans": spans, **({"ignore_spans": ignores} if ignores else {})})

    out["lines"], out["augmented"] = new_lines, True
    return out


def expand_real_ocr_dataset(in_jsonl: Path, out_jsonl: Path, *, split: str = "train", copies_per_record: int = 12, seed: int = 2026) -> int:
    records = [json.loads(ln) for ln in in_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pool, rng, expanded = IdentityPool(split, seed=seed), random.Random(seed), []
    for rec in records:
        expanded.append(rec)
        n_aug = copies_per_record if any(ln.get("spans") for ln in rec.get("lines", ())) else max(3, copies_per_record // 2)
        expanded.extend(aug for _ in range(n_aug) if (aug := augment_ocr_record(rec, pool, rng))["lines"])
    rng.shuffle(expanded)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in expanded) + "\n", encoding="utf-8")
    return len(expanded)


def main():
    p = argparse.ArgumentParser(description="Expand aligned real-UI OCR graphs")
    p.add_argument("--in-jsonl", type=Path, required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--copies", type=int, default=12)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    print(json.dumps({"input": str(a.in_jsonl), "output": str(a.out_jsonl), "total_records": expand_real_ocr_dataset(a.in_jsonl, a.out_jsonl, split=a.split, copies_per_record=a.copies, seed=a.seed)}, indent=2))


if __name__ == "__main__":
    main()
