"""OCR-graph augmentation anchored 100% to real 4-app macOS layouts (`cmux`, `Safari`, `Maccy`, `Finder`).

Expands ~800 real captured training screens into ~10,000-16,000 diverse training examples
WITHOUT fake Pillow UIs while keeping exact real macOS 2D coordinates & app chrome:
  1. Value-swap augmentation: swaps injected positive spans with fresh split-disjoint secrets
     (scaling bbox width proportionally & adjusting downstream spans on the same line).
  2. Cue-word dropout (25%): strips preceding label cues (`OPENAI_API_KEY=`, `Local Channel ID:`,
     `Address:`, `Email:`) so the model detects naked secrets (like Maccy preview popovers!)
     without relying on trigger words.
  3. Mid-typing partial prefix augmentation (15%): truncates a secret to a partial prefix with
     optional trailing cursor `|` so mid-typing states are covered.
  4. Vertical scroll shift + edge clipping (20%): shifts all lines vertically to simulate scroll.
"""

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
    if category == "email":
        return p.email
    if category == "phone_number":
        return p.phone
    if category == "street_address":
        choice = rng.randrange(3)
        if choice == 0:
            return p.street
        if choice == 1:
            return p.unit
        return f"{p.street}, {p.city_state_zip}"
    if category == "ipv4":
        return p.public_ip if rng.random() < 0.6 else f"192.168.{rng.randint(1, 250)}.{rng.randint(2, 250)}"
    if category == "credit_debit_card":
        return p.card_number
    if category == "ssn":
        return p.ssn
    if category == "hex_secret":
        return pool.secret("hex32")[0]
    if category == "jwt":
        return pool.secret("jwt")[0]
    if category == "db_uri":
        return pool.secret("db_uri")[0]
    if category == "password":
        return pool.secret("password")[0]
    if category == "otp":
        return pool.secret("otp")[0]
    if category == "secret_token":
        return pool.secret(rng.choice(("random_hyphen", "aws_secret")))[0]
    return pool.secret(rng.choice(("openai", "anthropic", "github", "stripe", "aws_key")))[0]


def augment_ocr_record(
    rec: dict,
    pool: IdentityPool,
    rng: random.Random,
    *,
    cue_drop_prob: float = 0.25,
    typing_prob: float = 0.15,
    scroll_prob: float = 0.20,
) -> dict:
    """Return one augmented copy of an aligned real-UI OCR record."""
    out = copy.deepcopy(rec)
    width = int(out["width"])
    height = int(out["height"])

    # Consistent per-record value mapping so duplicate secrets (e.g. Maccy list + preview!)
    # stay 100% consistent after value swapping!
    swap_map: dict[str, str] = {}

    # Optional vertical scroll shift across all lines
    dy = rng.choice((-180, -110, -55, 55, 110, 180)) if rng.random() < scroll_prob else 0

    new_lines: list[dict] = []
    for item in out["lines"]:
        x, y, w, h = (int(v) for v in item["bbox"])
        ny = y + dy
        if ny < 0 or ny + h > height:
            continue

        text = str(item["text"])
        spans = [dict(s) for s in item.get("spans", ())]
        ignores = [dict(g) for g in item.get("ignore_spans", ())]

        if spans and not ignores:
            # Sort spans left-to-right and swap each positive span with a fresh synthetic value.
            spans.sort(key=lambda s: int(s["start"]))
            pieces: list[str] = []
            updated_spans: list[dict] = []
            cursor = 0
            orig_len = max(1, len(text))

            for sp in spans:
                s0, s1, cat = int(sp["start"]), int(sp["end"]), str(sp["category"])
                if s0 < cursor or s1 > len(text) or s0 >= s1:
                    continue
                pieces.append(text[cursor:s0])
                orig_val = text[s0:s1]
                if cat == "pem":
                    replacement = orig_val
                else:
                    if orig_val not in swap_map:
                        swap_map[orig_val] = _fresh_value_for_category(cat, pool, rng)
                    replacement = swap_map[orig_val]
                    # Optional mid-typing prefix truncation on trailing single-span line
                    if (
                        len(spans) == 1
                        and s1 >= len(text) - 2
                        and len(replacement) >= 8
                        and rng.random() < typing_prob
                    ):
                        replacement = pool.partial_prefix(replacement)
                new_s0 = sum(len(p) for p in pieces)
                pieces.append(replacement)
                new_s1 = new_s0 + len(replacement)
                updated_spans.append({"start": new_s0, "end": new_s1, "category": cat})
                cursor = s1

            pieces.append(text[cursor:])
            new_text = "".join(pieces)

            # Cue-word dropout (25%): strip leading cue label so Ettin catches naked secrets!
            if updated_spans and rng.random() < cue_drop_prob:
                m = _CUE_PREFIX_RE.match(new_text)
                if m and m.end() <= updated_spans[0]["start"]:
                    cut = m.end()
                    px_shift = int(w * (cut / max(1, len(new_text))))
                    new_text = new_text[cut:]
                    x = min(width - 20, x + px_shift)
                    w = max(16, w - px_shift)
                    updated_spans = [
                        {"start": sp["start"] - cut, "end": sp["end"] - cut, "category": sp["category"]}
                        for sp in updated_spans
                    ]

            # Scale bbox width proportionally to new text length
            scale = len(new_text) / float(orig_len)
            nw = max(16, min(width - x, round(w * scale)))
            new_lines.append({"text": new_text, "bbox": [x, ny, nw, h], "spans": updated_spans})
        else:
            entry = {"text": text, "bbox": [x, ny, w, h], "spans": spans}
            if ignores:
                entry["ignore_spans"] = ignores
            new_lines.append(entry)

    out["lines"] = new_lines
    out["augmented"] = True
    return out


def expand_real_ocr_dataset(
    in_jsonl: Path,
    out_jsonl: Path,
    *,
    split: str = "train",
    copies_per_record: int = 12,
    seed: int = 2026,
) -> int:
    """Keep all original real captures + generate `copies_per_record` augmented variants."""
    records = [
        json.loads(ln)
        for ln in in_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    pool = IdentityPool(split, seed=seed)
    rng = random.Random(seed)

    expanded: list[dict] = []
    for rec in records:
        expanded.append(rec)
        # Augment clean screens lightly (scroll/crop diversity) and mixed screens heavily (value swaps + cue dropout!)
        has_pos = any(bool(ln.get("spans")) for ln in rec.get("lines", ()))
        n_aug = copies_per_record if has_pos else max(3, copies_per_record // 2)
        for _ in range(n_aug):
            aug = augment_ocr_record(rec, pool, rng)
            if aug["lines"]:
                expanded.append(aug)

    rng.shuffle(expanded)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in expanded:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(expanded)


def main():
    parser = argparse.ArgumentParser(description="Expand aligned real-UI OCR graphs for desktop fine-tuning")
    parser.add_argument("--in-jsonl", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--copies", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    n = expand_real_ocr_dataset(args.in_jsonl, args.out_jsonl, split=args.split, copies_per_record=args.copies, seed=args.seed)
    print(json.dumps({"input": str(args.in_jsonl), "output": str(args.out_jsonl), "total_records": n}, indent=2))


if __name__ == "__main__":
    main()
