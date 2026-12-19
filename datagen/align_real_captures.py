"""Real-UI PP-OCRv5 extraction and hardened character-span ground-truth aligner.

Processes real 2560x1440 screenshots captured in Phase B (`manifest.jsonl` from real cmux,
Safari, Maccy, and Finder) through the EXACT live `PP-OCRv5` (`Detector` + `Recognizer`) +
`order_lines` pipeline, then aligns injected ground-truth secrets using 5 hardened strategies:
  1. Exact + 0/O, 1/l OCR-folded substring matching.
  2. Maccy mid-string ellipsis (`...` / `…`) prefix & suffix fragment matching (>= 6 chars).
  3. Cross-line vertical wrap matching (narrow cmux split panes wrapping long tokens).
  4. Fuzzy OCR edit-distance-1/2 window matching for >= 10 char secrets.
  5. Ambiguous / low-confidence boundary `ignore_spans` (`-100` loss mask) so garbled or
     clipped OCR tokens never poison the model with noisy `0` labels.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from difflib import SequenceMatcher
from pathlib import Path

import cv2

from screen_redact.det import DET_MODEL, Detector
from screen_redact.ledger import ocr_fold
from screen_redact.ordering import order_lines
from screen_redact.rec import REC_MODEL, Recognizer
from screen_redact.types import OcrLine


def _merge_intervals(spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda x: (x[0], -x[1]))
    out: list[tuple[int, int, str]] = [ordered[0]]
    for s0, s1, cat in ordered[1:]:
        p0, p1, pcat = out[-1]
        if s0 <= p1:
            out[-1] = (p0, max(p1, s1), pcat)
        else:
            out.append((s0, s1, cat))
    return out


def _fuzzy_find_span(haystack: str, needle: str, max_edits: int) -> tuple[int, int] | None:
    """Locate an OCR-glitched occurrence of `needle` inside `haystack` within `max_edits`."""
    n = len(needle)
    if n < 6 or len(haystack) < n - max_edits:
        return None
    # Fast anchor filter: require at least one short chunk of needle to appear in haystack
    k = 3 if n < 10 else (4 if n < 18 else 5)
    positions_in_needle = (0, max(0, n // 4), max(0, n // 2 - k // 2), max(0, 3 * n // 4 - k), max(0, n - k))
    hit_positions: list[int] = []
    for off in dict.fromkeys(positions_in_needle):
        anc = needle[off : off + k]
        if len(anc) < k:
            continue
        pos = haystack.find(anc)
        while pos != -1:
            hit_positions.append(max(0, pos - off))
            pos = haystack.find(anc, pos + 1)
    if not hit_positions:
        return None

    best_ratio = 0.0
    best_span: tuple[int, int] | None = None
    min_ratio = max(0.76, 1.0 - (max_edits + 0.6) / float(n))
    seen_starts: set[int] = set()
    for base in hit_positions:
        for delta in (-2, -1, 0, 1, 2):
            s = max(0, base + delta)
            if s in seen_starts or s >= len(haystack):
                continue
            seen_starts.add(s)
            e = min(len(haystack), s + n)
            cand = haystack[s:e]
            if abs(len(cand) - n) > max_edits:
                continue
            ratio = SequenceMatcher(None, cand, needle).ratio()
            if ratio >= min_ratio and ratio > best_ratio:
                best_ratio = ratio
                best_span = (s, e)
    return best_span


def align_injected_to_ocr_lines(
    ordered_lines: Sequence[OcrLine],
    injected: Sequence[dict[str, str]],
    *,
    width: int = 2560,
    height: int = 1440,
) -> tuple[list[list[dict]], list[list[dict]], dict[str, int]]:
    """Align ground-truth injected secrets onto real PP-OCRv5 `ordered_lines`.

    Returns `(line_spans, line_ignore_spans, stats)` aligned 1-to-1 with `ordered_lines`.
    """
    n_lines = len(ordered_lines)
    raw_spans: list[list[tuple[int, int, str]]] = [[] for _ in range(n_lines)]
    raw_ignores: list[list[tuple[int, int, str]]] = [[] for _ in range(n_lines)]
    folded_lines = [ocr_fold(ln.text) for ln in ordered_lines]

    matched_targets: set[int] = set()

    for t_idx, item in enumerate(injected):
        secret = str(item.get("text", "")).strip()
        cat = str(item.get("category", "secret"))
        if len(secret) < 2:
            continue
        if len(secret) < 4 and not secret.startswith("#"):
            continue
        f_sec = ocr_fold(secret)
        sec_len = len(secret)
        found_this = False

        # Strategy 1: Exact / OCR-folded substring match on single lines
        matched_lines: set[int] = set()
        for li, f_ln in enumerate(folded_lines):
            if len(f_ln) < sec_len:
                continue
            pos = 0
            while True:
                idx = f_ln.find(f_sec, pos)
                if idx == -1:
                    break
                # For short `#9` unit tokens, require token boundary so we don't hit random `#9` substrings
                if sec_len < 4 and idx + sec_len < len(f_ln) and f_ln[idx + sec_len].isalnum():
                    pos = idx + 1
                    continue
                raw_spans[li].append((idx, min(len(ordered_lines[li].text), idx + sec_len), cat))
                matched_lines.add(li)
                found_this = True
                pos = idx + sec_len

        # Strategy 2: Maccy ellipsis (`...` / `…`) mid-string truncation fragments (>= 6 chars)
        if sec_len >= 10:
            pref_len = min(10, sec_len // 2)
            suff_len = min(10, sec_len // 2)
            pref = f_sec[:pref_len]
            suff = f_sec[-suff_len:]
            for li, f_ln in enumerate(folded_lines):
                if li in matched_lines:
                    continue
                if "..." not in ordered_lines[li].text and "…" not in ordered_lines[li].text:
                    continue
                if len(pref) >= 6:
                    p_idx = f_ln.find(pref)
                    if p_idx != -1:
                        ell = ordered_lines[li].text.find("...", p_idx)
                        if ell == -1:
                            ell = ordered_lines[li].text.find("…", p_idx)
                        end_p = ell if (ell != -1 and ell - p_idx <= sec_len) else min(len(f_ln), p_idx + pref_len)
                        if end_p > p_idx:
                            raw_spans[li].append((p_idx, end_p, cat))
                            matched_lines.add(li)
                            found_this = True
                if len(suff) >= 6:
                    s_idx = f_ln.find(suff)
                    if s_idx != -1:
                        raw_spans[li].append((s_idx, min(len(f_ln), s_idx + suff_len), cat))
                        matched_lines.add(li)
                        found_this = True

        # Strategy 3: Cross-line vertical wrapping in narrow cmux panes (>= 14 char secrets)
        if sec_len >= 14:
            for li in range(n_lines - 1):
                ln_a = ordered_lines[li]
                ln_b = ordered_lines[li + 1]
                dy = ln_b.region.y - ln_a.region.bottom
                if not (-4 <= dy <= max(24, int(ln_a.region.h * 1.4))):
                    continue
                if abs(ln_a.region.x - ln_b.region.x) > 80:
                    continue
                joined = folded_lines[li] + folded_lines[li + 1]
                j_idx = joined.find(f_sec)
                if j_idx == -1:
                    continue
                split_pt = len(folded_lines[li])
                j_end = j_idx + sec_len
                if j_idx < split_pt < j_end:
                    raw_spans[li].append((j_idx, split_pt, cat))
                    raw_spans[li + 1].append((0, min(len(ln_b.text), j_end - split_pt), cat))
                    matched_lines.add(li)
                    matched_lines.add(li + 1)
                    found_this = True

        # Strategy 4: Per-line fuzzy OCR match (catches OCR glitches even on duplicate occurrences
        # like Maccy list + preview popover, and scales edit budget proportionally for long keys!)
        if sec_len >= 6:
            max_ed = 1 if sec_len < 12 else min(8, max(2, round(sec_len * 0.16)))
            for li, f_ln in enumerate(folded_lines):
                if li in matched_lines:
                    continue
                hit = _fuzzy_find_span(f_ln, f_sec, max_ed)
                if hit is not None:
                    raw_spans[li].append((hit[0], hit[1], cat))
                    matched_lines.add(li)
                    found_this = True

        # Strategy 5: Ambiguous clipped/low-conf partial match -> ignore_index (-100) instead of noisy 0!
        if not found_this and sec_len >= 8:
            frag = f_sec[:6]
            for li, (ln, f_ln) in enumerate(zip(ordered_lines, folded_lines, strict=True)):
                at_edge = ln.region.y < 8 or ln.region.bottom > height - 8
                if (at_edge or ln.confidence < 0.55) and frag in f_ln:
                    idx = f_ln.find(frag)
                    raw_ignores[li].append((idx, min(len(ln.text), idx + sec_len), "ambiguous_ocr"))

        if found_this:
            matched_targets.add(t_idx)

    line_spans_out = [
        [{"start": s, "end": e, "category": c} for s, e, c in _merge_intervals(sp)]
        for sp in raw_spans
    ]
    line_ignores_out = [
        [{"start": s, "end": e, "category": c} for s, e, c in _merge_intervals(ig)]
        for ig in raw_ignores
    ]
    stats = {
        "injected_total": len(injected),
        "injected_matched": len(matched_targets),
        "total_spans": sum(len(x) for x in line_spans_out),
        "total_ignores": sum(len(x) for x in line_ignores_out),
    }
    return line_spans_out, line_ignores_out, stats


def render_qa_overlay(
    image_bgr,
    ordered_lines: Sequence[OcrLine],
    line_spans: Sequence[list[dict]],
    line_ignores: Sequence[list[dict]],
    out_path: Path,
) -> None:
    """Draw green (0), red (1), and yellow (-100 ignore) boxes on half-res QA image."""
    vis = image_bgr.copy()
    for ln, spans, ignores in zip(ordered_lines, line_spans, line_ignores, strict=True):
        r = ln.region
        color = (60, 190, 90)
        thickness = 1
        if spans:
            color = (50, 50, 235)
            thickness = 2
        elif ignores:
            color = (40, 210, 230)
            thickness = 2
        cv2.rectangle(vis, (r.x, r.y), (r.right, r.bottom), color, thickness)
    small = cv2.resize(vis, (1280, 720), interpolation=cv2.INTER_AREA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), small)


def align_capture_dir(
    capture_dir: Path,
    model_dir: Path,
    out_dir: Path,
    *,
    device: str = "cuda",
    qa_samples: int = 24,
    min_match_rate: float = 0.85,
) -> dict:
    """Run real PP-OCRv5 on all Phase B PNGs and emit aligned `{train,val,test}.jsonl`."""
    manifest_path = capture_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.jsonl in {capture_dir}")

    entries = [
        json.loads(ln)
        for ln in manifest_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    det = Detector(model_dir / DET_MODEL, device=device)
    rec = Recognizer(model_dir / REC_MODEL, device=device, cache_mib=64, fixed=(device == "cuda"))
    det.prime()
    rec.prime()

    out_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = out_dir / "qa_overlays"
    rng = random.Random(42)
    qa_picks = set(rng.sample(range(len(entries)), k=min(qa_samples, len(entries))))

    by_split: dict[str, list[dict]] = defaultdict(list)
    app_totals: Counter[str] = Counter()
    app_matched: Counter[str] = Counter()
    dropped_low_align = 0

    for idx, entry in enumerate(entries):
        img_path = capture_dir / entry["image"]
        if not img_path.is_file():
            continue
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]

        # Reset tile cache per independent screenshot!
        det.reset()
        regions = det(bgr)
        ocr_lines = rec(bgr, regions)
        ordered = order_lines(ocr_lines, w, h)

        injected = entry.get("injected", [])
        line_spans, line_ignores, st = align_injected_to_ocr_lines(ordered, injected, width=w, height=h)

        app = entry.get("app", "unknown")
        app_totals[app] += st["injected_total"]
        app_matched[app] += st["injected_matched"]

        # Drop severely misaligned positive screenshots (e.g. if a window didn't render)
        # while always keeping 100%-clean frames!
        if injected and st["injected_matched"] == 0:
            dropped_low_align += 1
            continue

        if idx in qa_picks:
            render_qa_overlay(
                bgr,
                ordered,
                line_spans,
                line_ignores,
                qa_dir / f"qa_{idx:04d}_{app}_{entry.get('mode', 'unk')}.png",
            )

        rec_lines = []
        for ln, sp, ig in zip(ordered, line_spans, line_ignores, strict=True):
            item = {
                "text": ln.text,
                "bbox": [ln.region.x, ln.region.y, ln.region.w, ln.region.h],
                "spans": sp,
            }
            if ig:
                item["ignore_spans"] = ig
            rec_lines.append(item)

        record = {
            "image": entry.get("image", ""),
            "width": w,
            "height": h,
            "source": f"real_{app}_{entry.get('subapp', '')}",
            "app": app,
            "mode": entry.get("mode", "clean"),
            "lines": rec_lines,
        }
        by_split[entry.get("split", "train")].append(record)

    for split, records in by_split.items():
        p = out_dir / f"{split}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    tot_inj = sum(app_totals.values())
    tot_mat = sum(app_matched.values())
    overall_rate = tot_mat / max(1, tot_inj)
    report = {
        "records_by_split": {k: len(v) for k, v in by_split.items()},
        "dropped_zero_match_positive": dropped_low_align,
        "overall_alignment_rate": round(overall_rate, 4),
        "per_app_alignment": {
            app: {
                "matched": app_matched[app],
                "total": app_totals[app],
                "rate": round(app_matched[app] / max(1, app_totals[app]), 4),
            }
            for app in sorted(app_totals)
        },
    }
    (out_dir / "alignment_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if tot_inj > 0 and overall_rate < min_match_rate:
        raise RuntimeError(
            f"Alignment rate {overall_rate:.2%} fell below min_match_rate={min_match_rate:.2%}!"
        )
    return report


def main():
    parser = argparse.ArgumentParser(description="Align real 4-app macOS captures via PP-OCRv5")
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--qa-samples", type=int, default=24)
    parser.add_argument("--min-match-rate", type=float, default=0.80)
    args = parser.parse_args()

    report = align_capture_dir(
        args.captures,
        args.models,
        args.out,
        device=args.device,
        qa_samples=args.qa_samples,
        min_match_rate=args.min_match_rate,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
