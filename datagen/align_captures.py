"""Real-UI PP-OCRv5 extraction and hardened 5-strategy character-span ground-truth aligner."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from difflib import SequenceMatcher
from pathlib import Path

import cv2

from stream_shield.det import DET_MODEL, Detector
from stream_shield.ledger import ocr_fold
from stream_shield.ordering import order_lines
from stream_shield.rec import REC_MODEL, Recognizer
from stream_shield.types import OcrLine


def _merge_intervals(spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda x: (x[0], -x[1]))
    out = [ordered[0]]
    for s0, s1, cat in ordered[1:]:
        p0, p1, pcat = out[-1]
        if s0 <= p1:
            out[-1] = (p0, max(p1, s1), pcat)
        else:
            out.append((s0, s1, cat))
    return out


def _fuzzy_find_span(haystack: str, needle: str, max_edits: int) -> tuple[int, int] | None:
    n = len(needle)
    if n < 6 or len(haystack) < n - max_edits:
        return None
    k = 3 if n < 10 else (4 if n < 18 else 5)
    hits: list[int] = []
    for off in dict.fromkeys((0, max(0, n // 4), max(0, n // 2 - k // 2), max(0, 3 * n // 4 - k), max(0, n - k))):
        anc = needle[off : off + k]
        if len(anc) < k:
            continue
        pos = haystack.find(anc)
        while pos != -1:
            hits.append(max(0, pos - off))
            pos = haystack.find(anc, pos + 1)
    if not hits:
        return None
    best_ratio, best_span, min_ratio, seen = 0.0, None, max(0.76, 1.0 - (max_edits + 0.6) / n), set()
    for base in hits:
        for d in (-2, -1, 0, 1, 2):
            s = max(0, base + d)
            if s in seen or s >= len(haystack):
                continue
            seen.add(s)
            e = min(len(haystack), s + n)
            if abs((e - s) - n) <= max_edits and (r := SequenceMatcher(None, haystack[s:e], needle).ratio()) >= min_ratio and r > best_ratio:
                best_ratio, best_span = r, (s, e)
    return best_span


def align_injected_to_ocr_lines(
    ordered_lines: Sequence[OcrLine], injected: Sequence[dict[str, str]], *, width: int = 2560, height: int = 1440
) -> tuple[list[list[dict]], list[list[dict]], dict[str, int]]:
    n_lines = len(ordered_lines)
    raw_spans: list[list[tuple[int, int, str]]] = [[] for _ in range(n_lines)]
    raw_ignores: list[list[tuple[int, int, str]]] = [[] for _ in range(n_lines)]
    folded = [ocr_fold(ln.text) for ln in ordered_lines]
    matched_targets: set[int] = set()

    for t_idx, item in enumerate(injected):
        secret, cat = str(item.get("text", "")).strip(), str(item.get("category", "secret"))
        if len(secret) < 2 or (len(secret) < 4 and not secret.startswith("#")):
            continue
        f_sec, slen, found, mlines = ocr_fold(secret), len(secret), False, set()

        for li, f_ln in enumerate(folded):
            if len(f_ln) < slen:
                continue
            pos = 0
            while (idx := f_ln.find(f_sec, pos)) != -1:
                if slen < 4 and idx + slen < len(f_ln) and f_ln[idx + slen].isalnum():
                    pos = idx + 1
                    continue
                raw_spans[li].append((idx, min(len(ordered_lines[li].text), idx + slen), cat))
                mlines.add(li)
                found = True
                pos = idx + slen

        if slen >= 10:
            pl = min(10, slen // 2)
            pref, suff = f_sec[:pl], f_sec[-pl:]
            for li, f_ln in enumerate(folded):
                txt = ordered_lines[li].text
                if li in mlines or ("..." not in txt and "…" not in txt):
                    continue
                if len(pref) >= 6 and (pi := f_ln.find(pref)) != -1:
                    ell = txt.find("...", pi)
                    if ell == -1:
                        ell = txt.find("…", pi)
                    end_p = ell if (ell != -1 and ell - pi <= slen) else min(len(f_ln), pi + pl)
                    if end_p > pi:
                        raw_spans[li].append((pi, end_p, cat))
                        mlines.add(li)
                        found = True
                if len(suff) >= 6 and (si := f_ln.find(suff)) != -1:
                    raw_spans[li].append((si, min(len(f_ln), si + pl), cat))
                    mlines.add(li)
                    found = True

        if slen >= 14:
            for li in range(n_lines - 1):
                la, lb = ordered_lines[li], ordered_lines[li + 1]
                if not (-4 <= lb.region.y - la.region.bottom <= max(24, int(la.region.h * 1.4))) or abs(la.region.x - lb.region.x) > 80:
                    continue
                if (ji := (folded[li] + folded[li + 1]).find(f_sec)) != -1 and ji < (sp_pt := len(folded[li])) < ji + slen:
                    raw_spans[li].append((ji, sp_pt, cat))
                    raw_spans[li + 1].append((0, min(len(lb.text), ji + slen - sp_pt), cat))
                    mlines.update((li, li + 1))
                    found = True

        if slen >= 6:
            max_ed = 1 if slen < 12 else min(8, max(2, round(slen * 0.16)))
            for li, f_ln in enumerate(folded):
                if li not in mlines and (hit := _fuzzy_find_span(f_ln, f_sec, max_ed)) is not None:
                    raw_spans[li].append((hit[0], hit[1], cat))
                    mlines.add(li)
                    found = True

        if not found and slen >= 8:
            frag = f_sec[:6]
            for li, (ln, f_ln) in enumerate(zip(ordered_lines, folded, strict=True)):
                if (ln.region.y < 8 or ln.region.bottom > height - 8 or ln.confidence < 0.55) and (idx := f_ln.find(frag)) != -1:
                    raw_ignores[li].append((idx, min(len(ln.text), idx + slen), "ambiguous_ocr"))
        if found:
            matched_targets.add(t_idx)

    sp_out = [[{"start": s, "end": e, "category": c} for s, e, c in _merge_intervals(sp)] for sp in raw_spans]
    ig_out = [[{"start": s, "end": e, "category": c} for s, e, c in _merge_intervals(ig)] for ig in raw_ignores]
    return sp_out, ig_out, {"injected_total": len(injected), "injected_matched": len(matched_targets), "total_spans": sum(len(x) for x in sp_out), "total_ignores": sum(len(x) for x in ig_out)}


def render_qa_overlay(image_bgr, ordered_lines: Sequence[OcrLine], line_spans: Sequence[list[dict]], line_ignores: Sequence[list[dict]], out_path: Path) -> None:
    vis = image_bgr.copy()
    for ln, sp, ig in zip(ordered_lines, line_spans, line_ignores, strict=True):
        color, th = ((50, 50, 235), 2) if sp else (((40, 210, 230), 2) if ig else ((60, 190, 90), 1))
        cv2.rectangle(vis, (ln.region.x, ln.region.y), (ln.region.right, ln.region.bottom), color, th)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.resize(vis, (1280, 720), interpolation=cv2.INTER_AREA))


def align_capture_dir(capture_dir: Path, model_dir: Path, out_dir: Path, *, device: str = "cuda", qa_samples: int = 24, min_match_rate: float = 0.85) -> dict:
    mpath = capture_dir / "manifest.jsonl"
    if not mpath.is_file():
        raise FileNotFoundError(f"Missing manifest.jsonl in {capture_dir}")
    entries = [json.loads(ln) for ln in mpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
    det = Detector(model_dir / DET_MODEL, device=device)
    rec = Recognizer(model_dir / REC_MODEL, device=device, cache_mib=64, fixed=(device == "cuda"))
    det.prime()
    rec.prime()

    out_dir.mkdir(parents=True, exist_ok=True)
    qa_picks = set(random.Random(42).sample(range(len(entries)), k=min(qa_samples, len(entries))))
    by_split: dict[str, list[dict]] = defaultdict(list)
    app_tot: Counter[str] = Counter()
    app_mat: Counter[str] = Counter()
    dropped = 0

    for idx, entry in enumerate(entries):
        ip = capture_dir / entry["image"]
        if not ip.is_file() or (bgr := cv2.imread(str(ip))) is None:
            continue
        h, w = bgr.shape[:2]
        det.reset()
        ordered = order_lines(rec(bgr, det(bgr)), w, h)
        inj = entry.get("injected", [])
        lsp, lig, st = align_injected_to_ocr_lines(ordered, inj, width=w, height=h)
        app = entry.get("app", "unknown")
        app_tot[app] += st["injected_total"]
        app_mat[app] += st["injected_matched"]
        if inj and st["injected_matched"] == 0:
            dropped += 1
            continue
        if idx in qa_picks:
            render_qa_overlay(bgr, ordered, lsp, lig, out_dir / "qa_overlays" / f"qa_{idx:04d}_{app}_{entry.get('mode', 'unk')}.png")
        by_split[entry.get("split", "train")].append({
            "image": entry.get("image", ""), "width": w, "height": h, "source": f"real_{app}_{entry.get('subapp', '')}",
            "app": app, "mode": entry.get("mode", "clean"),
            "lines": [{"text": ln.text, "bbox": list(ln.region.xywh()), "spans": sp, **({"ignore_spans": ig} if ig else {})} for ln, sp, ig in zip(ordered, lsp, lig, strict=True)],
        })

    for split, recs in by_split.items():
        (out_dir / f"{split}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    tot_i, tot_m = sum(app_tot.values()), sum(app_mat.values())
    rate = tot_m / max(1, tot_i)
    rep = {"records_by_split": {k: len(v) for k, v in by_split.items()}, "dropped_zero_match_positive": dropped, "overall_alignment_rate": round(rate, 4), "per_app_alignment": {a: {"matched": app_mat[a], "total": app_tot[a], "rate": round(app_mat[a] / max(1, app_tot[a]), 4)} for a in sorted(app_tot)}}
    (out_dir / "alignment_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if tot_i > 0 and rate < min_match_rate:
        raise RuntimeError(f"Alignment rate {rate:.2%} fell below min_match_rate={min_match_rate:.2%}!")
    return rep


def main():
    p = argparse.ArgumentParser(description="Align real captures via PP-OCRv5")
    p.add_argument("--captures", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--qa-samples", type=int, default=24)
    p.add_argument("--min-match-rate", type=float, default=0.80)
    a = p.parse_args()
    print(json.dumps(align_capture_dir(a.captures, a.models, a.out, device=a.device, qa_samples=a.qa_samples, min_match_rate=a.min_match_rate), indent=2))


if __name__ == "__main__":
    main()
