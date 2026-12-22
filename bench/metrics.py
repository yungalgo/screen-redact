"""Strict pixel-ink and temporal scoring metrics for VibeStreamBench."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import cv2
import numpy as np

from .schema import BenchClip, Box, ClipScore

INK_DIFF_TOL = 22
SECRET_COVER_MIN = 0.85  # >= 85% of secret's ink pixels must be covered to count as redacted
CLEAN_LOSS_MIN = 0.15    # >= 15% of clean word's ink pixels covered counts as word loss
DEADLINE_MS = 49.0


def _pct(vals: Sequence[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, round((p / 100.0) * (len(s) - 1)))
    return round(s[idx], 2)


def _clip_box(box: Box, w: int, h: int) -> tuple[int, int, int, int] | None:
    x, y, bw, bh = box
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(w, int(x + bw)), min(h, int(y + bh))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _build_mask_bitmap(boxes: Sequence[Box], w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.bool_)
    for box in boxes:
        clipped = _clip_box(box, w, h)
        if clipped is not None:
            x0, y0, x1, y1 = clipped
            mask[y0:y1, x0:x1] = True
    return mask


def _ink_coverage(frame: np.ndarray, mask: np.ndarray, box: Box, bg_bgr: tuple[int, int, int]) -> float:
    h, w = frame.shape[:2]
    clipped = _clip_box(box, w, h)
    if clipped is None:
        return 0.0
    x0, y0, x1, y1 = clipped
    crop = frame[y0:y1, x0:x1]
    bg = np.asarray(bg_bgr, dtype=np.uint8).reshape(1, 1, 3)
    ink = cv2.absdiff(crop, np.broadcast_to(bg, crop.shape)).max(axis=2) > INK_DIFF_TOL
    ink_count = int(ink.sum())
    if ink_count == 0:
        # Fallback to area coverage if a synthetic box had very low contrast
        return float(mask[y0:y1, x0:x1].mean())
    covered = int((ink & mask[y0:y1, x0:x1]).sum())
    return covered / ink_count


def clip_manifest_sha256(clips: Sequence[BenchClip]) -> str:
    """Deterministic SHA-256 fingerprint over all clip frames and ground truth."""
    h = hashlib.sha256()
    for clip in clips:
        h.update(clip.name.encode("utf-8"))
        for fr in clip.frames:
            # Hash downsampled thumbnail + exact GT metadata (fast & deterministic)
            h.update(fr.bgr[::8, ::8].tobytes())
            for s in fr.secrets:
                h.update(f"{s.track_id}|{s.category}|{s.text}|{s.box}".encode())
            for c in fr.clean_words:
                h.update(f"{c.track_id}|{c.text}|{c.box}".encode())
    return h.hexdigest()


def score_clip(
    clip: BenchClip,
    frame_boxes: Sequence[Sequence[Box]],
    frame_latencies_ms: Sequence[float],
    *,
    deadline_ms: float = DEADLINE_MS,
) -> ClipScore:
    if len(frame_boxes) != len(clip.frames):
        raise ValueError(f"Box list length {len(frame_boxes)} != clip length {len(clip.frames)}")

    secret_instances = 0
    secret_leaked = 0
    unique_secrets: set[str] = set()
    unique_leaked: set[str] = set()
    clean_words_total = 0
    clean_words_lost = 0
    area_fracs: list[float] = []
    secret_flickers = 0
    secret_tracked_pairs = 0
    clean_flickers = 0
    leaked_examples: list[dict] = []
    fp_examples: list[dict] = []

    prev_secret_state: dict[str, bool] = {}
    prev_clean_state: dict[str, bool] = {}

    for fr, boxes in zip(clip.frames, frame_boxes, strict=True):
        h, w = fr.bgr.shape[:2]
        mask = _build_mask_bitmap(boxes, w, h)
        if clip.is_clean_only:
            area_fracs.append(float(mask.mean()) * 100.0)

        cur_secret_state: dict[str, bool] = {}
        for sp in fr.secrets:
            secret_instances += 1
            unique_secrets.add(sp.track_id)
            cov = _ink_coverage(fr.bgr, mask, sp.box, sp.bg_bgr)
            caught = cov >= SECRET_COVER_MIN
            cur_secret_state[sp.track_id] = caught
            if not caught:
                secret_leaked += 1
                unique_leaked.add(sp.track_id)
                if len(leaked_examples) < 12:
                    leaked_examples.append({
                        "frame": fr.frame_idx,
                        "track_id": sp.track_id,
                        "category": sp.category,
                        "text": sp.text,
                        "coverage": round(cov, 3),
                    })
            if sp.track_id in prev_secret_state:
                secret_tracked_pairs += 1
                # Dropping a previously active mask while the secret is still visible = flicker!
                if prev_secret_state[sp.track_id] and not caught:
                    secret_flickers += 1
        prev_secret_state = cur_secret_state

        cur_clean_state: dict[str, bool] = {}
        for cw in fr.clean_words:
            clean_words_total += 1
            cov = _ink_coverage(fr.bgr, mask, cw.box, cw.bg_bgr)
            lost = cov >= CLEAN_LOSS_MIN
            cur_clean_state[cw.track_id] = lost
            if lost:
                clean_words_lost += 1
                if len(fp_examples) < 12:
                    fp_examples.append({
                        "frame": fr.frame_idx,
                        "track_id": cw.track_id,
                        "text": cw.text,
                        "coverage": round(cov, 3),
                    })
            if cw.track_id in prev_clean_state and prev_clean_state[cw.track_id] != lost:
                clean_flickers += 1
        prev_clean_state = cur_clean_state

    lats = list(frame_latencies_ms)
    deadline_ok = sum(1 for ms in lats if ms <= deadline_ms)
    return ClipScore(
        clip_name=clip.name,
        is_clean_only=clip.is_clean_only,
        n_frames=len(clip.frames),
        secret_instances=secret_instances,
        secret_leaked=secret_leaked,
        unique_secrets=len(unique_secrets),
        unique_secrets_ever_leaked=len(unique_leaked),
        clean_words_total=clean_words_total,
        clean_words_lost=clean_words_lost,
        clean_area_masked_pct=round(sum(area_fracs) / len(area_fracs), 4) if area_fracs else 0.0,
        secret_flickers=secret_flickers,
        secret_tracked_pairs=secret_tracked_pairs,
        clean_flickers=clean_flickers,
        p50_ms=_pct(lats, 50),
        p95_ms=_pct(lats, 95),
        max_ms=round(max(lats), 2) if lats else 0.0,
        deadline_pass_pct=round(100.0 * deadline_ok / max(1, len(lats)), 2),
        leaked_examples=leaked_examples,
        fp_examples=fp_examples,
    )


def aggregate_scores(clip_scores: Sequence[ClipScore], all_latencies_ms: Sequence[float], *, deadline_ms: float = DEADLINE_MS) -> dict:
    sec_tot = sum(c.secret_instances for c in clip_scores)
    sec_leak = sum(c.secret_leaked for c in clip_scores)
    uniq_tot = sum(c.unique_secrets for c in clip_scores)
    uniq_leak = sum(c.unique_secrets_ever_leaked for c in clip_scores)
    cw_tot = sum(c.clean_words_total for c in clip_scores)
    cw_lost = sum(c.clean_words_lost for c in clip_scores)
    clean_clips = [c for c in clip_scores if c.is_clean_only]
    clean_cw_tot = sum(c.clean_words_total for c in clean_clips)
    clean_cw_lost = sum(c.clean_words_lost for c in clean_clips)
    clean_area = round(sum(c.clean_area_masked_pct for c in clean_clips) / max(1, len(clean_clips)), 4)
    sec_flick = sum(c.secret_flickers for c in clip_scores)
    sec_pairs = sum(c.secret_tracked_pairs for c in clip_scores)
    clean_flick = sum(c.clean_flickers for c in clip_scores)
    deadline_ok = sum(1 for ms in all_latencies_ms if ms <= deadline_ms)

    return {
        "frames_total": sum(c.n_frames for c in clip_scores),
        "secret_instances": sec_tot,
        "secret_leaked": sec_leak,
        "secret_leak_rate_pct": round(100.0 * sec_leak / max(1, sec_tot), 2),
        "secret_recall_pct": round(100.0 * (sec_tot - sec_leak) / max(1, sec_tot), 2),
        "unique_secrets": uniq_tot,
        "unique_secrets_ever_leaked": uniq_leak,
        "clean_word_loss_all_pct": round(100.0 * cw_lost / max(1, cw_tot), 3),
        "clean_word_loss_clean_clips_pct": round(100.0 * clean_cw_lost / max(1, clean_cw_tot), 3),
        "clean_area_masked_pct": clean_area,
        "secret_flickers": sec_flick,
        "secret_flicker_rate_pct": round(100.0 * sec_flick / max(1, sec_pairs), 3),
        "clean_flickers": clean_flick,
        "e2e_p50_ms": _pct(all_latencies_ms, 50),
        "e2e_p95_ms": _pct(all_latencies_ms, 95),
        "e2e_max_ms": round(max(all_latencies_ms), 2) if all_latencies_ms else 0.0,
        "deadline_49ms_pass_pct": round(100.0 * deadline_ok / max(1, len(all_latencies_ms)), 2),
    }
