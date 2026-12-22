"""Unit tests for VibeStreamBench clips, disjointness, and pixel-ink scoring."""

from __future__ import annotations

import numpy as np

from bench.clips import build_clips
from bench.metrics import aggregate_scores, clip_manifest_sha256, score_clip
from datagen.identities import _CITIES, _DOMAINS, _STREETS


def test_vibestream_clips_are_deterministic_and_disjoint_from_training():
    clips_a = build_clips()
    clips_b = build_clips()
    assert len(clips_a) == 8
    assert clip_manifest_sha256(clips_a) == clip_manifest_sha256(clips_b)

    train_domains = {d.lower() for d in _DOMAINS}
    train_streets = {s.lower() for s in _STREETS}
    train_cities = {f"{c}, {st} {z}".lower() for c, st, z in _CITIES}

    for clip in clips_a:
        assert len(clip.frames) >= 20
        for fr in clip.frames:
            assert fr.bgr.shape == (1440, 2560, 3)
            assert fr.bgr.dtype == np.uint8
            if clip.is_clean_only:
                assert len(fr.secrets) == 0
                assert len(fr.clean_words) > 0
            for sp in fr.secrets:
                low = sp.text.lower()
                if "@" in low:
                    dom = low.split("@", 1)[1]
                    assert dom not in train_domains, f"Training domain overlap: {dom}"
                for st in train_streets:
                    assert st not in low, f"Training street overlap: {st}"
                for csz in train_cities:
                    assert csz not in low, f"Training city/zip overlap: {csz}"


def test_pixel_ink_scoring_catches_partial_leaks_and_flickers():
    clip = build_clips(["1_agent"])[0]
    # Trim to 3 frames for fast synthetic scoring check
    clip.frames = clip.frames[:3]
    assert len(clip.frames[0].secrets) >= 4

    # 1. Exact GT boxes on all 3 frames -> 0 leaks, 0 flickers, 0 clean word loss
    perfect_boxes = [[s.box for s in fr.secrets] for fr in clip.frames]
    s_perf = score_clip(clip, perfect_boxes, [12.0, 15.0, 18.0])
    assert s_perf.secret_leaked == 0
    assert s_perf.secret_flickers == 0
    assert s_perf.clean_words_lost == 0
    assert s_perf.deadline_pass_pct == 100.0

    # 2. Half-width boxes cover ~50% ink (<85%) -> every secret counts as leaked
    half_boxes = [[(s.box[0], s.box[1], max(1, s.box[2] // 2), s.box[3]) for s in fr.secrets] for fr in clip.frames]
    s_half = score_clip(clip, half_boxes, [10.0, 10.0, 10.0])
    assert s_half.secret_leaked == s_half.secret_instances

    # 3. Redact frame 0, drop box 0 on frame 1, restore frame 2 -> 1 secret flicker!
    flicker_boxes = [
        [s.box for s in clip.frames[0].secrets],
        [s.box for s in clip.frames[1].secrets[1:]],
        [s.box for s in clip.frames[2].secrets],
    ]
    s_flick = score_clip(clip, flicker_boxes, [20.0, 60.0, 20.0])
    assert s_flick.secret_leaked == 1
    assert s_flick.secret_flickers == 1
    assert s_flick.deadline_pass_pct == 66.67

    agg = aggregate_scores([s_flick], [20.0, 60.0, 20.0])
    assert agg["secret_flickers"] == 1
    assert agg["secret_leaked"] == 1
