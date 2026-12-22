"""Property-based regression tests (Hypothesis) covering EVERY bug fixed across git history
and all 7 counterexamples uncovered by Z3 formal verification.
"""

from __future__ import annotations

import random
import time

import cv2
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from datagen.align_captures import align_injected_to_ocr_lines
from datagen.augment import augment_ocr_record
from datagen.identities import IdentityPool
from datagen.noise import perturb_line_and_spans
from stream_shield.classifier import _is_non_pii_ui_artifact
from stream_shield.ctc import (
    decode_ctc_with_spans,
    merge_nearby_boxes,
    span_to_box,
    stitch_tiled_lines,
)
from stream_shield.det import merge_overlapping_regions
from stream_shield.encoding import (
    build_padded_windows,
    encode_screen_lines,
    probs_to_spans,
    resolve_special_ids,
)
from stream_shield.floor import scan_line_floor
from stream_shield.gate import Gate, Masks, Output
from stream_shield.ledger import FrameAnalysis, SessionLedger
from stream_shield.live import frames_within_tol
from stream_shield.ordering import (
    merge_same_row_lines,
    order_lines,
    order_regions,
    split_spatial_panes,
)
from stream_shield.pipeline import (
    _apply_allowlist,
    _box_still_present,
    _clamp_box_against_neighbors,
    _extract_ink_mask,
    propagate_flagged_spans,
    spans_to_masks,
)
from stream_shield.publish import Publisher
from stream_shield.rec import Recognizer, _CachedReading
from stream_shield.types import CharSpan, OcrLine, Region, TextSpan

_FAST = settings(max_examples=50, deadline=None)


def _mini_tokenizer() -> Tokenizer:
    vocab = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "\n": 3, "[UNK]": 4}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    return tok


# ---------------------------------------------------------------------------
# 1. INV-7: Region.expand strictly inside [0, W] x [0, H]
# ---------------------------------------------------------------------------
@_FAST
@given(
    w=st.integers(1, 2560),
    h=st.integers(1, 1440),
    rx=st.integers(-50, 2600),
    ry=st.integers(-50, 1500),
    rw=st.integers(-10, 400),
    rh=st.integers(-10, 200),
    dx=st.integers(-20, 40),
    dy=st.integers(-20, 40),
)
def test_prop_01_region_expand_always_in_bounds(w, h, rx, ry, rw, rh, dx, dy):
    out = Region(rx, ry, rw, rh).expand(dx, dy, w, h)
    assert 0 <= out.x < out.right <= w
    assert 0 <= out.y < out.bottom <= h


# ---------------------------------------------------------------------------
# 2. Commit 6804421 + INV-5: _clamp_box_against_neighbors never collapses secret
# ---------------------------------------------------------------------------
@_FAST
@given(
    H=st.integers(64, 1440),
    sy=st.integers(12, 1200),
    sh=st.integers(8, 40),
    above_overlap=st.integers(0, 14),
    below_overlap=st.integers(0, 14),
)
def test_prop_02_clamp_box_preserves_min_height_and_bounds(H, sy, sh, above_overlap, below_overlap):
    sy = min(sy, H - sh - 12)
    sb = sy + sh
    above_bot = min(sb - 4, sy + above_overlap)
    above_y = max(0, above_bot - 20)
    below_y = max(sy + 4, sb - below_overlap)
    below_h = max(6, min(20, H - below_y))
    lines = [
        OcrLine(Region(100, above_y, 300, max(4, above_bot - above_y)), "clean_above", 0.99),
        OcrLine(Region(100, sy, 300, sh), "sk-secret-123456", 0.99),
        OcrLine(Region(100, below_y, 300, below_h), "clean_below", 0.99),
    ]
    raw = (100, max(0, sy - 4), 300, min(H, sb + 4) - max(0, sy - 4))
    ox, oy, ow, oh = _clamp_box_against_neighbors(raw, 1, lines, {1}, H)
    assert 0 <= oy < oy + oh <= H
    assert oh >= min(sh, 8)
    assert ox == 100 and ow == 300


# ---------------------------------------------------------------------------
# 3. Commit 6804421 + INV-8: merge_nearby_boxes idempotent & covers all inputs
# ---------------------------------------------------------------------------
@_FAST
@given(
    boxes=st.lists(
        st.tuples(st.integers(0, 400), st.integers(0, 200), st.integers(4, 80), st.integers(8, 28)),
        min_size=0,
        max_size=18,
    )
)
def test_prop_03_merge_nearby_boxes_idempotent_and_covering(boxes):
    m1 = merge_nearby_boxes(boxes)
    m2 = merge_nearby_boxes(m1)
    assert m1 == m2
    for bx, by, bw, bh in boxes:
        assert any(mx <= bx and my <= by and mx + mw >= bx + bw and my + mh >= by + bh for mx, my, mw, mh in m1)


# ---------------------------------------------------------------------------
# 4. Commit c3c689e: merge_overlapping_regions covers every input box
# ---------------------------------------------------------------------------
@_FAST
@given(
    regs=st.lists(
        st.tuples(st.integers(0, 600), st.integers(0, 300), st.integers(6, 120), st.integers(8, 26)),
        min_size=0,
        max_size=24,
    )
)
def test_prop_04_merge_overlapping_regions_covers_inputs(regs):
    in_regs = [Region(*r) for r in regs]
    merged = merge_overlapping_regions(in_regs)
    for r in in_regs:
        assert any(m.x <= r.x and m.y <= r.y and m.right >= r.right and m.bottom >= r.bottom for m in merged)


# ---------------------------------------------------------------------------
# 5. Commit fd3163e + INV-9: stabilize_boxes NEVER shrinks any edge of cur
# ---------------------------------------------------------------------------
@_FAST
@given(
    cx=st.integers(20, 400),
    cy=st.integers(20, 400),
    cw=st.integers(12, 200),
    ch=st.integers(10, 40),
    dx=st.integers(-12, 12),
    dy=st.integers(-6, 6),
    dw=st.integers(-8, 8),
    dh=st.integers(-4, 4),
)
def test_prop_05_stabilize_boxes_never_shrinks(cx, cy, cw, ch, dx, dy, dw, dh):
    px, py = max(0, cx + dx), max(0, cy + dy)
    pw, ph = max(6, cw + dw), max(6, ch + dh)
    w, h = max(cx + cw, px + pw) + 20, max(cy + ch, py + ph) + 20
    led = SessionLedger()
    fa = FrameAnalysis(1, w, h, (), (), 1, {})
    led.stabilize_boxes(fa, ((px, py, pw, ph),))
    out = led.stabilize_boxes(fa, ((cx, cy, cw, ch),))
    assert any(ox <= cx and oy <= cy and ox + ow >= cx + cw and oy + oh >= cy + ch for ox, oy, ow, oh in out)


# ---------------------------------------------------------------------------
# 6. INV-4 + Commit a2d404b: Allowlist exact match only; blocklist ALWAYS wins
# ---------------------------------------------------------------------------
@_FAST
@given(
    term=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=3, max_size=12),
    prefix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=8),
    suffix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_.", min_size=1, max_size=8),
)
def test_prop_06_allowlist_exact_and_blocklist_supremacy(term, prefix, suffix):
    superstr = f"{prefix}{term}{suffix}"
    lines = [OcrLine(Region(10, 40, 300, 16), superstr, 0.99), OcrLine(Region(10, 70, 300, 16), term, 0.99)]
    spans = [
        TextSpan(0, 0, len(superstr), "ettin2d", 0.95),
        TextSpan(1, 0, len(term), "blocklist", 1.0),
        TextSpan(1, 0, len(term), "ettin2d", 0.95),
    ]
    kept = _apply_allowlist(lines, spans, (term,))
    assert any(s.line_index == 0 and s.source == "ettin2d" for s in kept), "Superstring secret leaked via allowlist!"
    assert any(s.line_index == 1 and s.source == "blocklist" for s in kept), "Blocklist overridden by allowlist!"
    assert not any(s.line_index == 1 and s.source == "ettin2d" for s in kept), "Exact allowlist did not suppress non-blocklist!"


# ---------------------------------------------------------------------------
# 7. Commit 420e190 + INV-1 + INV-2: Gate hold=0 never holds & blackout never resurrects
# ---------------------------------------------------------------------------
@_FAST
@given(hold_ms=st.sampled_from([0, 40]))
def test_prop_07_gate_hold_horizon_and_no_blackout_resurrection(hold_ms):
    fail_next = False

    def scan(_frame):
        if fail_next:
            raise RuntimeError("injected OCR error")
        return Masks(())

    frame1 = np.full((16, 16, 3), 77, np.uint8)
    frame2 = np.full((16, 16, 3), 155, np.uint8)
    with Gate(scan, width=16, height=16, delay_ms=20, fps=60, hold_last_safe_ms=hold_ms) as g:
        g.submit(frame1)
        o0 = g.take()
        assert o0.status == "checked"

        # Test INV-1: hold_ms == 0 must NEVER hold stale frames; hold_ms > 0 reuses within horizon
        g.submit_hold()
        o1 = g.take()
        if hold_ms == 0:
            assert o1.status == "late" and o1.boxes == ((0, 0, 16, 16),)
        else:
            assert o1.status in ("checked", "held") and o1.reused

        # Test INV-2: after scan_error blackout on new frame, submit_hold MUST NOT resurrect pre-error frame
        fail_next = True
        g.submit(frame2)
        o_err = g.take()
        assert o_err.status == "scan_error" and o_err.boxes == ((0, 0, 16, 16),)
        g.submit_hold()
        o_after = g.take()
        assert o_after.status == "late" and o_after.boxes == ((0, 0, 16, 16),)


# ---------------------------------------------------------------------------
# 8. Commit 420e190 + INV-3: Publisher accepts ONLY checked/held & enforces clocks
# ---------------------------------------------------------------------------
@_FAST
@given(status=st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=12))
def test_prop_08_publisher_fail_closed_status_whitelist(status):
    pub = object.__new__(Publisher)
    pub._last = -1
    pub._previous = None
    pub._previous_frame = None
    pub._staging = np.zeros((16, 16, 4), np.uint8)
    covered = []
    wrote = []
    pub._cover = lambda: covered.append(True)
    pub._write = lambda **kw: wrote.append(kw)
    pub.black = lambda: covered.append(True)

    now = time.perf_counter_ns()
    out = Output(0, now - 10_000_000, now - 5_000_000, now - 1_000_000, status, (), b"\x00" * (16 * 16 * 3), 1_000_000, False)
    if status in ("checked", "held"):
        # Mock resize shape expectation by testing status branch on valid shape
        pub._previous = out.bgr  # repeat fast-path avoids 1440p reshape
        pub.send(out)
        assert len(wrote) == 1 and not covered
    else:
        pub.send(out)
        assert len(covered) == 1 and not wrote


# ---------------------------------------------------------------------------
# 9. Commit 420e190: Hover lock survives arbitrary uniform CSS :hover RGB tint
# ---------------------------------------------------------------------------
@_FAST
@given(tint=st.integers(-45, 45))
def test_prop_09_hover_lock_survives_uniform_tint_and_drops_on_blank(tint):
    crop = np.full((24, 240, 3), 80, np.uint8)
    cv2.putText(crop, "sk-proj-abc123def", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1)
    ink, cnt = _extract_ink_mask(crop)
    assert cnt >= 16
    tinted = np.clip(crop.astype(np.int16) + tint, 0, 255).astype(np.uint8)
    assert _box_still_present(tinted, crop, ink, cnt, noise_tol=12)
    blank = np.full_like(crop, 80)
    assert not _box_still_present(blank, crop, ink, cnt, noise_tol=12)


# ---------------------------------------------------------------------------
# 10. Commit 7157e10 + 2ef85f2: SessionLedger monotonic & retro skips Maccy shortcuts
# ---------------------------------------------------------------------------
@_FAST
@given(secret_suffix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=10, max_size=18))
def test_prop_10_session_ledger_monotonic_and_retro_shortcut_guard(secret_suffix):
    secret = f"sk-live-{secret_suffix}"
    led = SessionLedger(thr_lock=0.75, thr_soft=0.35, lookahead_window_frames=30)
    ln_full = OcrLine(Region(40, 100, 360, 18), f"KEY={secret}", 0.99)
    fa_future = FrameAnalysis(10, 1280, 720, (ln_full,), (TextSpan(0, 4, 4 + len(secret), "floor:secret_prefix", 1.0),), 1, {})
    led.record(fa_future)

    # Same secret appearing anywhere else later is monotonically masked by ledger
    ln_later = OcrLine(Region(600, 400, 360, 18), f"echo {secret}", 0.99)
    res_later = led.resolve(FrameAnalysis(11, 1280, 720, (ln_later,), (), 1, {}))
    assert any(s.source == "ledger" for s in res_later)

    # Earlier frame with Maccy shortcut glyph must NOT trigger retro_prefix
    ln_shortcut = OcrLine(Region(40, 100, 80, 18), "⌘1", 0.99)
    res_sc = led.resolve(FrameAnalysis(5, 1280, 720, (ln_shortcut,), (), 1, {}))
    assert not any(s.source == "retro_prefix" for s in res_sc)


# ---------------------------------------------------------------------------
# 11. Commit 7157e10 + INV-10: bridged_boxes never ghost-trails after secret disappears
# ---------------------------------------------------------------------------
@_FAST
@given(dirty=st.integers(0, 6))
def test_prop_11_bridged_boxes_zero_ghost_trail(dirty):
    led = SessionLedger(bridge_radius=2)
    box_ln = OcrLine(Region(50, 100, 200, 18), "sk-proj-abcdefghijklmnop", 0.99)
    fa1 = FrameAnalysis(1, 1280, 720, (box_ln,), (TextSpan(0, 0, len(box_ln.text), "floor:secret_prefix", 1.0),), 1, {})
    fa2 = FrameAnalysis(2, 1280, 720, (), (), dirty, {})
    fa3 = FrameAnalysis(3, 1280, 720, (), (), 1, {})
    led.record(fa1)
    led.record(fa2)
    led.record(fa3)
    # After secret permanently disappeared on frame 2..3, frame 2 has NO `after` confirmation -> zero ghost!
    assert led.bridged_boxes(fa2, ()) == ()


# ---------------------------------------------------------------------------
# 12. Commit 6963fe9: propagate_flagged_spans catches 0/O and 1/l OCR-folded duplicates
# ---------------------------------------------------------------------------
@_FAST
@given(body=st.text(alphabet="abcdefghkmnpqrstuvwxyz23456789", min_size=6, max_size=14))
def test_prop_12_propagate_catches_ocr_folded_duplicates_and_skips_plain_words(body):
    secret = f"0I{body}1O"
    ocr_noisy = secret.replace("0", "O").replace("1", "l")
    lines = [
        OcrLine(Region(20, 60, 240, 16), f"tok={secret}", 0.99),
        OcrLine(Region(600, 60, 240, 16), f"dup {ocr_noisy}", 0.99),
        OcrLine(Region(20, 100, 240, 16), "plainword", 0.99),
        OcrLine(Region(600, 100, 240, 16), "plainword", 0.99),
    ]
    base = [TextSpan(0, 4, 4 + len(secret), "ettin2d", 0.9), TextSpan(2, 0, 9, "ettin2d", 0.8)]
    out = propagate_flagged_spans(lines, base)
    assert any(s.line_index == 1 and s.source == "propagated" for s in out)
    assert not any(s.line_index == 3 and s.source == "propagated" for s in out)


# ---------------------------------------------------------------------------
# 13. Commit 897a86e + dd642c4: order_regions permutation, word-join spans, pane partition
# ---------------------------------------------------------------------------
@_FAST
@given(
    boxes=st.lists(
        st.tuples(st.integers(0, 2400), st.integers(0, 1380), st.integers(10, 140), st.integers(10, 26)),
        min_size=0,
        max_size=24,
    )
)
def test_prop_13_ordering_permutation_word_join_and_pane_partition(boxes):
    regs = [Region(*b) for b in boxes]
    perm = order_regions(regs, 2560, 1440)
    assert sorted(perm) == list(range(len(regs)))

    lines = [
        OcrLine(r, f"tok{i}", 0.95, tuple(CharSpan(r.x + j, r.x + j + 1) for j in range(len(f"tok{i}"))))
        for i, r in enumerate(regs)
    ]
    ordered = order_lines(lines, 2560, 1440)
    for ln in ordered:
        assert not ln.char_spans or len(ln.char_spans) == len(ln.text)
    panes = split_spatial_panes(ordered, 2560, 1440)
    flat = [i for g in panes for i in g]
    assert flat == list(range(len(ordered)))

    # merge_same_row_lines must never merge across a large vertical gap
    a = OcrLine(Region(10, 100, 40, 16), "foo", 0.99)
    b = OcrLine(Region(54, 160, 40, 16), "bar", 0.99)
    assert len(merge_same_row_lines([a, b])) == 2


# ---------------------------------------------------------------------------
# 14. Commit 547623e + INV-11: decode_ctc_with_spans & stitch_tiled_lines invariants
# ---------------------------------------------------------------------------
@_FAST
@given(
    seq=st.lists(st.integers(0, 26), min_size=1, max_size=64),
    rx=st.integers(0, 1000),
    rw=st.integers(1, 600),
    sw=st.integers(8, 320),
)
def test_prop_14_ctc_decode_and_stitch_span_invariants(seq, rx, rw, sw):
    bw = max(sw, 64)
    vocab = [""] + [chr(65 + i) for i in range(26)]
    rect = Region(rx, 50, rw, 20)
    txt, conf, spans = decode_ctc_with_spans(
        np.asarray(seq, np.int64), np.full((len(seq),), 0.95, np.float32), vocab, rect=rect, scaled_width=sw, bucket_width=bw
    )
    assert len(spans) == len(txt)
    assert 0.0 <= conf <= 1.0
    for i, sp in enumerate(spans):
        assert rect.x <= sp.x0 < sp.x1 <= rect.right
        if i > 0:
            assert sp.x0 >= spans[i - 1].x0

    if len(txt) >= 6:
        c1 = OcrLine(rect, txt, conf, spans)
        r2 = Region(rect.right - max(1, rect.w // 4), 50, rw, 20)
        sp2 = tuple(CharSpan(r2.x + i % max(1, rw - 1), min(r2.right, r2.x + i % max(1, rw - 1) + 1)) for i in range(len(txt)))
        stitched = stitch_tiled_lines(rect.include(r2), [c1, OcrLine(r2, txt, conf, sp2)])
        assert not stitched.char_spans or len(stitched.char_spans) == len(stitched.text)


# ---------------------------------------------------------------------------
# 15. Commit c38efa6 + INV-12: encoding & build_padded_windows full coverage + valid bboxes
# ---------------------------------------------------------------------------
@_FAST
@given(
    n_lines=st.integers(1, 16),
    words_per_line=st.integers(1, 8),
    bucket_max=st.sampled_from([16, 32, 64]),
)
def test_prop_15_encoding_windows_full_coverage_and_valid_bboxes(n_lines, words_per_line, bucket_max):
    tok = _mini_tokenizer()
    sids = resolve_special_ids(tok)
    lines = [
        OcrLine(Region(20, 40 + i * 24, 400, 16), " ".join(f"w{i}_{j}" for j in range(words_per_line)), 0.98)
        for i in range(n_lines)
    ]
    enc = encode_screen_lines(lines, 1280, 720, tok, sids)
    n = len(enc.input_ids)
    assert n > 0
    boxes = enc.bboxes
    assert (boxes[:, 0] >= 0).all() and (boxes[:, 2] <= 1000).all()
    assert (boxes[:, 1] >= 0).all() and (boxes[:, 3] <= 1000).all()
    assert (boxes[:, 0] <= boxes[:, 2]).all() and (boxes[:, 1] <= boxes[:, 3]).all()
    assert (boxes[:, 4] == boxes[:, 2] - boxes[:, 0]).all()
    assert (boxes[:, 5] == boxes[:, 3] - boxes[:, 1]).all()

    wins = build_padded_windows(enc, sids, buckets=(8, bucket_max), overlap=4)
    covered = set()
    for w in wins:
        covered.update(int(p) for p in w.source_positions if p >= 0)
    assert covered == set(range(n))

    # probs_to_spans produces valid in-bounds spans
    probs = np.full((n,), 0.9, np.float32)
    spans = probs_to_spans(lines, enc, probs, threshold=0.5)
    for sp in spans:
        assert 0 <= sp.line_index < n_lines
        assert 0 <= sp.start < sp.end <= len(lines[sp.line_index].text)


# ---------------------------------------------------------------------------
# 16. Commit 0c9d071 + fd3163e + 2ef85f2: UI artifact filter & floor safety
# ---------------------------------------------------------------------------
@_FAST
@given(
    p1=st.sampled_from(["Screen", "Frame", "Session", "Token", "Window"]),
    p2=st.sampled_from(["Redactor", "Pipeline", "Detector", "Buffer", "Layout"]),
    p3=st.sampled_from(["Config", "Manager", "Handler", "Builder", "State"]),
    secret_tail=st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=18, max_size=28),
)
def test_prop_16_ui_filter_and_floor_safety(p1, p2, p3, secret_tail):
    ident = f"{p1}{p2}{p3}"
    assert _is_non_pii_ui_artifact(ident, f"class {ident}:")
    # In secret context, PascalCase must NOT be filtered as UI artifact!
    assert not _is_non_pii_ui_artifact(ident, f"password={ident}")
    # Real secret prefix is ALWAYS caught by deterministic floor and NEVER filtered
    key = f"sk-proj-{secret_tail}"
    assert not _is_non_pii_ui_artifact(key, f"API_KEY={key}")
    hits = scan_line_floor(0, f"API_KEY={key}")
    assert any(h.source == "floor:secret_prefix" for h in hits)


# ---------------------------------------------------------------------------
# 17. Commit a735f08 + 7822aaf: Aligner, IdentityPool split disjointness, noise/augment bounds
# ---------------------------------------------------------------------------
@_FAST
@given(seed=st.integers(0, 10_000))
def test_prop_17_datagen_disjoint_align_noise_augment_invariants(seed):
    tr, va, te = IdentityPool("train", seed), IdentityPool("val", seed), IdentityPool("test", seed)
    assert set(tr.firsts).isdisjoint(va.firsts) and set(tr.firsts).isdisjoint(te.firsts) and set(va.firsts).isdisjoint(te.firsts)
    assert set(tr.domains).isdisjoint(va.domains) and set(tr.domains).isdisjoint(te.domains)

    p = tr.person()
    ln = OcrLine(Region(40, 100, 480, 18), f"Contact: {p.email} | {p.street}", 0.98)
    sp_out, _ig_out, st_map = align_injected_to_ocr_lines([ln], [{"text": p.email, "category": "email"}])
    assert st_map["injected_matched"] == 1
    for sp in sp_out[0]:
        assert 0 <= sp["start"] < sp["end"] <= len(ln.text)

    rng = random.Random(seed)
    nt, nsp = perturb_line_and_spans(ln.text, [(sp_out[0][0]["start"], sp_out[0][0]["end"], "email")], rng, char_sub_prob=0.2, space_drop_prob=0.3, truncate_prob=0.3)
    for s0, s1, _ in nsp:
        assert 0 <= s0 < s1 <= len(nt)

    rec = {"width": 1280, "height": 720, "lines": [{"text": ln.text, "bbox": list(ln.region.xywh()), "spans": sp_out[0]}]}
    aug = augment_ocr_record(rec, tr, rng, cue_drop_prob=0.5, typing_prob=0.5, scroll_prob=0.5)
    for item in aug["lines"]:
        x, y, w, h = item["bbox"]
        assert 0 <= x < x + w <= 1280 and 0 <= y < y + h <= 720
        for sp in item["spans"]:
            assert 0 <= sp["start"] < sp["end"] <= len(item["text"])


# ---------------------------------------------------------------------------
# 18. INV-16: frames_within_tol matches cv2.norm(NORM_INF) <= tol identically
# ---------------------------------------------------------------------------
@_FAST
@given(
    tol=st.integers(0, 40),
    delta=st.integers(0, 60),
    row=st.integers(0, 63),
    col=st.integers(0, 63),
    seed=st.integers(0, 5000),
)
def test_prop_18_frames_within_tol_matches_cv2_norm(tol, delta, row, col, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(60, 180, size=(64, 64, 3), dtype=np.uint8)
    b = a.copy()
    b[row, col, 0] = np.uint8(int(b[row, col, 0]) + delta)
    expected = cv2.norm(a, b, cv2.NORM_INF) <= tol
    assert frames_within_tol(a, b, tol) is expected


# ---------------------------------------------------------------------------
# 19. Commit c38efa6 + fd3163e: Recognizer _crop_sig survives HDMI jitter & invalidates on edit
# ---------------------------------------------------------------------------
@_FAST
@given(
    jitter=st.integers(-8, 8),
    edit_delta=st.integers(9, 120),
    ex=st.integers(0, 179),
    ey=st.integers(0, 23),
)
def test_prop_19_rec_sig_cache_hdmi_noise_and_edit_invalidation(jitter, edit_delta, ex, ey):
    rec = object.__new__(Recognizer)
    rec.noise_tol = 8
    rec.reset()
    base = np.full((24, 180, 3), 64, np.uint8)
    rd = _CachedReading("TOKEN=abc123", 0.99, ())
    sig = rec._crop_sig(base)
    rec._put_sig_cache(sig, base, rd)

    # Bounded HDMI noise (<= noise_tol) on same quantization cell hits cache cleanly
    noisy = np.clip(base.astype(np.int16) + jitter, 0, 255).astype(np.uint8)
    assert rec._lookup_sig_cache(rec._crop_sig(noisy), noisy) == rd

    # Safety invariant: ANY single-pixel edit > noise_tol MUST invalidate even on hash-bucket collision!
    edited = base.copy()
    edited[ey, ex, 0] = np.uint8(int(edited[ey, ex, 0]) + edit_delta)
    assert rec._lookup_sig_cache(sig, edited) is None
    assert rec._lookup_sig_cache(rec._crop_sig(edited), edited) is None


# ---------------------------------------------------------------------------
# 20. Commit a2d404b + INV-15: clamp_mask_sentinels clamps both initializers & Constants
# ---------------------------------------------------------------------------
@_FAST
@given(val=st.floats(allow_nan=False, allow_infinity=False, width=32))
def test_prop_20_clamp_mask_sentinels_initializers_and_constants(val):
    pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    from train.export_onnx import clamp_mask_sentinels

    init = numpy_helper.from_array(np.array([val], dtype=np.float32), name="mask_init")
    const_node = helper.make_node("Constant", inputs=[], outputs=["mask_c"], value_float=float(val))
    graph = helper.make_graph([const_node], "g", [], [helper.make_tensor_value_info("mask_c", TensorProto.FLOAT, [1])], initializer=[init])
    model = helper.make_model(graph)

    clamp_mask_sentinels(model, limit=10000.0)
    a_init = numpy_helper.to_array(model.graph.initializer[0])
    a_const = numpy_helper.to_array(model.graph.node[0].attribute[0].t)
    assert np.isfinite(a_init.astype(np.float16)).all() and abs(float(a_init[0])) <= 10000.0
    assert np.isfinite(a_const.astype(np.float16)).all() and abs(float(a_const[0])) <= 10000.0


# ---------------------------------------------------------------------------
# 21. spans_to_masks always outputs strictly in-bounds merged boxes
# ---------------------------------------------------------------------------
@_FAST
@given(
    w=st.integers(64, 2560),
    h=st.integers(64, 1440),
    x=st.integers(0, 2000),
    y=st.integers(0, 1200),
)
def test_prop_21_span_to_box_and_spans_to_masks_in_bounds(w, h, x, y):
    ln = OcrLine(Region(min(x, w - 10), min(y, h - 10), 40, 16), "sk-proj-test12345678", 0.99)
    b = span_to_box(ln, 0, len(ln.text), w, h)
    assert 0 <= b[0] < b[0] + b[2] <= w and 0 <= b[1] < b[1] + b[3] <= h
    m = spans_to_masks([ln], [TextSpan(0, 0, len(ln.text), "floor:secret_prefix", 1.0)], w, h)
    assert len(m.boxes) == 1
    mx, my, mw, mh = m.boxes[0]
    assert 0 <= mx < mx + mw <= w and 0 <= my < my + mh <= h


# ---------------------------------------------------------------------------
# 22. Security audit #1, #2, #3: Direct nvidia-smi SYSTEM task, PS 5.1 CSPRNG, OBS script & protocol parity
# ---------------------------------------------------------------------------
def test_prop_22_windows_scripts_security_and_obs_protocol_parity():
    from pathlib import Path

    from stream_shield.publish import MAGIC

    root = Path(__file__).resolve().parents[1]
    inst = (root / "scripts/windows/install-gpu-boost.ps1").read_text(encoding="utf-8")
    assert "nvidia-smi.exe" in inst
    assert "powershell.exe" not in inst.lower()
    assert "Set-Content -Path $onScript" not in inst

    runner = (root / "scripts/windows/run-stream-shield.ps1").read_text(encoding="utf-8")
    assert "RandomNumberGenerator]::Fill" not in runner
    assert "RandomNumberGenerator]::Create()" in runner

    assert (root / "obs/build-obs-dll.ps1").is_file()
    assert (root / "obs/LICENSE").is_file()
    setup_ps1 = (root / "scripts/windows/setup.ps1").read_text(encoding="utf-8")
    assert "Get-FileHash" in setup_ps1 and "stream-shield-obs-win64.zip" in setup_ps1
    hdr = (root / "obs/channel.hpp").read_text(encoding="utf-8")
    assert MAGIC.decode("ascii") in hdr
    assert "stream-shield-" in hdr


# ---------------------------------------------------------------------------
# 23. Security audit #4: FP filter never drops passwords with @, AM/PM, or "to delete" context
# ---------------------------------------------------------------------------
@_FAST
@given(
    word=st.sampled_from(["Blue", "Summer", "Silk", "Orbit", "Quartz"]),
    hh=st.integers(1, 12),
    mm=st.integers(10, 59),
    ampm=st.sampled_from(["am", "pm", "AM", "PM"]),
)
def test_prop_23_ui_filter_preserves_at_time_and_delete_context_secrets(word, hh, mm, ampm):
    pwd_time = f"{word}{hh}{mm}{ampm}"
    assert not _is_non_pii_ui_artifact(pwd_time, f"ADMIN_PASSWORD={pwd_time}")
    assert not _is_non_pii_ui_artifact(pwd_time, pwd_time)
    assert not _is_non_pii_ui_artifact("Silk741lTAx@2", "Silk741lTAx@2")
    assert not _is_non_pii_ui_artifact("tok_abc12345", "Use token tok_abc12345 to delete records")
    # Real UI artifacts remain filtered
    assert _is_non_pii_ui_artifact("3:57 PM", "Worked for 2m • 3:57 PM")
    assert _is_non_pii_ui_artifact("Press to delete", "Press ⌥⌫ to delete.")
    assert _is_non_pii_ui_artifact("dev@host ~/repo$", "dev@host ~/repo$")


# ---------------------------------------------------------------------------
# 24. Security audit #5: Floor catches DB_PASSWORD=, JSON "password":, and $-prefixed passwords
# ---------------------------------------------------------------------------
@_FAST
@given(
    prefix=st.sampled_from(["DB_", "ADMIN_", "POSTGRES_", ""]),
    val=st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$_", min_size=6, max_size=14),
)
def test_prop_24_floor_catches_prefixed_json_and_dollar_passwords(prefix, val):
    # Avoid accidental $ALL_CAPS_ENV placeholder
    secret = f"${val}9x"
    for line in (
        f"{prefix}PASSWORD={secret}",
        f'"{prefix.lower()}password": "{secret}"',
        "ADMIN_PASSWORD=Summer1130am",
    ):
        hits = scan_line_floor(0, line)
        assert any(h.source == "floor:password" for h in hits), f"Missed: {line}"
    # Pure $ENV_VAR references stay clean
    assert not scan_line_floor(0, "DB_PASSWORD=$PROD_DB_PASS")
    assert not scan_line_floor(0, "DB_PASSWORD=${PROD_DB_PASS}")


# ---------------------------------------------------------------------------
# 25. Security audit #6 + growth: Ledger rebuild swaps cache dict (race-safe) & bounds size
# ---------------------------------------------------------------------------
def test_prop_25_ledger_rebuild_race_safe_and_bounded():
    led = SessionLedger(thr_lock=0.75, max_confirmed=16)
    ln_init = OcrLine(Region(20, 40, 300, 16), "KEY=sk-live-initial000001", 0.99)
    led.record(FrameAnalysis(1, 1280, 720, (ln_init,), (TextSpan(0, 4, len(ln_init.text), "floor:secret_prefix", 1.0),), 1, {}))

    # Populate cache before adding secret2, grabbing the old dict reference (simulating concurrent reader)
    ln_probe = OcrLine(Region(20, 80, 300, 16), "echo sk-live-second999999", 0.99)
    assert not led.resolve(FrameAnalysis(2, 1280, 720, (ln_probe,), (), 1, {}))
    stale_cache_ref = led._ac_line_cache

    # Add secret2 -> triggers rebuild (allocating fresh dict)
    ln_sec2 = OcrLine(Region(20, 120, 300, 16), "KEY=sk-live-second999999", 0.99)
    led.record(FrameAnalysis(3, 1280, 720, (ln_sec2,), (TextSpan(0, 4, len(ln_sec2.text), "floor:secret_prefix", 1.0),), 1, {}))
    res = led.resolve(FrameAnalysis(4, 1280, 720, (ln_probe,), (), 1, {}))
    assert any(s.source == "ledger" for s in res)

    # Stale thread writes old "no match" back into its old dict ref -> MUST NOT poison new cache!
    stale_cache_ref[ln_probe.text] = ()
    assert stale_cache_ref is not led._ac_line_cache
    res_after = led.resolve(FrameAnalysis(5, 1280, 720, (ln_probe,), (), 1, {}))
    assert any(s.source == "ledger" for s in res_after)

    # Prefix pruning + max_confirmed cap
    for i in range(30):
        ln_i = OcrLine(Region(20, 40, 300, 16), f"KEY=sk-live-captest{i:06d}xyz", 0.99)
        led.record(FrameAnalysis(10 + i, 1280, 720, (ln_i,), (TextSpan(0, 4, len(ln_i.text), "floor:secret_prefix", 1.0),), 1, {}))
    assert led.confirmed_count <= 16


# ---------------------------------------------------------------------------
# 26. Security audit #7: pos_cache never drops newly typed trailing character (+6..16 px width)
# ---------------------------------------------------------------------------
@_FAST
@given(extra_w=st.integers(6, 16))
def test_prop_26_rec_pos_cache_invalidates_on_typed_char_growth(extra_w):
    rec = object.__new__(Recognizer)
    rec.noise_tol = 8
    rec.reset()
    img = np.full((64, 320, 3), 24, np.uint8)
    cv2.putText(img, "4242 4242 4242 4242", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1)
    r_old = Region(20, 22, 160, 22)
    old_crop = img[r_old.y : r_old.bottom, r_old.x : r_old.right].copy()
    rd = _CachedReading("4242 4242 4242 424", 0.99, ())
    rec._put_pos_cache(r_old.xywh(), old_crop, rd)

    # Box grows by extra_w px to include newly typed final digit -> MUST MISS cache!
    r_new = Region(20, 22, 160 + extra_w, 22)
    new_crop = img[r_new.y : r_new.bottom, r_new.x : r_new.right]
    assert rec._lookup_pos_cache(img, r_new, new_crop, 320, 64) is None

    # Static 2px box jitter STILL hits cache cleanly
    r_jit = Region(21, 22, 161, 22)
    jit_crop = img[r_jit.y : r_jit.bottom, r_jit.x : r_jit.right]
    hit = rec._lookup_pos_cache(img, r_jit, jit_crop, 320, 64)
    assert hit is not None and hit[1] == rd


# ---------------------------------------------------------------------------
# 27. Security audit #8: Missing explicit settings/lists and bad classifier SHA-256 fail closed
# ---------------------------------------------------------------------------
def test_prop_27_fail_closed_config_lists_and_classifier_hash(tmp_path):
    from stream_shield.classifier import Ettin2DClassifier
    from stream_shield.config import load_settings
    from stream_shield.floor import load_blocklist

    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "missing_settings.json")
    with pytest.raises(FileNotFoundError):
        load_blocklist(tmp_path / "missing_blocklist.txt", required=True)

    bad_dir = tmp_path / "bad_cls"
    bad_dir.mkdir()
    (bad_dir / "ettin_2d.onnx").write_bytes(b"corrupted-onnx-bytes")
    (bad_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (bad_dir / "SHA256SUMS").write_text("0" * 64 + "  ettin_2d.onnx\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        Ettin2DClassifier(bad_dir, device="cpu")


# ---------------------------------------------------------------------------
# 28. Real dev artifact exemptions (loopback IP, K8s pods, git SHAs) preserve all secrets
# ---------------------------------------------------------------------------
@_FAST
@given(
    oct2=st.integers(0, 255),
    oct3=st.integers(0, 255),
    oct4=st.integers(0, 255),
    hex8=st.text(alphabet="0123456789abcdef", min_size=8, max_size=10),
    pod5=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=5, max_size=5),
)
def test_prop_28_classifier_dev_artifacts_and_secret_preservation(oct2, oct3, oct4, hex8, pod5):
    from stream_shield.classifier import _is_non_pii_ui_artifact

    # Loopback 127.x and 0.0.0.0 are non-PII; private LAN & public IPs are NOT exempted
    assert _is_non_pii_ui_artifact(f"127.{oct2}.{oct3}.{oct4}", f"bind='127.{oct2}.{oct3}.{oct4}'")
    assert _is_non_pii_ui_artifact("0.0.0.0", "host: '0.0.0.0'")
    assert not _is_non_pii_ui_artifact("192.168.1.42", "ping 192.168.1.42")
    assert not _is_non_pii_ui_artifact("203.0.113.84", "Egress IP: 203.0.113.84")

    # K8s pod names exempted on normal lines, NEVER on secret lines
    pod = f"api-gateway-{hex8}-{pod5}"
    assert _is_non_pii_ui_artifact(pod, f"default  {pod}  1/1  Running")
    assert not _is_non_pii_ui_artifact(pod, f"API_KEY={pod}")

    # 40-hex commit SHA exempted ONLY with explicit git/commit/sha context and no secret keyword
    if not (set(hex8) <= {"0"}):
        sha40 = (hex8 * 5)[:40]
        assert _is_non_pii_ui_artifact(sha40, f"const COMMIT_SHA = '{sha40}';")
        assert not _is_non_pii_ui_artifact(sha40, f"WEBHOOK_SECRET={sha40}")
        assert not _is_non_pii_ui_artifact(sha40, sha40)


# ---------------------------------------------------------------------------
# 29. Ledger versioned pre-resolve cache is 100% equivalent to fresh resolve()
# ---------------------------------------------------------------------------
def test_prop_29_ledger_version_pre_resolve_exact_equivalence():
    from stream_shield.ledger import resolve_analysis_to_boxes
    from stream_shield.pipeline import spans_to_masks

    led = SessionLedger()
    ln1 = OcrLine(Region(40, 100, 320, 20), "echo sk-live-alpha1234567890", 0.99)
    sp1 = TextSpan(0, 5, len(ln1.text), "floor:secret_prefix", 1.0)
    fa1 = FrameAnalysis(1, 1280, 720, (ln1,), (sp1,), 1, {})
    led.record(fa1)
    ver1 = led.version
    pre_spans = led.resolve(fa1)
    pre_masks = spans_to_masks(fa1.ordered, pre_spans, 1280, 720)
    fa1_cached = FrameAnalysis(1, 1280, 720, (ln1,), (sp1,), 1, {}, (), (), 0, ver1, tuple(pre_spans), pre_masks)

    # Same version -> reuses cached pre_masks identically
    m_cached, s_cached = resolve_analysis_to_boxes(led, fa1_cached, spans_to_masks)
    m_fresh, s_fresh = resolve_analysis_to_boxes(led, fa1, spans_to_masks)
    assert m_cached == m_fresh and s_cached == s_fresh

    # Newer record bumps ledger.version -> invalidates cache so retroactive/ledger updates apply!
    ln2 = OcrLine(Region(40, 140, 320, 20), "echo beta@example.invalid", 0.99)
    led.record(FrameAnalysis(2, 1280, 720, (ln2,), (TextSpan(0, 5, len(ln2.text), "floor:email", 1.0),), 1, {}))
    assert led.version > ver1
    fa_stale = FrameAnalysis(1, 1280, 720, (ln2,), (), 1, {}, (), (), 0, ver1, (), Masks(()))
    m_re, s_re = resolve_analysis_to_boxes(led, fa_stale, spans_to_masks)
    assert any(s.source == "ledger" for s in s_re) and len(m_re.boxes) == 1

