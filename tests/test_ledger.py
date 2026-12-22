from time import sleep

import numpy as np

from stream_shield.gate import Gate
from stream_shield.ledger import FrameAnalysis, SessionLedger, resolve_analysis_to_boxes
from stream_shield.pipeline import spans_to_masks
from stream_shield.types import OcrLine, Region, TextSpan


def test_ledger_retroactively_masks_typing_prefixes_and_duplicates_in_gate():
    """Verify full retroactive lookahead inside Gate:
    - Frame 0: user types 's|' (cursor glyph at end, not yet flagged by classifier)
    - Frame 1: user types 'API_KEY=sk-p|' (inline delimiter + cursor, not yet flagged)
    - Frame 2: full secret 'API_KEY=sk-proj-secret123456' appears and is flagged!
    - Frame 3: same secret appears alone in a different pane with OCR 0/O confusion and NO classifier hit!
    ALL 4 frames must exit Gate with the secret/prefix 100% masked!
    """
    ledger = SessionLedger(thr_lock=0.45, thr_soft=0.25)
    raw_frames = [bytes([i + 10] * (100 * 400 * 3)) for i in range(4)]

    def analyze(arr: np.ndarray) -> FrameAnalysis:
        idx = int(arr[0, 0, 0]) - 10
        if idx == 0:
            lines = (OcrLine(Region(20, 20, 120, 22), "API_KEY=s|", 0.99),)
            spans = ()
        elif idx == 1:
            lines = (OcrLine(Region(20, 20, 150, 22), "API_KEY=sk-p|", 0.99),)
            spans = ()
        elif idx == 2:
            lines = (OcrLine(Region(20, 20, 320, 22), "API_KEY=sk-proj-secret123456", 0.99),)
            spans = (TextSpan(0, 8, 28, "floor:secret_prefix", 1.0),)
        else:
            lines = (OcrLine(Region(20, 65, 240, 22), "sk-pr0j-secret123456", 0.99),)
            spans = ()
        a = FrameAnalysis(idx + 1, 400, 100, lines, spans, dirty_tiles=1, stats={})
        ledger.record(a)
        return a

    def resolve(analysis: FrameAnalysis):
        masks, _ = resolve_analysis_to_boxes(ledger, analysis, spans_to_masks)
        return masks

    with Gate(analyze, width=400, height=100, delay_ms=250, fps=30, resolve=resolve) as gate:
        for f in raw_frames:
            gate.submit(f)
            sleep(0.015)
        gate.end()
        outputs = list(gate)

    assert len(outputs) == 4
    assert all(o.status == "checked" for o in outputs)
    for i, o in enumerate(outputs):
        assert len(o.boxes) >= 1, f"Frame {i} leaked unmasked!"


def test_ledger_retroactively_masks_multi_word_address_typing():
    ledger = SessionLedger(thr_lock=0.45, thr_soft=0.25)
    a1 = FrameAnalysis(
        1, 1000, 200,
        (OcrLine(Region(40, 80, 210, 22), "Address: 742 Everg|", 0.99),),
        (),
        dirty_tiles=1,
        stats={},
    )
    a2 = FrameAnalysis(
        2, 1000, 200,
        (OcrLine(Region(40, 80, 310, 22), "Address: 742 Evergreen Way", 0.99),),
        (TextSpan(0, 9, 26, "ettin2d", 0.92),),
        dirty_tiles=1,
        stats={},
    )
    ledger.record(a1)
    ledger.record(a2)
    r1 = ledger.resolve(a1)
    assert len(r1) == 1
    assert r1[0].source == "retro_prefix"
    assert a1.ordered[0].text[r1[0].start : r1[0].end] == "742 Everg|"


def test_ledger_rejects_single_frame_weak_flicker_while_keeping_consistent_hits():
    ledger = SessionLedger(thr_lock=0.45, thr_soft=0.25)

    a1 = FrameAnalysis(
        1, 2560, 1440,
        (OcrLine(Region(40, 100, 200, 20), "build-483092", 0.99),),
        (TextSpan(0, 0, 12, "ettin2d", 0.34),),
        dirty_tiles=1,
        stats={},
    )
    # Frame 2 & 3: consistent hit (0.48) on real street address -> seen twice -> confirmed & locked!
    a2 = FrameAnalysis(
        2, 2560, 1440,
        (OcrLine(Region(40, 200, 240, 20), "131 Continental Dr", 0.99),),
        (TextSpan(0, 0, 18, "ettin2d", 0.48),),
        dirty_tiles=1,
        stats={},
    )
    a3 = FrameAnalysis(
        3, 2560, 1440,
        (OcrLine(Region(40, 200, 240, 20), "131 Continental Dr", 0.99),),
        (TextSpan(0, 0, 18, "ettin2d", 0.48),),
        dirty_tiles=1,
        stats={},
    )
    a4 = FrameAnalysis(
        4, 2560, 1440,
        (OcrLine(Region(900, 500, 240, 20), "131 Continental Dr", 0.99),),
        (),
        dirty_tiles=1,
        stats={},
    )

    for a in (a1, a2, a3, a4):
        ledger.record(a)

    assert ledger.resolve(a1) == []  # 1-frame weak noise suppressed -> ZERO flicker!
    assert len(ledger.resolve(a2)) == 1
    assert len(ledger.resolve(a3)) == 1
    r4 = ledger.resolve(a4)
    assert len(r4) == 1 and r4[0].source == "ledger"


def test_ledger_bidirectional_bridging_kills_1frame_ocr_miss_with_zero_ghost_trail():
    """Frame 1 has secret, Frame 2 has 1-frame OCR dropout, Frame 3 has secret, Frame 4 window closes.
    Frame 2 MUST be bridged (0 flicker); Frame 4 MUST be clean (0 ghost box)!
    """
    ledger = SessionLedger(thr_lock=0.45, thr_soft=0.25, bridge_radius=3)
    secret_line = (OcrLine(Region(100, 200, 260, 24), "sk-proj-secret123456", 0.99),)
    secret_span = (TextSpan(0, 0, 20, "floor:secret_prefix", 1.0),)

    a1 = FrameAnalysis(1, 2560, 1440, secret_line, secret_span, dirty_tiles=1, stats={})
    a2 = FrameAnalysis(2, 2560, 1440, (), (), dirty_tiles=1, stats={})  # 1-frame OCR dropout!
    a3 = FrameAnalysis(3, 2560, 1440, secret_line, secret_span, dirty_tiles=1, stats={})
    a4 = FrameAnalysis(4, 2560, 1440, (), (), dirty_tiles=1, stats={})  # window closed!
    a5 = FrameAnalysis(5, 2560, 1440, (), (), dirty_tiles=1, stats={})

    for a in (a1, a2, a3, a4, a5):
        ledger.record(a)

    m1, _ = resolve_analysis_to_boxes(ledger, a1, spans_to_masks)
    m2, _ = resolve_analysis_to_boxes(ledger, a2, spans_to_masks)
    m3, _ = resolve_analysis_to_boxes(ledger, a3, spans_to_masks)
    m4, _ = resolve_analysis_to_boxes(ledger, a4, spans_to_masks)
    assert len(m1.boxes) == 1
    assert len(m2.boxes) == 1  # bridged seamlessly across 1-frame OCR miss!
    assert len(m3.boxes) == 1
    assert len(m4.boxes) == 0  # zero ghost box once window closes!


def test_ledger_confirms_scrolling_medium_score_secret_and_stabilizes_static_jitter():
    ledger = SessionLedger(thr_lock=0.75, thr_soft=0.35)
    # Phone number scrolls 40px upward between frames with score 0.55 (medium): must confirm!
    s1 = FrameAnalysis(
        1, 2560, 1440,
        (OcrLine(Region(100, 400, 220, 24), "415-555-0194", 0.99),),
        (TextSpan(0, 0, 12, "ettin2d", 0.55),),
        dirty_tiles=16,
        stats={},
    )
    s2 = FrameAnalysis(
        2, 2560, 1440,
        (OcrLine(Region(100, 360, 220, 24), "415-555-0194", 0.99),),
        (TextSpan(0, 0, 12, "ettin2d", 0.58),),
        dirty_tiles=16,
        stats={},
    )
    ledger.record(s1)
    ledger.record(s2)
    assert len(ledger.resolve(s1)) == 1
    assert len(ledger.resolve(s2)) == 1

    # Static box jitter (±2px) must stabilize to pixel-identical boxes!
    j1 = FrameAnalysis(
        3, 2560, 1440,
        (OcrLine(Region(100, 360, 220, 24), "415-555-0194", 0.99),),
        (TextSpan(0, 0, 12, "ettin2d", 0.90),),
        dirty_tiles=1,
        stats={},
    )
    j2 = FrameAnalysis(
        4, 2560, 1440,
        (OcrLine(Region(101, 360, 218, 24), "415-555-0194", 0.99),),
        (TextSpan(0, 0, 12, "ettin2d", 0.90),),
        dirty_tiles=1,
        stats={},
    )
    ledger.record(j1)
    ledger.record(j2)
    m1, _ = resolve_analysis_to_boxes(ledger, j1, spans_to_masks)
    m2, _ = resolve_analysis_to_boxes(ledger, j2, spans_to_masks)
    assert m1.boxes == m2.boxes

    # 6-word street+city+state+ZIP address MUST also lock into SessionLedger (caught in HIL Run #2!)
    addr = "890 Oakridge Blvd, Austin, TX 78701"
    a_full = FrameAnalysis(
        5, 2560, 1440,
        (OcrLine(Region(100, 500, 420, 24), addr, 0.99),),
        (TextSpan(0, 0, len(addr), "ettin2d", 0.92),),
        dirty_tiles=1,
        stats={},
    )
    a_later = FrameAnalysis(
        6, 2560, 1440,
        (OcrLine(Region(100, 200, 420, 24), addr, 0.99),),
        (),
        dirty_tiles=16,
        stats={},
    )
    ledger.record(a_full)
    ledger.record(a_later)
    r_later = ledger.resolve(a_later)
    assert len(r_later) == 1 and r_later[0].source == "ledger"


def test_ledger_never_tags_maccy_shortcut_glyphs_as_retro_prefix_and_keeps_static_tail():
    ledger = SessionLedger(thr_lock=0.55, thr_soft=0.30)
    # Earlier frame has Maccy right-edge shortcut glyph '⌘1' at same Y/X area as a later secret.
    f1 = FrameAnalysis(
        1, 2560, 1440,
        (OcrLine(Region(1800, 300, 36, 20), "⌘1", 0.98),),
        (),
        dirty_tiles=1,
        stats={},
    )
    f2 = FrameAnalysis(
        2, 2560, 1440,
        (OcrLine(Region(1795, 300, 280, 20), "sk-proj-secret123456", 0.99),),
        (TextSpan(0, 0, 20, "floor:secret_prefix", 1.0),),
        dirty_tiles=1,
        stats={},
    )
    ledger.record(f1)
    ledger.record(f2)
    assert ledger.resolve(f1) == []

    # Static tail with medium-confidence (0.42) secret MUST confirm immediately when screen stops!
    f3 = FrameAnalysis(
        3, 2560, 1440,
        (OcrLine(Region(100, 400, 260, 20), "742 Evergreen Terrace", 0.99),),
        (TextSpan(0, 0, 21, "ettin2d", 0.42),),
        dirty_tiles=16,
        stats={},
    )
    ledger.record(f3)
    assert len(ledger.resolve(f3)) == 1

