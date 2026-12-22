from stream_shield.classifier import _is_non_pii_ui_artifact
from stream_shield.pipeline import propagate_flagged_spans, spans_to_masks
from stream_shield.types import OcrLine, Region, TextSpan


def test_spans_to_masks_clamps_vertically_against_clean_neighbors():
    # Three tightly-packed terminal lines where det slightly overlapped the neighbor below:
    # Clean line above (y=100..120), secret line (y=121..146 overlaps below!), clean line below (y=142..162).
    lines = [
        OcrLine(Region(40, 100, 400, 20), "PORT=8080", 0.99),
        OcrLine(Region(40, 121, 400, 25), "API_KEY=sk-proj-secret123456", 0.99),
        OcrLine(Region(40, 142, 400, 20), "LOG_LEVEL=info", 0.99),
    ]
    masks = spans_to_masks(lines, [TextSpan(1, 0, 28, "ettin2d", 0.95)], 2560, 1440)
    assert len(masks.boxes) == 1
    _x, y, _w, h = masks.boxes[0]
    # Must NEVER touch line above (bottom=120) or line below (top=142)!
    assert y >= 120, f"Mask bled into line above: y={y} < 120"
    assert y + h <= 142, f"Mask bled into line below: bottom={y + h} > 142"


def test_non_pii_ui_artifact_filters_code_types_clocks_and_clipped_noise():
    assert _is_non_pii_ui_artifact("string;", "title: string;", 0.99)
    assert _is_non_pii_ui_artifact("number;", "frameRate: number;", 0.99)
    assert _is_non_pii_ui_artifact("20, 2026 9:46 AM", "First copy time: Dec 20, 2026 9:46 AM", 0.95)
    assert _is_non_pii_ui_artifact("uMom", "uMom", 0.72)
    assert _is_non_pii_ui_artifact("0O00 00OO 0000 0O00", "0O00 00OO 0000 0O00", 0.95)
    assert _is_non_pii_ui_artifact("N 97", "N 97", 0.92)
    assert _is_non_pii_ui_artifact("github.com/yungalgo", "Repo: https://github.com/yungalgo/stream-shield", 0.99)
    assert _is_non_pii_ui_artifact("S=4", "MAX_WORKERS=4", 0.99)
    assert _is_non_pii_ui_artifact("@AirDrop", "@AirDrop", 0.95)
    assert _is_non_pii_ui_artifact("Applcatic", "Applcatic", 0.78)
    assert _is_non_pii_ui_artifact("20, 20281117 AM", "20, 20281117 AM", 0.95)
    assert _is_non_pii_ui_artifact("202811:21.AM", "20, 202811:21.AM", 0.95)
    assert _is_non_pii_ui_artifact("81%63%0%26%il", "81%63%0%26%il", 0.92)
    assert _is_non_pii_ui_artifact("Maccy Q", "Maccy Q type to search...", 0.95)
    assert _is_non_pii_ui_artifact("Decmber 20, 2026", "Decmber 20, 2026 11:55AM", 0.90)
    assert _is_non_pii_ui_artifact("alexdev@machine ~/Desktc", "alexdev@machine ~/Desktc", 0.90)
    # Must NEVER filter a real secret typed into Maccy's search bar or after a shell prompt!
    assert not _is_non_pii_ui_artifact("4021 Ridgecrest", "Maccy Q 4021 Ridgecrest", 0.95)
    assert not _is_non_pii_ui_artifact("ops@198.51.100.130", "alexdev@machine ~/repos $ ssh ops@198.51.100.130", 0.98)
    # Must NEVER filter real secrets, PINs, or addresses!
    assert not _is_non_pii_ui_artifact("348350", "348350", 0.96)
    assert not _is_non_pii_ui_artifact("1234", "PIN=1234", 0.99)
    assert not _is_non_pii_ui_artifact("Suite 530", "Suite 530", 0.98)
    assert not _is_non_pii_ui_artifact("Silk@4988v70eF@4", "Password: Silk@4988v70eF@4", 0.99)


def test_classifier_pane_cache_keeps_line_index_alignment_when_1char_blobs_disappear():
    from collections import OrderedDict

    from stream_shield.classifier import Ettin2DClassifier

    clf = Ettin2DClassifier.__new__(Ettin2DClassifier)
    clf.threshold = 0.55
    clf.threshold_keep = 0.47
    clf._pane_cache = OrderedDict()
    clf._active_line_keys = set()
    clf.last_panes_run = 0
    clf.last_panes_cached = 0

    calls = [0]

    def fake_predict(sub_lines, screen_w, screen_h):
        calls[0] += 1
        # Flag only the last line ("API_TOKEN=secret123456") using a minimal mock EncodedScreen.
        import numpy as np

        from stream_shield.encoding import EncodedScreen

        idx = next(i for i, ln in enumerate(sub_lines) if "secret123456" in ln.text)
        enc = EncodedScreen(
            input_ids=[1],
            bboxes=[(0, 0, 10, 10, 10, 10)],
            line_indices=[idx],
            char_spans=[(10, 22)],
        )
        return enc, np.array([0.99], dtype=np.float32)

    clf.predict_probs = fake_predict

    # Frame 1: includes a 1-char video/cursor blob at line 0 above the real lines
    frame1 = [
        OcrLine(Region(100, 80, 14, 14), "o", 0.80),
        OcrLine(Region(1600, 200, 300, 20), "export CUDA_VISIBLE_DEVICES=0", 0.99),
        OcrLine(Region(1600, 230, 340, 20), "API_TOKEN=secret123456", 0.99),
    ]
    spans1 = clf.classify_panes(frame1, 2560, 1440)
    assert len(spans1) == 1
    assert frame1[spans1[0].line_index].text[spans1[0].start : spans1[0].end] == "secret123456"
    assert calls[0] == 1

    # Frame 2: 1-char blob disappears -> MUST hit pane cache AND still map to line 1 (NOT IndexError or shift!)
    frame2 = [
        OcrLine(Region(1600, 200, 300, 20), "export CUDA_VISIBLE_DEVICES=0", 0.99),
        OcrLine(Region(1600, 230, 340, 20), "API_TOKEN=secret123456", 0.99),
    ]
    spans2 = clf.classify_panes(frame2, 2560, 1440)
    assert calls[0] == 1  # verified cache hit!
    assert len(spans2) == 1
    assert frame2[spans2[0].line_index].text[spans2[0].start : spans2[0].end] == "secret123456"


def test_recognizer_spatial_pos_cache_tolerates_2px_jitter_but_invalidates_on_pixel_change():
    import numpy as np

    from stream_shield.rec import Recognizer, _CachedReading

    rec = Recognizer.__new__(Recognizer)
    rec.noise_tol = 8
    rec.reset()

    frame = np.full((200, 400, 3), 20, dtype=np.uint8)
    frame[50:70, 60:180] = 220
    orig_rect = Region(60, 50, 120, 20)
    orig_crop = np.ascontiguousarray(orig_rect.crop(frame))
    rd = _CachedReading("hello world", 0.99, ())
    rec._put_pos_cache(orig_rect.xywh(), orig_crop, rd)

    # 2px position + 10px width detector jitter (e.g. 1280x720 motion mode) on identical screen pixels
    jittered = Region(62, 51, 110, 20)
    hit = rec._lookup_pos_cache(frame, jittered, jittered.crop(frame), 400, 200)
    assert hit is not None
    assert hit[0] == orig_rect
    assert hit[1].text == "hello world"

    # Change pixels inside orig_rect -> MUST invalidate and return None (never stale!)
    changed = frame.copy()
    changed[55:65, 90:100] = 10
    miss = rec._lookup_pos_cache(changed, jittered, jittered.crop(changed), 400, 200)
    assert miss is None


def test_recognizer_sig_cache_survives_vertical_scroll_and_hdmi_noise_but_invalidates_on_edit():
    import numpy as np

    from stream_shield.rec import Recognizer, _CachedReading

    rec = Recognizer.__new__(Recognizer)
    rec.noise_tol = 8
    rec.reset()

    rng = np.random.default_rng(123)
    strip = np.full((22, 180, 3), 24, dtype=np.uint8)
    # Draw crisp high-contrast synthetic glyphs inside the strip
    strip[4:18, 10:15] = 235
    strip[4:18, 25:32] = 235
    strip[10:14, 40:80] = 235

    rd = _CachedReading("API_TOKEN=secret", 0.99, ())
    sig = rec._crop_sig(strip)
    rec._put_sig_cache(sig, strip.copy(), rd)

    # Simulate scrolling the exact strip to a totally different Y with +/-4 HDMI capture noise
    noisy = np.clip(strip.astype(np.int16) + rng.integers(-4, 5, size=strip.shape), 0, 255).astype(
        np.uint8
    )
    hit = rec._lookup_sig_cache(rec._crop_sig(noisy), noisy)
    assert hit is not None
    assert hit.text == "API_TOKEN=secret"

    # Change 1 glyph (e.g. '3' -> '8') -> MUST NOT falsely hit sig_cache!
    edited = strip.copy()
    edited[6:16, 100:108] = 235
    assert rec._lookup_sig_cache(rec._crop_sig(edited), edited) is None


def test_propagate_flagged_spans_catches_left_and_right_duplicates_with_ocr_confusables():
    lines = [
        # Left floating preview popover (OCR reads leading '0' as '0')
        OcrLine(Region(600, 760, 340, 24), "0be290d4a39b4d468d724b8d29ae06c1", 0.98),
        # Right Maccy row (OCR reads leading '0' as 'O', flagged by Ettin)
        OcrLine(Region(1006, 898, 341, 24), "Obe290d4a39b4d468d724b8d29ae06c1", 0.97),
        # Unrelated clean code line
        OcrLine(Region(40, 200, 300, 24), "git status --short", 0.99),
    ]
    initial = [TextSpan(1, 0, 32, "ettin2d", 0.89)]
    propagated = propagate_flagged_spans(lines, initial)

    flagged_lines = {sp.line_index for sp in propagated}
    assert flagged_lines == {0, 1}
    dup = next(sp for sp in propagated if sp.line_index == 0)
    assert dup.source == "propagated"
    assert dup.score == 0.89
    assert lines[0].text[dup.start : dup.end] == "0be290d4a39b4d468d724b8d29ae06c1"


def test_propagate_never_amplifies_plain_lowercase_word():
    lines = [
        OcrLine(Region(10, 10, 80, 20), "cleanly", 0.78),
        OcrLine(Region(10, 40, 400, 20), "Tests pass cleanly on CI.", 0.99),
    ]
    initial = [TextSpan(0, 0, 7, "ettin2d", 0.80)]
    propagated = propagate_flagged_spans(lines, initial)
    assert len(propagated) == 1


def test_propagate_ignores_short_tokens_and_punctuation():
    lines = [
        OcrLine(Region(10, 10, 80, 20), "id = 1234", 0.99),
        OcrLine(Region(10, 40, 80, 20), "id = 9999", 0.99),
    ]
    initial = [TextSpan(0, 5, 9, "ettin2d", 0.9)]
    propagated = propagate_flagged_spans(lines, initial)
    assert len(propagated) == 1


def test_hover_lock_survives_cursor_and_tint_but_clears_on_delete_or_scroll():
    import cv2
    import numpy as np

    from stream_shield.pipeline import _box_still_present, _extract_ink_mask

    # Render synthetic white-background text crop (like Safari / Fish Audio)
    orig = np.full((28, 260, 3), 255, dtype=np.uint8)
    cv2.putText(orig, "secret_user@example.com", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 25, 25), 1, cv2.LINE_AA)
    ink, cnt = _extract_ink_mask(orig)
    assert cnt >= 40

    # 1. Mouse pointer occludes the left 24x24px corner -> MUST keep locked!
    hovered = orig.copy()
    hovered[2:26, 6:30] = (0, 0, 0)
    assert _box_still_present(hovered, orig, ink, cnt) is True

    # 2. CSS :hover shifts background from 255 -> 225 AND cursor occludes corner -> MUST keep locked!
    tinted = np.full((28, 260, 3), 225, dtype=np.uint8)
    cv2.putText(tinted, "secret_user@example.com", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 25, 25), 1, cv2.LINE_AA)
    tinted[2:26, 6:30] = (15, 15, 15)
    assert _box_still_present(tinted, orig, ink, cnt) is True

    # 3. Line cleared / popup closed (blank background) -> MUST drop immediately!
    blank = np.full((28, 260, 3), 255, dtype=np.uint8)
    assert _box_still_present(blank, orig, ink, cnt) is False

    # 4. Different text scrolled into the same rectangle -> MUST drop immediately!
    scrolled = np.full((28, 260, 3), 255, dtype=np.uint8)
    cv2.putText(scrolled, "Welcome to documentation", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 25, 25), 1, cv2.LINE_AA)
    assert _box_still_present(scrolled, orig, ink, cnt) is False

    # 5. Dark-mode row :hover highlight (#14171c -> #262c36) + cursor occlusion -> MUST stay locked!
    dark_orig = np.full((28, 320, 3), (28, 23, 20), dtype=np.uint8)
    cv2.putText(dark_orig, "415-555-0194 | 742 Evergreen", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (243, 237, 230), 1, cv2.LINE_AA)
    d_ink, d_cnt = _extract_ink_mask(dark_orig)
    dark_hover = np.full((28, 320, 3), (54, 44, 38), dtype=np.uint8)
    cv2.putText(dark_hover, "415-555-0194 | 742 Evergreen", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (243, 237, 230), 1, cv2.LINE_AA)
    dark_hover[2:24, 180:204] = (240, 240, 240)
    assert _box_still_present(dark_hover, dark_orig, d_ink, d_cnt) is True


def test_ui_counter_row_filter_blocks_stats_keeps_secrets():
    from stream_shield.classifier import _is_non_pii_ui_artifact

    assert _is_non_pii_ui_artifact("683 | 2", "||| 683 | 2", 0.92) is True
    assert _is_non_pii_ui_artifact("1.6K | 11", "1.6K | 11", 0.95) is True
    assert _is_non_pii_ui_artifact("457 | 4", "11 457 | 4", 0.90) is True
    # Never filter phone numbers, PINs, or secrets
    assert _is_non_pii_ui_artifact("555-0199", "Phone: 555-0199", 0.95) is False
    assert _is_non_pii_ui_artifact("4821", "PIN: 4821", 0.95) is False

    # Pure-alphabetic >=3-hump PascalCase code identifiers stay visible unless on a secret line
    assert _is_non_pii_ui_artifact("StreamShieldGpuBoostOn", "Task StreamShieldGpuBoostOn ready", 0.96) is True
    assert _is_non_pii_ui_artifact("GetConsoleScreenBufferInfo", "call GetConsoleScreenBufferInfo()", 0.96) is True
    assert _is_non_pii_ui_artifact("CorrectHorseBatteryStaple", "password=CorrectHorseBatteryStaple", 0.96) is False


def test_batched_multi_pane_classifier_runs_single_forward_pass():
    from collections import OrderedDict
    from dataclasses import dataclass

    import numpy as np

    from stream_shield.classifier import Ettin2DClassifier
    from stream_shield.encoding import SpecialIds

    @dataclass
    class _FakeEnc:
        ids: list[int]
        offsets: list[tuple[int, int]]

    class _FakeTok:
        def encode_batch(self, texts, add_special_tokens=False):
            return [_FakeEnc([10 + i], [(0, len(t))]) for i, t in enumerate(texts)]

    batch_sizes: list[int] = []

    class _FakeSession:
        def run(self, _out_names, feed):
            bsz, seqlen = feed["input_ids"].shape
            batch_sizes.append(bsz)
            logits = np.full((bsz, seqlen), -5.0, dtype=np.float32)
            # Mark token 1 on every pane as sensitive
            logits[:, 1] = 6.0
            return (logits,)

    clf = Ettin2DClassifier.__new__(Ettin2DClassifier)
    clf.tokenizer = _FakeTok()
    clf.special_ids = SpecialIds(cls_id=1, sep_id=2, pad_id=0, newline_id=3)
    clf.buckets = (16, 32)
    clf.session = _FakeSession()
    clf.output_name = "logits"
    clf.threshold = 0.50
    clf.threshold_keep = 0.40
    clf._pane_cache = OrderedDict()
    clf._active_line_keys = set()
    clf.last_panes_run = 0
    clf.last_panes_cached = 0

    # Two tall split panes (left y=120..520, right y=120..520) -> MUST batch into 1 call (bsz=2)!
    lines = [
        OcrLine(Region(40, 120, 260, 20), "secret_alpha@example.com", 0.99),
        OcrLine(Region(40, 260, 260, 20), "status ok worker 1", 0.99),
        OcrLine(Region(40, 390, 260, 20), "latency 12.4ms", 0.99),
        OcrLine(Region(40, 520, 260, 20), "build passed", 0.99),
        OcrLine(Region(1400, 120, 260, 20), "secret_beta@example.com", 0.99),
        OcrLine(Region(1400, 260, 260, 20), "status ok worker 2", 0.99),
        OcrLine(Region(1400, 390, 260, 20), "latency 11.8ms", 0.99),
        OcrLine(Region(1400, 520, 260, 20), "tests passed", 0.99),
    ]
    spans = clf.classify_panes(lines, 2560, 1440)
    assert batch_sizes == [2]
    assert len(spans) == 2
    assert clf.last_panes_run == 2
    assert clf.last_panes_cached == 0

    # Second identical call MUST hit pane cache (0 session calls)
    spans2 = clf.classify_panes(lines, 2560, 1440)
    assert batch_sizes == [2]
    assert len(spans2) == 2
    assert clf.last_panes_run == 0
    assert clf.last_panes_cached == 2


def test_settings_json_loader_and_allowlist_precedence(tmp_path):
    import json

    from stream_shield.config import load_settings
    from stream_shield.floor import load_allowlist, load_blocklist

    cfg_file = tmp_path / "settings.json"
    cfg_file.write_text(
        json.dumps(
            {
                "delay_ms": 1500,
                "fps": 60,
                "hold_last_safe_ms": 250,
                "retroactive_typing": False,
                "hover_lock": False,
                "threshold": 0.42,
                "redact_home_paths": True,
                "mask_fill_rgb": [10, 20, 30],
                "mask_border_rgb": None,
            }
        ),
        encoding="utf-8",
    )
    cfg = load_settings(cfg_file)
    assert cfg.delay_ms == 1500
    assert cfg.fps == 60
    assert cfg.hold_last_safe_ms == 250
    assert cfg.retroactive_typing is False
    assert cfg.hover_lock is False
    assert cfg.threshold == 0.42
    assert cfg.redact_home_paths is True
    assert cfg.mask_fill_bgr == (30, 20, 10)
    assert cfg.mask_border_bgr is None

    bl_file = tmp_path / "blocklist.txt"
    bl_file.write_text("# comment\nMySecretHandle\n", encoding="utf-8")
    al_file = tmp_path / "allowlist.txt"
    al_file.write_text("public_handle\nMySecretHandle\n", encoding="utf-8")
    assert load_blocklist(bl_file) == ("mysecrethandle",)
    assert load_allowlist(al_file) == ("public_handle", "mysecrethandle")
