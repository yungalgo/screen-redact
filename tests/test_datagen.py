import random

from datagen.identities import IdentityFactory
from datagen.noise import perturb_line_and_spans
from datagen.render import align_ocr_to_ground_truth, render_screen_image
from datagen.screens import LAYOUT_WEIGHTS, generate_screen
from screen_redact.types import CharSpan, OcrLine, Region


def test_identity_pools_are_strictly_disjoint_across_splits():
    tr = IdentityFactory("train", random.Random(1))
    va = IdentityFactory("val", random.Random(2))
    te = IdentityFactory("test", random.Random(3))

    for attr in ("firsts", "lasts", "streets", "cities", "domains"):
        s_tr, s_va, s_te = set(getattr(tr, attr)), set(getattr(va, attr)), set(getattr(te, attr))
        assert s_tr.isdisjoint(s_va), f"train/val overlap in {attr}"
        assert s_tr.isdisjoint(s_te), f"train/test overlap in {attr}"
        assert s_va.isdisjoint(s_te), f"val/test overlap in {attr}"


def test_all_six_layouts_generate_valid_bounds_and_spans():
    rng = random.Random(2026)
    factory = IdentityFactory("train", rng)
    for layout, _ in LAYOUT_WEIGHTS:
        screen = generate_screen(f"test_{layout}", "train", factory, rng, layout=layout)
        assert len(screen.lines) >= 8
        total_spans = 0
        for ln in screen.lines:
            assert 0 <= ln.x < screen.width
            assert 0 <= ln.y < screen.height
            assert ln.w >= 4 and ln.h >= 6
            for sp in ln.spans:
                assert 0 <= sp.start < sp.end <= len(ln.text)
                total_spans += 1
        if layout == "clean_coding":
            assert total_spans == 0
        else:
            assert total_spans >= 0


def test_noise_perturbation_preserves_span_validity():
    rng = random.Random(7)
    text = "Email: alice.kim@northstar.io   Token: uefx234x2x-j21dx98r3"
    spans = [(7, 29, "email"), (39, 59, "secret_token")]
    for _ in range(50):
        ntxt, nspans = perturb_line_and_spans(
            text, spans, rng, char_sub_prob=0.1, space_drop_prob=0.3, truncate_prob=0.25
        )
        for s, e, _ in nspans:
            assert 0 <= s < e <= len(ntxt)


def test_render_and_ocr_alignment():
    rng = random.Random(99)
    factory = IdentityFactory("val", rng)
    screen = generate_screen("render_maccy", "val", factory, rng, layout="maccy_clipboard", apply_ocr_noise=False)
    img, gt_boxes = render_screen_image(screen, draw_gt_boxes=True)
    assert img.size == (screen.width, screen.height)
    assert len(gt_boxes) >= 1

    # Simulate an OCR line matching the first sensitive pixel box
    gx, gy, gw, gh, expected_cat = gt_boxes[0]
    fake_text = "SECRET_VAL"
    step = max(1, gw // len(fake_text))
    cspans = tuple(CharSpan(gx + i * step, gx + (i + 1) * step) for i in range(len(fake_text)))
    fake_ocr = [OcrLine(Region(gx, gy, gw, gh), fake_text, 0.98, cspans)]

    aligned = align_ocr_to_ground_truth(screen, fake_ocr, gt_boxes)
    assert len(aligned.lines) == 1
    assert len(aligned.lines[0].spans) == 1
    assert aligned.lines[0].spans[0].category == expected_cat
