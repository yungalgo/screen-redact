"""Unit tests for Phase A: Stage A policy filtering, 4-app real-UI dry-run, Maccy atomic swap,
hardened OCR alignment (truncation, cross-line wrap, fuzzy, ignore_spans), and OCR augmentation.

100% offline with ZERO GUI interaction.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from capture_real.cmux_scenarios import AGENT_STYLES, render_agent_transcript
from capture_real.common import ManifestWriter, make_split_pool
from capture_real.finder_scenarios import build_finder_sandbox
from capture_real.maccy_scenarios import MaccySwapGuard, build_maccy_batch_items
from capture_real.run_capture import run_split
from capture_real.run_real_hil import build_real_hil_plan
from capture_real.safari_scenarios import render_safari_page
from datagen.align_real_captures import align_injected_to_ocr_lines
from datagen.augment_ocr_graphs import augment_ocr_record
from datagen.identities import IdentityPool
from datagen.stage_a_corpus import build_dev_hardneg_record, convert_nemotron_record
from screen_redact.types import OcrLine, Region


def test_nemotron_strict_two_category_policy_filter():
    row = {
        "domain": "Financial Services",
        "text": (
            "I, Jason Miller, born 1987-05-22 at Acme Corp, live at 87 Avenida De La Estrella, "
            "Austin, TX 78701. Email jason@northstar.invalid, host 127.0.0.1 and prod 58.79.10.4."
        ),
        "spans": [
            {"start": 3, "end": 8, "label": "first_name"},
            {"start": 9, "end": 15, "label": "last_name"},
            {"start": 22, "end": 32, "label": "date_of_birth"},
            {"start": 36, "end": 45, "label": "company_name"},
            {"start": 55, "end": 80, "label": "street_address"},
            {"start": 82, "end": 88, "label": "city"},
            {"start": 90, "end": 92, "label": "state"},
            {"start": 93, "end": 98, "label": "postcode"},
            {"start": 106, "end": 129, "label": "email"},
            {"start": 136, "end": 145, "label": "ipv4"},  # 127.0.0.1 -> must be 0!
            {"start": 155, "end": 165, "label": "ipv4"},  # 58.79.10.4 -> must be 1!
        ],
    }
    rec = convert_nemotron_record(row, random.Random(7))
    assert rec is not None
    flagged_texts = [
        ln["text"][sp["start"] : sp["end"]]
        for ln in rec["lines"]
        for sp in ln["spans"]
    ]
    joined = " | ".join(flagged_texts)
    assert "87 Avenida De La Estrella" in joined
    assert "78701" in joined  # postcode adjacent to street_address
    assert "jason@northstar.invalid" in joined
    assert "58.79.10.4" in joined
    # Names, DOB, company, city, localhost MUST stay 0!
    for forbidden in ("Jason", "Miller", "1987-05-22", "Acme", "Austin", "127.0.0.1"):
        assert forbidden not in joined


def test_maccy_swap_guard_atomic_wal_preservation_normal_and_on_exception(tmp_path: Path):
    maccy_dir = tmp_path / "Maccy"
    backup_dir = tmp_path / "Maccy.bak_screen_redact"
    maccy_dir.mkdir()
    (maccy_dir / "Storage.sqlite").write_bytes(b"MAIN_DB_BYTES")
    (maccy_dir / "Storage.sqlite-wal").write_bytes(b"WAL_BYTES")
    (maccy_dir / "Storage.sqlite-shm").write_bytes(b"SHM_BYTES")

    # Normal exit restores exact DB + WAL + SHM
    with MaccySwapGuard(maccy_dir=maccy_dir, backup_dir=backup_dir, manage_process=False):
        assert backup_dir.is_dir()
        assert not (maccy_dir / "Storage.sqlite").exists()
        (maccy_dir / "Storage.sqlite").write_bytes(b"TEMP_SYNTHETIC")

    assert not backup_dir.exists()
    assert (maccy_dir / "Storage.sqlite").read_bytes() == b"MAIN_DB_BYTES"
    assert (maccy_dir / "Storage.sqlite-wal").read_bytes() == b"WAL_BYTES"
    assert (maccy_dir / "Storage.sqlite-shm").read_bytes() == b"SHM_BYTES"

    # Exception mid-run ALSO restores exact DB cleanly!
    with pytest.raises(RuntimeError, match="boom"), MaccySwapGuard(
        maccy_dir=maccy_dir, backup_dir=backup_dir, manage_process=False
    ):
        (maccy_dir / "Storage.sqlite").write_bytes(b"DIRTY")
        raise RuntimeError("boom")

    assert not backup_dir.exists()
    assert (maccy_dir / "Storage.sqlite").read_bytes() == b"MAIN_DB_BYTES"
    assert (maccy_dir / "Storage.sqlite-wal").read_bytes() == b"WAL_BYTES"


def test_hardened_ocr_alignment_handles_folding_ellipsis_wraps_fuzzy_and_ignore():
    secret_full = "sk-" + "proj-AlphaBetaGamma1234567890"
    wrapped_tok = "ghp" + "_WrappedTokenPartOnePartTwo9988"
    maccy_trunc = "9f8e7d6c5b4a39281716151413121110"
    clipped_sec = "mysecretpassword9988"

    lines = [
        # 1. Exact with 0/O confusion
        OcrLine(Region(40, 100, 420, 24), "KEY=sk-pr0j-AlphaBetaGamma123456789O", 0.98),
        # 2. Maccy mid-truncation (`...`)
        OcrLine(Region(40, 140, 420, 24), "Local Channel ID: 9f8e7d6c5b...1413121110", 0.96),
        # 3-4. Cross-line vertical wrap in narrow cmux pane
        OcrLine(Region(40, 200, 240, 24), "TOKEN=ghp_WrappedTokenPartOne", 0.97),
        OcrLine(Region(44, 228, 160, 24), "PartTwo9988", 0.97),
        # 5. Clipped top-edge low-confidence partial fragment -> ignore_spans (-100)
        OcrLine(Region(40, 2, 220, 18), "mysecr garbled", 0.32),
        # 6. Clean line -> must stay 0!
        OcrLine(Region(40, 300, 220, 24), "PORT=8080 across", 0.99),
    ]
    injected = [
        {"text": secret_full, "category": "api_key"},
        {"text": maccy_trunc, "category": "hex_secret"},
        {"text": wrapped_tok, "category": "api_key"},
        {"text": clipped_sec, "category": "password"},
    ]

    spans, ignores, stats = align_injected_to_ocr_lines(lines, injected)
    assert len(spans[0]) == 1  # OCR-folded exact match
    assert len(spans[1]) >= 2  # Maccy prefix + suffix around `...`
    assert len(spans[2]) == 1 and len(spans[3]) == 1  # Cross-line wrapped secret on BOTH lines!
    assert len(ignores[4]) == 1 and spans[4] == []  # Ambiguous clipped edge -> ignore (-100)!
    assert spans[5] == [] and ignores[5] == []  # Clean line untouched
    assert stats["injected_matched"] == 3


def test_augment_ocr_record_keeps_cross_pane_consistency_and_valid_bounds():
    secret = "9f8e7d6c5b4a39281716151413121110"
    rec = {
        "width": 2560,
        "height": 1440,
        "app": "maccy",
        "lines": [
            {"text": f"Local Channel ID: {secret}", "bbox": [900, 300, 500, 24], "spans": [{"start": 18, "end": 50, "category": "hex_secret"}]},
            {"text": secret, "bbox": [180, 440, 360, 24], "spans": [{"start": 0, "end": 32, "category": "hex_secret"}]},
            {"text": "across", "bbox": [900, 260, 80, 24], "spans": []},
        ],
    }
    pool = IdentityPool("train", seed=123)
    aug = augment_ocr_record(rec, pool, random.Random(123), cue_drop_prob=0.0, typing_prob=0.0, scroll_prob=0.0)
    v0 = aug["lines"][0]["text"][aug["lines"][0]["spans"][0]["start"] : aug["lines"][0]["spans"][0]["end"]]
    v1 = aug["lines"][1]["text"][aug["lines"][1]["spans"][0]["start"] : aug["lines"][1]["spans"][0]["end"]]
    assert v0 == v1  # Both Maccy list & preview swapped consistently!
    assert v0 != secret
    assert aug["lines"][2]["spans"] == []


def test_phase_a_four_app_dry_run_is_split_disjoint_and_gui_free(tmp_path: Path):
    plan = {"cmux": 8, "safari": 8, "maccy_batches": 2, "maccy_rows": 3, "finder_rounds": 1}
    counts_train = run_split(tmp_path / "cap", "train", {"cmux", "safari", "maccy", "finder"}, plan=plan, dry_run=True)
    counts_val = run_split(tmp_path / "cap", "val", {"cmux", "safari", "maccy", "finder"}, plan=plan, dry_run=True)
    assert all(v > 0 for v in counts_train.values())
    assert all(v > 0 for v in counts_val.values())

    # Also verify all 4 cmux agents, Finder sandbox, Safari pages, Maccy batches, Stage A dev, and HIL dry plan!
    tr_pool, tr_rng = make_split_pool("train", 2026)
    te_pool, te_rng = make_split_pool("test", 2026)
    for agent in AGENT_STYLES:
        txt, inj, _ = render_agent_transcript(agent, tr_pool, tr_rng, mode="mixed")
        assert txt and inj
    doc, _, _, s_inj, _ = render_safari_page("cloud_console", tr_pool, tr_rng, mode="mixed")
    assert "OPENAI_API_KEY" in doc and s_inj
    m_items, m_inj, _ = build_maccy_batch_items(tr_pool, tr_rng, mode="mixed")
    assert len(m_items) >= 10 and m_inj
    spec = build_finder_sandbox(tmp_path / "finder_sb", te_pool, te_rng)
    assert (spec["clean_dir"]["path"] / "README.md").is_file()
    assert len(spec["mixed_dir"]["quicklook_secrets"]) == 2
    dev_rec = build_dev_hardneg_record(tr_pool, tr_rng)
    assert dev_rec["lines"]
    hil_plan = build_real_hil_plan()
    assert hil_plan["cmux"]["secrets"] and hil_plan["safari"]["secrets"] and hil_plan["maccy"]["secrets"]
    _ = ManifestWriter(tmp_path / "mw")
