"""Dataset PyTorch loader using the exact runtime `screen_redact.encoding` pipeline.

Supports:
  - Single or multiple JSONL files (for Stage A replay + Pass-2 mined hard negatives).
  - Explicit per-line `ignore_spans` (`-100` loss mask for ambiguous OCR boundaries).
  - Per-record `sample_weight` (default 1.0; upweighted for mined hard negatives).
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path

import torch
from torch.utils.data import Dataset

from datagen.noise import jitter_bbox, perturb_line_and_spans
from screen_redact.encoding import (
    EncodedScreen,
    SpecialIds,
    encode_screen_lines,
    resolve_special_ids,
)
from screen_redact.ordering import order_lines
from screen_redact.types import OcrLine, Region


def record_to_ordered_lines(
    rec: dict,
    *,
    augment_rng: random.Random | None = None,
) -> tuple[
    list[OcrLine],
    list[list[tuple[int, int, str]]],
    list[list[tuple[int, int, str]]],
]:
    """Deserialize one JSONL record into XY-cut ordered OcrLines, GT spans, and ignore spans."""
    width = int(rec["width"])
    height = int(rec["height"])

    raw_lines: list[OcrLine] = []
    raw_spans: list[list[tuple[int, int, str]]] = []
    raw_ignores: list[list[tuple[int, int, str]]] = []

    for item in rec["lines"]:
        x, y, w, h = (int(v) for v in item["bbox"])
        text = str(item["text"])
        spans = [(int(s["start"]), int(s["end"]), str(s["category"])) for s in item.get("spans", ())]
        ignores = [
            (int(s["start"]), int(s["end"]), str(s.get("category", "ignore")))
            for s in item.get("ignore_spans", ())
        ]

        if augment_rng is not None and not ignores:
            text, spans = perturb_line_and_spans(
                text,
                spans,
                augment_rng,
                char_sub_prob=0.012,
                space_drop_prob=0.03,
                truncate_prob=0.015,
            )
            x, y, w, h = jitter_bbox(x, y, w, h, width, height, augment_rng, max_jitter=3)

        if not text.strip():
            continue
        raw_lines.append(OcrLine(Region(x, y, w, h), text, 0.99))
        raw_spans.append(spans)
        raw_ignores.append(ignores)

    # Apply the EXACT same XY-cut reading order used at live runtime (JSONL lines are already logical lines).
    ordered_lines = order_lines(raw_lines, width, height, merge_words=False)
    buckets: dict[
        tuple[Region, str],
        list[tuple[list[tuple[int, int, str]], list[tuple[int, int, str]]]],
    ] = {}
    for ln, sp, ig in zip(raw_lines, raw_spans, raw_ignores, strict=True):
        buckets.setdefault((ln.region, ln.text), []).append((sp, ig))
    ordered_spans: list[list[tuple[int, int, str]]] = []
    ordered_ignores: list[list[tuple[int, int, str]]] = []
    for ln in ordered_lines:
        sp, ig = buckets[(ln.region, ln.text)].pop(0)
        ordered_spans.append(sp)
        ordered_ignores.append(ig)
    return ordered_lines, ordered_spans, ordered_ignores


def align_token_labels(
    encoded: EncodedScreen,
    ordered_spans: list[list[tuple[int, int, str]]],
    ordered_ignores: list[list[tuple[int, int, str]]] | None = None,
) -> list[int]:
    """Label each encoded token: 1=sensitive, 0=clean, -100=separator or ambiguous ignore span."""
    labels: list[int] = []
    for li, (c0, c1) in zip(encoded.line_indices, encoded.char_spans, strict=True):
        if li < 0 or c0 >= c1:
            labels.append(-100)
            continue
        hit = 0
        for s0, s1, _ in ordered_spans[li]:
            if c0 < s1 and c1 > s0:
                hit = 1
                break
        if hit == 0 and ordered_ignores is not None:
            for g0, g1, _ in ordered_ignores[li]:
                if c0 < g1 and c1 > g0:
                    hit = -100
                    break
        labels.append(hit)
    return labels


class ScreenPIIDataset(Dataset):
    """Loads one or more JSONL files and encodes them identically to live runtime."""

    def __init__(
        self,
        jsonl_paths: str | Path | Sequence[str | Path],
        tokenizer,
        *,
        max_length: int = 2048,
        augment: bool = False,
        seed: int = 42,
    ):
        paths = [Path(jsonl_paths)] if isinstance(jsonl_paths, (str, Path)) else [Path(p) for p in jsonl_paths]
        self.paths = paths
        self.records: list[dict] = []
        for p in paths:
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.records.append(json.loads(line))
        self.tokenizer = tokenizer
        self.special_ids: SpecialIds = resolve_special_ids(tokenizer)
        self.max_length = max_length
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        aug_rng = random.Random(self.seed + idx * 997 + random.randrange(1_000_000)) if self.augment else None
        lines, gt_spans, ig_spans = record_to_ordered_lines(rec, augment_rng=aug_rng)

        width, height = int(rec["width"]), int(rec["height"])
        encoded = encode_screen_lines(lines, width, height, self.tokenizer, self.special_ids)
        token_labels = align_token_labels(encoded, gt_spans, ig_spans)

        cap = self.max_length - 2
        n = len(encoded.input_ids)
        if n > cap:
            pos_idx = [i for i, y in enumerate(token_labels) if y == 1]
            if pos_idx and self.augment:
                center = random.choice(pos_idx)
                start = max(0, min(n - cap, center - cap // 2))
            else:
                start = 0
            end = start + cap
            ids_body = encoded.input_ids[start:end]
            box_body = encoded.bboxes[start:end]
            lbl_body = token_labels[start:end]
        else:
            ids_body = encoded.input_ids
            box_body = encoded.bboxes
            lbl_body = token_labels

        full_ids = [self.special_ids.cls_id, *ids_body, self.special_ids.sep_id]
        full_boxes = [(0, 0, 1000, 1000, 1000, 1000), *box_body, (0, 0, 1000, 1000, 1000, 1000)]
        full_labels = [-100, *lbl_body, -100]

        return {
            "input_ids": full_ids,
            "bboxes": full_boxes,
            "labels": full_labels,
            "sample_weight": float(rec.get("sample_weight", 1.0)),
        }


def make_collate_fn(pad_id: int, pad_to_multiple_of: int = 8):
    def _collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        if pad_to_multiple_of > 1:
            max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        bboxes = torch.zeros((bsz, max_len, 6), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        sample_weights = torch.ones((bsz,), dtype=torch.float32)

        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :seq_len] = 1
            bboxes[i, :seq_len] = torch.tensor(item["bboxes"], dtype=torch.long)
            labels[i, :seq_len] = torch.tensor(item["labels"], dtype=torch.long)
            sample_weights[i] = float(item.get("sample_weight", 1.0))

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "bboxes": bboxes,
            "labels": labels,
            "sample_weights": sample_weights,
        }

    return _collate
