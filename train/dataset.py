"""PyTorch Dataset using the exact runtime `screen_redact.encoding` pipeline."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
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
    rec: dict, *, augment_rng: random.Random | None = None
) -> tuple[list[OcrLine], list[list[tuple[int, int, str]]], list[list[tuple[int, int, str]]]]:
    width, height = int(rec["width"]), int(rec["height"])
    raw_lines, raw_spans, raw_ignores = [], [], []
    for item in rec["lines"]:
        x, y, w, h = (int(v) for v in item["bbox"])
        text = str(item["text"])
        spans = [(int(s["start"]), int(s["end"]), str(s["category"])) for s in item.get("spans", ())]
        ignores = [(int(s["start"]), int(s["end"]), str(s.get("category", "ignore"))) for s in item.get("ignore_spans", ())]
        if augment_rng is not None and not ignores:
            text, spans = perturb_line_and_spans(text, spans, augment_rng, char_sub_prob=0.012, space_drop_prob=0.03, truncate_prob=0.015)
            x, y, w, h = jitter_bbox(x, y, w, h, width, height, augment_rng, max_jitter=3)
        if not text.strip():
            continue
        raw_lines.append(OcrLine(Region(x, y, w, h), text, 0.99))
        raw_spans.append(spans)
        raw_ignores.append(ignores)

    ordered = order_lines(raw_lines, width, height, merge_words=False)
    buckets: dict[tuple[Region, str], list] = {}
    for ln, sp, ig in zip(raw_lines, raw_spans, raw_ignores, strict=True):
        buckets.setdefault((ln.region, ln.text), []).append((sp, ig))
    o_spans, o_ignores = [], []
    for ln in ordered:
        sp, ig = buckets[(ln.region, ln.text)].pop(0)
        o_spans.append(sp)
        o_ignores.append(ig)
    return ordered, o_spans, o_ignores


def align_token_labels(
    encoded: EncodedScreen,
    ordered_spans: list[list[tuple[int, int, str]]],
    ordered_ignores: list[list[tuple[int, int, str]]] | None = None,
) -> list[int]:
    labels: list[int] = []
    for li_raw, (c0, c1) in zip(encoded.line_indices, encoded.char_spans, strict=True):
        li = int(li_raw)
        if li < 0 or c0 >= c1:
            labels.append(-100)
        elif any(c0 < s1 and c1 > s0 for s0, s1, _ in ordered_spans[li]):
            labels.append(1)
        elif ordered_ignores is not None and any(c0 < g1 and c1 > g0 for g0, g1, _ in ordered_ignores[li]):
            labels.append(-100)
        else:
            labels.append(0)
    return labels


class ScreenPIIDataset(Dataset):
    def __init__(self, jsonl_paths: str | Path | Sequence[str | Path], tokenizer, *, max_length: int = 2048, augment: bool = False, seed: int = 42):
        paths = [Path(jsonl_paths)] if isinstance(jsonl_paths, (str, Path)) else [Path(p) for p in jsonl_paths]
        self.records = [json.loads(ln) for p in paths for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.tokenizer = tokenizer
        self.special_ids: SpecialIds = resolve_special_ids(tokenizer)
        self.max_length, self.augment, self.seed = max_length, augment, seed

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        aug_rng = random.Random(self.seed + idx * 997 + random.randrange(1_000_000)) if self.augment else None
        lines, gt_spans, ig_spans = record_to_ordered_lines(rec, augment_rng=aug_rng)
        encoded = encode_screen_lines(lines, int(rec["width"]), int(rec["height"]), self.tokenizer, self.special_ids)
        tok_lbls = align_token_labels(encoded, gt_spans, ig_spans)
        ids_arr = np.asarray(encoded.input_ids, dtype=np.int64)
        box_arr = np.asarray(encoded.bboxes, dtype=np.int64).reshape(-1, 6)

        cap, n = self.max_length - 2, len(ids_arr)
        if n > cap:
            pos_idx = [i for i, y in enumerate(tok_lbls) if y == 1]
            start = max(0, min(n - cap, random.choice(pos_idx) - cap // 2)) if (pos_idx and self.augment) else 0
            ids_body, box_body, lbl_body = ids_arr[start : start + cap], box_arr[start : start + cap], tok_lbls[start : start + cap]
        else:
            ids_body, box_body, lbl_body = ids_arr, box_arr, tok_lbls

        cls_box = np.array([[0, 0, 1000, 1000, 1000, 1000]], dtype=np.int64)
        return {
            "input_ids": np.concatenate(([self.special_ids.cls_id], ids_body, [self.special_ids.sep_id])),
            "bboxes": np.concatenate((cls_box, box_body, cls_box), axis=0),
            "labels": np.asarray([-100, *lbl_body, -100], dtype=np.int64),
            "sample_weight": float(rec.get("sample_weight", 1.0)),
        }


def make_collate_fn(pad_id: int, pad_to_multiple_of: int = 8):
    def _collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        if pad_to_multiple_of > 1:
            max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        bsz = len(batch)
        ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((bsz, max_len), dtype=torch.long)
        boxes = torch.zeros((bsz, max_len, 6), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        weights = torch.tensor([float(it.get("sample_weight", 1.0)) for it in batch], dtype=torch.float32)
        for i, it in enumerate(batch):
            sl = len(it["input_ids"])
            ids[i, :sl] = torch.as_tensor(it["input_ids"], dtype=torch.long)
            mask[i, :sl] = 1
            boxes[i, :sl] = torch.as_tensor(it["bboxes"], dtype=torch.long)
            labels[i, :sl] = torch.as_tensor(it["labels"], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": mask, "bboxes": boxes, "labels": labels, "sample_weights": weights}

    return _collate
