"""Training, span-level leak evaluation, and automatic threshold calibration for Ettin-32M + 2D."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from screen_redact.encoding import (
    DEFAULT_BUCKETS,
    build_padded_windows,
    encode_screen_lines,
    probs_to_spans,
    resolve_special_ids,
)

from .dataset import ScreenPIIDataset, make_collate_fn, record_to_ordered_lines
from .model import DEFAULT_BACKBONE, Ettin2DForPII, recall_weighted_focal_bce


@torch.no_grad()
def evaluate_span_metrics(
    model: Ettin2DForPII,
    eval_path: Path,
    tokenizer,
    device: torch.device,
    *,
    thresholds: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70),
    max_screens: int | None = None,
) -> dict:
    """Evaluate exact end-to-end span coverage, leak rate, and clean-screen FP across thresholds."""
    model.eval()
    special_ids = resolve_special_ids(tokenizer)
    records = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_screens is not None:
        records = records[:max_screens]

    # Run model once per screen to collect per-token probabilities, then sweep all thresholds cheaply.
    cached = []
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16

    for rec in records:
        lines, gt_spans, _ig_spans = record_to_ordered_lines(rec, augment_rng=None)
        width, height = int(rec["width"]), int(rec["height"])
        encoded = encode_screen_lines(lines, width, height, tokenizer, special_ids)
        n = len(encoded.input_ids)
        probs = np.zeros((n,), dtype=np.float32)

        if n > 0:
            windows = build_padded_windows(encoded, special_ids, buckets=DEFAULT_BUCKETS)
            for win in windows:
                ids = torch.from_numpy(win.input_ids).to(device)
                mask = torch.from_numpy(win.attention_mask).to(device)
                boxes = torch.from_numpy(win.bboxes).to(device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = model(ids, mask, boxes)
                win_probs = torch.sigmoid(logits[0].float()).cpu().numpy()
                valid = win.source_positions >= 0
                src = win.source_positions[valid]
                probs[src] = np.maximum(probs[src], win_probs[valid])

        cached.append((lines, gt_spans, encoded, probs, str(rec.get("app", rec.get("source", "unknown")))))

    sweep: list[dict] = []
    for thr in thresholds:
        total_gt = 0
        missed_gt = 0
        partial_leak_gt = 0
        clean_screens = 0
        clean_screen_fps = 0
        clean_lines = 0
        clean_line_fps = 0
        per_app: dict[str, dict[str, int]] = {}

        for lines, gt_spans, encoded, probs, app_name in cached:
            app_st = per_app.setdefault(
                app_name,
                {"gt": 0, "missed": 0, "clean_screens": 0, "clean_screen_fps": 0, "clean_lines": 0, "clean_line_fps": 0},
            )
            pred_spans = probs_to_spans(lines, encoded, probs, threshold=thr, expand_subwords=True)
            pred_by_line: dict[int, list[tuple[int, int]]] = {}
            for sp in pred_spans:
                pred_by_line.setdefault(sp.line_index, []).append((sp.start, sp.end))

            has_any_gt = any(bool(s) for s in gt_spans)
            if not has_any_gt:
                clean_screens += 1
                app_st["clean_screens"] += 1
                if pred_spans:
                    clean_screen_fps += 1
                    app_st["clean_screen_fps"] += 1

            for li, line_gt in enumerate(gt_spans):
                preds = pred_by_line.get(li, [])
                if not line_gt:
                    clean_lines += 1
                    app_st["clean_lines"] += 1
                    if preds:
                        clean_line_fps += 1
                        app_st["clean_line_fps"] += 1
                    continue
                for gs, ge, _ in line_gt:
                    total_gt += 1
                    app_st["gt"] += 1
                    any_overlap = any(ps < ge and pe > gs for ps, pe in preds)
                    full_cover = any(ps <= gs and pe >= ge for ps, pe in preds)
                    if not any_overlap:
                        missed_gt += 1
                        app_st["missed"] += 1
                    if not full_cover:
                        partial_leak_gt += 1

        sweep.append(
            {
                "threshold": thr,
                "total_gt_spans": total_gt,
                "missed_span_rate": missed_gt / max(1, total_gt),
                "partial_leak_rate": partial_leak_gt / max(1, total_gt),
                "clean_screen_fp_rate": clean_screen_fps / max(1, clean_screens),
                "clean_line_fp_rate": clean_line_fps / max(1, clean_lines),
                "per_app": {
                    k: {
                        "missed_rate": round(v["missed"] / max(1, v["gt"]), 4),
                        "clean_screen_fp": round(v["clean_screen_fps"] / max(1, v["clean_screens"]), 4),
                        "clean_line_fp": round(v["clean_line_fps"] / max(1, v["clean_lines"]), 4),
                        "gt": v["gt"],
                        "clean_screens": v["clean_screens"],
                    }
                    for k, v in sorted(per_app.items())
                },
            }
        )

    # Pick highest threshold achieving <= 0.5% missed spans (or lowest partial leak rate overall).
    acceptable = [row for row in sweep if row["missed_span_rate"] <= 0.005]
    if acceptable:
        best = max(acceptable, key=lambda r: ( -r["clean_line_fp_rate"], r["threshold"] ))
    else:
        best = min(sweep, key=lambda r: (r["missed_span_rate"], r["partial_leak_rate"], r["clean_line_fp_rate"]))

    return {"best": best, "sweep": sweep}


def train(args: argparse.Namespace):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")

    if args.resume is not None:
        print(f"Resuming weights from checkpoint {args.resume} on {device}...")
        tokenizer = AutoTokenizer.from_pretrained(args.resume, use_fast=True)
        special_ids = resolve_special_ids(tokenizer)
        model, _ = Ettin2DForPII.load_checkpoint(
            args.resume,
            attn_implementation="sdpa" if device.type == "cuda" else "eager",
            map_location="cpu",
        )
        model = model.to(device)
    else:
        print(f"Loading tokenizer & backbone {args.backbone} on {device}...")
        tokenizer = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
        special_ids = resolve_special_ids(tokenizer)

        model = Ettin2DForPII.from_pretrained_backbone(
            args.backbone,
            coord_dim=args.coord_dim,
            dropout=args.dropout,
            attn_implementation="sdpa" if device.type == "cuda" else "eager",
        ).to(device)

    teacher: Ettin2DForPII | None = None
    if args.teacher is not None:
        print(
            f"Loading distillation teacher from {args.teacher} "
            f"(alpha={args.distill_alpha}, T={args.distill_temp})..."
        )
        teacher, _ = Ettin2DForPII.load_checkpoint(
            args.teacher,
            attn_implementation="sdpa" if device.type == "cuda" else "eager",
            map_location="cpu",
        )
        teacher = teacher.to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    train_paths = [args.data / "train.jsonl", *args.extra_train]
    train_ds = ScreenPIIDataset(
        train_paths,
        tokenizer,
        max_length=args.max_length,
        augment=True,
        seed=args.seed,
    )
    collate = make_collate_fn(special_ids.pad_id)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
        drop_last=True,
    )

    # Slightly higher LR for newly initialized 2D spatial embeddings & head vs pretrained encoder.
    backbone_params = []
    adapter_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("encoder."):
            backbone_params.append(param)
        else:
            adapter_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": adapter_params, "lr": args.lr * 3.0, "weight_decay": 0.01},
        ]
    )

    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(10, int(0.06 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(args.out)

    best_score = float("inf")
    best_meta: dict = {}
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.monotonic()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            boxes = batch["bboxes"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            s_weights = batch["sample_weights"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(ids, mask, boxes)
                gt_loss = recall_weighted_focal_bce(
                    logits,
                    labels,
                    pos_weight=args.pos_weight,
                    gamma=args.focal_gamma,
                    sample_weights=s_weights,
                )
                if teacher is not None and args.distill_alpha > 0.0:
                    with torch.no_grad():
                        t_logits = teacher(ids, mask, boxes)
                    valid = labels >= 0
                    if valid.any():
                        temp = float(args.distill_temp)
                        t_probs = torch.sigmoid(t_logits[valid].float() / temp)
                        kd_loss = F.binary_cross_entropy_with_logits(
                            logits[valid].float() / temp,
                            t_probs,
                        ) * (temp * temp)
                        loss = (
                            (1.0 - args.distill_alpha) * gt_loss + args.distill_alpha * kd_loss
                        ) / args.grad_accum
                    else:
                        loss = gt_loss / args.grad_accum
                else:
                    loss = gt_loss / args.grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            if step % 200 == 0:
                print(
                    f"epoch={epoch} step={step}/{len(train_loader)} "
                    f"loss={running_loss / step:.4f} lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )

        elapsed = time.monotonic() - t0
        val_report = evaluate_span_metrics(
            model, args.data / "val.jsonl", tokenizer, device, max_screens=args.eval_limit
        )
        best_val = val_report["best"]
        print(
            f"[Epoch {epoch}/{args.epochs}] time={elapsed:.1f}s train_loss={running_loss / max(1, len(train_loader)):.4f} "
            f"val_thr={best_val['threshold']:.2f} missed={best_val['missed_span_rate']:.4%} "
            f"partial_leak={best_val['partial_leak_rate']:.4%} "
            f"clean_line_fp={best_val['clean_line_fp_rate']:.4%} "
            f"clean_screen_fp={best_val['clean_screen_fp_rate']:.4%}",
            flush=True,
        )

        # Primary objective: zero missed spans, then minimal clean-line FP.
        score = best_val["missed_span_rate"] * 100.0 + best_val["partial_leak_rate"] * 10.0 + best_val["clean_line_fp_rate"]
        if score < best_score:
            best_score = score
            best_meta = {
                "threshold": best_val["threshold"],
                "buckets": list(DEFAULT_BUCKETS),
                "cls_id": special_ids.cls_id,
                "sep_id": special_ids.sep_id,
                "pad_id": special_ids.pad_id,
                "newline_id": special_ids.newline_id,
                "best_epoch": epoch,
                "val_metrics": best_val,
            }
            model.save_checkpoint(args.out, backbone_name=args.backbone, extra_meta=best_meta)
            (args.out / "val_sweep.json").write_text(json.dumps(val_report, indent=2), encoding="utf-8")

    # Final untouched test-split evaluation using calibrated val threshold
    test_path = args.data / "test.jsonl"
    if test_path.is_file() and best_meta:
        best_model, _ = Ettin2DForPII.load_checkpoint(args.out, attn_implementation="sdpa" if device.type == "cuda" else "eager")
        best_model.to(device)
        thr = float(best_meta["threshold"])
        test_report = evaluate_span_metrics(best_model, test_path, tokenizer, device, thresholds=(thr,))
        test_row = test_report["sweep"][0]
        print(
            f"[TEST @ thr={thr:.2f}] missed={test_row['missed_span_rate']:.4%} "
            f"partial_leak={test_row['partial_leak_rate']:.4%} "
            f"clean_line_fp={test_row['clean_line_fp_rate']:.4%} "
            f"clean_screen_fp={test_row['clean_screen_fp_rate']:.4%}",
            flush=True,
        )
        (args.out / "test_metrics.json").write_text(json.dumps(test_row, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Train Ettin-32M + 2D BBox PII classifier")
    parser.add_argument("--data", type=Path, required=True, help="Dataset v2 directory containing train/val/test.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Checkpoint output directory")
    parser.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE)
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint dir to fine-tune from")
    parser.add_argument("--teacher", type=Path, default=None, help="Optional larger teacher checkpoint dir for knowledge distillation")
    parser.add_argument("--distill-alpha", type=float, default=0.4, help="Weight on teacher KD loss (0..1)")
    parser.add_argument("--distill-temp", type=float, default=2.0, help="Distillation temperature")
    parser.add_argument("--extra-train", type=Path, action="append", default=[], help="Extra JSONL files (e.g. mined hard negatives or Stage A replay)")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--coord-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pos-weight", type=float, default=2.5)
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
