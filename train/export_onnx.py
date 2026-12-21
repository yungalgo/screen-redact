"""Export trained Ettin2DForPII checkpoint to FP32 + FP16 ONNX and verify numerical parity."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from screen_redact.encoding import DEFAULT_BUCKETS

from .model import Ettin2DForPII


def _convert_onnx_fp16(fp32_path: Path, fp16_path: Path):
    """Convert ONNX model to GeGLU-safe mixed-FP16 (keeps LayerNorm/Softmax/GeGLU gate in FP32)."""
    from scripts.optimize_onnx import convert_safe_fp16

    model = onnx.load(str(fp32_path))
    fp16_model = convert_safe_fp16(model, keep_geglu_fp32=True)
    fp16_model.ir_version = min(fp16_model.ir_version, 10)
    onnx.save(fp16_model, str(fp16_path))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_checkpoint(
    ckpt_dir: Path,
    out_dir: Path,
    *,
    opset: int = 18,
    make_fp16: bool = False,
    fp16_as_primary: bool = False,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Force eager attention (no Triton / torch.compile / FlashAttention) for portable ONNX export.
    model, meta = Ettin2DForPII.load_checkpoint(
        ckpt_dir, attn_implementation="eager", map_location="cpu"
    )
    model.eval()

    seq_len = 256
    cls_id = int(meta.get("cls_id", 0))
    sep_id = int(meta.get("sep_id", 2))
    pad_id = int(meta.get("pad_id", 1))

    dummy_ids = torch.full((1, seq_len), pad_id, dtype=torch.long)
    dummy_ids[0, 0] = cls_id
    dummy_ids[0, 1:12] = torch.arange(10, 21, dtype=torch.long)
    dummy_ids[0, 12] = sep_id
    dummy_mask = torch.zeros((1, seq_len), dtype=torch.long)
    dummy_mask[0, :13] = 1
    dummy_boxes = torch.zeros((1, seq_len, 6), dtype=torch.long)
    dummy_boxes[0, 1:12] = torch.tensor([100, 200, 400, 220, 300, 20], dtype=torch.long)

    fp32_path = out_dir / "ettin_2d.onnx"
    print(f"Exporting FP32 ONNX (opset {opset}) to {fp32_path}...")
    batch_dim = torch.export.Dim("batch", min=1, max=16)
    seq_dim = torch.export.Dim("seq", min=8, max=4096)
    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask, dummy_boxes),
        str(fp32_path),
        input_names=["input_ids", "attention_mask", "bboxes"],
        output_names=["logits"],
        dynamic_shapes={
            "input_ids": {0: batch_dim, 1: seq_dim},
            "attention_mask": {0: batch_dim, 1: seq_dim},
            "bboxes": {0: batch_dim, 1: seq_dim},
        },
        opset_version=opset,
        dynamo=True,
        external_data=False,
    )
    # Strip PyTorch 2.6 dynamo SplitToSequence/SequenceAt/CastLike CPU fallbacks and clamp IR <= 10.
    from scripts.optimize_onnx import remove_cpu_fallbacks

    exported_proto = onnx.load(str(fp32_path))
    exported_proto, cleanup_stats = remove_cpu_fallbacks(exported_proto)
    print(f"ONNX graph cleanup: {cleanup_stats}")
    onnx.save(exported_proto, str(fp32_path))
    onnx.checker.check_model(str(fp32_path))

    # Verify numerical parity and finiteness across all runtime bucket lengths.
    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    for test_len in DEFAULT_BUCKETS:
        active = min(test_len - 1, 600)
        t_ids = torch.full((1, test_len), pad_id, dtype=torch.long)
        t_ids[0, 0] = cls_id
        t_ids[0, 1:active] = torch.arange(100, 100 + active - 1, dtype=torch.long)
        t_ids[0, active] = sep_id
        t_mask = torch.zeros((1, test_len), dtype=torch.long)
        t_mask[0, : active + 1] = 1
        t_boxes = torch.zeros((1, test_len, 6), dtype=torch.long)
        t_boxes[0, 1:active] = torch.tensor([50, 120, 320, 140, 270, 20], dtype=torch.long)

        with torch.no_grad():
            pt_out = model(t_ids, t_mask, t_boxes).numpy()
        (ort_out,) = sess.run(
            ["logits"],
            {
                "input_ids": t_ids.numpy(),
                "attention_mask": t_mask.numpy(),
                "bboxes": t_boxes.numpy(),
            },
        )
        if not np.isfinite(ort_out).all():
            raise RuntimeError(f"ONNX FP32 produced non-finite logits at L={test_len}")
        max_diff = float(np.max(np.abs(pt_out[:, : active + 1] - ort_out[:, : active + 1])))
        print(f"FP32 parity check (L={test_len}): max_abs_diff={max_diff:.6f}")
        if max_diff > 1e-3:
            raise RuntimeError(f"ONNX FP32 parity failed at L={test_len}: {max_diff}")

    if make_fp16 or fp16_as_primary:
        fp16_path = out_dir / "ettin_2d_fp16.onnx"
        print(f"Converting to GeGLU-safe mixed-FP16 ONNX at {fp16_path}...")
        _convert_onnx_fp16(fp32_path, fp16_path)
        avail = ort.get_available_providers()
        fp16_providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in avail
            else ["CPUExecutionProvider"]
        )
        sess16 = ort.InferenceSession(str(fp16_path), providers=fp16_providers)
        for test_len in DEFAULT_BUCKETS:
            for active in sorted({min(test_len - 1, 600), max(16, test_len // 2)}):
                t_ids = torch.full((1, test_len), pad_id, dtype=torch.long)
                t_ids[0, 0] = cls_id
                t_ids[0, 1:active] = torch.arange(100, 100 + active - 1, dtype=torch.long)
                t_ids[0, active] = sep_id
                t_mask = torch.zeros((1, test_len), dtype=torch.long)
                t_mask[0, : active + 1] = 1
                t_boxes = torch.zeros((1, test_len, 6), dtype=torch.long)
                t_boxes[0, 1:active] = torch.tensor([50, 120, 320, 140, 270, 20], dtype=torch.long)
                with torch.no_grad():
                    pt_ref = model(t_ids, t_mask, t_boxes).numpy()
                (ort16_out,) = sess16.run(
                    ["logits"],
                    {
                        "input_ids": t_ids.numpy(),
                        "attention_mask": t_mask.numpy(),
                        "bboxes": t_boxes.numpy(),
                    },
                )
                if not np.isfinite(ort16_out).all():
                    raise RuntimeError(
                        f"Mixed-FP16 ONNX produced non-finite logits at L={test_len} active={active}"
                    )
                diff16 = float(np.max(np.abs(pt_ref[:, : active + 1] - ort16_out[:, : active + 1])))
                print(
                    f"Mixed-FP16 parity check (L={test_len}, active={active}, {fp16_providers[0]}): max_abs_diff={diff16:.6f}"
                )
                if diff16 > 0.05:
                    raise RuntimeError(
                        f"Mixed-FP16 parity failed at L={test_len} active={active}: max_diff={diff16}"
                    )
        # Also verify batched multi-pane execution (B=4, L=512) with mixed padding lengths
        b_ids = torch.full((4, 512), pad_id, dtype=torch.long)
        b_mask = torch.zeros((4, 512), dtype=torch.long)
        b_boxes = torch.zeros((4, 512, 6), dtype=torch.long)
        for bi, alen in enumerate((64, 180, 340, 510)):
            b_ids[bi, 0] = cls_id
            b_ids[bi, 1:alen] = torch.arange(100, 100 + alen - 1, dtype=torch.long)
            b_ids[bi, alen] = sep_id
            b_mask[bi, : alen + 1] = 1
            b_boxes[bi, 1:alen] = torch.tensor([50, 120, 320, 140, 270, 20], dtype=torch.long)
        (b_out,) = sess16.run(
            ["logits"],
            {"input_ids": b_ids.numpy(), "attention_mask": b_mask.numpy(), "bboxes": b_boxes.numpy()},
        )
        if not np.isfinite(b_out).all() or b_out.shape != (4, 512):
            raise RuntimeError(f"Mixed-FP16 batched (4,512) check failed: shape={b_out.shape}")
        if fp16_as_primary:
            fp16_path.replace(fp32_path)
            print(f"Replaced primary {fp32_path.name} with verified mixed-FP16 ONNX ({fp32_path.stat().st_size / 1e6:.1f} MB)")

    # Copy tokenizer.json and write runtime meta.json + SHA256SUMS
    tok_src = ckpt_dir / "tokenizer.json"
    if tok_src.is_file():
        shutil.copy2(tok_src, out_dir / "tokenizer.json")
    runtime_meta = {
        "backbone": meta.get("backbone", "jhu-clsp/ettin-encoder-32m"),
        "precision": "mixed_fp16" if fp16_as_primary else "fp32",
        "threshold": float(meta.get("threshold", 0.35)),
        "buckets": list(meta.get("buckets", DEFAULT_BUCKETS)),
        "cls_id": cls_id,
        "sep_id": sep_id,
        "pad_id": pad_id,
        "newline_id": int(meta.get("newline_id", sep_id)),
    }
    (out_dir / "meta.json").write_text(json.dumps(runtime_meta, indent=2), encoding="utf-8")
    sums = []
    for fname in ("ettin_2d.onnx", "ettin_2d_fp16.onnx", "tokenizer.json", "meta.json"):
        p = out_dir / fname
        if p.is_file():
            sums.append(f"{_sha256_file(p)}  {fname}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"Export bundle ready in {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Export Ettin2D checkpoint to ONNX")
    parser.add_argument("--ckpt", type=Path, required=True, help="Trained checkpoint directory")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for ONNX bundle")
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--fp16", action="store_true", help="Also emit GeGLU-safe mixed-FP16 ONNX")
    parser.add_argument("--fp16-only", action="store_true", help="Ship verified GeGLU-safe mixed-FP16 as primary ettin_2d.onnx")
    args = parser.parse_args()
    export_checkpoint(
        args.ckpt,
        args.out,
        opset=args.opset,
        make_fp16=args.fp16,
        fp16_as_primary=args.fp16_only,
    )


if __name__ == "__main__":
    main()
