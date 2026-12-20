"""Export trained Ettin2DForPII checkpoint to FP32 + FP16 ONNX and verify numerical parity."""

from __future__ import annotations

import argparse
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
    """Convert ONNX model to FP16 keeping LayerNorm/Softmax/ReduceMean in FP32 for numerical safety."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(str(fp32_path))
    fp16_model = convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=[
            "ArrayFeatureExtractor",
            "Binarizer",
            "CastMap",
            "CategoryMapper",
            "DictVectorizer",
            "FeatureVectorizer",
            "Imputer",
            "LabelEncoder",
            "LinearClassifier",
            "LinearRegressor",
            "Normalizer",
            "OneHotEncoder",
            "RandomUniformLike",
            "SVMClassifier",
            "SVMRegressor",
            "Scaler",
            "TreeEnsembleClassifier",
            "TreeEnsembleRegressor",
            "ZipMap",
            "Softmax",
            "LayerNormalization",
            "SimplifiedLayerNormalization",
            "SkipLayerNormalization",
            "ReduceMean",
            "Pow",
            "Sqrt",
            "Where",
            "Range",
            "TopK",
        ],
    )
    fp16_model.ir_version = min(fp16_model.ir_version, 10)
    onnx.save(fp16_model, str(fp16_path))


def export_checkpoint(
    ckpt_dir: Path,
    out_dir: Path,
    *,
    opset: int = 18,
    make_fp16: bool = False,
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

    if make_fp16:
        fp16_path = out_dir / "ettin_2d_fp16.onnx"
        print(f"Converting to FP16 ONNX at {fp16_path}...")
        _convert_onnx_fp16(fp32_path, fp16_path)
        sess16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
        (ort16_out,) = sess16.run(
            ["logits"],
            {
                "input_ids": dummy_ids.numpy(),
                "attention_mask": dummy_mask.numpy(),
                "bboxes": dummy_boxes.numpy(),
            },
        )
        with torch.no_grad():
            pt_ref = model(dummy_ids, dummy_mask, dummy_boxes).numpy()
        diff16 = float(np.max(np.abs(pt_ref[:, :13] - ort16_out[:, :13])))
        print(f"FP16 parity check (L={seq_len}): max_abs_diff={diff16:.6f}")
        if not np.isfinite(ort16_out).all() or diff16 > 0.15:
            raise RuntimeError(f"ONNX FP16 parity failed: max_diff={diff16}")

    # Copy tokenizer.json and write runtime meta.json
    tok_src = ckpt_dir / "tokenizer.json"
    if tok_src.is_file():
        shutil.copy2(tok_src, out_dir / "tokenizer.json")
    runtime_meta = {
        "backbone": meta.get("backbone", "jhu-clsp/ettin-encoder-32m"),
        "threshold": float(meta.get("threshold", 0.35)),
        "buckets": list(meta.get("buckets", DEFAULT_BUCKETS)),
        "cls_id": cls_id,
        "sep_id": sep_id,
        "pad_id": pad_id,
        "newline_id": int(meta.get("newline_id", sep_id)),
    }
    (out_dir / "meta.json").write_text(json.dumps(runtime_meta, indent=2), encoding="utf-8")
    print(f"Export bundle ready in {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Export Ettin2D checkpoint to ONNX")
    parser.add_argument("--ckpt", type=Path, required=True, help="Trained checkpoint directory")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for ONNX bundle")
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--fp16", action="store_true", help="Also emit experimental FP16 ONNX (warning: ModernBERT GeGLU can overflow FP16 on long sequences)")
    args = parser.parse_args()
    export_checkpoint(args.ckpt, args.out, opset=args.opset, make_fp16=args.fp16)


if __name__ == "__main__":
    main()
