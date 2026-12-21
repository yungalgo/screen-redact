"""Export Ettin2DForPII to verified GeGLU-safe mixed-FP16 / FP32 ONNX + SHA256SUMS."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import deque
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import helper, numpy_helper

from screen_redact.encoding import DEFAULT_BUCKETS

from .model import Ettin2DForPII

_FP32_OPS = [
    "LayerNormalization", "SimplifiedLayerNormalization", "SkipLayerNormalization",
    "Softmax", "Erf", "Div", "Pow", "Sqrt", "ReduceMean", "Where", "Range", "TopK", "Cos", "Sin", "Cast",
]


def clamp_mask_sentinels(model: onnx.ModelProto, limit: float = 10000.0) -> int:
    """Clamp extreme FP32 attention-mask sentinels (-3.4e38) in BOTH initializers and Constants."""
    clamped = 0
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        if np.issubdtype(arr.dtype, np.floating) and arr.size <= 16 and np.any(np.abs(arr) > limit):
            init.CopyFrom(numpy_helper.from_array(np.clip(arr, -limit, limit).astype(arr.dtype), name=init.name))
            clamped += 1
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for idx, attr in enumerate(node.attribute):
            if attr.name in ("value_float", "value_floats"):
                arr = np.array(attr.f if attr.name == "value_float" else list(attr.floats), dtype=np.float32)
                node.attribute[idx].CopyFrom(helper.make_attribute("value", numpy_helper.from_array(arr)))
                attr = node.attribute[idx]
            if attr.name == "value":
                arr = numpy_helper.to_array(attr.t)
                if np.issubdtype(arr.dtype, np.floating) and arr.size <= 16 and np.any(np.abs(arr) > limit):
                    attr.t.CopyFrom(numpy_helper.from_array(np.clip(arr, -limit, limit).astype(arr.dtype)))
                    clamped += 1
    return clamped


def _topo_sort_graph(graph: onnx.GraphProto) -> None:
    avail = {i.name for i in graph.input} | {i.name for i in graph.initializer} | {""}
    nodes = list(graph.node)
    prod = {out: idx for idx, n in enumerate(nodes) for out in n.output if out}
    in_deg, deps = [0] * len(nodes), [[] for _ in range(len(nodes))]
    for idx, n in enumerate(nodes):
        for p in {prod[inp] for inp in n.input if inp not in avail and inp in prod}:
            in_deg[idx] += 1
            deps[p].append(idx)
    q = deque(i for i, d in enumerate(in_deg) if d == 0)
    ordered: list[onnx.NodeProto] = []
    while q:
        u = q.popleft()
        ordered.append(nodes[u])
        for v in deps[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)
    if len(ordered) != len(nodes):
        raise RuntimeError("Cycle detected during ONNX topo sort")
    del graph.node[:]
    graph.node.extend(ordered)


def convert_safe_fp16(model: onnx.ModelProto, *, keep_geglu_fp32: bool = True) -> onnx.ModelProto:
    """Convert ONNX graph to mixed FP16 while preventing ModernBERT attention/RoPE/GeGLU overflow."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    clamp_mask_sentinels(model, limit=10000.0)
    node_block = [n.name for n in model.graph.node if n.name and any("rotary_emb" in i for i in n.input)]
    if keep_geglu_fp32:
        geglu = {n.output[0] for n in model.graph.node if n.op_type == "Erf"}
        for _ in range(4):
            for n in model.graph.node:
                if n.op_type in ("Add", "Mul") and any(i in geglu for i in n.input):
                    if n.name and n.name not in node_block:
                        node_block.append(n.name)
                    geglu.update(n.output)
        node_block.extend(n.name for n in model.graph.node[-6:] if n.name and n.name not in node_block)
    fp16 = convert_float_to_float16(model, keep_io_types=True, op_block_list=_FP32_OPS, node_block_list=node_block or None)
    _topo_sort_graph(fp16.graph)
    fp16.ir_version = min(fp16.ir_version, 10)
    return fp16


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_parity(model: Ettin2DForPII, onnx_path: Path, sids: tuple[int, int, int], *, tol: float, providers: list[str], check_padded: bool = False):
    cls_id, sep_id, pad_id = sids
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    for test_len in DEFAULT_BUCKETS:
        actives = sorted({min(test_len - 1, 600), max(16, test_len // 2)}) if check_padded else [min(test_len - 1, 600)]
        for active in actives:
            t_ids = torch.full((1, test_len), pad_id, dtype=torch.long)
            t_ids[0, 0], t_ids[0, 1:active], t_ids[0, active] = cls_id, torch.arange(100, 100 + active - 1), sep_id
            t_mask = torch.zeros((1, test_len), dtype=torch.long)
            t_mask[0, : active + 1] = 1
            t_boxes = torch.zeros((1, test_len, 6), dtype=torch.long)
            t_boxes[0, 1:active] = torch.tensor([50, 120, 320, 140, 270, 20], dtype=torch.long)
            with torch.no_grad():
                pt = model(t_ids, t_mask, t_boxes).numpy()
            (ort_out,) = sess.run(["logits"], {"input_ids": t_ids.numpy(), "attention_mask": t_mask.numpy(), "bboxes": t_boxes.numpy()})
            if not np.isfinite(ort_out).all():
                raise RuntimeError(f"Non-finite ONNX logits at L={test_len} active={active}")
            diff = float(np.max(np.abs(pt[:, : active + 1] - ort_out[:, : active + 1])))
            if diff > tol:
                raise RuntimeError(f"Parity failed at L={test_len} active={active}: diff={diff}")
    # Verify batched multi-pane inference (4, 512) with mixed padding
    b_ids, b_mask, b_boxes = torch.full((4, 512), pad_id, dtype=torch.long), torch.zeros((4, 512), dtype=torch.long), torch.zeros((4, 512, 6), dtype=torch.long)
    for bi, alen in enumerate((64, 180, 340, 510)):
        b_ids[bi, 0], b_ids[bi, 1:alen], b_ids[bi, alen] = cls_id, torch.arange(100, 100 + alen - 1), sep_id
        b_mask[bi, : alen + 1] = 1
        b_boxes[bi, 1:alen] = torch.tensor([50, 120, 320, 140, 270, 20], dtype=torch.long)
    (b_out,) = sess.run(["logits"], {"input_ids": b_ids.numpy(), "attention_mask": b_mask.numpy(), "bboxes": b_boxes.numpy()})
    if not np.isfinite(b_out).all() or b_out.shape != (4, 512):
        raise RuntimeError(f"Batched (4,512) check failed: shape={b_out.shape}")


def export_checkpoint(ckpt_dir: Path, out_dir: Path, *, opset: int = 18, make_fp16: bool = False, fp16_as_primary: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = Ettin2DForPII.load_checkpoint(ckpt_dir, attn_implementation="eager", map_location="cpu")
    model.eval()
    cls_id, sep_id, pad_id = int(meta.get("cls_id", 0)), int(meta.get("sep_id", 2)), int(meta.get("pad_id", 1))
    d_ids = torch.full((1, 256), pad_id, dtype=torch.long)
    d_ids[0, 0], d_ids[0, 1:12], d_ids[0, 12] = cls_id, torch.arange(10, 21), sep_id
    d_mask = torch.zeros((1, 256), dtype=torch.long)
    d_mask[0, :13] = 1
    d_boxes = torch.zeros((1, 256, 6), dtype=torch.long)
    d_boxes[0, 1:12] = torch.tensor([100, 200, 400, 220, 300, 20], dtype=torch.long)

    fp32_path = out_dir / "ettin_2d.onnx"
    b_dim, s_dim = torch.export.Dim("batch", min=1, max=16), torch.export.Dim("seq", min=8, max=4096)
    torch.onnx.export(
        model, (d_ids, d_mask, d_boxes), str(fp32_path),
        input_names=["input_ids", "attention_mask", "bboxes"], output_names=["logits"],
        dynamic_shapes={"input_ids": {0: b_dim, 1: s_dim}, "attention_mask": {0: b_dim, 1: s_dim}, "bboxes": {0: b_dim, 1: s_dim}},
        opset_version=opset, dynamo=True, external_data=False,
    )
    proto = onnx.load(str(fp32_path))
    proto.ir_version = min(proto.ir_version, 10)
    onnx.save(proto, str(fp32_path))
    onnx.checker.check_model(str(fp32_path))
    _verify_parity(model, fp32_path, (cls_id, sep_id, pad_id), tol=1e-3, providers=["CPUExecutionProvider"])

    if make_fp16 or fp16_as_primary:
        fp16_path = out_dir / "ettin_2d_fp16.onnx"
        onnx.save(convert_safe_fp16(onnx.load(str(fp32_path))), str(fp16_path))
        provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
        _verify_parity(model, fp16_path, (cls_id, sep_id, pad_id), tol=0.05, providers=provs, check_padded=True)
        if fp16_as_primary:
            fp16_path.replace(fp32_path)

    if (tok_src := ckpt_dir / "tokenizer.json").is_file():
        shutil.copy2(tok_src, out_dir / "tokenizer.json")
    runtime_meta = {
        "backbone": meta.get("backbone", "jhu-clsp/ettin-encoder-32m"),
        "precision": "mixed_fp16" if fp16_as_primary else "fp32",
        "threshold": float(meta.get("threshold", 0.35)),
        "buckets": list(meta.get("buckets", DEFAULT_BUCKETS)),
        "cls_id": cls_id, "sep_id": sep_id, "pad_id": pad_id, "newline_id": int(meta.get("newline_id", sep_id)),
    }
    (out_dir / "meta.json").write_text(json.dumps(runtime_meta, indent=2), encoding="utf-8")
    sums = [f"{_sha256_file(p)}  {f}" for f in ("ettin_2d.onnx", "ettin_2d_fp16.onnx", "tokenizer.json", "meta.json") if (p := out_dir / f).is_file()]
    (out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="Export Ettin2D checkpoint to ONNX")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--opset", type=int, default=18)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--fp16-only", action="store_true")
    args = p.parse_args()
    export_checkpoint(args.ckpt, args.out, opset=args.opset, make_fp16=args.fp16, fp16_as_primary=args.fp16_only)


if __name__ == "__main__":
    main()
