"""ONNX graph optimizer for Ettin2D (zero-Memcpy CUDA Split + safe mixed-FP16).

PyTorch 2.6 dynamo ONNX export lowers ModernBERT's `x.chunk(2, dim=-1)` in GeGLU MLP
layers into `SplitToSequence` + `SequenceAt`, which have no CUDA kernel in ONNX Runtime
1.20.2 and force 42 GPU<->CPU Memcpy nodes per forward pass.

This pass performs two clean graph rewrites without retraining:
  1. `remove_cpu_fallbacks(model)`:
     - Replaces every `SplitToSequence(x, chunk, axis=-1)` + `SequenceAt(seq, 0..k-1)`
       with a single native CUDA `Split(x, [chunk, ...], axis=-1)`.
     - Replaces every `CastLike(x, ref)` with an explicit `Cast(x, to=ref_dtype)` so
       ORT constant-folding runs cleanly with zero warnings.
     - Clamps `ir_version <= 10` for ORT 1.20.x compatibility.
  2. `convert_safe_fp16(model, keep_geglu_fp32=True)`:
     - Replaces `-3.4028e38` (`float32.min` attention-mask sentinel) with `-10000.0` so
       FP16 conversion never produces `-inf` -> `NaN` in padded softmax rows.
     - Converts weights and compute to FP16 while keeping `LayerNormalization`, `Softmax`,
       `Erf`, `Div`, `Where`, and (optionally) GeGLU gate products + final head in FP32.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _extract_const_map(graph: onnx.GraphProto) -> dict[str, np.ndarray]:
    consts: dict[str, np.ndarray] = {}
    for init in graph.initializer:
        consts[init.name] = numpy_helper.to_array(init)
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    consts[node.output[0]] = numpy_helper.to_array(attr.t)
    return consts


def _extract_dtype_map(graph: onnx.GraphProto) -> dict[str, int]:
    dtypes: dict[str, int] = {}
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type:
            dtypes[vi.name] = vi.type.tensor_type.elem_type
    for init in graph.initializer:
        dtypes[init.name] = init.data_type
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    dtypes[node.output[0]] = attr.t.data_type
        elif node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to":
                    dtypes[node.output[0]] = attr.i
        elif node.op_type in ("Shape", "Range"):
            dtypes[node.output[0]] = TensorProto.INT64
    return dtypes


def remove_cpu_fallbacks(model: onnx.ModelProto) -> tuple[onnx.ModelProto, dict[str, int]]:
    """Replace SplitToSequence+SequenceAt with native Split and CastLike with Cast."""
    graph = model.graph
    consts = _extract_const_map(graph)
    dtypes = _extract_dtype_map(graph)

    # Index SequenceAt consumers of every SplitToSequence output.
    s2s_consumers: dict[str, list[tuple[int, onnx.NodeProto]]] = {}
    sa_nodes_to_drop: set[int] = set()
    for idx, node in enumerate(graph.node):
        if node.op_type == "SequenceAt" and len(node.input) >= 2:
            seq_name = node.input[0]
            pos_arr = consts.get(node.input[1])
            if pos_arr is not None and pos_arr.size == 1:
                s2s_consumers.setdefault(seq_name, []).append((int(pos_arr.reshape(-1)[0]), node))
                sa_nodes_to_drop.add(idx)

    new_nodes: list[onnx.NodeProto] = []
    added_split_inits: dict[str, onnx.TensorProto] = {}
    replaced_s2s = 0
    replaced_castlike = 0

    for idx, node in enumerate(graph.node):
        if idx in sa_nodes_to_drop:
            continue

        if node.op_type == "SplitToSequence":
            seq_out = node.output[0]
            consumers = s2s_consumers.get(seq_out, [])
            if not consumers:
                new_nodes.append(node)
                continue
            consumers.sort(key=lambda item: item[0])
            expected_indices = list(range(len(consumers)))
            if [c[0] for c in consumers] != expected_indices:
                raise RuntimeError(
                    f"Non-contiguous SequenceAt indices for {node.name}: {[c[0] for c in consumers]}"
                )

            axis = 0
            for attr in node.attribute:
                if attr.name == "axis":
                    axis = int(attr.i)

            split_inputs = [node.input[0]]
            if len(node.input) >= 2 and node.input[1]:
                chunk_arr = consts.get(node.input[1])
                if chunk_arr is None:
                    raise RuntimeError(f"Dynamic split length unsupported for {node.name}")
                if chunk_arr.ndim == 0 or chunk_arr.size == 1:
                    chunk_sz = int(chunk_arr.reshape(-1)[0])
                    split_vec = np.array([chunk_sz] * len(consumers), dtype=np.int64)
                else:
                    split_vec = chunk_arr.astype(np.int64).reshape(-1)
                init_name = f"sr_split_{'_'.join(str(v) for v in split_vec)}"
                if init_name not in added_split_inits:
                    added_split_inits[init_name] = numpy_helper.from_array(split_vec, name=init_name)
                split_inputs.append(init_name)

            split_outputs = [c[1].output[0] for c in consumers]
            split_node = helper.make_node(
                "Split",
                inputs=split_inputs,
                outputs=split_outputs,
                name=f"sr_Split_{replaced_s2s}",
                axis=axis,
            )
            new_nodes.append(split_node)
            replaced_s2s += 1
            continue

        if node.op_type == "CastLike":
            target_dt = dtypes.get(node.input[1])
            if target_dt is not None:
                cast_node = helper.make_node(
                    "Cast",
                    inputs=[node.input[0]],
                    outputs=list(node.output),
                    name=f"sr_Cast_{replaced_castlike}",
                    to=int(target_dt),
                )
                dtypes[node.output[0]] = int(target_dt)
                new_nodes.append(cast_node)
                replaced_castlike += 1
                continue

        new_nodes.append(node)

    del graph.node[:]
    graph.node.extend(new_nodes)
    for init in added_split_inits.values():
        graph.initializer.append(init)

    # Prune dead Constant nodes that were only feeding dropped SplitToSequence/SequenceAt.
    used_inputs: set[str] = {out.name for out in graph.output}
    for node in graph.node:
        used_inputs.update(node.input)
    pruned_nodes = [
        n for n in graph.node if not (n.op_type == "Constant" and n.output[0] not in used_inputs)
    ]
    pruned_consts = len(graph.node) - len(pruned_nodes)
    del graph.node[:]
    graph.node.extend(pruned_nodes)

    model.ir_version = min(model.ir_version, 10)
    stats = {
        "replaced_split_to_sequence": replaced_s2s,
        "replaced_castlike": replaced_castlike,
        "pruned_constants": pruned_consts,
    }
    return model, stats


def normalize_float_constants(model: onnx.ModelProto) -> int:
    """Convert Constant(value_float / value_floats) to TensorProto `value` for clean FP16 pass."""
    converted = 0
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for idx, attr in enumerate(node.attribute):
            if attr.name == "value_float":
                arr = np.array(attr.f, dtype=np.float32)
                new_attr = helper.make_attribute("value", numpy_helper.from_array(arr))
                node.attribute[idx].CopyFrom(new_attr)
                converted += 1
            elif attr.name == "value_floats":
                arr = np.array(list(attr.floats), dtype=np.float32)
                new_attr = helper.make_attribute("value", numpy_helper.from_array(arr))
                node.attribute[idx].CopyFrom(new_attr)
                converted += 1
    return converted


def clamp_mask_sentinels(model: onnx.ModelProto, limit: float = 10000.0) -> int:
    """Replace extreme FP32 attention-mask sentinels (e.g., -3.4e38) with -limit for FP16 safety."""
    clamped = 0
    # PyTorch 2.6 dynamo stores scalar `torch.finfo(float32).min` in `graph.initializer`!
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        if np.issubdtype(arr.dtype, np.floating) and arr.size <= 16 and np.any(np.abs(arr) > limit):
            new_arr = np.clip(arr, -limit, limit).astype(arr.dtype)
            init.CopyFrom(numpy_helper.from_array(new_arr, name=init.name))
            clamped += 1
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name != "value":
                continue
            arr = numpy_helper.to_array(attr.t)
            if np.issubdtype(arr.dtype, np.floating) and arr.size <= 16 and np.any(np.abs(arr) > limit):
                new_arr = np.clip(arr, -limit, limit).astype(arr.dtype)
                attr.t.CopyFrom(numpy_helper.from_array(new_arr))
                clamped += 1
    return clamped


def _topo_sort_graph(graph: onnx.GraphProto) -> None:
    """Topologically sort nodes in `graph` so onnx.checker passes after Cast insertion."""
    from collections import deque

    available: set[str] = {i.name for i in graph.input} | {i.name for i in graph.initializer}
    available.add("")
    nodes = list(graph.node)
    producer: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        for out in node.output:
            if out:
                producer[out] = idx

    in_deg = [0] * len(nodes)
    dependents: list[list[int]] = [[] for _ in range(len(nodes))]
    for idx, node in enumerate(nodes):
        seen_parents: set[int] = set()
        for inp in node.input:
            if inp in available:
                continue
            p = producer.get(inp)
            if p is not None and p not in seen_parents:
                seen_parents.add(p)
                in_deg[idx] += 1
                dependents[p].append(idx)

    q = deque(i for i, d in enumerate(in_deg) if d == 0)
    ordered: list[onnx.NodeProto] = []
    while q:
        u = q.popleft()
        ordered.append(nodes[u])
        for v in dependents[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)

    if len(ordered) != len(nodes):
        raise RuntimeError(f"Cycle detected during topo sort ({len(ordered)}/{len(nodes)})")
    del graph.node[:]
    graph.node.extend(ordered)


def convert_safe_fp16(
    model: onnx.ModelProto,
    *,
    keep_geglu_fp32: bool = True,
) -> onnx.ModelProto:
    """Convert ONNX model to mixed FP16 while preventing ModernBERT attention/RoPE/GeGLU overflow."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    normed = normalize_float_constants(model)
    clamped = clamp_mask_sentinels(model, limit=10000.0)
    print(
        f"Normalized {normed} value_float Constant(s); clamped {clamped} extreme sentinel(s) to +/-10000.0"
    )

    op_block_list = [
        "LayerNormalization",
        "SimplifiedLayerNormalization",
        "SkipLayerNormalization",
        "Softmax",
        "Erf",
        "Div",
        "Pow",
        "Sqrt",
        "ReduceMean",
        "Where",
        "Range",
        "TopK",
        "Cos",
        "Sin",
        "Cast",
    ]
    # Keep RoPE inv_freq multiplications in FP32 so long-range theta=160000 frequencies stay exact.
    node_block_list: list[str] = [
        n.name
        for n in model.graph.node
        if n.name and any("rotary_emb" in inp for inp in n.input)
    ]
    if keep_geglu_fp32:
        # Keep every GeGLU gate Mul (consumer of `gelu` output right after Erf block)
        # plus the final classifier MatMul/Add in FP32 so logits stay full precision.
        erf_outputs: set[str] = set()
        for node in model.graph.node:
            if node.op_type == "Erf":
                erf_outputs.add(node.output[0])
        geglu_tensors = set(erf_outputs)
        for _ in range(4):
            for node in model.graph.node:
                if node.op_type in ("Add", "Mul") and any(i in geglu_tensors for i in node.input):
                    if node.name and node.name not in node_block_list:
                        node_block_list.append(node.name)
                    geglu_tensors.update(node.output)
        for node in model.graph.node[-6:]:
            if node.name and node.name not in node_block_list:
                node_block_list.append(node.name)

    fp16_model = convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=op_block_list,
        node_block_list=node_block_list or None,
    )
    _topo_sort_graph(fp16_model.graph)
    fp16_model.ir_version = min(fp16_model.ir_version, 10)
    return fp16_model


def main():
    parser = argparse.ArgumentParser(description="Optimize Ettin2D ONNX for RTX 3090 CUDA")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-fp32", type=Path, default=None)
    parser.add_argument("--out-safe-fp16", type=Path, default=None)
    parser.add_argument("--out-fast-fp16", type=Path, default=None)
    args = parser.parse_args()

    base = onnx.load(str(args.input))
    clean_fp32, stats = remove_cpu_fallbacks(base)
    print("Graph cleanup stats:", stats)
    onnx.checker.check_model(clean_fp32)

    if args.out_fp32 is not None:
        args.out_fp32.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(clean_fp32, str(args.out_fp32))
        print(f"Saved clean FP32 -> {args.out_fp32} ({args.out_fp32.stat().st_size / 1e6:.1f} MB)")

    if args.out_safe_fp16 is not None:
        m = onnx.ModelProto()
        m.CopyFrom(clean_fp32)
        safe16 = convert_safe_fp16(m, keep_geglu_fp32=True)
        onnx.checker.check_model(safe16)
        args.out_safe_fp16.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(safe16, str(args.out_safe_fp16))
        print(f"Saved safe FP16 -> {args.out_safe_fp16} ({args.out_safe_fp16.stat().st_size / 1e6:.1f} MB)")

    if args.out_fast_fp16 is not None:
        m = onnx.ModelProto()
        m.CopyFrom(clean_fp32)
        fast16 = convert_safe_fp16(m, keep_geglu_fp32=False)
        onnx.checker.check_model(fast16)
        args.out_fast_fp16.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(fast16, str(args.out_fast_fp16))
        print(f"Saved fast FP16 -> {args.out_fast_fp16} ({args.out_fast_fp16.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
