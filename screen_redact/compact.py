"""Add TopK(1) and FP16 static-shape specialization to en_PP-OCRv5_rec_mobile.onnx."""

from __future__ import annotations

import numpy as np
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory


def schema():
    f = descriptor_pb2.FileDescriptorProto(name="recognizer.proto", syntax="proto2")
    kinds = descriptor_pb2.FieldDescriptorProto
    defs = {
        "Model": [("graph", 7, "Graph"), ("opset", 8, "*Opset")],
        "Opset": [("domain", 1, "STRING"), ("version", 2, "INT64")],
        "Graph": [
            ("node", 1, "*Node"),
            ("initializer", 5, "*Initializer"),
            ("input", 11, "*Value"),
            ("intermediate", 13, "*Value"),
            ("output", 12, "*Value"),
        ],
        "Node": [
            ("input", 1, "*STRING"),
            ("output", 2, "*STRING"),
            ("op_type", 4, "STRING"),
        ],
        "Initializer": [
            ("dims", 1, "*INT64"),
            ("data_type", 2, "INT32"),
            ("int64_data", 7, "*INT64"),
            ("raw", 9, "BYTES"),
            ("values", 4, "*FLOAT"),
            ("name", 8, "STRING"),
        ],
        "Value": [("name", 1, "STRING"), ("type", 2, "ValueType")],
        "ValueType": [("tensor", 1, "Tensor")],
        "Tensor": [("elem_type", 1, "INT32"), ("shape", 2, "Shape")],
        "Shape": [("dim", 1, "*Dim")],
        "Dim": [("size", 1, "INT64"), ("param", 2, "STRING")],
    }
    for name, fields in defs.items():
        msg = f.message_type.add(name=name)
        for field_name, number, kind in fields:
            item = msg.field.add(name=field_name, number=number)
            item.label = (
                kinds.LABEL_REPEATED if kind.startswith("*") else kinds.LABEL_OPTIONAL
            )
            kind = kind.lstrip("*")
            if kind in defs:
                item.type = kinds.TYPE_MESSAGE
                item.type_name = "." + kind
            else:
                item.type = getattr(kinds, "TYPE_" + kind)
    pool = descriptor_pool.DescriptorPool()
    pool.Add(f)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("Model"))


def compact(data: bytes) -> tuple[bytes, int]:
    model = schema().FromString(data)
    (version,) = [o.version for o in model.opset if o.domain in ("", "ai.onnx")]
    graph = model.graph
    (scores,) = graph.output
    shape = scores.type.tensor.shape.dim
    if version < 11 or len(shape) != 3 or scores.type.tensor.elem_type != 1:
        raise ValueError("Expected rank-three FP32 OCR output")
    classes = shape[2].size
    graph.initializer.add(name="sr_keep_one", dims=[1], data_type=7, int64_data=[1])
    graph.node.add(
        op_type="TopK",
        input=[scores.name, "sr_keep_one"],
        output=["sr_peak", "sr_index"],
    )
    scores.name = "sr_peak"
    shape[2].size = 1
    ids = graph.output.add()
    ids.CopyFrom(scores)
    ids.name = "sr_index"
    ids.type.tensor.elem_type = 7
    return model.SerializeToString(), classes


def specialize(packed: bytes, count: int, width: int) -> bytes:
    model = schema().FromString(packed)
    graph = model.graph
    (entry,) = graph.input
    dims = entry.type.tensor.shape.dim
    if (
        len(dims) != 4
        or dims[1].size != 3
        or (dims[2].size != 48 and not dims[2].param)
    ):
        raise ValueError("Unexpected OCR shape")
    for d, n in zip(dims, [count, 3, 48, width], strict=True):
        d.ClearField("param")
        d.size = n
    for tensor in graph.initializer:
        if tensor.data_type != 1:
            continue
        old = (
            np.frombuffer(tensor.raw, np.float32)
            if tensor.raw
            else np.asarray(tensor.values, np.float32)
        )
        new = old.astype(np.float16)
        if not np.isfinite(new).all() or new.size != np.prod(tensor.dims):
            raise ValueError("Invalid converted initializer")
        tensor.raw = new.tobytes()
        tensor.ClearField("values")
        tensor.data_type = 10
    for value in [entry, *graph.output, *graph.intermediate]:
        if value.type.tensor.elem_type == 1:
            value.type.tensor.elem_type = 10
    return model.SerializeToString()
