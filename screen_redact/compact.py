"""Add TopK(1) and FP16 static-shape specialization to en_PP-OCRv5_rec_mobile.onnx,
and GPU uint8 NHWC->NCHW normalization + static-shape specialization to ch_PP-OCRv5_det_mobile.onnx.
"""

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
            ("name", 3, "STRING"),
            ("op_type", 4, "STRING"),
            ("attribute", 5, "*Attribute"),
        ],
        "Attribute": [
            ("name", 1, "STRING"),
            ("i", 3, "INT64"),
            ("ints", 8, "*INT64"),
            ("type", 20, "INT32"),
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


def specialize_u8_dynamic(
    data: bytes,
    *,
    in_name: str = "sr_bgr_u8",
    height: int | None = None,
) -> bytes:
    """Rewrite an NCHW FP32 image model to accept dynamic uint8 NHWC `(batch, H, W, 3)`.

    Normalizes `(uint8 / 127.5) - 1.0` and transposes NHWC->NCHW directly on GPU inside
    TensorRT FP16, eliminating CPU `blobFromImage` / `cv2.LUT` + 4x PCIe upload overhead.
    """
    model = schema().FromString(data)
    graph = model.graph
    (entry,) = graph.input
    orig_in = entry.name
    entry.name = in_name
    entry.type.tensor.elem_type = 2  # TensorProto.UINT8
    dims = entry.type.tensor.shape.dim
    if len(dims) != 4:
        raise ValueError("Unexpected image model input rank")

    for d in dims:
        d.ClearField("size")
        d.ClearField("param")
    dims[0].param = "batch"
    if height is not None:
        dims[1].size = height
    else:
        dims[1].param = "height"
    dims[2].param = "width"
    dims[3].size = 3

    graph.initializer.add(name="sr_u8_scale", dims=[1], data_type=1, values=[1.0 / 127.5])
    graph.initializer.add(name="sr_u8_bias", dims=[1], data_type=1, values=[-1.0])

    existing_raw = [n.SerializeToString() for n in graph.node]
    del graph.node[:]

    n_cast = graph.node.add(
        op_type="Cast", name="sr_u8_cast", input=[in_name], output=["sr_u8_f32"]
    )
    n_cast.attribute.add(name="to", i=1, type=2)

    n_tr = graph.node.add(
        op_type="Transpose", name="sr_nhwc_nchw", input=["sr_u8_f32"], output=["sr_nchw"]
    )
    n_tr.attribute.add(name="perm", ints=[0, 3, 1, 2], type=7)

    graph.node.add(
        op_type="Mul",
        name="sr_scale",
        input=["sr_nchw", "sr_u8_scale"],
        output=["sr_scaled"],
    )
    graph.node.add(
        op_type="Add",
        name="sr_shift",
        input=["sr_scaled", "sr_u8_bias"],
        output=[orig_in],
    )

    for raw_n in existing_raw:
        graph.node.add().ParseFromString(raw_n)

    return model.SerializeToString()


def specialize_det_u8(data: bytes, batch: int, height: int, width: int) -> bytes:
    """Fix detector input to uint8 (batch, height, width, 3) and normalize on GPU.

    Eliminates CPU `cv2.dnn.blobFromImage` (8+ ms at 1600x928) and cuts PCIe upload 4x
    while keeping all detector weights and activations in exact FP32.
    """
    model = schema().FromString(data)
    graph = model.graph
    (entry,) = graph.input
    orig_in = entry.name
    entry.name = "sr_bgr_u8"
    entry.type.tensor.elem_type = 2  # TensorProto.UINT8
    dims = entry.type.tensor.shape.dim
    if len(dims) != 4:
        raise ValueError("Unexpected detector input rank")
    for d, n in zip(dims, [batch, height, width, 3], strict=True):
        d.ClearField("param")
        d.size = n

    graph.initializer.add(name="sr_det_scale", dims=[1], data_type=1, values=[1.0 / 127.5])
    graph.initializer.add(name="sr_det_bias", dims=[1], data_type=1, values=[-1.0])

    existing_raw = [n.SerializeToString() for n in graph.node]
    del graph.node[:]

    n_cast = graph.node.add(
        op_type="Cast", name="sr_u8_cast", input=["sr_bgr_u8"], output=["sr_u8_f32"]
    )
    n_cast.attribute.add(name="to", i=1, type=2)

    n_tr = graph.node.add(
        op_type="Transpose", name="sr_nhwc_nchw", input=["sr_u8_f32"], output=["sr_nchw"]
    )
    n_tr.attribute.add(name="perm", ints=[0, 3, 1, 2], type=7)

    graph.node.add(
        op_type="Mul",
        name="sr_scale",
        input=["sr_nchw", "sr_det_scale"],
        output=["sr_scaled"],
    )
    graph.node.add(
        op_type="Add",
        name="sr_shift",
        input=["sr_scaled", "sr_det_bias"],
        output=[orig_in],
    )

    for raw_n in existing_raw:
        graph.node.add().ParseFromString(raw_n)

    return model.SerializeToString()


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
