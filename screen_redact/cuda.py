"""Fixed-shape FP16 CUDA graph runner for PP-OCRv5 mobile recognition."""

from __future__ import annotations

import numpy as np

from .compact import compact, specialize

WIDTHS = (128, 192, 320, 640, 1024)
ROWS = 8


class Graph:
    def __init__(self, ort, data: bytes, count: int, width: int):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        self.session = ort.InferenceSession(
            specialize(data, count, width),
            opts,
            providers=[
                (
                    "CUDAExecutionProvider",
                    {"cudnn_conv_algo_search": "HEURISTIC", "enable_cuda_graph": "1"},
                )
            ],
        )
        self.session.disable_fallback()
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("GPU session unavailable")
        self.shape = (count, 3, 48, width)
        self.value = ort.OrtValue.ortvalue_from_shape_and_type(
            self.shape, np.float16, "cuda", 0
        )
        self.binding = self.session.io_binding()
        self.binding.bind_ortvalue_input(self.session.get_inputs()[0].name, self.value)
        for item in self.session.get_outputs():
            self.binding.bind_output(item.name, "cuda", 0)

    def run(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if x.shape != self.shape or not x.flags.c_contiguous:
            raise RuntimeError("Unexpected graph input")
        if x.dtype != np.float16:
            raise ValueError("Unexpected input type")
        self.value.update_inplace(x)
        self.session.run_with_iobinding(self.binding)
        self.binding.synchronize_outputs()
        values, indices = self.binding.copy_outputs_to_cpu()
        if (
            values.shape != indices.shape
            or values.ndim != 3
            or values.shape[0] != len(x)
            or values.shape[2] != 1
        ):
            raise RuntimeError("Unexpected graph output")
        return values[:, :, 0].astype(np.float32), indices[:, :, 0]


class Reader:
    def __init__(self, ort, model: bytes):
        packed, self.classes = compact(model)
        self.engines = {
            (count, width): Graph(ort, packed, count, width)
            for count in (1, ROWS)
            for width in WIDTHS
        }
        self.meta = self.engines[1, WIDTHS[0]].session.get_modelmeta()

    def prime(self):
        for graph in self.engines.values():
            graph.run(np.zeros(graph.shape, dtype=np.float16))

    def run(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        width = batch.shape[-1]
        n = len(batch)
        if n > ROWS:
            raise ValueError("Bad batch")
        if 1 < n < min(ROWS, 2 + width // 128):
            answers = [self.engines[1, width].run(batch[i : i + 1]) for i in range(n)]
            parts = [np.concatenate(part, axis=0) for part in zip(*answers, strict=True)]
            return parts[0], parts[1]
        if 1 < n < ROWS:
            full = np.zeros((ROWS, *batch.shape[1:]), np.float16)
            full[:n] = batch
        else:
            full = batch
        prob, ids = self.engines[len(full), width].run(full)
        return prob[:n], ids[:n]
