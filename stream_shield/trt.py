"""TensorRT 10.x Execution Provider helpers, shared ORT session builder, & Windows GPU clock lock."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Self

_DLL_HANDLES: list[object] = []
_DLL_DIRS_ADDED = False
_TRT_OK: bool | None = None


def _run_quiet(cmd: list[str], timeout: int = 3) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, check=False)


class GpuClockLock:
    """Best-effort NVIDIA boost-clock lock during streaming & TRT build (restores on exit)."""

    def __init__(self) -> None:
        self._locked_gr = self._locked_mem = self._used_task = False

    def __enter__(self) -> Self:
        if sys.platform != "win32":
            return self
        with suppress(OSError, ValueError, subprocess.SubprocessError):
            q = _run_quiet(["nvidia-smi", "--query-gpu=clocks.max.gr,clocks.max.mem", "--format=csv,noheader,nounits"])
            if q.returncode != 0 or not q.stdout.strip():
                return self
            parts = [int(x.strip()) for x in q.stdout.splitlines()[0].split(",")]
            if len(parts) != 2 or min(parts) < 500:
                return self
            max_gr, max_mem = parts
            min_gr, min_mem = max(500, int(max_gr * 0.80)), max(500, int(max_mem * 0.90))
            self._locked_gr = _run_quiet(["nvidia-smi", "-lgc", f"{min_gr},{max_gr}"]).returncode == 0
            self._locked_mem = _run_quiet(["nvidia-smi", "-lmc", f"{min_mem},{max_mem}"]).returncode == 0
            if not self._locked_gr and _run_quiet(["schtasks", "/Run", "/TN", "StreamShieldGpuBoostOn"]).returncode == 0:
                deadline = time.monotonic() + 0.8
                while time.monotonic() < deadline:
                    gq = _run_quiet(["nvidia-smi", "--query-gpu=clocks.gr", "--format=csv,noheader,nounits"], timeout=2)
                    if gq.returncode == 0 and gq.stdout.strip() and int(gq.stdout.splitlines()[0].strip()) >= min(1000, min_gr):
                        break
                    time.sleep(0.05)
                self._used_task = True
        return self

    def __exit__(self, *_) -> None:
        with suppress(OSError, subprocess.SubprocessError):
            if self._used_task:
                _run_quiet(["schtasks", "/Run", "/TN", "StreamShieldGpuBoostOff"])
            if self._locked_gr:
                _run_quiet(["nvidia-smi", "-rgc"])
            if self._locked_mem:
                _run_quiet(["nvidia-smi", "-rmc"])


@contextmanager
def trt_build_clock_lock(cache_dir: Path):
    if any(cache_dir.glob("*.engine")):
        yield
        return
    with GpuClockLock():
        yield


def ensure_trt_dll_paths() -> None:
    global _DLL_DIRS_ADDED
    if _DLL_DIRS_ADDED or sys.platform != "win32":
        return
    _DLL_DIRS_ADDED = True
    roots = list(dict.fromkeys([Path(sys.prefix) / "Lib" / "site-packages", *(Path(p) for p in sys.path if p and p.endswith("site-packages"))]))
    cands = [
        d for sp in roots
        for d in (([sp / "tensorrt_libs"] if (sp / "tensorrt_libs").is_dir() else []) + ([sub / "bin" for sub in sorted((sp / "nvidia").iterdir()) if (sub / "bin").is_dir()] if (sp / "nvidia").is_dir() else []))
    ]
    parts, added = os.environ.get("PATH", "").split(os.pathsep), False
    for d in cands:
        s = str(d)
        if hasattr(os, "add_dll_directory"):
            with suppress(OSError):
                _DLL_HANDLES.append(os.add_dll_directory(s))
        if s not in parts:
            parts.insert(0, s)
            added = True
    if added:
        os.environ["PATH"] = os.pathsep.join(parts)


def trt_available(ort) -> bool:
    global _TRT_OK
    if os.environ.get("STREAM_SHIELD_NO_TRT", "").strip() == "1":
        return False
    if _TRT_OK is not None:
        return _TRT_OK
    ensure_trt_dll_paths()
    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        _TRT_OK = False
        return False
    try:
        ctypes.CDLL("nvinfer_10.dll" if sys.platform == "win32" else "libnvinfer.so.10")
        _TRT_OK = True
    except OSError:
        _TRT_OK = False
    return _TRT_OK


def trt_cache_dir(model_path: Path, subdir: str) -> Path:
    base = os.environ.get("STREAM_SHIELD_TRT_CACHE", "").strip()
    target = (Path(base) if base else (model_path.parent / ".trt_cache")) / subdir
    target.mkdir(parents=True, exist_ok=True)
    return target


def trt_provider_options(cache_dir: Path, *, min_shapes: str, opt_shapes: str, max_shapes: str, fp16: bool = True, opt_level: int = 2, workspace_mb: int = 2048) -> dict[str, object]:
    return {
        "device_id": 0, "trt_fp16_enable": fp16, "trt_max_workspace_size": workspace_mb * 1024 * 1024,
        "trt_engine_cache_enable": True, "trt_engine_cache_path": str(cache_dir), "trt_builder_optimization_level": opt_level,
        "trt_profile_min_shapes": min_shapes, "trt_profile_opt_shapes": opt_shapes, "trt_profile_max_shapes": max_shapes,
    }


def open_ort_session(
    model: bytes | str | Path,
    *,
    device: str,
    label: str,
    cuda_heuristic: bool = False,
    trt: tuple[Path, str, str, str, str, int] | None = None,
):
    """Unified ORT session builder for CUDA+TRT, CUDA, and CPU with strict fail-closed checks."""
    if device == "cuda":
        ensure_trt_dll_paths()
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1 if device == "cuda" else 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    src = str(model) if isinstance(model, Path) else model

    if device == "cpu":
        return ort.InferenceSession(src, opts, providers=["CPUExecutionProvider"])
    if device != "cuda":
        raise ValueError(f"Unsupported device: {device}")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(f"CUDA is required for live {label}")
    cuda_ep: object = ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}) if cuda_heuristic else "CUDAExecutionProvider"

    if trt is not None and trt_available(ort):
        model_path, subdir, mn, opt_s, mx, ws_mb = trt
        cache = trt_cache_dir(model_path, subdir)
        trt_opts = trt_provider_options(cache, min_shapes=mn, opt_shapes=opt_s, max_shapes=mx, fp16=True, opt_level=2, workspace_mb=ws_mb)
        with trt_build_clock_lock(cache):
            sess = ort.InferenceSession(src, opts, providers=[("TensorrtExecutionProvider", trt_opts), cuda_ep])
        if "TensorrtExecutionProvider" not in sess.get_providers():
            raise RuntimeError(f"TensorRT EP unavailable for {label}")
        return sess

    sess = ort.InferenceSession(src, opts, providers=[cuda_ep])
    sess.disable_fallback()
    if sess.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"GPU session unavailable for {label}")
    return sess
