"""Auto-detected TensorRT 10.x Execution Provider helpers with graceful CUDA fallback."""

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


class GpuClockLock:
    """Best-effort NVIDIA boost-clock lock during streaming & TensorRT engine compilation.

    Prevents Windows NVIDIA PowerMizer from dropping clocks ~8-9x (e.g. 1950->210 MHz) during
    static screen dedup or low-duty-cycle typing (which otherwise causes 100-350ms P8 stalls).
    Tries direct `nvidia-smi -lgc/-lmc` first; if running non-elevated on Windows, falls back
    to the optional zero-UAC scheduled tasks (`ScreenRedactGpuBoostOn`/`Off`). Always restores
    default clocks on exit.
    """

    def __init__(self) -> None:
        self._locked_gr = False
        self._locked_mem = False
        self._used_task = False

    @staticmethod
    def _current_gr_clock() -> int:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.gr", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if q.returncode != 0 or not q.stdout.strip():
            return 0
        return int(q.stdout.splitlines()[0].strip())

    def __enter__(self) -> Self:
        if sys.platform != "win32":
            return self
        with suppress(OSError, ValueError, subprocess.SubprocessError):
            q = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=clocks.max.gr,clocks.max.mem",
                    "--format=csv,noheader,nounits",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if q.returncode != 0 or not q.stdout.strip():
                return self
            parts = [int(x.strip()) for x in q.stdout.splitlines()[0].split(",")]
            if len(parts) != 2 or parts[0] < 500 or parts[1] < 500:
                return self
            max_gr, max_mem = parts
            min_gr = max(500, int(max_gr * 0.80))
            min_mem = max(500, int(max_mem * 0.90))
            r_gr = subprocess.run(
                ["nvidia-smi", "-lgc", f"{min_gr},{max_gr}"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=3,
                check=False,
            )
            self._locked_gr = r_gr.returncode == 0
            r_mem = subprocess.run(
                ["nvidia-smi", "-lmc", f"{min_mem},{max_mem}"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=3,
                check=False,
            )
            self._locked_mem = r_mem.returncode == 0

            if not self._locked_gr:
                # Non-admin fallback: invoke optional zero-UAC boost scheduled task if installed.
                r_task = subprocess.run(
                    ["schtasks", "/Run", "/TN", "ScreenRedactGpuBoostOn"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=3,
                    check=False,
                )
                if r_task.returncode == 0:
                    deadline = time.monotonic() + 0.8
                    while time.monotonic() < deadline:
                        if self._current_gr_clock() >= min(1000, min_gr):
                            self._used_task = True
                            break
                        time.sleep(0.05)
                    if not self._used_task:
                        # Task launched cleanly; still schedule reset on exit.
                        self._used_task = True

            if not (self._locked_gr or self._used_task):
                print(
                    "Warning: GPU boost clock lock unavailable without Admin permissions; "
                    "NVIDIA PowerMizer P8 throttling may increase frame latency.",
                    file=sys.stderr,
                    flush=True,
                )
        return self

    def __exit__(self, *_) -> None:
        if self._used_task:
            with suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    ["schtasks", "/Run", "/TN", "ScreenRedactGpuBoostOff"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=3,
                    check=False,
                )
        if self._locked_gr:
            subprocess.run(
                ["nvidia-smi", "-rgc"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=3,
                check=False,
            )
        if self._locked_mem:
            subprocess.run(
                ["nvidia-smi", "-rmc"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=3,
                check=False,
            )


@contextmanager
def trt_build_clock_lock(cache_dir: Path):
    """Lock GPU clocks ONLY when compiling a fresh TensorRT engine (no cached .engine yet)."""
    if any(cache_dir.glob("*.engine")):
        yield
        return
    with GpuClockLock():
        yield


def ensure_trt_dll_paths() -> None:
    """Register bundled NVIDIA/TensorRT DLL directories on Windows before ORT loads TRT EP."""
    global _DLL_DIRS_ADDED
    if _DLL_DIRS_ADDED or sys.platform != "win32":
        return
    _DLL_DIRS_ADDED = True

    candidates: list[Path] = []
    # Check both sys.prefix (active venv) and onnxruntime's own site-packages root.
    site_roots: list[Path] = [Path(sys.prefix) / "Lib" / "site-packages"]
    for p in sys.path:
        if p and p.endswith("site-packages"):
            sp = Path(p)
            if sp not in site_roots:
                site_roots.append(sp)

    for sp in site_roots:
        trt_libs = sp / "tensorrt_libs"
        if trt_libs.is_dir():
            candidates.append(trt_libs)
        nvidia_dir = sp / "nvidia"
        if nvidia_dir.is_dir():
            for sub in sorted(nvidia_dir.iterdir()):
                bin_dir = sub / "bin"
                if bin_dir.is_dir():
                    candidates.append(bin_dir)

    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    added_path = False
    for d in candidates:
        s = str(d)
        if hasattr(os, "add_dll_directory"):
            try:
                _DLL_HANDLES.append(os.add_dll_directory(s))
            except OSError:
                pass
        if s not in path_parts:
            path_parts.insert(0, s)
            added_path = True
    if added_path:
        os.environ["PATH"] = os.pathsep.join(path_parts)


def trt_available(ort) -> bool:
    """Return True iff ORT TensorrtExecutionProvider and TensorRT 10 runtime DLLs are usable."""
    global _TRT_OK
    if os.environ.get("SCREEN_REDACT_NO_TRT", "").strip() == "1":
        return False
    if _TRT_OK is not None:
        return _TRT_OK

    ensure_trt_dll_paths()
    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        _TRT_OK = False
        return False

    lib_names = ("nvinfer_10.dll",) if sys.platform == "win32" else ("libnvinfer.so.10",)
    for lib in lib_names:
        try:
            ctypes.CDLL(lib)
            _TRT_OK = True
            return True
        except OSError:
            continue
    _TRT_OK = False
    return False


def trt_cache_dir(model_path: Path, subdir: str) -> Path:
    """Return persistent directory for cached TensorRT engines and timing caches."""
    base = os.environ.get("SCREEN_REDACT_TRT_CACHE", "").strip()
    root = Path(base) if base else (model_path.parent / ".trt_cache")
    target = root / subdir
    target.mkdir(parents=True, exist_ok=True)
    return target


def trt_provider_options(
    cache_dir: Path,
    *,
    min_shapes: str,
    opt_shapes: str,
    max_shapes: str,
    fp16: bool = True,
    opt_level: int = 2,
    workspace_mb: int = 2048,
) -> dict[str, object]:
    """Build standard ORT 1.20+ TensorrtExecutionProvider option dict with disk engine cache."""
    return {
        "device_id": 0,
        "trt_fp16_enable": fp16,
        "trt_max_workspace_size": workspace_mb * 1024 * 1024,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_dir),
        "trt_builder_optimization_level": opt_level,
        "trt_profile_min_shapes": min_shapes,
        "trt_profile_opt_shapes": opt_shapes,
        "trt_profile_max_shapes": max_shapes,
    }
