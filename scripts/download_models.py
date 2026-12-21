"""Download and SHA-256 verify all 3 Apache-2.0 ONNX models for screen-redact.

Fetches:
  1. ch_PP-OCRv5_det_mobile.onnx (4.6 MB, PaddleOCR v5 mobile text detector)
  2. en_PP-OCRv5_rec_mobile.onnx (7.8 MB, PaddleOCR v5 English mobile recognizer)
  3. ettin_2d/ (ettin_2d.onnx, tokenizer.json, meta.json, SHA256SUMS) from GitHub Releases
     (or an optional Hugging Face repo).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

from screen_redact.det import DET_MODEL, DET_SHA256
from screen_redact.rec import REC_MODEL, REC_SHA256

DET_URL = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx"
REC_URL = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx"

DEFAULT_RELEASE_BASE = "https://github.com/yungalgo/screen-redact/releases/download/v1.0.0"
CLASSIFIER_FILES = ("SHA256SUMS", "ettin_2d.onnx", "tokenizer.json", "meta.json")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dst: Path, expected_sha256: str | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and expected_sha256 and _sha256(dst) == expected_sha256:
        print(f"OK (cached): {dst.name}")
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"Downloading {dst.name} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "screen-redact-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    got = _sha256(tmp)
    if expected_sha256 and got != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch on {dst.name}: expected {expected_sha256}, got {got}")
    tmp.replace(dst)
    print(f"Verified {dst.name} ({dst.stat().st_size / 1e6:.1f} MB, sha256={got[:12]}...)")


def _parse_sha256sums(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            out[parts[1]] = parts[0].lower()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify screen-redact ONNX models")
    parser.add_argument("--out", type=Path, default=Path("models"), help="Target models directory")
    parser.add_argument(
        "--release-base",
        type=str,
        default=DEFAULT_RELEASE_BASE,
        help="Base URL for Ettin-2D classifier release assets (GitHub Release or HF resolve URL)",
    )
    parser.add_argument("--ocr-only", action="store_true", help="Download only PP-OCRv5 det + rec")
    args = parser.parse_args()

    out: Path = args.out
    _download(DET_URL, out / DET_MODEL, DET_SHA256)
    _download(REC_URL, out / REC_MODEL, REC_SHA256)

    if args.ocr_only:
        return

    base = args.release_base.rstrip("/")
    cls_dir = out / "ettin_2d"
    sums_path = cls_dir / "SHA256SUMS"
    _download(f"{base}/SHA256SUMS", sums_path)
    expected = _parse_sha256sums(sums_path)
    for fname in ("ettin_2d.onnx", "tokenizer.json", "meta.json"):
        _download(f"{base}/{fname}", cls_dir / fname, expected.get(fname))
    print(f"\nAll models ready in {out.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
