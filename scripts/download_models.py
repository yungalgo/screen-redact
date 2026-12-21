"""Download and SHA-256 verify all 3 Apache-2.0 ONNX models for screen-redact."""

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


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dst: Path, expected: str | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and expected and _sha256(dst) == expected:
        print(f"OK (cached): {dst.name}")
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"Downloading {dst.name} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "screen-redact-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    got = _sha256(tmp)
    if expected and got != expected:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch on {dst.name}: expected {expected}, got {got}")
    tmp.replace(dst)
    print(f"Verified {dst.name} ({dst.stat().st_size / 1e6:.1f} MB, sha256={got[:12]}...)")


def main() -> None:
    p = argparse.ArgumentParser(description="Download and verify screen-redact ONNX models")
    p.add_argument("--out", type=Path, default=Path("models"))
    p.add_argument("--release-base", type=str, default=DEFAULT_RELEASE_BASE)
    p.add_argument("--ocr-only", action="store_true")
    args = p.parse_args()

    _download(DET_URL, args.out / DET_MODEL, DET_SHA256)
    _download(REC_URL, args.out / REC_MODEL, REC_SHA256)
    if args.ocr_only:
        return
    base = args.release_base.rstrip("/")
    cls_dir = args.out / "ettin_2d"
    sums_p = cls_dir / "SHA256SUMS"
    _download(f"{base}/SHA256SUMS", sums_p)
    expected = {parts[1]: parts[0].lower() for ln in sums_p.read_text(encoding="utf-8").splitlines() if len(parts := ln.strip().split()) == 2}
    for fname in ("ettin_2d.onnx", "tokenizer.json", "meta.json"):
        _download(f"{base}/{fname}", cls_dir / fname, expected.get(fname))
    print(f"\nAll models ready in {args.out.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
