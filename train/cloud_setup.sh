#!/usr/bin/env bash
# End-to-end Linux GPU VM training & knowledge-distillation script (NVIDIA L4 / A10G / 3090+).
# Reproduces our stream-shield-32m model:
#   1. Generates synthetic developer/UI + NVIDIA Nemotron-PII corpus (strict 2-category policy)
#   2. Trains Ettin-68M 2D teacher (optional if DISTILL=0)
#   3. Distills stream-shield-32m student (Ettin-32M + 2D BBox embeddings) from the 68M teacher
#   4. Exports GeGLU-safe mixed-FP16 ONNX with padded CUDA parity checks + SHA256SUMS
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODELS_DIR="${MODELS_DIR:-$REPO_ROOT/models}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/synthetic}"
EXTRA_TRAIN="${EXTRA_TRAIN:-}"       # Optional path to your own aligned real-capture train_aug.jsonl
TEACHER_CKPT="${TEACHER_CKPT:-$REPO_ROOT/checkpoints/teacher_68m}"
STUDENT_CKPT="${STUDENT_CKPT:-$REPO_ROOT/checkpoints/stream_shield_32m}"
EXPORT_DIR="${EXPORT_DIR:-$MODELS_DIR/ettin_2d}"
DISTILL="${DISTILL:-1}"              # 1 = 68M teacher -> 32M KD student (default), 0 = train 32M directly

echo "==> 1. Ensuring uv + Python 3.12 + training dependencies"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --python 3.12 --extra runtime --extra datagen --extra train

NV_LIBS="$(uv run --python 3.12 python -c '
import glob, os, site
paths = []
for sp in site.getsitepackages():
    paths.extend(glob.glob(os.path.join(sp, "nvidia", "*", "lib")))
print(":".join(p for p in paths if os.path.isdir(p)))
')"
if [ -n "$NV_LIBS" ]; then
  export LD_LIBRARY_PATH="${NV_LIBS}:${LD_LIBRARY_PATH:-}"
fi

echo "==> 2. Downloading & SHA-256 verifying stock PaddleOCR v5 ONNX models"
uv run --python 3.12 python scripts/download_models.py --out "$MODELS_DIR" --ocr-only

echo "==> 3. Generating synthetic developer/UI + Nemotron-PII corpus"
uv run --python 3.12 python -m datagen.synthetic_corpus \
  --out "$DATA_DIR" \
  --nemotron-train 20000 \
  --nemotron-val 1500 \
  --nemotron-test 1500 \
  --dev-train 12000 \
  --dev-val 1000 \
  --dev-test 1000

EXTRA_ARGS=()
if [ -n "$EXTRA_TRAIN" ]; then
  EXTRA_ARGS=(--extra-train "$EXTRA_TRAIN")
fi

if [ "$DISTILL" = "1" ]; then
  echo "==> 4a. Training 68M teacher (jhu-clsp/ettin-encoder-68m + 2D BBox)"
  uv run --python 3.12 python -m train.train \
    --data "$DATA_DIR" "${EXTRA_ARGS[@]}" \
    --out "$TEACHER_CKPT" \
    --backbone jhu-clsp/ettin-encoder-68m \
    --epochs 4 --batch-size 8 --grad-accum 2 --lr 4e-5 --pos-weight 8.0 --device cuda

  echo "==> 4b. Distilling stream-shield-32m student from 68M teacher"
  uv run --python 3.12 python -m train.train \
    --data "$DATA_DIR" "${EXTRA_ARGS[@]}" \
    --out "$STUDENT_CKPT" \
    --backbone jhu-clsp/ettin-encoder-32m \
    --teacher "$TEACHER_CKPT" --distill-alpha 0.5 \
    --epochs 4 --batch-size 8 --grad-accum 2 --lr 5e-5 --pos-weight 8.0 --device cuda
else
  echo "==> 4. Training stream-shield-32m directly (DISTILL=0)"
  uv run --python 3.12 python -m train.train \
    --data "$DATA_DIR" "${EXTRA_ARGS[@]}" \
    --out "$STUDENT_CKPT" \
    --backbone jhu-clsp/ettin-encoder-32m \
    --epochs 4 --batch-size 8 --grad-accum 2 --lr 5e-5 --pos-weight 8.0 --device cuda
fi

echo "==> 5. Exporting verified GeGLU-safe mixed-FP16 ONNX bundle to $EXPORT_DIR"
uv run --python 3.12 python -m train.export_onnx \
  --ckpt "$STUDENT_CKPT" \
  --out "$EXPORT_DIR" \
  --fp16-only

echo "==> Done! Verified stream-shield-32m bundle ready in $EXPORT_DIR."
