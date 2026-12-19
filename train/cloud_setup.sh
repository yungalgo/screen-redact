#!/usr/bin/env bash
# End-to-end Linux GPU VM training script (GCP L4 g2-standard-4 / AWS A10G g5.xlarge).
# Generates Dataset v2 (with real GPU PP-OCRv5 alignment), trains Ettin-32M + 2D BBox,
# calibrates threshold for near-zero leaks, and exports the FP16 ONNX runtime bundle.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODELS_DIR="${MODELS_DIR:-$REPO_ROOT/models}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/v2}"
CKPT_DIR="${CKPT_DIR:-$REPO_ROOT/checkpoints/ettin2d-v2}"
EXPORT_DIR="${EXPORT_DIR:-$MODELS_DIR/ettin_2d}"

DET_URL="https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx"
DET_SHA="4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae"
REC_URL="https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx"
REC_SHA="c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8"

echo "==> 1. Ensuring uv + Python 3.12 + dependencies"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --python 3.12 --extra runtime --extra datagen --extra train

# Expose PyTorch/NVIDIA pip CUDA & cuDNN shared libraries for onnxruntime-gpu on bare VMs.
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

echo "==> 2. Downloading & SHA-256 verifying PP-OCRv5 ONNX models"
mkdir -p "$MODELS_DIR"
if [ ! -f "$MODELS_DIR/ch_PP-OCRv5_det_mobile.onnx" ]; then
  curl -L --fail -o "$MODELS_DIR/ch_PP-OCRv5_det_mobile.onnx" "$DET_URL"
fi
if [ ! -f "$MODELS_DIR/en_PP-OCRv5_rec_mobile.onnx" ]; then
  curl -L --fail -o "$MODELS_DIR/en_PP-OCRv5_rec_mobile.onnx" "$REC_URL"
fi
echo "$DET_SHA  $MODELS_DIR/ch_PP-OCRv5_det_mobile.onnx" | sha256sum -c -
echo "$REC_SHA  $MODELS_DIR/en_PP-OCRv5_rec_mobile.onnx" | sha256sum -c -

echo "==> 3. Generating Dataset v2 (40k train / 4k val / 4k test, with GPU OCR alignment)"
uv run --python 3.12 python -m datagen.build_dataset \
  --out "$DATA_DIR" \
  --train 40000 \
  --val 4000 \
  --test 4000 \
  --ocr-align-train 8000 \
  --ocr-align-eval 1000 \
  --model-dir "$MODELS_DIR" \
  --device cuda

echo "==> 4. Training Ettin-32M + 2D BBox PII classifier"
uv run --python 3.12 python -m train.train \
  --data "$DATA_DIR" \
  --out "$CKPT_DIR" \
  --epochs 4 \
  --batch-size 8 \
  --grad-accum 2 \
  --lr 5e-5 \
  --pos-weight 8.0 \
  --device cuda

echo "==> 5. Exporting FP32 + FP16 ONNX bundle to $EXPORT_DIR"
uv run --python 3.12 python -m train.export_onnx \
  --ckpt "$CKPT_DIR" \
  --out "$EXPORT_DIR"

echo "==> Done! Copy $EXPORT_DIR (ettin_2d_fp16.onnx, tokenizer.json, meta.json) to your Windows streaming PC."
