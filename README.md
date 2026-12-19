# screen-redact

Open-source, fail-closed, real-time PII redaction for programming livestreams and OBS.

## Architecture (3 small Apache-2.0 models behind a zero-bypass OBS gate)

```text
Capture frame (2560x1440 @ 30fps)
  -> 1. PP-OCRv5_det_mobile (4.8 MB, 4x4 native 1:1 dirty tiles)
        Finds real text-line boxes, ignores photos/illustrations.
  -> 2. en_PP-OCRv5_rec_mobile (7.8 MB, noise-tolerant crop cache + CTC char map)
        Reads characters AND exact horizontal pixel bounds per character.
  -> 3. Column-aware XY-cut ordering + Ettin-32M + 2D BBox Classifier (~65 MB FP16)
        Sees full screen text + 2D layout in ~3ms; tags sensitive spans.
        Unioned with deterministic secret prefix floor + local user blocklist.
  -> 4. Fail-closed hard-deadline Gate -> shared memory -> OBS "Filtered desktop"
        Zero raw capture source in OBS; late/errored/missing frames output opaque black.
```

## Layout

- `screen_redact/` — Real-time inference pipeline, dirty-tile detector, cached CTC recognizer, XY-cut ordering, Ettin-2D ONNX classifier, fail-closed gate, and shared-memory publisher.
- `datagen/` — 100% synthetic, open-sourceable Dataset v2 generator covering split-pane code/terminal hard negatives, Maccy-style clipboard popups, WebPII-style partial-fill forms, multi-line addresses, wrapped secrets, PEM blocks, and OCR noise augmentation (plus optional real PaddleOCR alignment on GPU).
- `train/` — `Ettin2DForTokenClassification` (`jhu-clsp/ettin-encoder-32m` + zero-initialized 2D `(x0, y0, x1, y1, w, h)` embeddings), recall-weighted training loop, threshold calibration sweep, ONNX export, and cloud Linux GPU bootstrap (`cloud_setup.sh`).
- `obs/` — Native C++ OBS Studio input source (`Filtered desktop`, GPL-2.0-or-later for `libobs`).
- `tests/` — Unit tests for ordering, CTC pixel mapping, deterministic floor, synthetic data generator, fail-closed gate, and Ettin-2D model architecture.

## Quickstart (Local Dev & Dataset v2)

```bash
# Run unit tests
uv run --extra datagen --extra dev pytest

# Generate a synthetic training/validation dataset (JSONL, optionally rendered PNGs)
uv run --extra datagen python -m datagen.build_dataset --out data/v2 --train 40000 --val 4000 --test 4000

# Train Ettin-32M + 2D layout PII classifier on a Linux GPU VM (GCP L4 / AWS A10G)
bash train/cloud_setup.sh
```

## Licensing

- Python runtime, dataset generator, training pipeline, and trained weights: **Apache-2.0**.
- OBS plugin (`obs/`): **GPL-2.0-or-later** (to match `libobs`).
- Pretrained OCR models (`ch_PP-OCRv5_det_mobile.onnx`, `en_PP-OCRv5_rec_mobile.onnx`, `jhu-clsp/ettin-encoder-32m`): **Apache-2.0**.
