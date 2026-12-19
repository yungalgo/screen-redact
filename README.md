# screen-redact

Open-source, fail-closed, real-time PII redaction for 1440p/1080p programming livestreams and OBS.

## Architecture (3 Apache-2.0 models behind a zero-bypass OBS gate)

```text
Capture frame (2560x1440 @ 30fps)
  -> 1. PP-OCRv5_det_mobile (4.8 MB, 4x4 native 1:1 dirty tiles)
        Finds real text-line boxes, ignores photos/illustrations.
  -> 2. en_PP-OCRv5_rec_mobile (7.8 MB, FP16 CUDA graphs + noise-tolerant crop cache + CTC char map)
        Reads characters AND exact horizontal pixel bounds per character.
  -> 3. Column-aware XY-cut + same-row word joining -> Ettin-32M + 2D BBox ONNX (125 MB FP32)
        Sees full screen text + 2D (x0, y0, x1, y1, w, h) layout; tags sensitive spans.
        Unioned with deterministic secret prefix floor + optional local blocklist.txt.
  -> 4. Fail-closed hard-deadline Gate -> shared memory -> OBS "Filtered desktop"
        Zero raw capture source in OBS; late/errored/missing frames output opaque black.
```

> **Why FP32 for Ettin-32M ONNX?** ModernBERT/Ettin uses GeGLU activations that can overflow FP16 (`NaN`) on long sequences (`1024–2048` tokens). FP32 `ettin_2d.onnx` is `125 MB`, 100% finite across all bucket lengths, has `1e-6` parity with PyTorch, and still runs well under the `33.3 ms` 30fps budget on consumer GPUs.

## Measured Performance

### Latency (2560×1440, full 3-model pipeline on NVIDIA RTX 3090)

| Scenario | p50 | p95 |
|---|---|---|
| Warm static desktop | `1.25 ms` | — |
| Animated waveform in 1 dirty tile (no text change) | `11.92 ms` | `15.34 ms` |
| Live typing a new secret in 1 dirty tile (full 3-model run) | `15.26 ms` | `16.37 ms` |
| Cold full-screen window switch (all 16 tiles) | `73.15 ms` | *(absorbed by 500 ms buffer)* |

### Accuracy (trained 100% on synthetic Dataset v2.2 — zero real recordings in training)

- **Synthetic identity-disjoint test split (2,000 screens, 6,212 spans):** `0.048%` missed spans, `0.0012%` clean-line FP, `0.000%` clean-screen FP.
- **Zero-shot sealed macOS ScreenCaptureKit benchmark (26 clips, 23,400 frames, `thr=0.25`):**
  - **96.20% full-exposure 100% pixel coverage** (18/20 positive clips with `0` leaks; `0` full leaks across `access_token`, `address`, `api_key`, `card`, `credential`, `email`, `government_id`, `name`, `password`, and `phone`).
  - **95.66% mid-typing partial-exposure coverage** (`0` partial leaks on `api_key`, `card`, `email`, `password`).
  - **0.23% mean masked screen area** on clean controls (`0.83%` on positive frames).

## Layout

- `screen_redact/` — Real-time inference pipeline, dirty-tile detector, cached CTC recognizer, XY-cut ordering & same-row word joining, Ettin-2D ONNX classifier, fail-closed gate, and shared-memory publisher.
- `datagen/` — 100% synthetic, open-sourceable Dataset v2.2 generator covering 9 surfaces (split-pane IDE/terminal, CLI agent stacked labels, Maccy-style clipboard popups + preview popovers, WebPII partial-fill forms, browser URL/search bars, tab/sidebar leaks, notification toasts, SaaS dashboards, and coding/diffstat/digest hard negatives) with optional GPU `PP-OCRv5` alignment.
- `train/` — `Ettin2DForPII` (`jhu-clsp/ettin-encoder-32m` + zero-projected 2D embeddings), recall-weighted focal BCE training loop (`--resume` supported), threshold calibration sweep, opset-18 ONNX export, and cloud Linux GPU bootstrap (`cloud_setup.sh`).
- `scripts/` — Video benchmark evaluator (`eval_video_benchmark.py`).
- `obs/` — Native C++ OBS Studio input source (`Filtered desktop`, GPL-2.0-or-later for `libobs`).
- `tests/` — Unit tests covering gate fail-closed invariants, CTC pixel bounds, XY-cut & word joining, deterministic floor, sliding-window encoding, synthetic data disjointness, and Ettin-2D architecture.

## Quickstart

```bash
# Run unit tests
uv run --extra datagen --extra dev pytest

# Generate synthetic Dataset v2.2
uv run --extra datagen python -m datagen.build_dataset --out data/v2 --train 40000 --val 4000 --test 4000

# Train Ettin-32M + 2D on a Linux GPU VM (GCP L4 / AWS L4/A10G)
bash train/cloud_setup.sh
```

## Licensing

- Python runtime, dataset generator, training pipeline, and trained weights: **Apache-2.0**.
- OBS plugin (`obs/`): **GPL-2.0-or-later** (to match `libobs`).
- Pretrained models (`ch_PP-OCRv5_det_mobile.onnx`, `en_PP-OCRv5_rec_mobile.onnx`, `jhu-clsp/ettin-encoder-32m`): **Apache-2.0**.
