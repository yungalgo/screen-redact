---
license: apache-2.0
language:
- en
base_model:
- jhu-clsp/ettin-encoder-32m
tags:
- privacy
- pii-detection
- token-classification
- livestreaming
- obs
- onnx
- tensorrt
- screen-redaction
pipeline_tag: token-classification
---

# screen-redact-32m

`screen-redact-32m` is a **32M-parameter 2D layout-aware token classifier** (`65.9 MB`, GeGLU-safe mixed FP16 ONNX) for real-time, on-device PII and secret redaction in `2560×1440 @ 60 FPS` programming livestreams.

Built by adding learned **2D screen bounding-box embeddings** `(x0, y0, x1, y1, w, h)` on top of [`jhu-clsp/ettin-encoder-32m`](https://huggingface.co/jhu-clsp/ettin-encoder-32m), fine-tuning a 68M teacher on synthetic developer/UI layouts + NVIDIA Nemotron-PII + OCR-aligned desktop layouts, and knowledge-distilling into this 32M student.

- **Open-source & ungated (`Apache-2.0`):** Weights, full OBS runtime (`screen-redact-obs.dll`), **VibecodeBench**, synthetic corpus builder, real-capture aligner, and distillation trainer are public at [`github.com/yungalgo/screen-redact`](https://github.com/yungalgo/screen-redact).
- **100% on-device:** Video never leaves your machine.
- **Full End-to-End `2560×1440 @ 60 FPS` Pipeline Latency (RTX 3090, TensorRT FP16, boost clocks locked):**
  - Static frame (dedup + paint): **`1.72 ms` p50** / `3.46 ms` p95
  - 1-tile UI animation: **`10.06 ms` p50** / `17.04 ms` p95
  - Live typing a secret: **`17.02 ms` p50** / `20.26 ms` p95
  - Fast vertical scroll (1 pane): **`25.73 ms` p50** / `37.06 ms` p95
  - Cold full-screen window switch (16 tiles): **`28.74 ms` p50** / `35.51 ms` p95 (`max 44.28 ms`)
  - 10s live 60 FPS `Gate` (`delay_ms=49`): **`600/600` checked (`0` blackouts)**, **`9.76 ms` p50 / `30.49 ms` p95**
- **Isolated Stage 3 (`screen-redact-32m` only, RTX 3090 TRT FP16):** `1.02 ms` (`b=1, L=256`), `1.17 ms` (`b=1, L=512`), `1.21 ms` (`b=2, L=512`), `2.32 ms` (`b=4, L=640`).

## What Is Stock vs. What We Trained

| Stage in `screen-redact` | Model | Trained by Us? |
|---|---|---|
| 1. Text Detection | PaddleOCR `PP-OCRv5_det_mobile` (`4.8 MB`) | **No** (stock upstream) |
| 2. Text Recognition | PaddleOCR `en_PP-OCRv5_rec_mobile` (`7.8 MB`) | **No** (stock upstream) |
| **3. 2D PII Classifier** | **`screen-redact-32m`** (`ettin_2d.onnx`, `65.9 MB`) | **Yes** (2D BBox architecture + fine-tuned & distilled from 68M teacher) |

## Benchmarks

### VibecodeBench (`2560×1440`, 8 streaming clips, 220 frames, 726 secret instances, RTX 3090)

| System *(RTX 3090, shared TRT `PP-OCRv5` + pane cache)* | Secret Recall | Secret Leak Rate | Clean Word Loss | Secret Flickers | E2E `p50` | E2E `p95` | `<= 49 ms` Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`screen-redact`** (`screen-redact-32m` TRT FP16 + floor + ledger) | **`98.21%`** *(713/726)* | **`1.79%`** | `1.845%` | **`12`** | **`14.25 ms`** | **`43.60 ms`** | **`97.7%`** |
| **NVIDIA `nvidia/gliner-PII`** *(CUDA FP16)* | `83.47%` *(606/726)* | `16.53%` | `0.727%` | `35` | `65.46 ms` | `153.87 ms` | `46.8%` |
| **`urchade/gliner_multi_pii-v1`** *(CUDA FP16)* | `56.89%` *(413/726)* | `43.11%` | `0.455%` | `42` | `41.29 ms` | `103.65 ms` | `67.3%` |
| **Regex Floor Only** *(no ML)* | `54.55%` *(396/726)* | `45.45%` | `0.000%` | `18` | `9.03 ms` | `34.81 ms` | `99.1%` |
| **Microsoft Presidio** *(spaCy `en_core_web_sm`)* | `31.68%` *(230/726)* | `68.32%` | `1.682%` | `20` | `32.35 ms` | `79.57 ms` | `72.3%` |

### Held-Out Real-Desktop OCR Split (305 Spans)

| Model | ONNX Size | Classifier Missed | Partial Span Err | Clean-Line FP | Clean-Screen FP | L4 CUDA `b=1, L=512` |
|---|---:|---:|---:|---:|---:|---:|
| Teacher `68M FP32` (`thr=0.15`) | `279.8 MB` | `0/305` (`0.00%`) | `1.97%` | `0.40%` | `1.85%` | `6.80 ms` |
| **`screen-redact-32m` (`thr=0.10`)** | **`65.9 MB`** | **`0/305` (`0.00%`)** | **`0.98%`** | **`0.22%`** | **`0.00%`** | **`2.61 ms`** |

## Redaction Policy & Limitations

- **Redacted (2 categories):** (1) Secrets & credentials (API keys, JWTs, passwords, `.env`/JSON secrets, DB URIs, private keys, PINs, cards) and (2) personal contact & location (emails, phone numbers, street addresses, non-local IPs).
- **Kept visible:** Source code, generic person names, file paths *(opt-in via `redact_home_paths`)*, git diffs, metrics, timestamps, terminal prompts, public URLs, and normal prose.
- **Known limits:** English developer UIs at `2560×1440` (other languages/themes benefit from post-training with our included dataset builder); BIP-39 wallet seed phrases are not caught by default (use `blocklist.txt`); at `N=305`, `0/305` supports a 95% upper miss bound of ~`1%`. All secrets in our real-UI training captures were 100% synthetic dummy values.

## Usage

```powershell
git clone https://github.com/yungalgo/screen-redact.git
cd screen-redact
# Windows one-command setup (venv + TensorRT + verified models + OBS plugin):
.\scripts\windows\setup.ps1
```
