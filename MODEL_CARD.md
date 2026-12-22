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

- **Open-source & ungated (`Apache-2.0`):** Weights, full OBS runtime (`screen-redact-obs.dll`), **VibeStreamBench**, synthetic corpus builder, real-capture aligner, and distillation trainer are public at [`github.com/yungalgo/screen-redact`](https://github.com/yungalgo/screen-redact).
- **100% on-device:** Video never leaves your machine.
- **Full End-to-End `2560×1440 @ 60 FPS` Pipeline Latency (RTX 3090, TensorRT FP16, boost clocks locked):**
  - Static frame (dedup + paint): **`1.70 ms` p50** / `3.57 ms` p95
  - 1-tile UI animation: **`10.06 ms` p50** / `16.05 ms` p95
  - Live typing a secret: **`17.84 ms` p50** / `18.85 ms` p95
  - Fast vertical scroll (1 pane, crisp `1920×1088` det): **`29.09 ms` p50** / `36.83 ms` p95
  - Cold full-screen window switch (16 tiles): **`30.65 ms` p50** / `34.67 ms` p95 (`max 43.40 ms`)
  - 10s live 60 FPS `Gate` (`delay_ms=49`): **`600/600` checked (`0` blackouts)**, **`10.09 ms` p50 / `31.53 ms` p95 / `41.52 ms` max**
- **Isolated Stage 3 (`screen-redact-32m` only, RTX 3090 TRT FP16):** `1.02 ms` (`b=1, L=256`), `1.17 ms` (`b=1, L=512`), `1.21 ms` (`b=2, L=512`), `2.32 ms` (`b=4, L=640`).

## What Is Stock vs. What We Trained

| Stage in `screen-redact` | Model | Trained by Us? |
|---|---|---|
| 1. Text Detection | PaddleOCR `PP-OCRv5_det_mobile` (`4.8 MB`) | **No** (stock upstream) |
| 2. Text Recognition | PaddleOCR `en_PP-OCRv5_rec_mobile` (`7.8 MB`) | **No** (stock upstream) |
| **3. 2D PII Classifier** | **`screen-redact-32m`** (`ettin_2d.onnx`, `65.9 MB`) | **Yes** (2D BBox architecture + fine-tuned & distilled from 68M teacher) |

## Benchmarks

### VibeStreamBench (`2560×1440`, 8 streaming clips, 220 frames, 726 secret instances, RTX 3090)

| System *(RTX 3090, shared TRT `PP-OCRv5` + pane cache)* | Secret Recall | Secret Leak Rate | Clean Word Loss | Secret Flickers | E2E `p50` | E2E `p95` | `<= 49 ms` Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`screen-redact` (Full)** *(32M TRT FP16 + floor + ledger)* | **`100.00%`** *(726/726)* | **`0.00%`** | **`0.355%`** | **`0`** | **`12.87 ms`** | **`35.71 ms`** | **`99.1%`** |
| **`screen-redact-32m` only** *(no floor, no ledger)* | **`95.73%`** *(695/726)* | **`4.27%`** | **`0.355%`** | **`0`** | **`11.60 ms`** | **`30.56 ms`** | **`100.0%`** |
| **NVIDIA `nvidia/gliner-PII`** *(CUDA FP16)* | `88.98%` *(646/726)* | `11.02%` | `0.818%` | `0` | `64.98 ms` | `124.69 ms` | `47.7%` |
| **GLiNER2** (`fastino/gliner2-base-v1`, CUDA FP16) | `75.07%` *(545/726)* | `24.93%` | `5.136%` | `1` | `38.62 ms` | `72.56 ms` | `69.5%` |
| **`urchade/gliner_multi_pii-v1`** *(CUDA FP16)* | `61.29%` *(445/726)* | `38.71%` | `0.455%` | `8` | `40.68 ms` | `84.35 ms` | `69.1%` |
| **Regex Floor Only** *(no ML)* | `57.30%` *(416/726)* | `42.70%` | `0.000%` | `0` | `8.54 ms` | `27.82 ms` | `100.0%` |
| **Microsoft Presidio** *(spaCy `en_core_web_sm`)* | `35.95%` *(261/726)* | `64.05%` | `1.682%` | `0` | `31.71 ms` | `64.99 ms` | `85.9%` |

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
