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

`screen-redact-32m` is a **32M-parameter 2D layout-aware token classifier** (`65.9 MB`, GeGLU-safe mixed FP16 ONNX) for real-time, on-device PII and secret redaction in programming livestreams and screen shares.

Built by adding learned **2D screen bounding-box embeddings** `(x0, y0, x1, y1, w, h)` on top of [`jhu-clsp/ettin-encoder-32m`](https://huggingface.co/jhu-clsp/ettin-encoder-32m), fine-tuning a 68M teacher on synthetic developer/UI layouts + NVIDIA Nemotron-PII + OCR-aligned desktop layouts, and knowledge-distilling into this 32M student.

- **Open-source & ungated (`Apache-2.0`):** Weights, full OBS runtime (`screen-redact-obs.dll`), synthetic corpus builder, real-capture aligner, and distillation trainer are all public at [`github.com/yungalgo/screen-redact`](https://github.com/yungalgo/screen-redact).
- **100% on-device:** Video never leaves your machine.
- **Latency on NVIDIA RTX 3090 (TensorRT FP16, boost clocks locked):**
  - `1.02 ms` (`b=1, L=256`)
  - `1.17 ms` (`b=1, L=512`)
  - `1.21 ms` (`b=2, L=512`, 2 split-screen panes batched)
  - `2.32 ms` (`b=4, L=640`, 4 dense panes batched)
- **Full live pipeline:** Runs at **2560×1440 @ 60 FPS** with a **49 ms fail-closed deadline** inside OBS Studio.

## What Is Stock vs. What We Trained

| Stage in `screen-redact` | Model | Trained by Us? |
|---|---|---|
| 1. Text Detection | PaddleOCR `PP-OCRv5_det_mobile` (`4.8 MB`) | **No** (stock upstream) |
| 2. Text Recognition | PaddleOCR `en_PP-OCRv5_rec_mobile` (`7.8 MB`) | **No** (stock upstream) |
| **3. 2D PII Classifier** | **`screen-redact-32m`** (`ettin_2d.onnx`, `65.9 MB`) | **Yes** (2D BBox architecture + fine-tuned & distilled from 68M teacher) |

## Accuracy (Held-Out Real-Desktop OCR Split, 305 Spans)

| Model | ONNX Size | Classifier Missed | Partial Span Err | Clean-Line FP | Clean-Screen FP | L4 CUDA `b=1, L=512` |
|---|---:|---:|---:|---:|---:|---:|
| Teacher `68M FP32` (`thr=0.15`) | `279.8 MB` | `0/305` (`0.00%`) | `1.97%` | `0.40%` | `1.85%` | `6.80 ms` |
| **`screen-redact-32m` (`thr=0.10`)** | **`65.9 MB`** | **`0/305` (`0.00%`)** | **`0.98%`** | **`0.22%`** | **`0.00%`** | **`2.61 ms`** |

### Zero-Shot `StreamBench 1.1` (`--quick` smoke check)

- **Classic (`public-0372`, 720p game + popups):** `59.91 / 100` (`92.9%` text visible, `96.9%` game visible; `0%` leaked on `apikey`, `address`, `iban`, `pin`, `totp`, `wifi`, `streamkey`, `code`, `balance`; misses mainly out-of-policy QR codes/person names/Meet links).
- **Clean (10 desktop apps):** `0.500%` word loss (`0.000%` word loss on 6/10 apps: `assistant`, `terminal`, `teamchat`, `sheet`, `settings`, `media`).
- **Street (`irl-public-0011`, outdoor camera):** `0.00 / 100` (expected out-of-domain; desktop UI redactor only).
*(Per StreamBench rules, `--quick` is not directly comparable to the 230-clip held-out archive.)*

## Redaction Policy & Limitations

- **Redacted (2 categories):** (1) Secrets & credentials (API keys, JWTs, passwords, `.env`/JSON secrets, private keys, PINs, card numbers) and (2) personal contact & location (emails, phone numbers, street addresses, non-local IPs).
- **Kept visible:** Source code, generic person names, file paths, git diffs, metrics, timestamps, terminal prompts, public URLs, and normal prose.
- **Known limits:** English developer UIs at 2560×1440 (other languages/themes benefit from post-training with our included dataset builder); BIP-39 wallet seed phrases are not caught by default (use `blocklist.txt`); at `N=305`, `0/305` supports an upper 95% confidence miss bound of ~`1%`. All secrets in our real-UI training captures were 100% synthetic dummy values.

## Usage

```bash
git clone https://github.com/yungalgo/screen-redact.git
cd screen-redact
# Windows one-command setup (venv + TensorRT + verified models + OBS plugin):
.\scripts\windows\setup.ps1
```

Or download just the classifier weights (`ettin_2d.onnx`, `tokenizer.json`, `meta.json`, `SHA256SUMS`) and verify SHA-256 with `scripts/download_models.py`.
