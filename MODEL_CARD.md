---
license: apache-2.0
language:
- en
base_model:
- jhu-clsp/ettin-encoder-32m
tags:
- privacy
- pii-detection
- secret-detection
- screen-redaction
- token-classification
- livestreaming
- obs
- onnx
- tensorrt
pipeline_tag: token-classification
---

# stream-shield-32m

`stream-shield-32m` is an open-source (`Apache-2.0`) **32M-parameter 2D layout-aware token classifier** (`65.9 MB`, GeGLU-safe mixed FP16 ONNX) for real-time, on-device secret and PII redaction in `2560x1440 @ 60 FPS` vibecoding livestreams.

Built by adding learned **2D screen bounding-box embeddings** `(x0, y0, x1, y1, w, h)` on top of [`jhu-clsp/ettin-encoder-32m`](https://huggingface.co/jhu-clsp/ettin-encoder-32m), fine-tuning a 68M teacher on synthetic developer UIs + NVIDIA Nemotron-PII + OCR-aligned desktop layouts, and knowledge-distilling into this 32M student.

- **Open & ungated (`Apache-2.0`):** Weights, OBS runtime (`stream-shield-obs.dll`), **VibeStreamBench**, dataset builder, and distillation trainer are at [`github.com/yungalgo/stream-shield`](https://github.com/yungalgo/stream-shield).
- **100% on-device:** Video never leaves your machine.
- **Stage 3 classifier latency (RTX 3090, TensorRT FP16):** `1.02 ms` (`b=1, L=256`), `1.17 ms` (`b=1, L=512`), `1.21 ms` (`b=2, L=512`), `2.32 ms` (`b=4, L=640`).

![Live before and after redaction on NVIDIA RTX 3090 across real macOS OMP, Safari, and Finder](docs/assets/demo-live.gif)

*Real NVIDIA RTX 3090 TensorRT FP16 output on live `2560x1440` macOS captures of OMP, Safari, and Finder (with synthetic dummy secrets).*

## Files & Tensor Interface

| File | Description |
|---|---|
| `ettin_2d.onnx` | 32M 2D BBox transformer in GeGLU-safe mixed FP16 (`65.9 MB`, dynamic batch & sequence length up to `1024`) |
| `tokenizer.json` | Fast Hugging Face tokenizer matching `jhu-clsp/ettin-encoder-32m` |
| `meta.json` | Recommended threshold (`0.10`), max sequence length, and export metadata |
| `SHA256SUMS` | Integrity hashes verified automatically by Stream Shield's downloader |

- **Inputs:** `input_ids` (`int64 [B, L]`), `attention_mask` (`int64 [B, L]`), `bboxes` (`int64 [B, L, 6]` normalized `0..1000` screen coordinates `(x0, y0, x1, y1, w, h)`).
- **Output:** `logits` (`float32 [B, L]`, binary per-token logit; `sigmoid(logits) >= 0.10` = redact).

## VibeStreamBench (`2560x1440`, RTX 3090)

![VibeStreamBench head-to-head recall and p95 latency chart](docs/assets/vibestreambench-results.png)

| System *(RTX 3090, shared TRT `PP-OCRv5` + pane cache)* | Secret Recall | Secret Leak Rate | Clean Word Loss | Secret Flickers | E2E `p50` | E2E `p95` | `<= 49 ms` Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`stream-shield` (Full)** *(32M TRT FP16 + floor + ledger)* | **`100.00%`** *(726/726)* | **`0.00%`** | **`0.355%`** | **`0`** | **`12.87 ms`** | **`35.71 ms`** | **`99.1%`** |
| **`stream-shield-32m` only** *(no floor, no ledger)* | **`95.73%`** *(695/726)* | **`4.27%`** | **`0.355%`** | **`0`** | **`11.60 ms`** | **`30.56 ms`** | **`100.0%`** |
| **NVIDIA `nvidia/gliner-PII`** *(CUDA FP16)* | `88.98%` *(646/726)* | `11.02%` | `0.818%` | `0` | `64.98 ms` | `124.69 ms` | `47.7%` |
| **GLiNER2** (`fastino/gliner2-base-v1`, CUDA FP16) | `75.07%` *(545/726)* | `24.93%` | `5.136%` | `1` | `38.62 ms` | `72.56 ms` | `69.5%` |
| **`urchade/gliner_multi_pii-v1`** *(CUDA FP16)* | `61.29%` *(445/726)* | `38.71%` | `0.455%` | `8` | `40.68 ms` | `84.35 ms` | `69.1%` |
| **Regex Floor Only** *(no ML)* | `57.30%` *(416/726)* | `42.70%` | `0.000%` | `0` | `8.54 ms` | `27.82 ms` | `100.0%` |
| **Microsoft Presidio** *(spaCy `en_core_web_sm`)* | `35.95%` *(261/726)* | `64.05%` | `1.682%` | `0` | `31.71 ms` | `64.99 ms` | `85.9%` |

## End-to-End `2560x1440 @ 60 FPS` Latency (RTX 3090)

![End-to-end 2560x1440 @ 60 FPS latency on RTX 3090](docs/assets/rtx3090-latency.png)

## Architecture: Stock vs. Trained

![Pipeline architecture: stock PaddleOCR v5 vs trained stream-shield-32m](docs/assets/architecture.png)

## Held-Out Real-Desktop OCR Split (305 Spans)

| Model | ONNX Size | Classifier Missed | Partial Span Err | Clean-Line FP | Clean-Screen FP | L4 CUDA `b=1, L=512` |
|---|---:|---:|---:|---:|---:|---:|
| Teacher `68M FP32` (`thr=0.15`) | `279.8 MB` | `0/305` (`0.00%`) | `1.97%` | `0.40%` | `1.85%` | `6.80 ms` |
| **`stream-shield-32m` (`thr=0.10`)** | **`65.9 MB`** | **`0/305` (`0.00%`)** | **`0.98%`** | **`0.22%`** | **`0.00%`** | **`2.61 ms`** |

## Redaction Policy & Limitations

- **Redacted:** (1) secrets and credentials (API keys, JWTs, passwords, `.env`/JSON secrets, DB URIs, private keys, PINs, cards) and (2) personal contact and location (emails, phone numbers, street addresses, non-loopback IPs).
- **Kept visible:** Source code, generic person names, file paths *(opt-in via `redact_home_paths`)*, git diffs, K8s pods, commit SHAs, metrics, timestamps, terminal prompts, public URLs, and normal prose.
- **Limitations:** Tuned for English desktop UIs at `2560x1440` (other languages or themes benefit from post-training with the included dataset builder). Plain-English BIP-39 wallet seed phrases are not caught by default (add critical strings to `blocklist.txt`). At `N=305`, `0/305` supports a ~`1%` 95% upper miss bound. All secrets in real-UI training captures were synthetic dummy values.

## Quickstart (Full OBS Runtime)

```powershell
git clone https://github.com/yungalgo/stream-shield.git
cd stream-shield
.\scripts\windows\setup.ps1
```
