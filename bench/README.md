# VibeStreamBench

**An open, deterministic `2560×1440` live secret & PII redaction benchmark for vibecoding livestreams.**

Streaming AI-assisted coding (`Claude Code`, `Codex`, terminals, `.env` files, Stripe/Vercel dashboards, clipboard managers, JSON API logs) breaks traditional PII detectors: secrets are unprefixed passwords, DB URIs, and JWTs mixed densely with UUIDs, git hashes, `localhost` IPs, SQL, and timestamps—and a single late frame or mask flicker leaks credentials to chat.

**VibeStreamBench** procedurally renders **8 deterministic `2560×1440` streaming clips (`220` frames)** with **100% synthetic, training-disjoint secrets** and exact pixel-level ground truth, and evaluates any redactor through a 10-line `RedactorAdapter` interface.

## Clips

| Clip | Frames | Type | What It Stress-Tests |
|---|---:|---|---|
| `1_agent_env_leak` | 20 | Secrets | AI coding agent reading `.env.local` (`sk-ant-`, `sk-proj-`, `postgresql://`, bare `ADMIN_PASSWORD=`, email) beside live dev server |
| `2_cloud_dashboard_scroll` | 30 | Secrets | Vertical-scrolling SaaS billing/API dashboard (`whsec_`, `sk_live_`, `AIzaSy`, phone, street address, egress IP, email) |
| `3_clipboard_popup_hover` | 30 | Secrets | Clipboard manager popup + side preview showing duplicate secrets while a dark hover highlight bar sweeps across entries |
| `4_live_typing_secret` | 30 | Secrets | Character-by-character typing of an API key and email into a live terminal prompt |
| `5_json_logs_auth` | 20 | Secrets | Streaming JSON logs with Bearer JWT, `"password":`, `DB_PASSWORD=`, `ghp_`, credit card, mixed with `12:30pm` & shell prompts |
| `6_clean_coding_hard_neg` | 25 | Clean (0 secrets) | Dense TypeScript/SQL/K8s/UUID/SHA-256/local-IP/version-number/author-name hard negatives |
| `7_clean_ui_animation` | 35 | Clean (0 secrets) | Static split-pane code with an animated 1-tile waveform/spinner |
| `8_window_switch_storm` | 30 | Mixed | Abrupt 16-tile full-screen context switches across IDE, billing, `.env`, and JSON logs |

## Strict Pixel & Temporal Scoring

- **Secret Leak Rate:** Every ground-truth secret is checked at the **ink-pixel level**—a secret is only counted redacted if `>= 85%` of its rendered ink pixels are covered by returned mask boxes. Partial half-masks count as leaks.
- **Clean Word Loss:** Fraction of clean code/UI word boxes with `>= 15%` ink pixels obscured by false-positive masks.
- **Secret Flickers:** Count of consecutive frames where an already-redacted tracked secret becomes exposed while remaining on screen.
- **End-to-End `2560×1440` Latency:** Wall-clock `p50` / `p95` / `max` ms per frame and `%` of frames finishing within the **`49 ms`** fail-closed deadline.
- **Anti-Tamper Manifest:** Every run prints `manifest_sha256` hashed over the exact rendered frames and ground-truth boxes.

## Reference Results (NVIDIA RTX 3090, `2560×1440`, `manifest=882819028634`)

| System *(shared TRT `PP-OCRv5` + pane cache)* | Secret Recall | Secret Leak Rate | Clean Word Loss | Secret Flickers | E2E `p50` | E2E `p95` | `<= 49 ms` Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`screen-redact` (Full)** *(32M TRT FP16 + floor + ledger)* | **`100.00%`** *(726/726)* | **`0.00%`** | **`0.355%`** | **`0`** | **`12.87 ms`** | **`35.71 ms`** | **`99.1%`** |
| **`screen-redact-32m` only** *(no floor, no ledger)* | **`95.73%`** *(695/726)* | **`4.27%`** | **`0.355%`** | **`0`** | **`11.60 ms`** | **`30.56 ms`** | **`100.0%`** |
| **NVIDIA `nvidia/gliner-PII`** *(CUDA FP16)* | `88.98%` *(646/726)* | `11.02%` | `0.818%` | `0` | `64.98 ms` | `124.69 ms` | `47.7%` |
| **GLiNER2** (`fastino/gliner2-base-v1`, CUDA FP16) | `75.07%` *(545/726)* | `24.93%` | `5.136%` | `1` | `38.62 ms` | `72.56 ms` | `69.5%` |
| **`urchade/gliner_multi_pii-v1`** *(CUDA FP16)* | `61.29%` *(445/726)* | `38.71%` | `0.455%` | `8` | `40.68 ms` | `84.35 ms` | `69.1%` |
| **Regex Floor Only** *(no ML)* | `57.30%` *(416/726)* | `42.70%` | `0.000%` | `0` | `8.54 ms` | `27.82 ms` | `100.0%` |
| **Microsoft Presidio** *(spaCy `en_core_web_sm`)* | `35.95%` *(261/726)* | `64.05%` | `1.682%` | `0` | `31.71 ms` | `64.99 ms` | `85.9%` |

## Running VibeStreamBench

```bash
# Built-in adapters (zero extra deps beyond screen-redact runtime):
uv run vibestream-bench --adapters screen-redact screen-redact-32m-only regex-floor --device cuda --out vibestream_results.json

# Head-to-head with open-source Microsoft Presidio, GLiNER-PII, and GLiNER2:
# (Install optional baseline packages into a separate bench env:
#  pip install presidio-analyzer spacy gliner gliner2 && python -m spacy download en_core_web_sm)
python -m bench.run --adapters screen-redact screen-redact-32m-only regex-floor presidio gliner-pii gliner2 --device cuda --out vibestream_results.json
```

## Plugging In Any Other Redactor

Implement `RedactorAdapter` in [`bench/schema.py`](schema.py):

```python
from bench.schema import Box, RedactorAdapter
import numpy as np

class MyRedactorAdapter(RedactorAdapter):
    name = "my-redactor"

    def redact_frame(self, frame_bgr: np.ndarray) -> list[Box]:
        # Input: 2560x1440 uint8 BGR frame
        # Return: list of (x, y, w, h) pixel boxes to redact
        return []
```

All built-in OCR adapters (`screen-redact`, `regex-floor`, `presidio`, `gliner-pii`) share the exact same PaddleOCR v5 front-end, static-frame dedup, spatial pane splitter, and pane-level text cache so comparisons are apples-to-apples.
