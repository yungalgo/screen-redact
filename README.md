# screen-redact

**Open-source (`Apache-2.0`), fail-closed PII and secret redaction for `2560×1440 @ 60 FPS` vibecoding livestreams in OBS.**

- **Real `2560×1440 @ 60 FPS` on RTX 3090** — **`9.8 ms` p50 / `30.5 ms` p95** end-to-end live across static, animated, typing, scrolling, and full-screen switch frames (`0` blackouts under the **`49 ms`** fail-closed deadline; `28.7 ms` p50 / `35.5 ms` p95 even on worst-case 16-tile full-screen switches).
- **100% on-device + native fail-closed OBS plugin (`screen-redact-obs.dll`):** OBS never sees unredacted frames; any stall, error, or crash drops immediately to opaque black via a native C++ `200 ms` watchdog.
- **Ungated weights, open benchmark, formal proofs:** Apache-2.0 `screen-redact-32m` weights, full synthetic corpus + distillation pipeline, **[VibecodeBench](bench/README.md)**, **16 Z3 SMT proofs**, and **27 Hypothesis property tests** in CI.

![Before and after live redaction on a synthetic developer desktop](docs/assets/demo-comparison.png)
*Live output of stock PaddleOCR v5 + `screen-redact-32m` + deterministic floor on a synthetic split-pane desktop: API keys, passwords, JWTs, webhook secrets, emails, phones, and street addresses are surgically masked while code, diffs, metrics, SQL, and UI chrome stay crisp.*

---

## Quickstart (Windows Capture PC + OBS)

**Prerequisites:** Windows 10/11 + NVIDIA GPU (tested on RTX 3090), OBS Studio 30+, [`uv`](https://docs.astral.sh/uv/) (`winget install astral-sh.uv`), and FFmpeg (`winget install Gyan.FFmpeg`).

```powershell
git clone https://github.com/yungalgo/screen-redact.git
cd screen-redact

# 1. One-command setup: Python 3.12 + CUDA/TensorRT 10, SHA-256 verified models,
#    pre-built OBS plugin (screen-redact-obs.dll), and RTX self-check:
.\scripts\windows\setup.ps1

# 2. (Recommended, once in Admin PowerShell) Lock NVIDIA boost clocks via direct nvidia-smi tasks:
.\scripts\windows\install-gpu-boost.ps1

# 3. In OBS Studio: remove raw capture sources, add "Screen Redact", and leave Channel ID BLANK.

# 4. Start live 60 FPS filtered capture (replace with your DirectShow capture device name):
.\scripts\windows\run-screen-redact.ps1 -Capture -Device "AVerMedia HD Capture GC573 1"
```

*(Prefer building `screen-redact-obs.dll` from source? Run `.\obs\build-obs-dll.ps1` with Visual Studio C++ Build Tools + CMake. Add `-DebugOverlay` to inspect live OCR boxes and telemetry, or `-Slate` to test OBS connectivity.)*

---

## Benchmarks (`2560×1440`, NVIDIA RTX 3090)

### 1. VibecodeBench Head-to-Head (`8` streaming clips, `220` frames, `726` secret instances)

All adapters share the exact same PaddleOCR v5 TensorRT front-end, static-frame dedup, spatial pane splitter, and pane text cache on the exact same `2560×1440` frames ([reproduce via `bench/`](bench/README.md)):

| System *(RTX 3090, shared TRT `PP-OCRv5` + pane cache)* | Secret Recall | Secret Leak Rate | Clean Word Loss | Secret Flickers | E2E `p50` | E2E `p95` | `<= 49 ms` Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`screen-redact`** (`screen-redact-32m` TRT FP16 + floor + ledger) | **`98.21%`** *(713/726)* | **`1.79%`** | `1.845%` | **`12`** | **`14.25 ms`** | **`43.60 ms`** | **`97.7%`** |
| **NVIDIA `nvidia/gliner-PII`** *(CUDA FP16)* | `83.47%` *(606/726)* | `16.53%` | `0.727%` | `35` | `65.46 ms` | `153.87 ms` | `46.8%` |
| **`urchade/gliner_multi_pii-v1`** *(CUDA FP16)* | `56.89%` *(413/726)* | `43.11%` | `0.455%` | `42` | `41.29 ms` | `103.65 ms` | `67.3%` |
| **Regex Floor Only** *(no ML classifier)* | `54.55%` *(396/726)* | `45.45%` | `0.000%` | `18` | `9.03 ms` | `34.81 ms` | `99.1%` |
| **Microsoft Presidio** *(spaCy `en_core_web_sm`)* | `31.68%` *(230/726)* | `68.32%` | `1.682%` | `20` | `32.35 ms` | `79.57 ms` | `72.3%` |

*`manifest=882819028634`. Compared to NVIDIA `gliner-PII`, `screen-redact` delivers **9.2× fewer leaks**, **2.9× fewer flickers**, and **3.5× lower `p95` latency** (`97.7%` vs `46.8%` within the `49 ms` live deadline).*

### 2. End-to-End `2560×1440` Frame Latency (Full Pipeline, RTX 3090 TRT FP16)

| Scenario (`~82–92` OCR lines across 2 panes) | End-to-End `p50` | End-to-End `p95` | `max` |
|---|---:|---:|---:|
| Static frame (dedup hit + mask paint) | **`1.72 ms`** | **`3.46 ms`** | `3.67 ms` |
| 1-tile UI animation (waveform, no text change) | **`10.06 ms`** | **`17.04 ms`** | `19.44 ms` |
| Live typing a secret (1 char/frame) | **`17.02 ms`** | **`20.26 ms`** | `21.07 ms` |
| Fast vertical scroll (1 full pane) | **`25.73 ms`** | **`37.06 ms`** | `38.52 ms` |
| Cold full-screen window switch (all 16 tiles dirty) | **`28.74 ms`** | **`35.51 ms`** | `44.28 ms` |

- **10s Live 60 FPS `Gate` (`delay_ms=49`):** **`600/600` frames `checked` (`0` blackouts, `59.8 FPS`)**, newly analyzed frames **`9.76 ms` p50 / `30.49 ms` p95**.
- **Held-out real-desktop OCR test (`305` spans):** `0/305` classifier misses, `0.00%` clean-screen FP.
- Full ablation tables, CPU hot-path speedups (`432×` / `183×` / `104×`), **16 Z3 SMT proofs**, **27 Hypothesis tests**, and zero-shot `StreamBench 1.1` notes live in **[`docs/benchmarks.md`](docs/benchmarks.md)**.

---

## How It Works: What Is Stock vs. What We Trained

Only Stage 3 (`screen-redact-32m`) is custom-architected, fine-tuned, and distilled by us. Stages 1 and 2 are unmodified stock upstream PaddleOCR v5 models.

```mermaid
flowchart LR
    A["Capture Card<br/>2560x1440 @ 60 FPS"] --> B["1. PP-OCRv5 Det<br/>(Stock) 4x4 Dirty Tiles"]
    B --> C["2. PP-OCRv5 Rec<br/>(Stock) Cached CTC"]
    C --> D["3. screen-redact-32m<br/>(Trained) Batched 2D FP16"]
    C --> E["Deterministic Floor<br/>+ blocklist / allowlist"]
    D --> F["Temporal Ledger<br/>+ Hover Lock"]
    E --> F
    F --> G["Fail-Closed Gate<br/>49 ms Deadline"]
    G --> H["Win32 SHM<br/>SRSAFE01"]
    H --> I["OBS Screen Redact<br/>200 ms Watchdog"]
```

| Stage | Model | Trained by Us? | Training Data / Notes | Precision / Size |
|---|---|---|---|---|
| **1. Text Detection** | **PaddleOCR `PP-OCRv5_det_mobile`** | **No** *(stock upstream)* | Upstream PaddleOCR v5 | `4.8 MB` (TRT FP16) |
| **2. Text Recognition** | **PaddleOCR `en_PP-OCRv5_rec_mobile`** | **No** *(stock upstream)* | Upstream PaddleOCR v5 English | `7.8 MB` (TRT FP16) |
| **3. 2D PII Classifier** | **`screen-redact-32m`** (`ettin_2d.onnx`) | **Yes** *(2D BBox embeddings on `jhu-clsp/ettin-encoder-32m`, distilled from 68M teacher)* | Synthetic dev/UI corpus + NVIDIA Nemotron-PII + OCR-aligned `2560×1440` desktop layouts with **100% synthetic dummy secrets** *(see [`MODEL_CARD.md`](MODEL_CARD.md))* | `65.9 MB` (GeGLU-safe FP16, SHA-256 verified) |

<details>
<summary>View <code>--debug-overlay</code> diagnostic HUD</summary>

![Debug HUD overlay](docs/assets/demo-debug-hud.png)

</details>

---

## Policy, Configuration & Honest Scope

- **Default 2-Category Policy:** Redacts **(1) secrets & credentials** (API keys, JWTs, passwords, `.env`/JSON secrets, DB URIs, private keys, PINs, cards) and **(2) personal contact & location** (emails, phone numbers, street addresses, non-local IPs). Keeps code, identifiers, generic person names, file paths *(opt-in via `redact_home_paths`)*, git diffs, timestamps, and public URLs visible.
- **Configuration:** Edit [`screen_redact/settings.json`](screen_redact/settings.json) (`delay_ms`, `fps`, `hold_last_safe_ms`, `retroactive_typing`, `hover_lock`, `threshold`, `redact_home_paths`, mask RGB colors) and optional gitignored **`blocklist.txt`** *(always redact, always wins)* and **`allowlist.txt`** *(exact-match never redact)*. Startup is fail-closed: missing explicitly configured files or missing `screen-redact-32m` abort instead of silently degrading.
- **Tested Scope & Limits:**
  - **Host:** Windows 10/11 + NVIDIA GPU (`2560×1440 @ 60 FPS` fixed in `publish.py` / `obs/channel.hpp`). Captures **any OS over HDMI** with zero software on the streamed machine.
  - **Domain:** English developer UIs (`>= 25` RGB contrast, `7–84 px` line height). Not designed for IRL outdoor cameras, QR codes, or non-English scripts.
  - **Wallet seed phrases:** Plain English 12/24-word BIP-39 phrases look like prose and are **not** caught by default—put critical words in `blocklist.txt` or post-train.
  - **Statistical bound:** `0/305` misses on our held-out real test split supports a ~`1%` 95% upper bound on similar screens; always pair with `blocklist.txt` for mission-critical strings.

---

## Build Your Own Dataset & Post-Train

Reproduce the full `68M teacher → screen-redact-32m` distillation pipeline on any Linux GPU VM (`L4`, `A10G`, `RTX 3090+`):

```bash
./train/cloud_setup.sh

# Optionally mix in your own OCR-aligned captures (using synthetic dummy secrets):
uv run --extra datagen python -m capture_real.run_capture --out data/real_captures
uv run --extra datagen python -m datagen.align_captures --captures data/real_captures --models models --out data/aligned
uv run --extra datagen python -m datagen.augment --in-jsonl data/aligned/train.jsonl --out-jsonl data/aligned/train_aug.jsonl --copies 12
EXTRA_TRAIN=data/aligned/train_aug.jsonl ./train/cloud_setup.sh
```

---

## Tests & Licensing

```bash
uv sync --python 3.12 --extra runtime-cpu --extra datagen --extra dev
uv run ruff check screen_redact datagen capture_real train scripts bench tests
uv run pytest -v
```

- **Layout:** `screen_redact/` (runtime), `obs/` (C++ OBS plugin), `bench/` (**VibecodeBench**), `datagen/` & `capture_real/` (corpus + real-app capture), `train/` (distillation + ONNX export), `scripts/` (Windows setup & model downloader), `tests/` (unit + 16 Z3 proofs + 27 Hypothesis tests).
- **Licenses:** Python runtime, training code, VibecodeBench, and `screen-redact-32m` weights are **`Apache-2.0`** ([`LICENSE`](LICENSE)). The native OBS Studio plugin (`obs/`) is **`GPL-2.0-or-later`** ([`obs/LICENSE`](obs/LICENSE)) to match `libobs`. Upstream PaddleOCR v5 and `jhu-clsp/ettin-encoder-*` weights are **`Apache-2.0`**.
