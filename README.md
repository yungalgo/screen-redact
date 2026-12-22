<div align="center">

# screen-redact

**The fastest open-source, fail-closed secret & PII redactor for `2560x1440 @ 60 FPS` coding livestreams.**

**4x the pixels and 2x the frame rate of 720p@30fps** | **`10.1 ms` p50 / `31.5 ms` p95** live on RTX 3090 | **`100.0%` recall, `0` flickers** on VibeStreamBench | **`17` Z3 formal proofs** | **100% ungated `Apache-2.0` weights**

[![CI](https://github.com/yungalgo/screen-redact/actions/workflows/ci.yml/badge.svg)](https://github.com/yungalgo/screen-redact/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/yungalgo/screen-redact?color=2ecc71)](https://github.com/yungalgo/screen-redact/releases/latest)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-screen--redact--32m-ffd21e.svg)](https://huggingface.co/yungalgo/screen-redact-32m)
[![License](https://img.shields.io/badge/license-Apache--2.0%20%2F%20GPL--2.0%2B-38bdf8.svg)](LICENSE)
[![Formal Proofs](https://img.shields.io/badge/Z3%20SMT%20proofs-17%20UNSAT-a78bfa.svg)](tests/test_formal_invariants.py)
[![VibeStreamBench](https://img.shields.io/badge/VibeStreamBench-100.0%25%20%7C%2035.7ms%20p95-2dd4bf.svg)](bench/README.md)

<br/>

![Live before and after redaction on NVIDIA RTX 3090 across live secret typing, scrolling dashboard, and clipboard hover](docs/assets/demo-live.gif)

<sub>Real NVIDIA RTX 3090 TensorRT FP16 output on synthetic `2560x1440` screens. Secrets, keys, passwords, emails, phones, addresses, and IPs are masked live while code, git logs, and UI stay readable.</sub>

</div>

---

## Why I built this

Vibe coding on stream has been taking off (especially after the xQc stream), with more people building live using agents like [OMP](https://github.com/can1357/oh-my-pi), [Pi](https://pi.dev), [AGY](https://antigravity.google), [Claude Code](https://github.com/anthropics/claude-code), and [Codex](https://github.com/openai/codex).

There has not really been a serious open system to protect against PII and secret leaks at livestream speed. Closed projects like [Blink](https://huggingface.co/Igorblinkk/Blink-4.3M) claim near-perfect scores on their own self-designed benchmark ([StreamBench](https://github.com/IgorBlink/StreamBench)), which grades synthetic pixel-art games, outdoor street signs, and a Clean split that is half Russian Cyrillic, while shipping zero public weights to verify any of it. Meanwhile, open general-purpose models like NVIDIA `gliner-PII` (`124.7 ms` p95) and `GLiNER2` (`72.6 ms` p95) blow past a `49 ms` budget at `1440p`, and regexes or Microsoft Presidio miss bare passwords, DB URIs, and custom tokens.

So I built `screen-redact` to beat every open baseline on recall, false positives, and `1440p @ 60 FPS` speed, with every single weight, proof, benchmark, and line of C++/Python code completely open. Even standalone (no regex floor, no ledger), our 32M distilled model (`screen-redact-32m`) outperforms NVIDIA's 435M `gliner-PII` on recall (`95.7%` vs `89.0%`) and clean word loss (`2.3x` lower) while running `4.1x` faster (`30.6 ms` vs `124.7 ms` p95).

Core features:
- **Native `2560x1440 @ 60 FPS` fail-closed OBS pipeline:** stock PaddleOCR v5 + our distilled `screen-redact-32m` 2D transformer in TensorRT FP16 + native C++ OBS plugin (`200 ms` watchdog that drops to black if anything stalls).
- **Formally verified safety invariants:** `17` Z3 SMT proofs (`UNSAT`) and `29` Hypothesis property tests running in CI on every commit.
- **Custom dataset builder & fine-tuning:** scripts to generate your own training data and run a fast fine-tune/distillation pass for your own apps and themes.
- **Customizable configuration:** `settings.json` plus `blocklist.txt` and `allowlist.txt` for buffer delay, FPS, thresholds, hover lock, retroactive typing, and mask colors.
- **Open benchmark (`VibeStreamBench`):** reproducible `2560x1440` streaming benchmark with adapters to compare against other tools.
- **Built for one setup, easy to extend:** tested on Windows + NVIDIA (`2560x1440 @ 60 FPS` HDMI capture), and open-source contributions are welcome for other operating systems, capture paths, or resolutions.

---

## VibeStreamBench (`2560x1440` Head-to-Head)

![VibeStreamBench head-to-head recall and p95 latency vs NVIDIA GLiNER-PII, GLiNER2, and Microsoft Presidio](docs/assets/vibestreambench-results.png)

<details>
<summary>Exact VibeStreamBench numbers & reproduction command (<code>8</code> clips, <code>220</code> frames, <code>726</code> secrets, <code>manifest=882819028634</code>)</summary>

All systems share the exact same TensorRT FP16 `PP-OCRv5` detector/recognizer, static-frame dedup, spatial pane splitter, and pane text cache on the same RTX 3090 `2560x1440` frames ([full benchmark guide](bench/README.md)):

| System *(RTX 3090, shared TRT `PP-OCRv5` + pane cache)* | Secret Recall | Secret Leak Rate | Clean Word Loss | Secret Flickers | E2E `p50` | E2E `p95` | `<= 49 ms` Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`screen-redact` (Full)** *(32M TRT FP16 + floor + ledger)* | **`100.00%`** *(726/726)* | **`0.00%`** | **`0.355%`** | **`0`** | **`12.87 ms`** | **`35.71 ms`** | **`99.1%`** |
| **`screen-redact-32m` only** *(no floor, no ledger)* | **`95.73%`** *(695/726)* | **`4.27%`** | **`0.355%`** | **`0`** | **`11.60 ms`** | **`30.56 ms`** | **`100.0%`** |
| **NVIDIA `nvidia/gliner-PII`** *(CUDA FP16)* | `88.98%` *(646/726)* | `11.02%` | `0.818%` | `0` | `64.98 ms` | `124.69 ms` | `47.7%` |
| **GLiNER2** (`fastino/gliner2-base-v1`, CUDA FP16) | `75.07%` *(545/726)* | `24.93%` | `5.136%` | `1` | `38.62 ms` | `72.56 ms` | `69.5%` |
| **`urchade/gliner_multi_pii-v1`** *(CUDA FP16)* | `61.29%` *(445/726)* | `38.71%` | `0.455%` | `8` | `40.68 ms` | `84.35 ms` | `69.1%` |
| **Regex Floor Only** *(no ML classifier)* | `57.30%` *(416/726)* | `42.70%` | `0.000%` | `0` | `8.54 ms` | `27.82 ms` | `100.0%` |
| **Microsoft Presidio** *(spaCy `en_core_web_sm`)* | `35.95%` *(261/726)* | `64.05%` | `1.682%` | `0` | `31.71 ms` | `64.99 ms` | `85.9%` |

```bash
uv run vibestream-bench --adapters screen-redact screen-redact-32m-only regex-floor --device cuda
```

</details>

---

## Real-Time `2560x1440 @ 60 FPS` Latency

![End-to-end 2560x1440 @ 60 FPS latency across 5 workloads and 10s live Gate test on RTX 3090](docs/assets/rtx3090-latency.png)

Distillation ablations (`68M -> 32M -> 17M`), held-out real-desktop OCR numbers (`0/305` classifier misses, `0.00%` clean-screen FP), CPU hot-path speedups, **17 Z3 SMT proofs**, **29 Hypothesis property tests**, and zero-shot `StreamBench 1.1` notes are in **[`docs/benchmarks.md`](docs/benchmarks.md)**.

---

## Quickstart (Windows Capture PC + OBS Studio)

**Requirements:** Windows 10/11 with an NVIDIA GPU (tested on RTX 3090), OBS Studio 30+, [`uv`](https://docs.astral.sh/uv/) (`winget install astral-sh.uv`), and FFmpeg (`winget install Gyan.FFmpeg`).

```powershell
git clone https://github.com/yungalgo/screen-redact.git
cd screen-redact

# 1. One-command setup: Python 3.12 + CUDA/TensorRT 10, SHA-256 verified models,
#    pre-built OBS plugin (screen-redact-obs.dll), and GPU self-check:
.\scripts\windows\setup.ps1

# 2. (Recommended, once in Admin PowerShell) Lock NVIDIA boost clocks via direct nvidia-smi tasks:
.\scripts\windows\install-gpu-boost.ps1

# 3. In OBS Studio: remove raw capture sources, add "Screen Redact", and leave Channel ID blank.

# 4. Start live 60 FPS filtered capture (replace with your DirectShow capture device name):
.\scripts\windows\run-screen-redact.ps1 -Capture -Device "AVerMedia HD Capture GC573 1"
```

Prefer building `screen-redact-obs.dll` from source? Run `.\obs\build-obs-dll.ps1` with Visual Studio C++ Build Tools + CMake. Pass `-DebugOverlay` for live boxes and timing, or `-Slate` to test OBS connectivity.

---

## Architecture: Stock vs. Trained

![Pipeline architecture: stock PaddleOCR v5 stages vs our trained screen-redact-32m classifier and fail-closed OBS plugin](docs/assets/architecture.png)

<details>
<summary>Real RTX 3090 <code>--debug-overlay</code> HUD (<code>12.4 ms</code> frame: green OCR boxes, red masked spans with confidence tags)</summary>

<br/>

![Real RTX 3090 debug overlay HUD showing 12.4 ms TensorRT FP16 telemetry](docs/assets/demo-debug-hud.png)

</details>

---

## Policy, Configuration & Known Limits

- **What gets redacted:** (1) secrets and credentials (API keys, JWTs, passwords, `.env`/JSON secrets, DB URIs, private keys, PINs, card numbers) and (2) personal contact and location (emails, phone numbers, street addresses, non-loopback IPs). Code, generic person names, file paths *(opt-in via `redact_home_paths`)*, git diffs, K8s pods, commit SHAs, timestamps, and public URLs stay visible.
- **Configuration:** Edit [`screen_redact/settings.json`](screen_redact/settings.json) (`delay_ms`, `fps`, `hold_last_safe_ms`, `retroactive_typing`, `hover_lock`, `threshold`, `redact_home_paths`, mask RGB colors) plus optional gitignored **`blocklist.txt`** *(always redact, always wins)* and **`allowlist.txt`** *(exact-match never redact)*. Startup fails closed if an explicitly configured file or `screen-redact-32m` is missing.
- **Known limits:** Runs on Windows 10/11 + NVIDIA GPU at `2560x1440 @ 60 FPS` (captures any OS over HDMI with no software on the streamed machine). Tuned for English desktop UIs (`>= 25` RGB contrast, `7-84 px` line height). Plain-English 12/24-word BIP-39 wallet seed phrases look like normal prose and are not caught by default, so add any critical strings to `blocklist.txt`. At `N=305`, `0/305` real held-out misses supports a ~`1%` 95% upper bound; pair with `blocklist.txt` for anything you cannot risk showing.

---

## Post-Train on Your Own Apps & Tests

```bash
# Reproduce the 68M teacher -> screen-redact-32m distillation pipeline on a Linux GPU VM:
./train/cloud_setup.sh

# Or mix in your own OCR-aligned captures (captured with fake dummy secrets):
uv run --extra datagen python -m capture_real.run_capture --out data/real_captures
uv run --extra datagen python -m datagen.align_captures --captures data/real_captures --models models --out data/aligned
uv run --extra datagen python -m datagen.augment --in-jsonl data/aligned/train.jsonl --out-jsonl data/aligned/train_aug.jsonl --copies 12
EXTRA_TRAIN=data/aligned/train_aug.jsonl ./train/cloud_setup.sh

# Run lint, unit tests, 17 Z3 SMT proofs, and 29 Hypothesis property tests locally:
uv sync --python 3.12 --extra runtime-cpu --extra datagen --extra dev
uv run ruff check screen_redact datagen capture_real train scripts bench tests && uv run pytest -q
```

**More docs:** [`bench/README.md`](bench/README.md) (VibeStreamBench) | [`docs/benchmarks.md`](docs/benchmarks.md) (full tables & Z3 proofs) | [`MODEL_CARD.md`](MODEL_CARD.md) (`screen-redact-32m` model card) | [`Hugging Face`](https://huggingface.co/yungalgo/screen-redact-32m).  
**Licensing:** Python runtime, VibeStreamBench, training code, and `screen-redact-32m` weights are **`Apache-2.0`** ([`LICENSE`](LICENSE)). The native OBS plugin (`obs/`) is **`GPL-2.0-or-later`** ([`obs/LICENSE`](obs/LICENSE)) to match `libobs`. Upstream PaddleOCR v5 and `jhu-clsp/ettin-encoder-*` weights are **`Apache-2.0`**.
