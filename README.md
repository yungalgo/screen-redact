<div align="center">

# Stream Shield

**Real-time, fail-closed secret & PII redaction for vibecoding livestreams in OBS (2560x1440 @ 60 FPS).**

**`10.1 ms` p50 / `31.5 ms` p95** on RTX 3090 | **`100.0%` recall, `0` flickers** on VibeStreamBench

[![CI](https://github.com/yungalgo/stream-shield/actions/workflows/ci.yml/badge.svg)](https://github.com/yungalgo/stream-shield/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/yungalgo/stream-shield?color=2ecc71)](https://github.com/yungalgo/stream-shield/releases/latest)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-stream--shield--32m-ffd21e.svg)](https://huggingface.co/yungalgo/stream-shield-32m)
[![License](https://img.shields.io/badge/license-Apache--2.0%20%2F%20GPL--2.0%2B-38bdf8.svg)](LICENSE)
[![Formal Proofs](https://img.shields.io/badge/Z3%20SMT%20proofs-17%20UNSAT-a78bfa.svg)](tests/test_formal_invariants.py)

<br/>

![Live before and after redaction on NVIDIA RTX 3090 across real macOS OMP, Safari, and Finder](docs/assets/demo-live.gif)

<sub>Real NVIDIA RTX 3090 TensorRT FP16 output on live `2560x1440` macOS captures of OMP, Safari, and Finder (with synthetic dummy secrets). API keys, DB URIs, emails, phones, addresses, and cards are masked live while code and UI stay readable.</sub>

<br/>

[Why I built this](#why-i-built-this) · [Choose your path](#choose-your-path) · [Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Configuration](#configuration--limits) · [Train your own](#train-on-your-own-apps) · [Repo map](#repo-map)

</div>

---

## Why I built this

With coding agents like [OMP](https://github.com/can1357/oh-my-pi), [Pi](https://pi.dev), [AGY](https://antigravity.google), [Claude Code](https://github.com/anthropics/claude-code), and [Codex](https://github.com/openai/codex) exploding in popularity, livestreaming is starting to shift from watching streamers just game to watching them build live. Watching [xQc vibecoding on stream](https://x.com/gabexeet/status/2131604208357106116) made that feel like a real new meta.

<div align="center">
  <a href="https://x.com/gabexeet/status/2131604208357106116">
    <img src="docs/assets/xqc-vibecoding.gif" alt="xQc vibecoding live on stream with AI coding agents" width="680" />
  </a>
  <br/>
  <sub>Clip via <a href="https://x.com/gabexeet/status/2131604208357106116">@gabexeet</a></sub>
</div>

I wanted something I could put in front of my own live coding sessions as a line of defense in case I flashed an API key or personal info. I searched around, and nothing worked out of the box to the bar I wanted: no FPS drop, clean redaction quality, low latency, and fully local. So I created Stream Shield.

---

## Choose your path

| If you want to... | Start here |
|---|---|
| **1. Stream live in OBS** *(Windows + NVIDIA GPU, pre-trained weights)* | Follow [Quickstart](#quickstart) (one setup script + OBS source) |
| **2. Tune policy or train on your own apps** *(custom themes, blocklists, fine-tune)* | Edit [Configuration](#configuration--limits) or run the [dataset builder & fine-tuner](#train-on-your-own-apps) |
| **3. Benchmark redactors or use the 32M model standalone** *(Apache-2.0 ONNX)* | Run [VibeStreamBench](bench/README.md) or grab [`yungalgo/stream-shield-32m`](https://huggingface.co/yungalgo/stream-shield-32m) |

Built and tested on Windows + NVIDIA (`2560x1440 @ 60 FPS` HDMI capture). PRs for other OSes, capture paths, or resolutions are welcome.

---

## Quickstart

**Requirements:** Windows 10/11 + NVIDIA GPU (tested on RTX 3090), OBS Studio 30+, [`uv`](https://docs.astral.sh/uv/) (`winget install astral-sh.uv`), and FFmpeg (`winget install Gyan.FFmpeg`).

**1. Clone and run one-command setup** (installs Python 3.12 + CUDA 12 / TensorRT 10, SHA-256 verified models, pre-built `stream-shield-obs.dll`, and runs a GPU self-check):

```powershell
git clone https://github.com/yungalgo/stream-shield.git
cd stream-shield
.\scripts\windows\setup.ps1
```

**2. Lock NVIDIA boost clocks** *(recommended, once in an Administrator PowerShell; prevents PowerMizer P8 throttling via direct `nvidia-smi` tasks)*:

```powershell
.\scripts\windows\install-gpu-boost.ps1
```

**3. Configure OBS Studio:** Remove raw display/capture sources from your streaming scene, add **Stream Shield**, and leave **Channel ID** blank (auto-connects locally).

**4. Start live 60 FPS capture** (replace with your DirectShow capture device name):

```powershell
.\scripts\windows\run-stream-shield.ps1 -Capture -Device "AVerMedia HD Capture GC573 1"
```

Useful flags: `-DebugOverlay` shows live OCR/mask boxes and latency; `-Slate` verifies OBS connectivity without a capture card. To build `stream-shield-obs.dll` from source instead of using the release binary, run `.\obs\build-obs-dll.ps1` (Visual Studio C++ Build Tools + CMake).

---

## Benchmarks

### VibeStreamBench (`2560x1440` Head-to-Head)

![VibeStreamBench head-to-head recall and p95 latency vs NVIDIA GLiNER-PII, GLiNER2, and Microsoft Presidio](docs/assets/vibestreambench-results.png)

<details>
<summary>Exact numbers & reproduction command (<code>8</code> clips, <code>220</code> frames, <code>726</code> secrets, <code>manifest=882819028634</code>)</summary>

All systems share the exact same TensorRT FP16 `PP-OCRv5` detector/recognizer, static-frame dedup, spatial pane splitter, and pane text cache on RTX 3090 ([benchmark guide](bench/README.md)):

| System *(RTX 3090, shared TRT `PP-OCRv5` + pane cache)* | Secret Recall | Secret Leak Rate | Clean Word Loss | Secret Flickers | E2E `p50` | E2E `p95` | `<= 49 ms` Pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`stream-shield` (Full)** *(32M TRT FP16 + floor + ledger)* | **`100.00%`** *(726/726)* | **`0.00%`** | **`0.355%`** | **`0`** | **`12.87 ms`** | **`35.71 ms`** | **`99.1%`** |
| **`stream-shield-32m` only** *(no floor, no ledger)* | **`95.73%`** *(695/726)* | **`4.27%`** | **`0.355%`** | **`0`** | **`11.60 ms`** | **`30.56 ms`** | **`100.0%`** |
| **NVIDIA `nvidia/gliner-PII`** *(CUDA FP16)* | `88.98%` *(646/726)* | `11.02%` | `0.818%` | `0` | `64.98 ms` | `124.69 ms` | `47.7%` |
| **GLiNER2** (`fastino/gliner2-base-v1`, CUDA FP16) | `75.07%` *(545/726)* | `24.93%` | `5.136%` | `1` | `38.62 ms` | `72.56 ms` | `69.5%` |
| **`urchade/gliner_multi_pii-v1`** *(CUDA FP16)* | `61.29%` *(445/726)* | `38.71%` | `0.455%` | `8` | `40.68 ms` | `84.35 ms` | `69.1%` |
| **Regex Floor Only** *(no ML classifier)* | `57.30%` *(416/726)* | `42.70%` | `0.000%` | `0` | `8.54 ms` | `27.82 ms` | `100.0%` |
| **Microsoft Presidio** *(spaCy `en_core_web_sm`)* | `35.95%` *(261/726)* | `64.05%` | `1.682%` | `0` | `31.71 ms` | `64.99 ms` | `85.9%` |

```bash
uv run vibestream-bench --adapters stream-shield stream-shield-32m-only regex-floor --device cuda
```

</details>

### Real-Time `2560x1440 @ 60 FPS` Latency

![End-to-end 2560x1440 @ 60 FPS latency across 5 workloads and 10s live Gate test on RTX 3090](docs/assets/rtx3090-latency.png)

Full distillation ablations (`68M -> 32M -> 17M`), held-out real-desktop OCR numbers (`0/305` misses, `0.00%` clean-screen FP), CPU hot-path speedups, **17 Z3 SMT proofs**, and **29 Hypothesis property tests** are in [`docs/benchmarks.md`](docs/benchmarks.md).

---

## Architecture

![Pipeline architecture: stock PaddleOCR v5 stages vs our trained stream-shield-32m classifier and fail-closed OBS plugin](docs/assets/architecture.png)

<details>
<summary>Real RTX 3090 <code>--debug-overlay</code> HUD (<code>12.4 ms</code> frame: green OCR boxes, red masked spans)</summary>

<br/>

![Real RTX 3090 debug overlay HUD showing 12.4 ms TensorRT FP16 telemetry](docs/assets/demo-debug-hud.png)

</details>

---

## Configuration & Limits

| Setting | Behavior |
|---|---|
| **Redacted by default** | **Secrets & credentials** (API keys, JWTs, passwords, `.env`/JSON secrets, DB URIs, private keys, PINs, cards) and **personal contact & location** (emails, phones, street addresses, non-loopback IPs). |
| **Kept visible** | Source code, generic person names, file paths *(opt-in via `redact_home_paths`)*, git diffs, K8s pods, commit SHAs, timestamps, and public URLs. |
| **Config files** | [`stream_shield/settings.json`](stream_shield/settings.json) (`delay_ms`, `fps`, `hold_last_safe_ms`, `retroactive_typing`, `hover_lock`, `threshold`, `redact_home_paths`, mask RGB) + optional gitignored `blocklist.txt` *(always wins)* and `allowlist.txt` *(exact match)*. Startup fails closed if an explicit config file or model is missing. |

**Known limits:**
- **Platform:** Runs on Windows 10/11 + NVIDIA GPU at `2560x1440 @ 60 FPS` (captures any OS over HDMI with zero software on the streamed machine).
- **UI & contrast:** Tuned for English desktop UIs (`>= 25` RGB contrast, `7-84 px` line height).
- **Plain-English seeds & bounds:** 12/24-word BIP-39 wallet seed phrases look like normal prose, so put critical strings in `blocklist.txt`. At `N=305`, `0/305` held-out misses supports a ~`1%` 95% upper bound.

---

## Train on Your Own Apps

**Reproduce `stream-shield-32m`** (68M teacher -> 32M distilled FP16 ONNX on a Linux GPU VM):

```bash
./train/cloud_setup.sh
```

**Mix in your own apps & themes** (capture with fake dummy secrets only):

```bash
uv run --extra datagen python -m capture_real.run_capture --out data/real_captures
uv run --extra datagen python -m datagen.align_captures --captures data/real_captures --models models --out data/aligned
uv run --extra datagen python -m datagen.augment --in-jsonl data/aligned/train.jsonl --out-jsonl data/aligned/train_aug.jsonl --copies 12
EXTRA_TRAIN=data/aligned/train_aug.jsonl ./train/cloud_setup.sh
```

**Run lint, unit tests, 17 Z3 proofs, and 29 Hypothesis property tests locally:**

```bash
uv sync --python 3.12 --extra runtime-cpu --extra datagen --extra dev
uv run ruff check stream_shield datagen capture_real train scripts bench tests && uv run pytest -q
```

---

## Repo Map

| Path | What lives here |
|---|---|
| [`stream_shield/`](stream_shield/) | Live OCR, `stream-shield-32m` inference, regex floor, temporal ledger, hover lock, fail-closed Gate, and `settings.json` |
| [`obs/`](obs/) | Native C++ Windows OBS plugin (`stream-shield-obs.dll`, `GPL-2.0-or-later`) and build script |
| [`scripts/windows/`](scripts/windows/) | One-command setup (`setup.ps1`), live runner (`run-stream-shield.ps1`), and zero-UAC GPU boost installer |
| [`bench/`](bench/) | [VibeStreamBench](bench/README.md) deterministic `2560x1440` streaming benchmark and redactor adapters |
| [`datagen/`](datagen/) & [`capture_real/`](capture_real/) | Synthetic UI corpus generator, real-desktop capture runner, OCR aligner, and augmenter |
| [`train/`](train/) | 2D BBox transformer training, 68M->32M knowledge distillation, and FP16 ONNX export (`cloud_setup.sh`) |
| [`tests/`](tests/) | Unit tests, [17 Z3 formal proofs](tests/test_formal_invariants.py), and [29 Hypothesis property tests](tests/test_bug_properties.py) |

**More docs:** [`docs/benchmarks.md`](docs/benchmarks.md) · [`bench/README.md`](bench/README.md) · [`MODEL_CARD.md`](MODEL_CARD.md) · [`Hugging Face`](https://huggingface.co/yungalgo/stream-shield-32m)  
**Licensing:** Python runtime, VibeStreamBench, training code, and `stream-shield-32m` weights are **`Apache-2.0`** ([`LICENSE`](LICENSE)). The native OBS plugin (`obs/`) is **`GPL-2.0-or-later`** ([`obs/LICENSE`](obs/LICENSE)) to match `libobs`. Upstream PaddleOCR v5 and `jhu-clsp/ettin-encoder-*` weights are **`Apache-2.0`**.
