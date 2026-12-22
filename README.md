# screen-redact

**Real-time, fail-closed PII and secret redaction for `2560×1440 @ 60 FPS` programming livestreams in OBS — 100% open source and ungated (`Apache-2.0`).**

- **Native `2560×1440 @ 60 FPS`** *(4× the pixels and 2× the frame rate of 720p @ 30 fps)* with a **`49 ms` fail-closed deadline** on RTX 3090 (**`1.02–2.32 ms`** classifier latency in TensorRT FP16 for 1–4 batched panes).
- **100% on-device & fail-closed OBS plugin included (`screen-redact-obs.dll`):** OBS only ever receives frames that have cleared the redaction gate; any stall, crash, or error drops immediately to opaque black via a native C++ `200 ms` watchdog.
- **Formally verified & open:** **16 Z3 SMT proofs** (`UNSAT`) + **27 Hypothesis property tests** in CI, plus the full dataset generator, OCR aligner, and knowledge-distillation trainer so you can post-train for your own apps.

![Before and after live redaction on a synthetic developer desktop](docs/assets/demo-comparison.png)
*Live output of stock PaddleOCR v5 + our distilled `screen-redact-32m` classifier + deterministic floor on a 100% synthetic split-pane desktop: API keys, passwords, JWTs, webhook secrets, emails, phone numbers, and street addresses are surgically masked while code, git diffs, metrics, SQL, and UI chrome stay crisp.*

---

## Architecture

```mermaid
flowchart LR
    A["HDMI Capture Card<br/>2560x1440 @ 60 FPS"] --> B["1. PaddleOCR PP-OCRv5 Det<br/>(Stock) 4x4 Dirty-Tile Grid"]
    B --> C["2. PaddleOCR PP-OCRv5 Rec<br/>(Stock) Cached CTC + Char Bounds"]
    C --> D["3. screen-redact-32m<br/>(Trained) Batched 2D FP16"]
    C --> E["Deterministic Floor<br/>+ blocklist / allowlist"]
    D --> F["Temporal Ledger<br/>+ Hover Lock"]
    E --> F
    F --> G["Fail-Closed Gate<br/>49 ms Deadline"]
    G --> H["4-Slot Win32 SHM<br/>SRSAFE01"]
    H --> I["OBS Plugin<br/>Screen Redact<br/>200 ms Watchdog"]
```

<details>
<summary>Inspect diagnostic <code>--debug-overlay</code> view (green OCR lines, red masked spans with confidence tags, live telemetry)</summary>

![Debug HUD overlay rendered by ScreenRedactor on CPU](docs/assets/demo-debug-hud.png)
*Rendered via `render_debug_overlay()` on CPU (macOS) for documentation; on NVIDIA RTX 3090 with TensorRT FP16, `screen-redact-32m` runs in `1.02–2.32 ms`.*

</details>

---

## What Is Stock vs. What We Trained

Only Stage 3 (`screen-redact-32m`) is custom-architected, fine-tuned, and distilled by us. Stages 1 and 2 are unmodified stock upstream PaddleOCR v5 models.

| Stage | Model Name & File | Trained by Us? | Training Data | Size / Precision | License |
|---|---|---|---|---|---|
| **1. Text Detection** | **PaddleOCR `PP-OCRv5_det_mobile`** (`ch_PP-OCRv5_det_mobile.onnx`) | **No** *(stock upstream, unmodified)* | Upstream PaddleOCR v5 | `4.8 MB` (TRT FP16) | Apache-2.0 |
| **2. Text Recognition** | **PaddleOCR `en_PP-OCRv5_rec_mobile`** (`en_PP-OCRv5_rec_mobile.onnx`) | **No** *(stock upstream, unmodified)* | Upstream PaddleOCR v5 English | `7.8 MB` (TRT FP16) | Apache-2.0 |
| **3. 2D PII Classifier** | **`screen-redact-32m`** (`models/ettin_2d/ettin_2d.onnx`) | **Yes** *(2D BBox embeddings added to `jhu-clsp/ettin-encoder-32m`, fine-tuned as 68M teacher, knowledge-distilled to 32M mixed FP16)* | (a) Synthetic dev/UI corpus + NVIDIA Nemotron-PII (filtered to 2 categories); (b) private `2560×1440` macOS captures (`cmux`, Safari, Maccy, Finder) where **100% of injected secrets were fake synthetic dummies** *(raw screenshots withheld only to avoid archiving personal OS chrome/tabs)* | `65.9 MB` (GeGLU-safe mixed FP16, SHA-256 verified) | Apache-2.0 |
| **4. Floor & User Lists** | Deterministic regex/Luhn floor (`floor.py`) + `blocklist.txt` / `allowlist.txt` | Rule-based | N/A | `0 MB` | Apache-2.0 |
| **5. Gate & OBS Plugin** | `gate.py`, `ledger.py`, `publish.py`, `screen-redact-obs.dll` | Deterministic runtime + C++ `libobs` | N/A | `~50 KB` native DLL | Apache-2.0 / `GPL-2.0-or-later` (`obs/`) |

**Default 2-Category Redaction Policy:**
- **Redacted:** (1) Secrets & credentials (API keys, JWT/OAuth/session tokens, passwords, `.env`/JSON secret values, private keys, PINs, card numbers) and (2) personal contact & location (emails, phone numbers, street addresses, non-local IPs).
- **Kept visible:** Source code, identifiers, generic person names (intentional so git/author UIs stay readable), file paths *(opt-in via `redact_home_paths`)*, timestamps, terminal prompts, public URLs/repos, and ordinary prose.

---

## Benchmarks & Formal Verification

### 1. Held-Out Real-Desktop OCR Test Split (305 PII Spans) & GPU Latency

Evaluated on our untouched real-desktop OCR test split (`305` ground-truth PII spans across terminal/CLI agents, browser, Finder, and clipboard manager) and a 500-screen synthetic + Nemotron-PII hard-negative split (`1,095` spans):

| Model | ONNX Size | Dynamic Batch | Classifier Missed (Real Test) | Partial Span Err | Clean-Line FP | Clean-Screen FP | L4 CUDA `b=1, L=512` | L4 CUDA `b=4, L=640` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher `68M FP32` (`thr=0.15`) | `279.8 MB` | No (`b=1`) | `0/305` (`0.00%`) | `1.97%` | `0.40%` | `1.85%` | `6.80 ms` | `37.55 ms` *(4× seq)* |
| Teacher `68M FP16` (`thr=0.15`) | `139.3 MB` | Yes (`b=1..16`) | `0/305` (`0.00%`) | `0.98%` | `0.32%` | `3.70%` | `6.76 ms` | `44.85 ms` |
| **`screen-redact-32m` (`thr=0.10`)** | **`65.9 MB`** | **Yes (`b=1..16`)** | **`0/305` (`0.00%`)** | **`0.98%`** | **`0.22%`** | **`0.00%`** | **`2.61 ms`** | **`16.22 ms`** |
| Fast `17M KD FP16` (`thr=0.10`) | `35.3 MB` | Yes (`b=1..16`) | `0/305` (`0.00%`) | `1.31%` | `0.25%` | `1.85%` | `1.74 ms` | `6.41 ms` |

**Measured NVIDIA RTX 3090 TensorRT FP16 Latency (`screen-redact-32m`, SM86 engine, boost clocks locked, all logits verified finite):**

| Batch / Sequence Shape | RTX 3090 TRT FP16 |
|---|---:|
| `b=1, L=256` *(single compact pane)* | **`1.02 ms`** |
| `b=1, L=512` *(single dense pane)* | **`1.17 ms`** |
| `b=2, L=512` *(split-screen 2 panes batched)* | **`1.21 ms`** |
| `b=4, L=640` *(4 dense panes batched)* | **`2.32 ms`** |

### 2. Zero-Shot Third-Party Evaluation on [`StreamBench 1.1`](https://github.com/IgorBlink/StreamBench) (`--quick`)

Evaluated completely **zero-shot** (never trained on StreamBench, pixel-art games, QR codes, or outdoor video) using StreamBench's official `--quick` suite (`public-0372` Classic + `irl-public-0011` Street + 10 Clean desktop layouts). *Per StreamBench rules, `--quick` is a smoke subset and is not directly comparable to the full 230-clip held-out archive:*

| StreamBench 1.1 Track (`--quick`) | `screen-redact` Result (Zero-Shot) | Notes |
|---|---:|---|
| **`Classic`** (`public-0372`, 720p game + popups) | **`59.91 / 100`** (`9/30` leaked; `92.9%` text visible, `96.9%` game visible) | **100% caught (`0` leaked)** on `apikey`, `address`, `iban`, `pin`, `totp`, `wifi`, `streamkey`, `code`, `balance`. Misses were mainly out-of-policy `qr` (`2/2`), `name` (`1/1`), and `meet` (`1/1`) plus `password` (`2/3`), `backup` (`2/10`), `ip` (`1/2`). |
| **`Clean`** (10 secret-free desktop apps) | **`0.500%` word loss** (`0.071%` screen area masked; `26.3%` interrupted frames) | **`0.000%` word loss (0 masked pixels)** across 6 of 10 layouts: `assistant`, `terminal`, `teamchat`, `sheet`, `settings`, `media`. |
| **`Street`** (`irl-public-0011`, outdoor camera) | **`0.00 / 100`** (`38/38` exposed) | Expected out-of-domain: `screen-redact` is a desktop UI redactor, not an IRL outdoor street-sign / license-plate detector. |

### 3. CPU Hot-Path Speedups & Formal Verification (Z3 + Hypothesis)

Every safety-critical CPU stage has been profiled, formally proven in **Z3 SMT** (`tests/test_formal_invariants.py`), and fuzz-tested with **Hypothesis** (`tests/test_bug_properties.py`):

| CPU Stage (1440p / 168 dense lines) | Before | After | Speedup | Technique |
|---|---:|---:|---:|---|
| Clean-frame paint (`paint_array`) | `172.9 µs` | **`0.4 µs`** | **`432×`** | Zero-copy read-only `ndarray` passthrough |
| Scroll frame diff (`frames_within_tol`) | `201.2 µs` | **`1.1 µs`** | **`183×`** | Contiguous-row coarse probe (Z3-proven 0% FP/FN) |
| Temporal ledger resolve (`60` confirmed / `80` retro) | `5,843.3 µs` | **`56.0 µs`** | **`104×`** | Cached Aho-Corasick automaton + 32 px Y-band retro index |
| Sliding window packer (`build_padded_windows`) | `911.8 µs` | **`30.9 µs`** | **`30×`** | Contiguous NumPy-backed `EncodedScreen` slices |
| Spatial pane splitter (`split_spatial_panes`) | `109.3 µs` | **`18.3 µs`** | **`6.0×`** | `O(N)` running accumulator |
| Neighbor-clamped mask builder (`spans_to_masks`) | `593.1 µs` | **`122.1 µs`** | **`4.9×`** | Sorted clean-neighbor `bisect_left` window |

- **16 Z3 SMT proofs (`UNSAT` in CI):** Gate hold horizon, blackout non-resurrection, fail-closed status whitelist & release-clock causality, allowlist/blocklist security lattice, neighbor-clamp minimum preserved height `>= min(src.h, 8)`, `Region.expand` & `span_to_box` bounds, fixpoint idempotent box merging, non-shrinking box stabilization, zero ghost-trail bridging, CTC monotonic X-bounds, sliding-window zero-gap coverage, XY-cut partition bijection, 8-step BMC of the 4-slot shared-memory ring buffer + C++ reader guard, IEEE-754 `Float16` sentinel finiteness, and `frames_within_tol` exact equivalence.
- **27 Hypothesis property-based regression tests:** Covering historical bugs, all 7 Z3 counterexamples, and security/privacy audit regressions.

---

## Quickstart (Windows Capture PC + OBS)

### Prerequisites
- **Windows 10/11** with an **NVIDIA GPU** (RTX 20/30/40 series recommended; tested on RTX 3090)
- **`uv`** (`winget install astral-sh.uv`) and **FFmpeg** (`winget install Gyan.FFmpeg`)
- **OBS Studio 30+** (tested on `33.0.3`)

### 1. One-Command Setup (Venv + TensorRT + Verified Models + OBS Plugin)

```powershell
git clone https://github.com/yungalgo/screen-redact.git
cd screen-redact

# Syncs Python 3.12 + CUDA/TensorRT 10.x, SHA-256 verifies all 3 models,
# downloads & SHA-256 verifies pre-built screen-redact-obs.dll into OBS, and runs --check:
.\scripts\windows\setup.ps1
```

*(Prefer building the OBS plugin from source instead of the pre-built DLL? Run `.\obs\build-obs-dll.ps1` with Visual Studio C++ Build Tools + CMake.)*

### 2. Add the Source in OBS Studio (Zero Copy-Pasting)
1. Remove any raw Display Capture / Video Capture Device source from your streaming scene.
2. Add the **`Screen Redact`** source.
3. Leave **Local channel ID** **blank** — it automatically connects to the private per-machine 32-hex channel in `%LOCALAPPDATA%\screen-redact\channel.txt` as soon as `screen-redact` starts.

### 3. (Recommended) Enable Zero-UAC NVIDIA Boost Clocks

Run once in an **Administrator PowerShell** so Windows PowerMizer doesn't drop your GPU to P8 (`210 MHz`) mid-stream. *(The scheduled tasks execute the immutable system `nvidia-smi.exe` binary directly—no user-writable scripts are created.)*

```powershell
.\scripts\windows\install-gpu-boost.ps1
```

### 4. Verify & Start Live 60 FPS Redaction

```powershell
# Optional: stream a static test slate to verify OBS "Screen Redact" receives frames
.\scripts\windows\run-screen-redact.ps1 -Slate

# Start live 60 FPS filtered capture (replace with your DirectShow capture device name)
.\scripts\windows\run-screen-redact.ps1 -Capture -Device "AVerMedia HD Capture GC573 1"

# Optional: enable diagnostic bounding-box & latency HUD overlay
.\scripts\windows\run-screen-redact.ps1 -Capture -Device "AVerMedia HD Capture GC573 1" -DebugOverlay
```

---

## Supported Scope & Honest Limitations

No OCR-based redactor can claim "100% zero leaks under all conditions." Here is the exact tested scope and where the boundaries sit:

| Dimension | Supported Today | Known Limits |
|---|---|---|
| **Capture / OBS Host** | **Windows 10/11 + NVIDIA GPU** (CUDA 12 / cuDNN 9 / TensorRT 10) | Live DirectShow capture + native Win32 OBS plugin (`screen-redact-obs.dll`). Linux/macOS live capture is out of scope. |
| **Captured Machine** | **Any OS over HDMI** (dual-PC capture card, e.g., AVerMedia GC573) | Zero software runs on the streamed workstation. |
| **Resolution & Rate** | **`2560×1440 @ 60 FPS`** | Fixed to `2560×1440` in `publish.py` and `obs/channel.hpp`. |
| **Target UIs** | **English developer UIs** (terminals/CLI agents, browsers, clipboard popups, file managers) | Not trained on IRL outdoor camera footage (`StreamBench Street`), QR codes, or non-English UIs. |
| **Uncovered Secrets** | Standard secrets, credentials, contact & location | **BIP-39 wallet seed phrases** (12/24 plain English words) look like normal prose and are **not** caught by default—add critical words to `blocklist.txt` or post-train. |
| **Physical OCR Limits** | Sharp UI text `>= 25` RGB contrast delta, `7–84 px` tall | Ultra-faint `< 20` RGB contrast text, heavily blurred text, or giant narrow `> 84 px` single-token boxes can be missed by `PP-OCRv5_det_mobile`. |
| **Statistical Bound** | `0/305` classifier misses on held-out real test split | At `N=305`, `0/305` supports a 95% upper miss bound of ~`1%` on similar screens; always pair with `blocklist.txt` for mission-critical strings. |

---

## Configuration

All runtime behavior lives in **[`screen_redact/settings.json`](screen_redact/settings.json)** (override via `--settings` / `SCREEN_REDACT_SETTINGS`) plus two optional gitignored plain-text files in the repo root: **`blocklist.txt`** and **`allowlist.txt`**.

- **Fail-closed startup:** Explicitly passed `--settings`, `SCREEN_REDACT_SETTINGS`, `SCREEN_REDACT_BLOCKLIST`, `SCREEN_REDACT_ALLOWLIST`, or custom paths in `settings.json` raise `FileNotFoundError` if missing. `screen-redact-live` requires `screen-redact-32m` by default (pass `--allow-floor-only` only for intentional regex-only testing).

```json
{
  "delay_ms": 49,
  "fps": 60,
  "hold_last_safe_ms": 500,
  "retroactive_typing": true,
  "hover_lock": true,
  "threshold": null,
  "redact_home_paths": false,
  "blocklist_path": "blocklist.txt",
  "allowlist_path": "allowlist.txt",
  "mask_fill_rgb": [26, 30, 34],
  "mask_border_rgb": [64, 72, 80]
}
```

| Setting | Default | Description |
|---|---:|---|
| `delay_ms` | `49` | Hard frame buffer delay (`1–10000` ms). Use **`49–100 ms`** for low-latency on-screen protection, or **`1500–4000 ms`** with `retroactive_typing: true` to retroactively mask earlier buffered frames while typing secrets from scratch. |
| `fps` | `60` | Output publish rate (`1–120`). |
| `hold_last_safe_ms` | `500` | Maximum window (`0–5000` ms) to hold the last verified frame during sudden full-screen transitions before failing closed to opaque black (`0` disables holding). |
| `retroactive_typing` | `true` | Retroactively masks matching prefixes across buffered frames once a typed string becomes sensitive. |
| `hover_lock` | `true` | Keeps a verified mask anchored when cursor hover / dark `:hover` styling briefly hides a line from OCR, releasing immediately once column ink clears. |
| `threshold` | `null` | Classifier threshold (`0.01–0.99`). `null` uses `models/ettin_2d/meta.json` (`0.10` for `screen-redact-32m`). |
| `redact_home_paths` | `false` | If `true`, also redacts OS usernames inside `/Users/<name>/...` and `C:\Users\<name>\...`. |
| `blocklist_path` | `"blocklist.txt"` | Always-redact literals (one per line; `#` comments ignored). **Always wins over `allowlist.txt`.** |
| `allowlist_path` | `"allowlist.txt"` | Exact-match never-redact literals (never substring-matched, so allowlisting `"northstar"` never unmasks `"admin@northstar.io"`). |
| `mask_fill_rgb` / `mask_border_rgb` | `[26,30,34]` / `[64,72,80]` | Solid RGB fill and 1 px border (`null` border = borderless). |

---

## Build Your Own Dataset & Post-Train

Reproduce our full `68M teacher → screen-redact-32m` knowledge-distillation pipeline on any Linux GPU VM (`L4`, `A10G`, `RTX 3090+`) in one command:

```bash
# Generates synthetic + Nemotron-PII corpus, trains 68M teacher, distills screen-redact-32m,
# and exports verified GeGLU-safe mixed-FP16 ONNX + SHA256SUMS:
./train/cloud_setup.sh

# Optionally mix in your own aligned real-app captures (captured with synthetic dummy secrets):
uv run --extra datagen python -m capture_real.run_capture --out data/real_captures
uv run --extra datagen python -m datagen.align_captures --captures data/real_captures --models models --out data/aligned
uv run --extra datagen python -m datagen.augment --in-jsonl data/aligned/train.jsonl --out-jsonl data/aligned/train_aug.jsonl --copies 12
EXTRA_TRAIN=data/aligned/train_aug.jsonl ./train/cloud_setup.sh
```

---

## Repository Layout, Tests & Licensing

- `screen_redact/` — Real-time runtime: dirty-tile detector (`det.py`), cached CTC recognizer (`rec.py`, `ctc.py`), XY-cut & pane splitter (`ordering.py`), NumPy 2D encoder (`encoding.py`), SHA-256 verified batched `screen-redact-32m` classifier (`classifier.py`), deterministic floor & lists (`floor.py`), bounded Aho-Corasick ledger (`ledger.py`), hover lock & pipeline (`pipeline.py`), fail-closed gate (`gate.py`), Win32 shared-memory publisher (`publish.py`), typed settings (`config.py`, `settings.json`), and live entry point (`live.py`).
- `obs/` — Native C++ Windows OBS Studio `Screen Redact` plugin (`channel.hpp`, `source.cpp`, `CMakeLists.txt`, `build-obs-dll.ps1`, `LICENSE` `GPL-2.0-or-later`).
- `datagen/` — Synthetic corpus builder (`synthetic_corpus.py`), identity & hard-negative banks (`identities.py`, `hard_negatives.py`), OCR noise simulator (`noise.py`), real-capture PP-OCRv5 aligner (`align_captures.py`), and 2D layout augmenter (`augment.py`).
- `capture_real/` — Opt-in real-app screenshot capture harnesses (`cmux`, `safari`, `finder`, `maccy`) with atomic database guards.
- `train/` — `Ettin2DForPII` model (`model.py`), focal BCE + knowledge distillation trainer (`train.py`), dataset loader (`dataset.py`), opset-18 GeGLU-safe mixed-FP16 exporter (`export_onnx.py`), and one-shot GPU VM script (`cloud_setup.sh`).
- `scripts/` — Verified model downloader (`download_models.py`) and Windows onboarding/runtime scripts (`scripts/windows/setup.ps1`, `run-screen-redact.ps1`, `install-gpu-boost.ps1`).
- `tests/` — Unit tests, **16 Z3 SMT formal proofs** (`test_formal_invariants.py`), and **27 Hypothesis property tests** (`test_bug_properties.py`).
- `MODEL_CARD.md` — Ready-to-publish Hugging Face Model Card for `screen-redact-32m`.

```bash
uv sync --python 3.12 --extra runtime-cpu --extra datagen --extra dev
uv run ruff check screen_redact datagen capture_real train scripts tests
uv run pytest -v
```

**Licensing:** Python runtime, dataset generator, training pipeline, and `screen-redact-32m` weights are **Apache-2.0** ([`LICENSE`](LICENSE)). The native OBS Studio plugin (`obs/`) is **`GPL-2.0-or-later`** ([`obs/LICENSE`](obs/LICENSE)) to match `libobs`. Upstream PaddleOCR v5 and `jhu-clsp/ettin-encoder-*` weights are **Apache-2.0**.
