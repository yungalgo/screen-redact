# screen-redact

Open-source, fail-closed, real-time PII and secret redaction for **2560×1440 @ 60 FPS** programming livestreams in OBS.

`screen-redact` sits **between** your capture source and OBS. Instead of placing a raw screen capture in OBS and hoping a filter catches secrets, **OBS only ever receives frames that have already cleared the redaction gate**. If a frame is late, errored, or unverified beyond the safe-hold window, the native C++ OBS plugin drops immediately to opaque black—nothing unredacted can bypass the gate.

![Before and after live redaction on a synthetic developer desktop](docs/assets/demo-comparison.png)
*Live output of the full 3-stage pipeline (`PP-OCRv5` + `Ettin-32M 2D` mixed-FP16 + deterministic floor) on a 100% synthetic split-pane desktop: API keys, passwords, JWTs, webhook secrets, emails, phone numbers, and street addresses are surgically masked while code, git diffs, metrics, SQL, and UI chrome stay crisp.*

---

## Architecture

```mermaid
flowchart LR
    A["HDMI Capture Card<br/>2560x1440 @ 60 FPS"] --> B["1. PP-OCRv5 Det<br/>4x4 Dirty-Tile Grid"]
    B --> C["2. PP-OCRv5 Rec<br/>Cached CTC + Char X-Bounds"]
    C --> D["3. Ettin-32M 2D<br/>Batched Multi-Pane FP16"]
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
*Rendered via `render_debug_overlay()` on CPU (macOS) for documentation; on NVIDIA RTX 3090 with TensorRT FP16, the classifier runs in `1.02–2.32 ms`.*

</details>

---

## Components & Training Data

Every stage has one distinct job. Only Stage 3 (`Ettin-32M 2D`) is custom post-trained/distilled; Stages 1 & 2 are stock upstream PaddleOCR v5 weights.

| Component | Role | Trained On | Size / Precision | License |
|---|---|---|---|---|
| **1. Text Detector** (`ch_PP-OCRv5_det_mobile.onnx`) | Finds text lines on dirty tiles while ignoring photos/icons | Stock upstream PaddleOCR v5 (no fine-tuning) | `4.8 MB` (TRT FP16) | Apache-2.0 |
| **2. Text Recognizer** (`en_PP-OCRv5_rec_mobile.onnx`) | Reads text + per-character horizontal pixel spans (with wide-line tiling) | Stock upstream PaddleOCR v5 English (no fine-tuning) | `7.8 MB` (TRT FP16) | Apache-2.0 |
| **3. 2D PII Classifier** (`ettin_2d/ettin_2d.onnx`) | Classifies every token using **text + 2D `(x0, y0, x1, y1, w, h)` screen layout** | **Base:** `jhu-clsp/ettin-encoder-32m` (ModernBERT). **Post-trained & distilled** from our 68M teacher on: (a) synthetic developer/UI corpus + NVIDIA Nemotron-PII filtered to our 2-category policy, and (b) private `2560×1440` macOS desktop captures across terminal agents (`cmux`), Safari, Finder, and Maccy *(raw screenshots not redistributed—see below)* | `65.9 MB` (GeGLU-safe mixed FP16, SHA-256 verified) | Apache-2.0 |
| **4. Deterministic Floor + Lists** (`floor.py`, `blocklist.txt`, `allowlist.txt`) | Instant regex/Luhn/prefix safety net (`sk-`, `ghp_`, `AKIA`, `hf_`, `DB_PASSWORD=`, JSON `"password":`, emails, PEM blocks, Luhn cards) + exact-match allowlist & always-win blocklist | Deterministic rules (no ML training) | `0 MB` | Apache-2.0 |
| **5. Gate, Ledger & OBS Plugin** (`gate.py`, `ledger.py`, `publish.py`, `obs/`) | Fail-closed deadline queue, bounded Aho-Corasick session ledger, hover ink lock, 4-slot Win32 shared memory (`SRSAFE01`), native C++ OBS `Screen Redact` source | Deterministic runtime + C++ `libobs` plugin | Native DLL (`screen-redact-obs.dll`) | Apache-2.0 / `GPL-2.0-or-later` (`obs/`) |

**Default 2-Category Redaction Policy:**
- **Redacted:** (1) Secrets & credentials (API keys, OAuth/JWT/session tokens, passwords, private keys, PINs, card numbers, `.env`/JSON secret values) and (2) personal contact & location (emails, phone numbers, street addresses, non-local IPs).
- **Kept visible:** Source code, identifiers, generic person names (intentional, so git/author UIs stay readable), file paths *(opt-in via `redact_home_paths`)*, timestamps, terminal prompts, public URLs/repos, and normal prose.

> **Why we ship the dataset builder instead of raw desktop screenshots:** Real desktop recordings contain personal OS chrome (menu bars, window titles, filenames). Instead of risking personal leaks in a public archive—or locking you to one desktop theme—we ship the **verified general-purpose `32M KD FP16` weights** plus the **complete synthetic corpus builder, real-capture harness, PP-OCRv5 aligner, and distillation trainer** so you can post-train for your own OS, apps, and privacy policy.

---

## Benchmarks & Formal Verification

### 1. Classifier Accuracy & GPU Latency

Evaluated on our held-out real-desktop OCR test split (`305` ground-truth PII spans across terminal/CLI agents, browser, Finder, and clipboard manager) and a 500-screen synthetic + Nemotron-PII hard-negative split (`1,095` spans), using validation-selected thresholds:

| Model | ONNX Size | Dynamic Batch | Classifier-Only Missed (Real Test) | Partial Span Err | Clean-Line FP | Clean-Screen FP | L4 CUDA `b=1, L=512` | L4 CUDA `b=4, L=640` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `68M FP32` (`thr=0.15`) | `279.8 MB` | No (`b=1`) | `0/305` (`0.00%`) | `1.97%` | `0.40%` | `1.85%` | `6.80 ms` | `37.55 ms` *(4× seq)* |
| Retrained `68M FP16` (`thr=0.15`) | `139.3 MB` | Yes (`b=1..16`) | `0/305` (`0.00%`) | `0.98%` | `0.32%` | `3.70%` | `6.76 ms` | `44.85 ms` |
| **Default `32M KD FP16` (`thr=0.10`)** | **`65.9 MB`** | **Yes (`b=1..16`)** | **`0/305` (`0.00%`)** | **`0.98%`** | **`0.22%`** | **`0.00%`** | **`2.61 ms`** | **`16.22 ms`** |
| Fast `17M KD FP16` (`thr=0.10`) | `35.3 MB` | Yes (`b=1..16`) | `0/305` (`0.00%`) | `1.31%` | `0.25%` | `1.85%` | `1.74 ms` | `6.41 ms` |

**Measured RTX 3090 TensorRT FP16 Latency (`32M KD FP16`, SM86 engine, boost clocks locked, all logits verified finite):**

| Batch / Sequence Shape | RTX 3090 TRT FP16 |
|---|---:|
| `b=1, L=256` *(single compact pane)* | **`1.02 ms`** |
| `b=1, L=512` *(single dense pane)* | **`1.17 ms`** |
| `b=2, L=512` *(split-screen 2 panes batched)* | **`1.21 ms`** |
| `b=4, L=640` *(4 dense panes batched)* | **`2.32 ms`** |

### 2. CPU Hot-Path Performance & Formal Proofs (Z3 + Hypothesis)

Every safety-critical CPU stage has been profiled, optimized, formally modeled in **Z3 SMT** (`tests/test_formal_invariants.py`), and fuzz-tested with **Hypothesis** (`tests/test_bug_properties.py`):

| CPU Stage (1440p / 168 dense lines) | Before | After | Speedup | Key Technique |
|---|---:|---:|---:|---|
| Clean-frame paint (`paint_array`) | `172.9 µs` | **`0.4 µs`** | **`432×`** | Zero-copy read-only `ndarray` passthrough |
| Scroll frame diff (`frames_within_tol`) | `201.2 µs` | **`1.1 µs`** | **`183×`** | Contiguous-row coarse probe (Z3-proven 0% FP/FN) |
| Temporal ledger resolve (`60` confirmed / `80` retro) | `5,843.3 µs` | **`56.0 µs`** | **`104×`** | Cached Aho-Corasick automaton + 32 px Y-band retro index |
| Sliding window packer (`build_padded_windows`) | `911.8 µs` | **`30.9 µs`** | **`30×`** | Contiguous NumPy-backed `EncodedScreen` slices |
| Spatial pane splitter (`split_spatial_panes`) | `109.3 µs` | **`18.3 µs`** | **`6.0×`** | `O(N)` running accumulator |
| Neighbor-clamped mask builder (`spans_to_masks`) | `593.1 µs` | **`122.1 µs`** | **`4.9×`** | Sorted clean-neighbor `bisect_left` window |

- **16 Z3 SMT proofs (`UNSAT` in CI):** Gate hold horizon, blackout non-resurrection, fail-closed status whitelist & release-clock causality, allowlist/blocklist security lattice, neighbor-clamp minimum preserved height `>= min(src.h, 8)`, `Region.expand` & `span_to_box` bounds, fixpoint idempotent box merging, non-shrinking box stabilization, zero ghost-trail bridging, CTC monotonic X-bounds, sliding-window zero-gap coverage, XY-cut partition bijection, 8-step BMC of the 4-slot shared-memory ring buffer + C++ reader guard, IEEE-754 `Float16` sentinel finiteness, and `frames_within_tol` exact equivalence.
- **27 Hypothesis property-based regression tests:** Covering historical bugs across git history, all 7 Z3-discovered counterexamples, and security/leak audit findings.

---

## Supported Scope & Honest Limitations

No OCR-based redactor can claim "100% zero leaks under all conditions." Here is the exact tested scope and where the boundaries are:

| Dimension | Supported / Verified Today | Known Limits / Notes |
|---|---|---|
| **Capture / OBS Host OS** | **Windows 10/11 + NVIDIA GPU** (CUDA 12 / cuDNN 9 / TensorRT 10) | Live DirectShow capture + native Win32 shared-memory OBS plugin (`screen-redact-obs.dll`). Linux/macOS live capture is not included. |
| **Captured Workstation OS** | **Any OS over HDMI** (dual-PC capture card, e.g., AVerMedia Live Gamer 4K GC573) | Zero agent software runs on the streamed machine. |
| **Resolution & Frame Rate** | **`2560×1440 @ 60 FPS`** | `WIDTH`/`HEIGHT` are fixed to `2560×1440` in `publish.py` and `obs/channel.hpp`. |
| **Target UIs & Language** | **English developer UIs** (terminals/CLI agents, browsers, clipboard popups, file managers) | Classifier was primarily trained on synthetic dev/UI + Nemotron-PII + macOS captures (`cmux`, Safari, Maccy, limited Finder coverage). Other languages/themes benefit from post-training. |
| **Uncovered Secret Classes** | Standard secrets, credentials, contact & location | **BIP-39 crypto wallet seed phrases** (12/24 plain English words) look like normal prose and are **not** caught by default—put sensitive wallet words in `blocklist.txt` or post-train. |
| **Physical OCR Limits** | Sharp UI text `>= 25` RGB contrast delta, `7–84 px` tall | Ultra-faint text (`< 20` RGB contrast delta), heavily blurred/rotated text, or giant narrow `> 84 px` single-token boxes may not be detected by `PP-OCRv5_det_mobile`. |
| **Statistical Bound** | `0/305` classifier misses on held-out real test split | At `N=305`, `0/305` gives a 95% upper confidence bound of ~`1%` true miss rate on similar screens; always combine with `blocklist.txt` for mission-critical strings. |

---

## Quickstart (Windows Capture PC + OBS)

### 1. Prerequisites
- **Windows 10/11** with an **NVIDIA GPU** (RTX 20/30/40 series recommended; tested on RTX 3090)
- **Python 3.12** + **`uv`** (`winget install astral-sh.uv`)
- **FFmpeg** on `PATH` (`winget install Gyan.FFmpeg`)
- **OBS Studio 30+** (tested on `33.0.3`)

### 2. Clone, Install Dependencies & Download Verified Models

```powershell
git clone https://github.com/yungalgo/screen-redact.git
cd screen-redact

# Install Python 3.12 CUDA runtime
uv sync --python 3.12 --extra runtime

# Download and SHA-256 verify PP-OCRv5 det/rec + Ettin-32M 2D mixed-FP16 classifier
uv run python scripts/download_models.py
```

### 3. Install the Native OBS Plugin (`Screen Redact`)

**Option A — Pre-built DLL (recommended, no Visual Studio needed):**
1. Download `screen-redact-obs-win64.zip` from [GitHub Releases](https://github.com/yungalgo/screen-redact/releases) and verify its SHA-256.
2. Copy `screen-redact-obs.dll` into `C:\Program Files\obs-studio\obs-plugins\64bit\`.

**Option B — Build from source (requires Visual Studio C++ Build Tools + CMake):**
```powershell
.\obs\build-obs-dll.ps1
```

**Configure OBS Studio (zero copy-pasting):**
1. Remove any raw Display Capture / Video Capture Device source from your streaming scene.
2. Add the **`Screen Redact`** source.
3. Leave **Local channel ID** **blank** — it automatically connects to the private per-machine 32-hex channel in `%LOCALAPPDATA%\screen-redact\channel.txt` as soon as `screen-redact` starts. *(Paste a custom 32-hex ID only if running multiple independent channels.)*

### 4. (Recommended) Enable Zero-UAC NVIDIA Boost Clocks

Windows PowerMizer drops idle GPUs to P8 (`210 MHz`), adding `25–40 ms` jitter on sudden screen changes. Run once in an **Administrator PowerShell** so `screen-redact` locks boost clocks while streaming and automatically resets them on exit. *(Security note: the scheduled tasks invoke the immutable system `nvidia-smi.exe` binary directly—no user-writable scripts are created.)*

```powershell
.\scripts\windows\install-gpu-boost.ps1
```

### 5. Verify & Start Live Redaction

```powershell
# 1. Verify CUDA/TensorRT + all 3 SHA-256 verified models + synthetic redaction check
.\scripts\windows\run-screen-redact.ps1 -Check

# 2. Optional: stream a static test slate to confirm OBS "Screen Redact" receives frames
.\scripts\windows\run-screen-redact.ps1 -Slate

# 3. Start live 60 FPS filtered capture (replace with your DirectShow capture device name)
.\scripts\windows\run-screen-redact.ps1 -Capture -Device "AVerMedia HD Capture GC573 1"

# Optional: run with diagnostic bounding-box & latency HUD overlay
.\scripts\windows\run-screen-redact.ps1 -Capture -Device "AVerMedia HD Capture GC573 1" -DebugOverlay
```

---

## Configuration

All runtime behavior lives in **[`screen_redact/settings.json`](screen_redact/settings.json)** (or override via `--settings` / `SCREEN_REDACT_SETTINGS`) plus two optional gitignored plain-text files in the repo root: **`blocklist.txt`** and **`allowlist.txt`**.

- **Fail-closed config:** Explicitly passed `--settings`, `SCREEN_REDACT_SETTINGS`, `SCREEN_REDACT_BLOCKLIST`, `SCREEN_REDACT_ALLOWLIST`, or custom paths in `settings.json` raise `FileNotFoundError` if missing rather than silently falling back. The live runner requires the `Ettin-2D` classifier by default (pass `--allow-floor-only` only if intentionally testing regex-only mode).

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
| `delay_ms` | `49` | Hard frame buffer delay (`1–10000` ms). Use **`49–100 ms`** for low-latency on-screen protection (masks pasted/displayed secrets immediately; typed strings mask once a pattern forms), or **`1500–4000 ms`** with `retroactive_typing: true` to retroactively paint earlier buffered frames while typing secrets from scratch. |
| `fps` | `60` | Output publish rate (`1–120`). |
| `hold_last_safe_ms` | `500` | Maximum window (`0–5000` ms) to hold the last verified frame during sudden full-screen transitions before failing closed to opaque black. `0` disables holding completely. |
| `retroactive_typing` | `true` | Retroactively masks matching prefixes across buffered frames once a typed string becomes sensitive. |
| `hover_lock` | `true` | Keeps a verified mask anchored when cursor hover / dark `:hover` styling briefly hides a line from OCR, releasing immediately once column ink clears. |
| `threshold` | `null` | Classifier threshold (`0.01–0.99`). `null` uses `models/ettin_2d/meta.json` (`0.10` for the default 32M KD FP16 model). |
| `redact_home_paths` | `false` | If `true`, also redacts OS usernames inside `/Users/<name>/...` and `C:\Users\<name>\...`. |
| `blocklist_path` | `"blocklist.txt"` | Always-redact literals (one per line; `#` comments ignored). **Always wins over `allowlist.txt`.** |
| `allowlist_path` | `"allowlist.txt"` | Exact-match never-redact literals (never substring-matched, so allowlisting `"northstar"` never unmasks `"admin@northstar.io"`). |
| `mask_fill_rgb` / `mask_border_rgb` | `[26,30,34]` / `[64,72,80]` | Solid RGB fill and 1 px border for redaction boxes (`null` border = borderless). |

---

## Build Your Own Dataset & Post-Train

Because the shipped classifier is a general-purpose baseline, you can post-train or distill it for your own OS, apps, or privacy policy in four steps:

```bash
# 1. Build a synthetic + Nemotron-PII corpus (strict 2-category policy, identity-disjoint splits)
uv run --extra datagen python -m datagen.synthetic_corpus \
  --out data/synthetic_corpus --nemotron-train 20000 --dev-train 12000

# 2. (Optional) Capture real screenshots of your own apps using synthetic dummy secrets
uv run --extra datagen python -m capture_real.run_capture --out data/real_captures

# 3. Align your captures through live PP-OCRv5 + generate 2D layout augmentations
uv run --extra datagen python -m datagen.align_captures \
  --captures data/real_captures --models models --out data/aligned
uv run --extra datagen python -m datagen.augment \
  --in-jsonl data/aligned/train.jsonl --out-jsonl data/aligned/train_aug.jsonl --copies 12

# 4. Train (or distill from a larger teacher) and export verified GeGLU-safe mixed-FP16 ONNX
uv run --extra train python -m train.train \
  --data data/synthetic_corpus --out ckpts/custom_32m \
  --backbone jhu-clsp/ettin-encoder-32m --epochs 3

uv run --extra train python -m train.export_onnx \
  --ckpt ckpts/custom_32m --out models/ettin_2d --fp16-only
```

---

## Repository Layout & Tests

- `screen_redact/` — Real-time runtime: dirty-tile detector (`det.py`), cached CTC recognizer (`rec.py`, `ctc.py`), XY-cut & pane splitter (`ordering.py`), NumPy 2D encoder (`encoding.py`), SHA-256 verified batched Ettin-2D classifier (`classifier.py`), deterministic floor & lists (`floor.py`), bounded Aho-Corasick ledger (`ledger.py`), hover lock & pipeline (`pipeline.py`), fail-closed gate (`gate.py`), Win32 shared-memory publisher (`publish.py`), typed settings (`config.py`, `settings.json`), and live entry point (`live.py`).
- `obs/` — Native C++ Windows OBS Studio `Screen Redact` plugin (`channel.hpp`, `source.cpp`, `CMakeLists.txt`, `build-obs-dll.ps1`, `LICENSE` `GPL-2.0-or-later`).
- `datagen/` — Synthetic corpus builder (`synthetic_corpus.py`), identity & hard-negative banks (`identities.py`, `hard_negatives.py`), OCR noise simulator (`noise.py`), real-capture PP-OCRv5 aligner (`align_captures.py`), and 2D layout augmenter (`augment.py`).
- `capture_real/` — Opt-in real-app screenshot capture harnesses (`cmux`, `safari`, `finder`, `maccy`) with atomic database guards.
- `train/` — `Ettin2DForPII` model (`model.py`), focal BCE + knowledge distillation trainer (`train.py`), dataset loader (`dataset.py`), and opset-18 GeGLU-safe mixed-FP16 exporter (`export_onnx.py`).
- `scripts/` — Verified model downloader (`download_models.py`) and hardened Windows launchers (`scripts/windows/`).
- `tests/` — Unit tests, **16 Z3 SMT formal invariant proofs** (`test_formal_invariants.py`), and **27 Hypothesis property-based regression tests** (`test_bug_properties.py`).

```bash
uv sync --python 3.12 --extra runtime-cpu --extra datagen --extra dev
uv run ruff check screen_redact datagen capture_real train scripts tests
uv run pytest -v
```

## Licensing

- Python runtime, dataset generator, training pipeline, and shipped Ettin-32M 2D classifier weights: **Apache-2.0** ([`LICENSE`](LICENSE)).
- Native OBS Studio plugin (`obs/`): **GPL-2.0-or-later** ([`obs/LICENSE`](obs/LICENSE)) to match `libobs`.
- Upstream pretrained models (`ch_PP-OCRv5_det_mobile.onnx`, `en_PP-OCRv5_rec_mobile.onnx`, `jhu-clsp/ettin-encoder-*`): **Apache-2.0**.
