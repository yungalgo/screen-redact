# screen-redact

Open-source, fail-closed, real-time PII and secret redaction for **60 FPS** programming livestreams in OBS.

`screen-redact` sits between your capture source and OBS. Instead of putting a raw screen capture inside OBS and hoping a filter catches secrets, **OBS only ever receives frames that have already passed through the redaction gate**. If a frame is late, errored, or unverified beyond the safe-hold window, the output drops to opaque black—nothing unredacted can bypass the gate.

---

## How the Pipeline Works

```text
Workstation HDMI / Capture Card (2560x1440 @ 60fps)
  │
  ▼
1. Text Detection — PP-OCRv5_det_mobile (4.8 MB ONNX, dirty-tile 4x4 grid)
   Finds text-line boxes only in tiles whose pixels actually changed.
  │
  ▼
2. Text Recognition — en_PP-OCRv5_rec_mobile (7.8 MB ONNX, cached CTC + TensorRT FP16)
   Reads text and exact per-character horizontal pixel boundaries.
  │
  ▼
3. Layout-Aware Classification — Ettin-32M + 2D BBox (65.9 MB mixed-FP16 ONNX, batched multi-pane)
   Reads each visual pane in XY-cut reading order with 2D (x0, y0, x1, y1, w, h) coordinates
   and scores every token for secrets, credentials, and personal contact/location info.
   Unioned with Deterministic Floor + blocklist.txt, then filtered by allowlist.txt
   (blocklist.txt always wins over allowlist.txt).
  │
  ▼
4. Temporal Ledger + Hover Lock + Fail-Closed Gate -> Shared Memory -> OBS "Filtered desktop"
   Holds verified boxes across hover/cursor/transient OCR drops, caps frame delay at delay_ms
   (default 49 ms), and publishes RGBA frames directly to the native C++ OBS plugin.
```

---

## Components & Training Data

Every stage has one clear job. Here is what each component is, what it was trained on, and whether you need to retrain it:

| Component | What It Does | Trained On | Size / Precision | License |
|---|---|---|---|---|
| **1. Text Detector** (`ch_PP-OCRv5_det_mobile.onnx`) | Locates text lines on screen while ignoring photos/icons | Upstream PaddleOCR v5 dataset (used as-is, no fine-tuning) | `4.8 MB` (FP32 / TRT FP16) | Apache-2.0 |
| **2. Text Recognizer** (`en_PP-OCRv5_rec_mobile.onnx`) | Reads text inside each detected box + per-character x-bounds | Upstream PaddleOCR v5 English dataset (used as-is, no fine-tuning) | `7.8 MB` (FP32 / TRT FP16) | Apache-2.0 |
| **3. 2D PII Classifier** (`ettin_2d/ettin_2d.onnx`) | Decides which character spans are sensitive using both **text + 2D screen layout** | **Base:** pretrained `jhu-clsp/ettin-encoder-32m` (ModernBERT). **Post-trained & distilled** from our 68M teacher on: (a) synthetic developer/UI corpus + NVIDIA Nemotron-PII filtered to our 2-category policy, and (b) private OCR-aligned desktop captures *(not redistributed—see below)* | `65.9 MB` (GeGLU-safe mixed FP16) | Apache-2.0 |
| **4. Deterministic Floor + Lists** (`floor.py`, `blocklist.txt`, `allowlist.txt`) | Instant regex/Luhn/prefix safety net (`sk-`, `ghp_`, `AKIA`, emails, etc.) + your custom always-hide / always-allow strings | Rule-based (no ML training) | `0 MB` | Apache-2.0 |
| **5. Gate & OBS Plugin** (`gate.py`, `ledger.py`, `publish.py`, `obs/`) | Fail-closed deadline buffer, zero-flicker hold-last-safe, column ink-survival hover lock, shared-memory transport into OBS | Deterministic runtime + C++ `libobs` source | Native DLL | Apache-2.0 / GPL-2.0 (`obs/`) |

**Default redaction policy (2 categories):**
- **Redacted:** (1) Secrets & credentials (API keys, OAuth/JWT/session tokens, passwords, private keys, PINs, card numbers, `.env` values) and (2) personal contact & location (emails, phone numbers, street addresses, non-local IPs).
- **Kept visible:** Code, identifiers, file paths *(optional via `redact_home_paths`)*, timestamps, terminal prompts, public URLs/repos, and normal prose/chat.

> **Why we share the dataset builder instead of raw desktop screenshots:** Real desktop recordings inevitably contain personal OS chrome (menu bars, Finder sidebars, window titles, usernames). Rather than risk leaking personal data in a public archive—or locking you into one OS theme—we ship the **pre-trained + general-purpose distilled classifier weights** (`v1.0.0` release) plus the **complete synthetic corpus builder, real-capture harness, OCR aligner, and distillation trainer** so you can post-train for your own OS, apps, and privacy policy.

---

## Benchmarks

### Classifier Model Comparison (Head-to-Head on NVIDIA L4)

All models evaluated on the same untouched real-desktop OCR test split (`305` ground-truth PII spans across terminal/CLI agents, browser, file manager, and clipboard manager) and a 500-screen synthetic + Nemotron-PII hard-negative test split (`1,095` spans), using validation-selected thresholds:

| Model | ONNX Size | Dynamic Batch | Real Test Missed Spans | Real Test Partial Err | Real Test Clean-Line FP | Real Test Clean-Screen FP | L4 CUDA `b=1, L=512` | L4 CUDA `b=1, L=640` | L4 CUDA `b=4, L=640` (4 panes) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `68M FP32` (`thr=0.15`) | `279.8 MB` | No (`b=1`) | `0.000%` (`0/305`) | `1.967%` | `0.402%` | `1.85%` | `6.80 ms` | `9.32 ms` | `37.55 ms` *(4× seq)* |
| Retrained `68M FP16` (`thr=0.15`) | `139.3 MB` | Yes (`b=1..16`) | `0.000%` (`0/305`) | `0.984%` | `0.318%` | `3.70%` | `6.76 ms` | `9.15 ms` | `44.85 ms` |
| **Default `32M KD FP16` (`thr=0.10`)** | **`65.9 MB`** | **Yes (`b=1..16`)** | **`0.000%` (`0/305`)** | **`0.984%`** | **`0.218%`** | **`0.00%`** | **`2.61 ms`** | **`3.69 ms`** | **`16.22 ms`** |
| Fast `17M KD FP16` (`thr=0.10`) | `35.3 MB` | Yes (`b=1..16`) | `0.000%` (`0/305`) | `1.311%` | `0.251%` | `1.85%` | `1.74 ms` | `1.74 ms` | `6.41 ms` |

- **`32M KD FP16` is the default `v1.0.0` release model:** `4.2×` smaller and `2.5×` faster than the original 68M FP32 model, with **`0/305` missed spans**, **`0.00%` clean-screen false positives** across all thresholds `0.10–0.60`, and **`0.00%` false positives** across all 8 synthetic developer/UI hard-negative banks.
- **GeGLU-safe mixed FP16:** Clamps extreme `-3.4e38` attention-mask sentinels in both `Constant` nodes and `graph.initializer` to `-10000.0` and keeps `LayerNormalization`, `Softmax`, RoPE frequencies, GeGLU gate ops, and the classifier head in FP32—verified finite across all 8 sequence buckets (`128..1024`) with padded CUDA parity `max_abs_diff <= 0.015`.

### Live End-to-End OBS Stress Test (NVIDIA RTX 3090, 2560×1440 @ 60 FPS)

Measured directly on the live OBS preview output via 60 FPS DXGI capture across sustained 60 FPS video playback, live typing, fast scrolling, clipboard popups, and dark-theme hover transitions:
- **Configured buffer (`delay_ms`):** `49 ms`
- **Blackouts / dropped frames:** `0 / 1,800` frames (`0.0%`)
- **Hover-state / dark-`:hover` leaks:** `0 / 488` frames (`0.0%`)
- **Typing backwards-frame flickers:** `0`

---

## Supported Platforms, Streaming Setups & Resolutions

| Dimension | Supported Today | Notes / Roadmap |
|---|---|---|
| **Capture / OBS Host OS** | **Windows 10/11 + NVIDIA GPU** (CUDA 12 / cuDNN 9 / optional TensorRT) | Runs DirectShow capture via `ffmpeg` -> Python pipeline -> Windows shared memory -> native C++ OBS plugin (`Filtered desktop`). |
| **Captured Workstation OS** | **Any OS over HDMI** (tested primarily on macOS; works for Windows/Linux desktops too) | Because redaction runs on the raw captured video signal, the streamed machine runs zero agent software. |
| **Streaming Architecture** | **Dual-PC + HDMI capture card** (tested on AVerMedia Live Gamer 4K GC573) | Single-PC Windows capture (DXGI Desktop Duplication) and Linux/macOS capture sources are straightforward additions on the roadmap. |
| **Resolution & Frame Rate** | **`2560×1440` @ 60 FPS** (native 1:1 4×4 dirty tiles) | `WIDTH`/`HEIGHT` are currently fixed to `2560×1440` in `screen_redact/publish.py` and `obs/`; supporting `1920×1080` and arbitrary resolutions via shared-memory header negotiation is next on the roadmap. |

---

## Quickstart (Windows Capture PC + OBS)

### 1. Prerequisites
- **Windows 10/11** with an **NVIDIA GPU** (RTX 20/30/40 series recommended; tested on RTX 3090)
- **Python 3.12** (`uv` recommended: `winget install astral-sh.uv`)
- **FFmpeg** on `PATH` (`winget install Gyan.FFmpeg`)
- **OBS Studio** (`30+`, tested on `33.0.3`)
- **Visual Studio Build Tools (C++ workload)** + **CMake** (only needed once to build the OBS plugin DLL)

### 2. Install Dependencies & Download Verified Models

```powershell
git clone https://github.com/yungalgo/screen-redact.git
cd screen-redact

# Create Python 3.12 environment with CUDA/TensorRT runtime
uv sync --python 3.12 --extra runtime

# Download and SHA-256 verify PP-OCRv5 det/rec + Ettin-32M 2D mixed-FP16 classifier
uv run python scripts/download_models.py
```

### 3. Build & Install the OBS Plugin (`obs/`)

```powershell
cd obs
.\build-obs-dll.ps1
cd ..
```

In OBS Studio:
1. Remove any raw Display Capture / Video Capture Device source from your streaming scene.
2. Add the **`Filtered desktop`** source.
3. Paste the private 32-hex channel ID generated in `channel.txt` (created automatically on first launch) into the source's **Channel ID** property.

### 4. (Recommended) Enable Zero-UAC NVIDIA Boost Clocks

Windows PowerMizer drops idle GPUs to P8 (`210 MHz`), which can add `25–40 ms` jitter on sudden screen transitions. Run once in an **Administrator PowerShell** so `screen-redact` locks boost clocks while streaming and automatically resets them on exit:

```powershell
.\scripts\windows\install-gpu-boost.ps1
```

### 5. Verify & Start Live Redaction

```powershell
# 1. Verify CUDA/TensorRT + all 3 models + deterministic floor
.\scripts\windows\run-screen-redact.ps1 -Check

# 2. Optional: stream a static test slate to verify your OBS channel wiring
.\scripts\windows\run-screen-redact.ps1 -Slate

# 3. Start live 60 FPS filtered capture (replace with your DirectShow capture device name)
.\scripts\windows\run-screen-redact.ps1 -Capture -Device "AVerMedia HD Capture GC573 1"

# Optional: run with diagnostic bounding-box & latency HUD overlay
.\scripts\windows\run-screen-redact.ps1 -Capture -Device "AVerMedia HD Capture GC573 1" -DebugOverlay
```

---

## Configuration

All runtime behavior lives in **[`screen_redact/settings.json`](screen_redact/settings.json)** (or point `SCREEN_REDACT_SETTINGS` to your own JSON file) plus two optional plain-text files in the repo root: **`blocklist.txt`** and **`allowlist.txt`** (both gitignored so personal strings are never committed).

### `screen_redact/settings.json`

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
| `delay_ms` | `49` | Hard frame buffer delay (`1–10000` ms). **Two operating modes:**<br>• **Low-latency on-screen mode (`49–100` ms):** Ideal for live interaction—hides everything that appears on screen (windows, terminals, clipboards, pasted secrets) with imperceptible lag. Characters typed *one keystroke at a time* are masked once a secret prefix/pattern forms.<br>• **Retroactive typing-safe mode (`1500–4000` ms):** Paired with `retroactive_typing: true`, gives the ledger enough look-ahead to retroactively paint earlier buffered frames *before* you finish typing a secret from scratch. |
| `fps` | `60` | Output publish rate (`1–120`). |
| `hold_last_safe_ms` | `500` | Maximum window (`0–5000` ms) to hold the last verified frame during sudden full-screen transitions before failing closed to opaque black. |
| `retroactive_typing` | `true` | Retroactively masks matching text prefixes across buffered frames once a typed string becomes sensitive. |
| `hover_lock` | `true` | Keeps a verified mask anchored when cursor hover / dark `:hover` styling briefly hides a line from OCR, releasing immediately once column ink disappears (scroll/window close). |
| `threshold` | `null` | Classifier probability threshold (`0.01–0.99`). `null` uses the calibrated value in `models/ettin_2d/meta.json` (`0.10` for the default 32M KD FP16 model). Raise to `0.20–0.30` if you prefer slightly fewer edge-case false positives on dense prose. |
| `redact_home_paths` | `false` | If `true`, also redacts the OS username segment inside `/Users/<name>/...` and `C:\Users\<name>\...` paths. |
| `blocklist_path` | `"blocklist.txt"` | Path to custom always-redact literals (one string per line; `#` comments ignored). **Always wins over `allowlist.txt`.** |
| `allowlist_path` | `"allowlist.txt"` | Path to custom never-redact literals (one string per line; `#` comments ignored) for brand names, test domains, or project handles you always want visible. |
| `mask_fill_rgb` | `[26, 30, 34]` | Solid RGB fill color for redaction boxes. |
| `mask_border_rgb` | `[64, 72, 80]` | 1 px RGB border around redaction boxes (set to `null` for borderless solid fills). |

---

## Build Your Own Dataset & Post-Train

Because the shipped classifier is a general-purpose model, you can post-train it for your own OS, editor themes, languages, or custom redaction policy in four steps:

```bash
# 1. Build a synthetic + Nemotron-PII corpus (strict 2-category policy, identity-disjoint splits)
uv run --extra datagen python -m datagen.synthetic_corpus \
  --out data/synthetic_corpus \
  --nemotron-train 20000 --dev-train 12000

# 2. (Optional) Capture real screenshots of your own apps using synthetic dummy secrets
uv run --extra datagen python -m capture_real.run_capture --out data/real_captures

# 3. Align your captures through live PP-OCRv5 + generate 2D layout augmentations
uv run --extra datagen python -m datagen.align_captures \
  --captures data/real_captures --models models --out data/aligned
uv run --extra datagen python -m datagen.augment \
  --in-jsonl data/aligned/train.jsonl --out-jsonl data/aligned/train_aug.jsonl --copies 12

# 4. Fine-tune (or distill from a larger teacher) and export verified mixed-FP16 ONNX
uv run --extra train python -m train.train \
  --data data/synthetic_corpus --out ckpts/custom_32m \
  --backbone jhu-clsp/ettin-encoder-32m --epochs 3

# Optional: distill a smaller/faster 17M student from your 68M or 32M teacher
uv run --extra train python -m train.train \
  --data data/aligned --extra-train data/synthetic_corpus/train.jsonl \
  --out ckpts/custom_17m --backbone jhu-clsp/ettin-encoder-17m \
  --teacher ckpts/custom_32m --distill-alpha 0.5 --epochs 4

# 5. Export GeGLU-safe mixed-FP16 ONNX with padded CUDA parity checks + SHA256SUMS
uv run --extra train python -m train.export_onnx \
  --ckpt ckpts/custom_32m --out models/ettin_2d --fp16-only
```

See [`train/cloud_setup.sh`](train/cloud_setup.sh) for a one-shot Linux GPU VM bootstrap script (tested on NVIDIA L4 / A10G).

---

## Repository Layout

- `screen_redact/` — Real-time runtime: dirty-tile detector (`det.py`), cached CTC recognizer (`rec.py`, `ctc.py`), XY-cut & pane splitter (`ordering.py`), NumPy 2D encoder (`encoding.py`), batched Ettin-2D classifier (`classifier.py`), deterministic floor & lists (`floor.py`), Aho-Corasick temporal ledger (`ledger.py`), hover lock & pipeline (`pipeline.py`), fail-closed gate (`gate.py`), direct-mmap shared-memory publisher (`publish.py`), typed settings (`config.py`, `settings.json`), and live entry point (`live.py`).
- `datagen/` — Synthetic corpus builder (`synthetic_corpus.py`), identity & hard-negative banks (`identities.py`, `hard_negatives.py`), OCR noise simulator (`noise.py`), real-capture PP-OCRv5 aligner (`align_captures.py`), and 2D layout augmenter (`augment.py`).
- `capture_real/` — Opt-in real-app screenshot capture harnesses (`cmux`, `safari`, `finder`, `maccy`) with atomic database guards.
- `train/` — `Ettin2DForPII` model (`model.py`), focal BCE + knowledge distillation trainer (`train.py`), dataset loader (`dataset.py`), and opset-18 GeGLU-safe mixed-FP16 exporter (`export_onnx.py`).
- `scripts/` — Verified model downloader (`download_models.py`) and Windows launchers (`scripts/windows/`).
- `obs/` — Native C++ OBS Studio `Filtered desktop` input source (`GPL-2.0-or-later`).
- `tests/` — Unit tests, **16 Z3 SMT formal invariant proofs** (`test_formal_invariants.py`), and **21 Hypothesis property-based regression tests** (`test_bug_properties.py`) covering every historical bug and formally discovered counterexample.

### Running Tests & Formal Verification

```bash
uv sync --python 3.12 --extra runtime-cpu --extra datagen --extra dev
uv run pytest -v
```

## Licensing

- Python runtime, dataset generator, training pipeline, and shipped Ettin-2D classifier weights: **Apache-2.0**.
- OBS Studio plugin (`obs/`): **GPL-2.0-or-later** (to match `libobs`).
- Upstream pretrained models (`ch_PP-OCRv5_det_mobile.onnx`, `en_PP-OCRv5_rec_mobile.onnx`, `jhu-clsp/ettin-encoder-*`): **Apache-2.0**.
