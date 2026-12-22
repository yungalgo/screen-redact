# Benchmarks & Formal Verification

All runtime latency numbers below were measured on **Windows 11 + NVIDIA GeForce RTX 3090** (`TensorRT 10` FP16 engines, boost clocks locked to `1725 MHz / 9501 MHz` via `scripts/windows/install-gpu-boost.ps1`) at native **`2560×1440`**.

---

## 1. End-to-End `2560×1440 @ 60 FPS` Latency (RTX 3090)

![End-to-end 2560x1440 @ 60 FPS latency on RTX 3090](assets/rtx3090-latency.png)

Full per-frame runtime including frame dedup (`frames_within_tol`), PaddleOCR v5 dirty-tile detection, cached CTC recognition, `screen-redact-32m` 2D batched classification, deterministic floor, temporal ledger, hover lock, and 1440p mask painting across dense 2-pane developer layouts (`~82–92` OCR lines/frame):

| `2560×1440` Scenario | End-to-End `p50` | End-to-End `p95` | `max` | `det / rec / cls` `p50` | Avg Dirty Tiles |
|---|---:|---:|---:|---|---:|
| **Static frame** (dedup hit + mask paint) | **`1.70 ms`** | **`3.57 ms`** | `4.92 ms` | `0.0 / 0.0 / 0.0 ms` | `0.0` |
| **1-tile UI animation** (dictation waveform, no text change) | **`10.06 ms`** | **`16.05 ms`** | `19.10 ms` | `4.0 / 0.1 / 0.6 ms` | `1.0` |
| **Live typing a secret** (1 char/frame, caught `true`) | **`17.84 ms`** | **`18.85 ms`** | `23.92 ms` | `6.3 / 2.4 / 2.9 ms` | `1.1` |
| **Fast vertical scroll** (1 full pane, crisp `1920×1088` det) | **`29.09 ms`** | **`36.83 ms`** | `41.04 ms` | `12.7 / 8.6 / 2.5 ms` | `7.5` |
| **Cold full-screen window switch** (brand-new 2-pane layout, caches bypassed) | **`30.65 ms`** | **`34.67 ms`** | `43.40 ms` | `12.2 / 8.0 / 3.7 ms` | `15.0` |

**10-Second Live 60 FPS `Gate` Simulation (`delay_ms=49`, `hold_last_safe_ms=500`):**
- Mixed 600-frame timeline (static → waveform animation → live secret typing → fast scroll → abrupt full-screen switch):
- **`600 / 600` frames `checked` (`0` blackouts, `59.8 FPS` effective)**
- Newly analyzed frames (`231` frames): **`10.09 ms` `p50`**, **`31.53 ms` `p95`**, **`41.52 ms` `max`** (100% under the `49 ms` fail-closed deadline).

---

## 2. VibeStreamBench (`2560×1440` Head-to-Head vs. Open-Source Baselines)

![VibeStreamBench head-to-head recall and p95 latency chart](assets/vibestreambench-results.png)

Evaluated on **VibeStreamBench v1.0** (`8` deterministic `2560×1440` streaming clips, `220` frames, `726` secret instances across `48` unique secrets, 100% synthetic and strictly disjoint from training identities, `manifest_sha256: 882819028634`, GPU: `RTX 3090`).

All systems share the exact same TensorRT FP16 `PP-OCRv5` detector/recognizer, static-frame dedup (`frames_within_tol`), spatial pane splitter, and pane-level text cache. Policy-matched entities/labels were used for Presidio, GLiNER-PII, and GLiNER2 (excluding generic person names and dates so baselines are not unfairly penalized). All GLiNER models ran in CUDA FP16 (`torch.autocast`) on the RTX 3090.

| System *(RTX 3090, shared TRT `PP-OCRv5` + pane cache)* | Secret Recall | Secret Leak Rate | Clean Word Loss *(Clean Clips)* | Clean Area Masked | Secret Flickers | E2E `p50` | E2E `p95` | E2E `max` | `<= 49 ms` Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`screen-redact` (Full)** *(32M TRT FP16 + floor + ledger)* | **`100.00%`** *(726/726)* | **`0.00%`** | **`0.355%`** | **`0.055%`** | **`0`** | **`12.87 ms`** | **`35.71 ms`** | `69.79 ms` | **`99.1%`** |
| **`screen-redact-32m` only** *(no floor, no ledger)* | **`95.73%`** *(695/726)* | **`4.27%`** | **`0.355%`** | **`0.054%`** | **`0`** | **`11.60 ms`** | **`30.56 ms`** | `41.96 ms` | **`100.0%`** |
| **NVIDIA `nvidia/gliner-PII`** *(CUDA FP16)* | `88.98%` *(646/726)* | `11.02%` | `0.818%` | `0.377%` | `0` | `64.98 ms` | `124.69 ms` | `208.98 ms` | `47.7%` |
| **GLiNER2** (`fastino/gliner2-base-v1`, CUDA FP16) | `75.07%` *(545/726)* | `24.93%` | `5.136%` | `1.214%` | `1` | `38.62 ms` | `72.56 ms` | `113.05 ms` | `69.5%` |
| **`urchade/gliner_multi_pii-v1`** *(CUDA FP16)* | `61.29%` *(445/726)* | `38.71%` | `0.455%` | `0.077%` | `8` | `40.68 ms` | `84.35 ms` | `197.38 ms` | `69.1%` |
| **Regex Floor Only** *(no ML classifier)* | `57.30%` *(416/726)* | `42.70%` | `0.000%` | `0.000%` | `0` | `8.54 ms` | `27.82 ms` | `41.11 ms` | `100.0%` |
| **Microsoft Presidio** *(spaCy `en_core_web_sm`)* | `35.95%` *(261/726)* | `64.05%` | `1.682%` | `0.219%` | `0` | `31.71 ms` | `64.99 ms` | `118.32 ms` | `85.9%` |

- **Model-only vs. full stack:** Even with zero regex floor and zero temporal ledger, **`screen-redact-32m` only** beats every standalone model (`95.73%` vs. `88.98%` recall, `0.355%` vs. `0.818%` clean loss, `4.1×` lower `p95` latency, `100.0% <= 49 ms`). Adding `+ floor + ledger` closes the remaining 31 instances (Luhn card digits + duplicate clipboard preview) to **`100.00%` (`726/726`)**.
- **Note on Presidio:** Stock Microsoft Presidio caught 100% of emails, phones, public IPs, and credit cards (beating `regex-floor` on contact-heavy `2_cloud_dashboard_scroll`: `99/185` vs. `79/185`), but lacks built-in API-key, JWT, and password recognizers. That is the same reason `OCR rules` outscores Presidio on StreamBench 1.1 (`25.9` vs. `16.1`).
- **Reproduce:** See [`bench/README.md`](../bench/README.md) (`vibestream-bench --adapters screen-redact screen-redact-32m-only regex-floor presidio gliner-pii gliner2 --device cuda`).

---

## 3. Held-Out Real-Desktop OCR Test Split (305 PII Spans) & Distillation Ablation

Evaluated on our untouched real-desktop OCR test split (`305` ground-truth PII spans across terminal/CLI agents, Safari, Finder, and Maccy) and a 500-screen synthetic + Nemotron-PII hard-negative split (`1,095` spans):

| Model | ONNX Size | Dynamic Batch | Classifier Missed (Real Test) | Partial Span Err | Clean-Line FP | Clean-Screen FP | L4 CUDA `b=1, L=512` | L4 CUDA `b=4, L=640` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher `68M FP32` (`thr=0.15`) | `279.8 MB` | No (`b=1`) | `0/305` (`0.00%`) | `1.97%` | `0.40%` | `1.85%` | `6.80 ms` | `37.55 ms` *(4× seq)* |
| Teacher `68M FP16` (`thr=0.15`) | `139.3 MB` | Yes (`b=1..16`) | `0/305` (`0.00%`) | `0.98%` | `0.32%` | `3.70%` | `6.76 ms` | `44.85 ms` |
| **`screen-redact-32m` (`thr=0.10`)** | **`65.9 MB`** | **Yes (`b=1..16`)** | **`0/305` (`0.00%`)** | **`0.98%`** | **`0.22%`** | **`0.00%`** | **`2.61 ms`** | **`16.22 ms`** |
| Fast `17M KD FP16` (`thr=0.10`) | `35.3 MB` | Yes (`b=1..16`) | `0/305` (`0.00%`) | `1.31%` | `0.25%` | `1.85%` | `1.74 ms` | `6.41 ms` |

*Note on statistical bounds:* At `N=305`, `0/305` classifier misses supports a 95% upper confidence miss bound of ~`1%` on similar screens. Pair with `blocklist.txt` for mission-critical literals.

**Stage 3 Isolated Microbenchmark (`screen-redact-32m` only, RTX 3090 TensorRT FP16, all logits verified finite):**
- `b=1, L=256`: **`1.02 ms`** | `b=1, L=512`: **`1.17 ms`** | `b=2, L=512`: **`1.21 ms`** | `b=4, L=640`: **`2.32 ms`**

---

## 4. CPU Hot-Path Speedups & Formal Verification (Z3 + Hypothesis)

Every safety-critical CPU stage has been profiled, formally proven in **Z3 SMT** ([`tests/test_formal_invariants.py`](../tests/test_formal_invariants.py)), and fuzz-tested with **Hypothesis** ([`tests/test_bug_properties.py`](../tests/test_bug_properties.py)):

| CPU Stage (1440p / 168 dense lines) | Before | After | Speedup | Technique |
|---|---:|---:|---:|---|
| Clean-frame paint (`paint_array`) | `172.9 µs` | **`0.4 µs`** | **`432×`** | Zero-copy read-only `ndarray` passthrough |
| Scroll frame diff (`frames_within_tol`) | `201.2 µs` | **`1.1 µs`** | **`183×`** | Contiguous-row coarse probe (Z3-proven 0% FP/FN) |
| Temporal ledger resolve (`60` confirmed / `80` retro) | `5,843.3 µs` | **`56.0 µs`** | **`104×`** | Cached Aho-Corasick automaton + 32 px Y-band retro index |
| Sliding window packer (`build_padded_windows`) | `911.8 µs` | **`30.9 µs`** | **`30×`** | Contiguous NumPy-backed `EncodedScreen` slices |
| Spatial pane splitter (`split_spatial_panes`) | `109.3 µs` | **`18.3 µs`** | **`6.0×`** | `O(N)` running accumulator |
| Neighbor-clamped mask builder (`spans_to_masks`) | `593.1 µs` | **`122.1 µs`** | **`4.9×`** | Sorted clean-neighbor `bisect_left` window |

- **17 Z3 SMT proofs (`UNSAT` in CI):** Gate hold horizon, blackout non-resurrection, fail-closed status whitelist & release-clock causality, allowlist/blocklist security lattice, neighbor-clamp minimum preserved height `>= min(src.h, 8)`, `Region.expand` & `span_to_box` bounds, fixpoint idempotent box merging, non-shrinking box stabilization, zero ghost-trail bridging, CTC monotonic X-bounds, sliding-window zero-gap coverage, XY-cut partition bijection, 8-step BMC of the 4-slot shared-memory ring buffer + C++ reader guard, IEEE-754 `Float16` sentinel finiteness, `frames_within_tol` exact equivalence, and `det.py` 4×4 disjoint-cell ownership partition & zero-ghost eviction.
- **29 Hypothesis property-based regression tests:** Covering historical bugs, all Z3 counterexamples, security/privacy audit regressions, dev-artifact exemptions, and ledger versioned pre-resolve equivalence.

---

## 5. Third-Party Zero-Shot Reference: `StreamBench 1.1`

Evaluated completely **zero-shot** (never trained on StreamBench, pixel-art games, QR codes, Russian Cyrillic UIs, or outdoor video):

| StreamBench 1.1 Suite | `screen-redact` Result (Zero-Shot) | Notes |
|---|---:|---|
| **`Clean` (Full 100-session archive, `3.4M` word-frames)** | **`1.030%` word loss (50 English sessions)** / `5.340%` all 100 | `0.129%` screen area masked on English sessions (`0.000%` on all 5 EN terminals & teamchat). The other 50 sessions are Russian Cyrillic, which our English-only stock `en_PP-OCRv5_rec_mobile` fails closed on (`9.762%`). |
| **`Classic` (`--quick` `public-0372`, 720p game + popups)** | **`59.91 / 100`** (`92.9%` text visible, `96.9%` game visible) | `0%` leaked on `apikey`, `address`, `iban`, `pin`, `totp`, `wifi`, `streamkey`, `code`, `balance`. Misses mainly out-of-policy QR codes, person names, and Meet links. *(Per StreamBench rules, `--quick` is not comparable to the full 230-clip held-out archive.)* |
| **`Street` (`--quick` `irl-public-0011`, outdoor camera)** | **`0.00 / 100`** | Expected out-of-domain: desktop UI redactor, not an IRL outdoor street-sign / license-plate detector. |
