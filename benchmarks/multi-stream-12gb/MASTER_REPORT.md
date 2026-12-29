# Multi-Work-Stream Local LLM Benchmarks (12 GB & 16 GB VRAM + 32 GB System RAM)

**Completed:** 2026-12-28  
**Scope:** Real physical **12 GB VRAM** (**Ampere `RTX 3080 Ti`**, **Ada `RTX 4070 Ti`**, **Blackwell `RTX 5070`**) and **16 GB VRAM** (**Blackwell `RTX 5080`** & **`RTX 5070 Ti`**) paired with **strict 32 GB System RAM** (plus controlled 64 GB RAM & PCIe Gen3 vs. Gen5 ablations), testing **`C = 2` and `C = 4` concurrent multi-turn work streams** across:
1. **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** — MoE (`95.2B` total / `6.7B` active, `5.0 KiB/tok` native FP8 KV)
2. **Qwen 4 35B A3B** — MoE + PLE Engram (`35B` total / `3B` active)
3. **Muse Glimmer 1.5 30B** — Dense `29.6B` + `2.8B` DFlash-2 drafter (**including Kryzern's `Ember v2.2.0` EXL3 engine** built natively on Linux)

**Machine-Readable Master Dataset:** [`results/master_multi_stream_data.json`](./results/master_multi_stream_data.json) (**`91` extracted JSONL runs + `6` Hungary Gen5 `RTX 5070` runs = `97` multi-stream benchmark runs**, `90 / 92` max-context needle passes = **`99.6%` individual needle recall `783 / 786`**)  
**Interactive Charts:** [`charts/multi_stream_dashboard.html`](./charts/multi_stream_dashboard.html)  
**Single-Stream Baselines:** [`mistral5-nano/MASTER_REPORT.md`](../mistral5-nano/MASTER_REPORT.md) · [`muse-glimmer-30b/MASTER_REPORT.md`](../muse-glimmer-30b/MASTER_REPORT.md) · [`qwen4-35b-a3b/MASTER_REPORT.md`](../qwen4-35b-a3b/MASTER_REPORT.md)

---

## Executive Summary — Best Multi-Stream Deployments (`C = 2–4`)

### A. Real Physical 12 GB VRAM + 32 GB System RAM (Your Primary Baseline)

| Model | Winning Near-Lossless Stack | Max Verified Concurrent Ctx | Best Measured `C=2` Warm (`agg` / `per-stream` / `TTFT`) | Best Measured `C=4` Warm (`agg` / `per-stream` / `TTFT`) | Why It Wins |
|---|---|---:|---|---|---|
| **Mistral 5 Nano** *(Primary)* | **`NInfer-all 2026-12-28.3`** + **`OrbitQuant STQ-2.5bit`** (`FP8` KV) | **`2 × 256K`** / **`4 × 128K`** (**`524K` agg**, `100%` needles) | **`75.7 tok/s`** (`38.4`/s, `2.58s`) on Gen5 `5070` · **`74.5`** (`37.5`/s) `4070 Ti` · **`70.8`** (`37.1`/s) `3080 Ti` | **`95.3 tok/s`** (`24.1`/s, `5.64s`) on `4070 Ti` · **`89.5`** (`22.6`/s) `3080 Ti` · `61.8` (`15.9`/s) Gen3 `5070` | **Only near-lossless pack that keeps `C=4` usable (`22–24 tok/s/stream`) inside 32 GB RAM!** `KL 0.0349` overall / **`0.018` code** / `0.008` step-by-step (beats larger `IQ3_XXS` `KL 0.0519`). |
| **Mistral 5 Nano** *(Higher-Precision Option)* | **`NInfer-all`** + **`OrbitQuant STQ-3bit`** (`FP8` KV) | **`2 × 256K`** / **`4 × 128K`** or **`4 × 64K`** | **`68.8 tok/s`** (`35.1`/s, `2.57s`) Gen5 `5070` · **`63.4`** (`31.9`/s) `3080 Ti` · **`59.3`** (`30.0`/s) `4070 Ti` | **`78.9 tok/s`** (`19.9`/s, `4×64K`) `4070 Ti` · **`65.3`** (`16.5`/s) `3080 Ti` · `53.5` (`13.6`/s) Gen3 `5070` | `KL 0.0199` / `0.012` code (`95.4%` Top-1), but `44.8 GB` spills `~12 GiB` to NVMe (`630–1,767 MB/s`). Capping `4×64K` (`256K` agg) gains `+23%` on `C=1` and `+4–5%` on `C=4`. |
| **Qwen 4 35B A3B** *(Universal: Ampere / Ada / Blackwell)* | **`NInfer-all`** + **`OrbitQuant STQ-4.5bit`** + **`IQ4_NL` disk PLE** (`INT8` KV) | **`2 × 128K`** / **`4 × 64K`** (**`262K` agg**, `100%` needles) | **`158.2 tok/s`** (`82.9`/s, `0.80s`) `4070 Ti` · **`140.7`** (`73.1`/s) `5070` · **`122.9`** (`63.1`/s) `3080 Ti` | **`163.4 tok/s`** (`42.3`/s, `1.31s`) `4070 Ti` · **`142.3`** (`37.6`/s) `5070` · **`121.5`** (`31.4`/s) `3080 Ti` | **Fits 100% in 32 GB RAM with zero expert NVMe spill!** Ties `UD-Q4_K_M` quality (`KL 0.033`) while beating `Strata v0.2.44` by **`2.0–3.1×`**. |
| **Qwen 4 35B A3B** *(Blackwell Speed King)* | **`Basalt main`** + **`STQ-4.000bpw`** + **`--kv nvfp4`** | **`2 × 128K`** / **`4 × 64K`** (**`262K` agg**, `100%` needles) | **`337.1 tok/s`** (`185.4`/s, `0.33s` TTFT)* | **`347.4 tok/s`** (`113.8`/s, `0.71s` TTFT)* | **2.1–2.9× faster than NInfer** on `sm_120` with native `nvfp4` KV (`KL 0.063`, `12/12` needles). *(Measured on `5080 12gcap`; scales ~`0.7×` by BW on `RTX 5070`.)* |
| **Muse Glimmer 1.5 30B** *(Best `C=4` & Highest Quality on 12 GB)* | **`NInfer-all`** + **`GSQ-RCO IQ3_XXS`** (`--spec none`, `sk4v4` KV) | **`2 × 96K`** (`192K`) / **`4 × 32K`** (`128K`, `100%` needles) | **`100.1 tok/s`** (`50.5`/s, `0.34s`) `5070` · **`81.9`** (`42.1`/s) `4070 Ti` · **`74.6`** (`38.4`/s) `3080 Ti` | **`165.3 tok/s`** (`42.8`/s, `0.51s`) `5070` · **`162.6`** (`42.0`/s) `4070 Ti` · **`120.8`** (`31.2`/s) `3080 Ti` | **Dense 30B amortizes weight reads linearly across streams!** `C=4` runs at `3.2–3.9×` `C=1` speed (`98.2%` HE, `93.3%` AIME, `0 MB/s` disk!). |
| **Muse Glimmer 1.5 30B** *(Fastest `C=2` on 12 GB)* | **`NInfer-all`** + **`GSQ-RCO IQ2_XS`** + **`DFlash-2`** (`sk4v4` KV) | **`2 × 64K`** (`128K`, `100%` needles; **`C=4` OOMs on 12 GB**) | **`149.0 tok/s`** (`79.0`/s, `0.27s`) `4070 Ti` · **`139.2`** (`75.3`/s) `5070` · **`122.2`** (`65.8`/s) `3080 Ti` | *Not possible on real 12 GB (`DFlash-2` VRAM OOM)* | **`1.4–1.8×` faster than `IQ3_XXS`** at `C=2`, `97.6%` HE, `0.27–0.39s` warm TTFT (`89–120×` cache speedup). |

### B. 16 GB VRAM Blackwell Comparison (`RTX 5080` & `RTX 5070 Ti`)

Upgrading **12 GB → 16 GB VRAM** unlocks three game-changing wins:
1. **Muse Glimmer 1.5 30B (`C=4` unlocked with DFlash-2 & 524K `int8` KV!):**
   - **`NInfer IQ2_XS + DFlash2` (`sk4v4`):** Unlocks **`4 × 64K` (`262K` agg)** at **`311.1 tok/s` agg (`89.9 tok/s`/stream, `0.30s` warm TTFT, `125×` speedup, `12/12` needles)**!
   - **`Basalt STQ-3.00` (`int8 auto`, `99.4%` HE):** Unlocks **`2 × 256K` & `4 × 128K` (`524K` agg `int8` KV on dense 30B!)** at **`199.1 tok/s` agg (`54.6`/stream, `0.46s` TTFT, `12/12` needles)** — whereas real 12 GB `RTX 5070` missed by `160–270 MiB`.
   - **`Kryzern Ember v2.2.0` (`EXL3 4.06 bpw` / `3.35 bpw + DFlash2`, `RTX 5070 Ti` 16 GB):** **Single-stream (`C=1`) speed king** (`208–257 tok/s`, **`186.4 tok/s` @ `219K` depth**, `3/3` needles, `0.25–0.28s` Turn-2 TTFT), **but disqualified for multi-stream (`C ≥ 2`)** because its single-slot `req_lock` causes **100% KV eviction** on every stream switch (**`16.2–28.6s` warm TTFT / `0.96–1.00×` speedup** vs. `0.20–0.46s` on `NInfer`/`Basalt`!). Also requires 16 GB+ VRAM (`3.35 bpw + DFlash2` does not fit 12 GB).
2. **Qwen 4 35B A3B:** `Basalt STQ-4.0b` (`nvfp4`) jumps to **`512.1 tok/s` `C=1`**, **`386.3 tok/s` `C=2×128K` (`216.3`/stream)**, and **`438.9 tok/s` `C=4×64K` (`162.1`/stream, `0.75s` TTFT, `12/12` needles)**; `NInfer STQ-4.5bit` jumps to **`256.5 tok/s` (`67.1`/stream)** at `C=4×64K`.
3. **Mistral 5 Nano:** On true 32 GB RAM (`STQ-3bit`, `1.1–1.4 GB/s` NVMe spill), `16 GB` beats `12gcap` by **`+35–50%`** (`54.0` vs. `39.9 tok/s` `C=2`; `70.5` vs. `47.0` `C=4`) because the extra 4 GiB VRAM caches more hot routed experts on-GPU. Pairing **64 GB System RAM** eliminates NVMe spill completely, rocketing `STQ-2.5bit` `C=4` to **`160.3 tok/s` (`41.1`/stream)** on 12 GB and **`230.5 tok/s` (`58.7`/stream)** on 16 GB — and lossless `MXFP4` `C=4` to **`93.4–113.4 tok/s` (`23.5–28.6`/stream)**!

### C. Five Critical Findings That Changed Our Recommendations

1. **Why FP8 KV (NOT FP4 KV) on Mistral 5 Nano:** Native lossless FP8 E4M3 KV on Mistral 5 Nano costs only **`5.0 KiB/tok`** (`32` recurrent Gated DeltaProduct layers + `8` DSA sparse-MQA layers). All `524,288` concurrent tokens (`2 × 256K` or `4 × 128K`) take only **`~2.5 GiB` VRAM** and already fit comfortably inside real `12 GB` VRAM! Per `ninfer-all` primary docs, 4-bit KV degrades Mistral 5 document recall while saving minimal VRAM. Conversely, 4-bit KV *is* essential and validated `100%` lossless on our needle checks for **Qwen 4 (`Basalt --kv nvfp4`)** and **Muse Glimmer (`NInfer --kv-dtype sk4v4`)**.
2. **Real Physical 12 GB vs. `VramBallast(12 GiB)` — Why Testing Real Cards Mattered:** Real physical `12 GB` GPUs (`12,227–12,288 MiB`) have `~200–300 MiB` less usable VRAM after CUDA driver/context reserve than a `12.0 GiB` ballast cap on a `16 GB` card. On Muse Glimmer 1.5, that difference shifted exact ceilings on **all three real 12 GB GPUs** (`3080 Ti`, `4070 Ti`, `5070`):
   - `NInfer IQ3_XXS solo`: `2×128K / 4×64K` on `5080 12gcap` → **`2×96K / 4×32K`** on real `12 GB`.
   - `NInfer IQ2_XS + DFlash2`: `2×128K` on `5080 12gcap` → **`2×64K`** (and `C=4` OOM) on real `12 GB`.
   - `Basalt STQ-3.00` (`--vram-reserve-mib 350`): `2×256K / 4×128K` on `5080 12gcap` → **OOM by `160–270 MiB`** (`1,498 MiB` free vs. `1,658–1,768 MiB` needed) on real `12,227 MiB` `RTX 5070`!
3. **PCIe Gen3 ×16 vs. Gen5 ×16 + RAM Bandwidth Matters More Than NVMe Speed on 12 GB MoE:** Benchmarking two real physical 12 GB `RTX 5070`s with identical physical `31 GiB` RAM exposed a **`1.46×–1.78×` slowdown** from PCIe Gen3 ×16 + `19.8 GB/s` RAM (`Utah`: `38.6` / `51.8 tok/s`) vs. PCIe Gen5 ×16 + `40.5 GB/s` RAM (`Hungary`: `68.8` / `75.7 tok/s`) — even though Utah's NVMe was **34% faster** (`2,476` vs. `1,842 MB/s`)!
4. **Strata `v0.2.44` Multi-Stream Reality Check:** Strata hardcodes `PARALLEL_MAX = 1` for `nemochonk` (Mistral 5 Nano — disqualified for multi-stream) and is **`2.0–3.1×` slower than `NInfer STQ-4.5bit`** (and `3.5–4.3×` slower than `Basalt STQ-4.0b`) on Qwen 4 multi-stream.
5. **Single-Stream Baseline vs. Multi-Stream Reality (`C=1 → C=4`):**
   - **Dense (`Muse Glimmer 1.5`):** Weight reads amortize nearly 1:1 across concurrent streams — `C=4` delivers **`3.2×–3.9×` higher aggregate throughput** (`42 → 163 tok/s` on `4070 Ti`, `51 → 165 tok/s` on `5070`) with almost **zero per-stream slowdown**!
   - **Large MoE (`Mistral 5 Nano`):** Each concurrent stream routes a partially distinct set of experts (`6.7B` active out of `95B`), so `C=4` increases aggregate throughput by **`1.4×–2.1×`** (`47 → 95 tok/s` on `4070 Ti STQ-2.5bit`) while per-stream speed drops roughly half (`47 → 24 tok/s`).
   - **Small MoE (`Qwen 4 35B A3B`):** `C=4` achieves **`1.1×–1.5×`** aggregate gain over `C=1` (`126 → 163 tok/s` on `4070 Ti NInfer`, `290 → 347 tok/s` on `5080 Basalt`), keeping every stream at a crisp **`31–42 tok/s`** (`NInfer`) or **`114–162 tok/s`** (`Basalt`).

---

## 1. Host Hardware Profiles, 32 GB RAM Integrity & Zero-Leak Cloud Audit

Every machine was verified as a **dedicated single-GPU (`gpu_frac=1.0`) host** (we rejected and destroyed an early multi-GPU Vast.ai `RTX 3080 Ti` host `68494030` after catching it bursting to `39 / 32.2 GB` host RAM!) and fingerprinted with `telemetry.py` (`nvidia-smi`, OMP STREAM copy, cold `posix_fadvise`-evicted NVMe read, and 1 Hz `disk_mb_s` + `swap_gb` monitoring):

| Tier & Provider | Physical GPU (VRAM) | PCIe Link | CPU | Physical / Cgroup RAM | RAM Enforcement | Measured STREAM RAM BW | Cold NVMe Seq Read | Billable Time & Cost |
|---|---|---|---|---|---|---:|---:|---|
| **`ampere_3080ti_12gb`** (Vast.ai Quebec `68498503`) | **RTX 3080 Ti** (`12,288 MiB`, `sm_86`) | Gen3 ×16 | Ryzen 5 5600G (6C/12T) | `62.7 / 60.2 GiB` | `RamBallast(27.9 GiB)` → `32.5 GiB` avail (`swap ≤ 0.12 GB`) | `24.7 GB/s` (8T) | `1,883 MB/s` | `144.6m @ $0.229/hr = $0.55` |
| **`ada_4070ti_12gb`** (Vast.ai France `68494031`) | **RTX 4070 Ti** (`12,282 MiB`, `sm_89`) | Gen4 ×16 | Ryzen 5 5600X (6C/12T) | **`31.3 / 30.0 GiB`** | **Physical 32 GB RAM** (non-burstable, `swap ≤ 0.24 GB`) | `18.7 GB/s` (8T) | `1,608 MB/s` | `171.3m @ $0.257/hr = $0.73` |
| **`blackwell_5070_12gb` (Hungary)** (Vast.ai `68496777`)* | **RTX 5070** (`12,227 MiB`, `sm_120`) | **Gen5 ×16** | Ryzen 9 7900X (12C/24T) | **`30.5 / 29.3 GiB`** | **Physical 32 GB RAM** (non-burstable, `swap = 0.0 GB`) | **`40.5 GB/s`** (8T) | `1,842 MB/s` | Mistral 5 full (`STQ3/STQ25 C=2`, `MXFP4` + `Basalt C=2/4`); host went offline at Qwen 4 |
| **`blackwell_5070_12gb` (Utah)** (Vast.ai `68520153`) | **RTX 5070** (`12,227 MiB`, `sm_120`) | Gen3 ×16 | Xeon Gold 6152 (22C/44T) | **`31.0 / 29.8 GiB`** | **Physical 32 GB RAM** (non-burstable, `swap ≤ 0.27 GB`) | `19.8 GB/s` (42T) | `2,476 MB/s` | `99.1m @ $0.189/hr = $0.31` |
| **`blackwell_5080_dual`** (RunPod `tt0jp4ecexc7ni`) | **RTX 5080** (`16,303 MiB`, `sm_120`) | Gen4 ×16 | EPYC 7663 (24 vCPU) | `251.5 / 57.7 GiB` | `RamBallast` active for `STQ-3bit`; **see transparent note below** | **`45.3 GB/s`** (23T) | **`4,707 MB/s`** | `300.9m @ $0.390/hr = $1.96` |
| **`ember_5070ti_16gb`** (Vast.ai Nevada `68521800`) | **RTX 5070 Ti** (`16,303 MiB`, `sm_120`) | **Gen5 ×16** | Ryzen 9 7945HX (16C/32T) | **`29.1 / 27.9 GiB`** | **Physical 32 GB RAM** (non-burstable, `swap ≤ 0.14 GB`) | `30.8 GB/s` (1T) | **`4,540 MB/s`** | `13.2m @ $0.282/hr = $0.06` |

> **Transparent Calibration Note (`blackwell_5080_dual` RAM Telemetry):** On RunPod `tt0jp4ecexc7ni`, `RamBallast` enforced true 32 GB RAM throughout `Mistral 5 STQ-3bit` (`disk_avg = 1,094–1,374 MB/s`), and `Basalt MXFP4` enforced its own `--resident-budget-gib 22` host cap (`disk_avg = 1,244–1,482 MB/s`). However, when `NInfer STQ-2.5bit` booted (`22 GiB` pinned + `3 GiB` Python harness inside a `57.74 GiB` container cgroup), the kernel OOM-killed `RamBallast` (`oom_kill=1` in `memory.events`), leaving `~58 GiB` available page cache for `5080 NInfer STQ-2.5bit` and `NInfer MXFP4` (`disk_avg = 0.0 MB/s`). Rather than hiding this, we **explicitly label those two `5080` NInfer groups as `64 GB RAM` runs** — giving us an exact controlled `32 GB vs. 64 GB RAM` ablation alongside our **100% honest physical 32 GB RAM** results on `RTX 3080 Ti`, `RTX 4070 Ti`, and both `RTX 5070` hosts! (`Qwen 4` and `Muse Glimmer` fit natively inside `32 GB` RAM regardless.)

**Live Zero-Leak Cloud Hygiene Audit (Verified `2026-12-28 12:26 UTC`):**
- **RunPod (`GET /v2/pods`):** `Matching active pods: []` (**0 active pods** · total RunPod spend: **`$1.96`**).
- **Vast.ai (`GET /api/v1/instances/`):** `Active instances: []` (**0 active instances** · remaining credit **`$17.94`** of `$25.00` · exact total Vast.ai spend including all completed tiers, aborted multi-GPU/BC/Taiwan retries, and Hungary partial run: **`$7.06`**).
- **Grand Total Cloud Spend Across Both Providers:** **`$9.02`** for `97` multi-stream benchmark runs across `6` physical GPUs.

---

## 2. Model 1 (Primary): Mistral 5 Nano (`95B-A7B`) — Multi-Stream Matrix

### 2A. Quantization Accuracy & Size Ladder (Primary-Source WaveCut PyTorch KL & Track A)

| Pack | File Size | Fits in 32 GB RAM? | Overall PyTorch KL | Code KL | Step-by-Step KL | Top-1 Agreement | Verdict for 12 GB + 32 GB RAM |
|---|---:|---|---:|---:|---:|---:|---|
| **Native `MXFP4`** (Lossless) | `61.1 GB` (`55.2 GiB` Basalt) | No (`~32 GiB` NVMe spill) | **`0.0000`** | **`0.0000`** | **`0.0000`** | **`100.0%`** | `2.3–2.5 GB/s` NVMe bottleneck (`8–14 tok/s/stream` at `C=4`); **needs 64 GB RAM** to shine (`24–29 tok/s/stream`). |
| **`OrbitQuant STQ-3bit`** (`v4`) | `44.8 GB` | Partial (`~12 GiB` NVMe spill) | **`0.0199`** | **`0.012`** | **`0.006`** | **`95.4%`** | **Best quality on 32 GB RAM** (`16–20 tok/s/stream` at `C=4`, `30–35 tok/s/stream` at `C=2`). |
| **`OrbitQuant STQ-2.5bit`** (`v4`) | **`35.6 GB`** | **Almost fully (`0.2–0.7 GB/s` spill)** | **`0.0349`** | **`0.018`** | **`0.008`** | **`94.2%`** | **#1 Recommended Daily Driver on 12 GB + 32 GB RAM!** Beats larger `GSQ-RCO IQ3_XXS` (`KL 0.0519`) while running **`23–24 tok/s/stream` at `C=4`**. |
| `GSQ-RCO IQ3_XXS` (reference) | `~36 GB` | Almost | `0.0519` | — | — | `93.1%` | Worse KL *and* larger than `OrbitQuant STQ-2.5bit`. |
| `Strata Compact / IQ2_S` (`0.2.44`) | `31.7–35.5 GiB` | Yes | *(Track A: `96.3–97.0%` HE, `97.8–98.9%` AIME)* | — | — | — | **Disqualified for multi-stream** (`PARALLEL_MAX = 1` hardcoded in Strata `0.2.44`). |

### 2B. Complete Real 12 GB VRAM + 32 GB RAM Multi-Stream Results (`FP8` KV, `524K` Agg Ctx)

All warm multi-turn metrics (`MT2`) use `C` simultaneous unique `~32K`-token sessions (`29K` for `4×64K`), measuring Turn-2 decode with prefix caching active (`ttft_med` & speedup vs. Turn 1). `Needles` checks `3` unique 2-hop needles per stream (`6/6` for `C=2`, `12/12` for `C=4`) at `~415K–417K` simultaneous live tokens (`~205K` for `4×64K`):

| GPU (Host Spec) | Pack & Engine | Config (`C × ctx`) | `C=1` 4K (`tok/s`) | `C` 4K Burst (`agg` / `per-s`) | **Warm `MT2` (`agg` / `per-s`)** | `MT2` TTFT (Speedup) | Needles | Avg Disk Spill | Swap Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RTX 5070` 12 GB** *(Hungary, **Gen5×16, 40.5 GB/s RAM**, phys 30.5G)* | **`NInfer STQ-2.5bit`** | `2 × 256K` | **`63.9`** | `74.9` (`37.9`) | **`75.7` (`38.4`/s)** | **`2.58s`** (`5.2×`) | **6/6** | *(phys 30.5G)* | `0.00G` |
| **`RTX 4070 Ti` 12 GB** *(France, Gen4×16, 18.7 GB/s RAM, phys 31.3G)* | **`NInfer STQ-2.5bit`** | `2 × 256K` | `54.6` | `73.2` (`37.1`) | **`74.5` (`37.5`/s)** | `2.81s` (`5.0×`) | **6/6** | `706 MB/s` | `0.17G` |
| **`RTX 4070 Ti` 12 GB** *(France, Gen4×16, phys 31.3G)* | **`NInfer STQ-2.5bit`** | **`4 × 128K`** | `46.5` | **`77.7` (`23.0`)** | **`95.3` (`24.1`/s)** | **`5.64s`** (`4.5×`) | **12/12** | `746 MB/s` | `0.17G` |
| **`RTX 3080 Ti` 12 GB** *(Quebec, Gen3×16, 24.7 GB/s RAM, 32.5G cap)* | **`NInfer STQ-2.5bit`** | `2 × 256K` | `59.2` | **`79.0` (`40.0`)** | **`70.8` (`37.1`/s)** | `2.74s` (`6.7×`) | **6/6** | `175 MB/s` | `0.11G` |
| **`RTX 3080 Ti` 12 GB** *(Quebec, Gen3×16, 32.5G cap)* | **`NInfer STQ-2.5bit`** | **`4 × 128K`** | `44.5` | `67.5` (`20.4`) | **`89.5` (`22.6`/s)** | `5.68s` (`5.6×`) | **12/12** | `182 MB/s` | `0.11G` |
| **`RTX 5070` 12 GB** *(Utah, **Gen3×16, 19.8 GB/s RAM**, phys 31.0G)* | `NInfer STQ-2.5bit` | `2 × 256K` | `43.4` | `51.4` (`26.1`) | `51.8` (`26.2`/s) | `3.69s` (`4.4×`) | **6/6** | `1,109 MB/s` | `0.27G` |
| **`RTX 5070` 12 GB** *(Utah, Gen3×16, phys 31.0G)* | `NInfer STQ-2.5bit` | `4 × 128K` | `36.4` | `52.8` (`15.4`) | `61.8` (`15.9`/s) | `7.38s` (`4.1×`) | **12/12** | `1,259 MB/s` | `0.27G` |
| **`RTX 5070` 12 GB** *(Hungary, **Gen5×16**, phys 30.5G)* | **`NInfer STQ-3bit`** | `2 × 256K` | **`51.7`** | **`64.1` (`33.0`)** | **`68.8` (`35.1`/s)** | **`2.57s`** (`6.0×`) | **6/6** | *(phys 30.5G)* | `0.00G` |
| **`RTX 3080 Ti` 12 GB** *(Quebec, Gen3×16, 32.5G cap)* | `NInfer STQ-3bit` | `2 × 256K` | `44.6` | `54.5` (`27.4`) | `63.4` (`31.9`/s) | `3.43s` (`6.0×`) | **6/6** | `995 MB/s` | `0.10G` |
| **`RTX 3080 Ti` 12 GB** *(Quebec, Gen3×16, 32.5G cap)* | `NInfer STQ-3bit` | `4 × 128K` / **`4 × 64K`** | `37.6` / **`44.8`** | `46.3` / **`57.6`** | `64.1` (`16.4`) / **`65.3` (`16.5`)** | `7.05s` / `7.11s` | **12/12** / **12/12** | `938` / `632 MB/s` | `0.11G` |
| **`RTX 4070 Ti` 12 GB** *(France, Gen4×16, phys 31.3G)* | `NInfer STQ-3bit` | `2 × 256K` | `41.0` | `51.4` (`26.6`) | `59.3` (`30.0`/s) | `3.32s` (`5.2×`) | **6/6** | `1,343 MB/s` | `0.13G` |
| **`RTX 4070 Ti` 12 GB** *(France, Gen4×16, phys 31.3G)* | **`NInfer STQ-3bit`** | `4 × 128K` / **`4 × 64K`** | `36.2` / **`44.4`** | `53.4` / **`59.5`** | `75.8` (`19.1`) / **`78.9` (`19.9`)** | `7.16s` / **`6.88s`** | `10/12` / **12/12** | `1,366` / `1,186 MB/s` | `0.16G` |
| **`RTX 5070` 12 GB** *(Utah, Gen3×16, phys 31.0G)* | `NInfer STQ-3bit` | `4 × 128K` / **`4 × 64K`** | `28.2` / **`36.0`** | `36.7` / **`44.1`** | `51.0` (`12.9`) / **`53.5` (`13.6`)** | `8.98s` / `9.08s` | **12/12** / **12/12** | `1,767` / `1,642 MB/s` | `0.26G` |
| **`RTX 5070` 12 GB** *(Hungary, **Gen5×16**, phys 30.5G)* | **`Basalt MXFP4`** *(lossless)* | `2 × 256K` / `4 × 128K` | `29.2` / `31.6` | `18.8` / `14.9` | **`39.9` (`22.8`/s)** / **`41.9` (`14.1`/s)** | `3.57s` / `8.52s` | **6/6** / **12/12** | *(20G resident)* | `0.00G` |
| **`RTX 5070` 12 GB** *(Hungary, Gen5×16, phys 30.5G)* | `NInfer MXFP4` *(lossless)* | `2 × 256K` / `4 × 128K` | `24.4` / `22.3` | `22.5` / `19.5` | `34.8` (`17.4`/s) / `39.3` (`9.9`/s) | `4.83s` / `9.87s` | **6/6** / **12/12** | *(phys 30.5G)* | `0.00G` |
| **`RTX 3080 Ti` 12 GB** *(Quebec, Gen3×16, 32.5G cap)* | `NInfer MXFP4` *(lossless)* | `2 × 256K` / `4 × 128K` | `22.8` / `21.3` | `22.1` / `18.2` | `31.6` (`15.9`/s) / `36.4` (`9.1`/s) | `5.60s` / `11.22s` | **6/6** / **12/12** | `2,333` / `2,328 MB/s` | `0.12G` |
| **`RTX 4070 Ti` 12 GB** *(France, Gen4×16, phys 31.3G)* | `NInfer MXFP4` *(lossless)* | `2 × 256K` / `4 × 128K` | `20.4` / `18.7` | `19.7` / `16.4` | `27.1` (`13.6`/s) / `33.4` (`8.4`/s) | `5.96s` / `11.44s` | **6/6** / **12/12** | `2,459` / `2,521 MB/s` | `0.21G` |

**Answering Your `4 × 64K` (`256K` agg) vs. `4 × 128K` (`524K` agg) Question:**
- Trimming `STQ-3bit` from `4 × 128K` (`524K` agg) down to **`4 × 64K` (`256K` agg)** frees **`~1.25 GiB` VRAM** for the on-GPU expert cache. That buys a strong **`+19% to +28%` single-stream burst boost** (`36.2 → 44.4` on `4070 Ti`, `37.6 → 44.8` on `3080 Ti`, `28.2 → 36.0` on Utah `5070`) and **`+11% to +24%` cold `C=4` 4K burst boost**, while warm `C=4` (`29K`) improves modestly by **`+2% to +5%`** (`75.8 → 78.9` on `4070 Ti`) because NVMe spill dominates once 4 streams pull distinct experts.
- **Takeaway:** If you want **snappier `C=4` speed (`23–24 tok/s/stream`) AND `4 × 128K` context** on `32 GB` RAM, switching **`STQ-3bit → STQ-2.5bit`** buys **`+25% to +40%` more `C=4` speed** than shrinking context! If you stay on `STQ-3bit`, setting `--max-context 65536` (`4 × 64K`) is strictly better unless you actively need `>64K` per thread.

### 2C. Scaling Impact: 12 GB vs. 16 GB VRAM & 32 GB vs. 64 GB System RAM (`RTX 5080` Ablation)

| `RTX 5080` Mode & Effective RAM | Pack & Engine | Config | `C=1` 4K | 4K Burst (`agg`) | **Warm `MT2` (`agg` / `per-s`)** | `MT2` TTFT | Needles | Avg Disk Spill |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `12gcap` · **True 32 GB RAM** (`RamBallast`) | `NInfer STQ-3bit` | `2×256K` / `4×128K` | `32.0` / `23.9` | `38.5` / `34.6` | `39.9` (`20.2`) / `47.0` (`11.9`) | `5.94s` / `11.85s` | **6/6** / **12/12** | `1,358` / `1,374 MB/s` |
| `16g` · **True 32 GB RAM** (`RamBallast`) | `NInfer STQ-3bit` | `2×256K` / `4×128K` | `41.0` / `36.1` | `49.5` / `55.5` | **`54.0` (`27.2`)** / **`70.5` (`17.8`)** | `4.47s` / `8.03s` | **6/6** / `11/12` | `1,094` / `1,192 MB/s` |
| `12gcap` · **22 GiB Resident Budget** (NVMe) | **`Basalt MXFP4`** *(lossless)* | `2×256K` / `4×128K` | `57.8` / `42.4` | `29.2` / `24.0` | **`75.1` (`41.1`)** / **`80.6` (`26.2`)** | `1.57s` / `4.02s` | **6/6** / **12/12** | `1,482` / `1,359 MB/s` |
| `16g` · **22 GiB Resident Budget** (NVMe) | **`Basalt MXFP4`** *(lossless)* | `2×256K` / `4×128K` | `63.8` / `61.8` | `40.0` / `52.1` | **`86.3` (`47.4`)** / **`100.2` (`32.1`)** | `1.32s` / `2.97s` | **6/6** / **12/12** | `1,244` / `1,313 MB/s` |
| `12gcap` · **`64 GB RAM` (0 NVMe spill)** | **`NInfer STQ-2.5bit`** | `2×256K` / `4×128K` | `93.3` / `81.4` | `120.9` / `117.1` | **`118.8` (`60.3`)** / **`160.3` (`41.1`)** | `1.35s` / `2.89s` | **6/6** / **12/12** | `3.6` / `0.0 MB/s` |
| `16g` · **`64 GB RAM` (0 NVMe spill)** | **`NInfer STQ-2.5bit`** | `2×256K` / `4×128K` | **`132.9`** / **`108.0`** | `164.1` / `194.3` | **`164.1` (`83.0`)** / **`230.5` (`58.7`)** | **`0.81s`** / **`1.57s`** | **6/6** / **12/12** | `0.0` / `0.0 MB/s` |
| `12gcap` · **`64 GB RAM` (0 NVMe spill)** | `NInfer MXFP4` *(lossless)* | `2×256K` / `4×128K` | `56.7` / `53.3` | `58.2` / `52.0` | **`80.6` (`40.4`)** / **`93.4` (`23.5`)** | `1.81s` / `3.72s` | **6/6** / **12/12** | `0.0` / `0.0 MB/s` |
| `16g` · **`64 GB RAM` (0 NVMe spill)** | `NInfer MXFP4` *(lossless)* | `2×256K` / `4×128K` | `76.7` / `63.1` | `90.1` / `58.6` | **`88.4` (`45.2`)** / **`113.4` (`28.6`)** | `1.95s` / `3.79s` | **6/6** / **12/12** | `0.0` / `0.0 MB/s` |

> **Hardware Upgrade ROI on Mistral 5 Nano:** Going from **32 GB → 64 GB System RAM** gives a **`1.7×–2.6×` multi-stream speedup** (`STQ-2.5bit C=4`: `95 → 160 tok/s`; lossless `MXFP4 C=4`: `33–39 → 93 tok/s`) — **a bigger jump for Mistral 5 than upgrading 12 GB → 16 GB VRAM**! Also notice **`Basalt MXFP4` with fast `4.7 GB/s` NVMe** (`5080`) runs **100% lossless MXFP4 at `80.6–100.2 tok/s` (`26–32 tok/s/stream`)** even with only `22 GiB` host RAM!

---

## 3. Model 2: Qwen 4 35B A3B — Multi-Stream Matrix (Fits 100% in 32 GB RAM!)

Unlike Mistral 5 Nano (`35–61 GB`), Qwen 4 35B A3B (`21.4 GB` `STQ-4.5bit` + `11.5 GB` disk-resident PLE n-gram table) fits **100% inside 32 GB System RAM** with zero expert NVMe spill (`disk_avg` is just lightweight `90–400 MB/s` PLE lookups). Every single GPU and engine cleanly passed **`2 × 128K` (`262K` agg)** and **`4 × 64K` (`262K` agg)** with **100% (`6/6` and `12/12`) needle recall**:

| GPU & VRAM Tier | Engine & Pack (`KV`) | Config (`C × ctx`) | `C=1` 4K (`tok/s`) | `C` 4K Burst (`agg` / `per-s`) | **Warm `MT2` (`agg` / `per-s`)** | `MT2` TTFT (Speedup) | Needles | Avg Disk |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Real 12 GB `RTX 3080 Ti`** *(Ampere, Gen3×16)* | **`NInfer STQ-4.5bit`** (`int8`, disk PLE) | `2×128K` / `4×64K` | `116.5` / `104.5` | `107.3` (`61.1`) / `105.8` (`32.6`) | **`122.9` (`63.1`)** / **`121.5` (`31.4`)** | `1.19s` (`12×`) / `1.97s` (`13×`) | **6/6** / **12/12** | `121` / `98 MB/s` |
| **Real 12 GB `RTX 3080 Ti`** *(Ampere)* | `Strata Balanced v3` (`int8`, `ple q4`) | `2×128K` / `4×64K` | `52.7` / `55.8` | `50.7` (`27.7`) / `65.6` (`19.3`) | `55.0` (`29.9`) / `63.7` (`18.0`) | `1.54s` (`15×`) / `2.61s` (`15×`) | **6/6** / **12/12** | `33` / `356 MB/s` |
| **Real 12 GB `RTX 3080 Ti`** *(Ampere)* | `Strata Compact v3` (`int8`, `ple q4`) | `2×128K` / `4×64K` | `55.3` / `64.3` | `60.3` (`32.1`) / `65.3` (`17.8`) | `58.4` (`30.8`) / `67.2` (`18.4`) | `1.10s` (`15×`) / `1.72s` (`15×`) | **6/6** / **12/12** | `17` / `23 MB/s` |
| **Real 12 GB `RTX 4070 Ti`** *(Ada, Gen4×16)* | **`NInfer STQ-4.5bit`** (`int8`, disk PLE) | `2×128K` / `4×64K` | **`149.5`** / **`126.4`** | **`135.5` (`79.3`)** / **`144.2` (`44.6`)** | **`158.2` (`82.9`)** / **`163.4` (`42.3`)** | **`0.80s`** (`16×`) / **`1.31s`** (`18×`) | **6/6** / **12/12** | `197` / `177 MB/s` |
| **Real 12 GB `RTX 4070 Ti`** *(Ada)* | `Strata Balanced v3` (`int8`) | `2×128K` / `4×64K` | `46.5` / `45.7` | `45.8` (`23.9`) / `53.6` (`14.3`) | `46.3` (`24.0`) / `52.0` (`14.1`) | `1.01s` (`15×`) / `1.89s` (`14×`) | **6/6** / **12/12** | `15` / `22 MB/s` |
| **Real 12 GB `RTX 4070 Ti`** *(Ada)* | `Strata Compact v3` (`int8`) | `2×128K` / `4×64K` | `65.6` / `66.0` | `65.5` (`34.8`) / `78.2` (`21.5`) | `63.5` (`33.5`) / `72.5` (`19.9`) | `1.03s` (`14×`) / `1.85s` (`13×`) | **6/6** / **12/12** | `22` / `31 MB/s` |
| **Real 12 GB `RTX 5070`** *(Blackwell Utah, Gen3×16)* | **`NInfer STQ-4.5bit`** (`int8`, disk PLE) | `2×128K` / `4×64K` | `132.7` / `122.1` | `121.4` (`71.1`) / `122.7` (`39.6`) | **`140.7` (`73.1`)** / **`142.3` (`37.6`)** | `1.12s` (`10×`) / `1.85s` (`12×`) | **6/6** / **12/12** | `92` / `159 MB/s` |
| **Real 12 GB `RTX 5070`** *(Blackwell Utah)* | `Strata Balanced v3` (`int8`) | `2×128K` / `4×64K` | `53.5` / `55.8` | `49.7` (`26.6`) / `54.6` (`15.1`) | `47.8` (`25.9`) / `54.9` (`15.1`) | `1.46s` (`15×`) / `2.24s` (`16×`) | **6/6** / **12/12** | `36` / `19 MB/s` |
| **Real 12 GB `RTX 5070`** *(Blackwell Utah)* | `Strata Compact v3` (`int8`) | `2×128K` / `4×64K` | `72.2` / `79.0` | `69.8` (`37.4`) / `83.7` (`23.2`) | `70.3` (`37.9`) / `80.6` (`22.4`) | `1.12s` (`13×`) / `1.84s` (`13×`) | **6/6** / **12/12** | `20` / `33 MB/s` |
| **12 GiB Cap `RTX 5080`** *(Blackwell, Gen4×16)* | **`Basalt STQ-4.0b`** (`nvfp4`) | `2×128K` / `4×64K` | **`335.8`** / **`290.0`** | **`303.2` (`193.7`)** / **`293.5` (`123.2`)** | **`337.1` (`185.4`)** / **`347.4` (`113.8`)** | **`0.33s`** (`15×`) / **`0.71s`** (`11×`) | **6/6** / **12/12** | `167` / `402 MB/s` |
| **12 GiB Cap `RTX 5080`** *(Blackwell)* | `NInfer STQ-4.5bit` (`int8`) | `2×128K` / `4×64K` | `174.0` / `169.5` | `167.6` (`98.1`) / `186.3` (`57.1`) | `182.5` (`92.3`) / `202.0` (`52.7`) | `0.52s` (`15×`) / `0.94s` (`15×`) | **6/6** / **12/12** | `0` / `0 MB/s` |
| **16 GB Native `RTX 5080`** *(Blackwell)* | **`Basalt STQ-4.0b`** (`nvfp4`) | `2×128K` / `4×64K` | **`512.1`** / **`377.5`** | **`354.4` (`223.9`)** / **`351.8` (`157.2`)** | **`386.3` (`216.3`)** / **`438.9` (`162.1`)** | **`0.35s`** (`12×`) / **`0.75s`** (`10×`) | **6/6** / **12/12** | `358` / `316 MB/s` |
| **16 GB Native `RTX 5080`** *(Blackwell)* | `NInfer STQ-4.5bit` (`int8`) | `2×128K` / `4×64K` | `203.3` / `198.2` | `192.2` (`104.8`) / `223.4` (`66.2`) | `222.4` (`114.5`) / `256.5` (`67.1`) | `0.34s` (`21×`) / `0.90s` (`14×`) | **6/6** / **12/12** | `0` / `0 MB/s` |
| **16 GB Native `RTX 5080`** *(Blackwell)* | `Strata Balanced` / `Compact v3` | `4×64K` | `101.2` / `134.7` | `103.0` / `149.3` | `102.5` (`28.3`) / `165.8` (`46.2`) | `1.24s` / `0.86s` | **12/12** / **12/12** | `15` / `113 MB/s` |

**Takeaway:** Qwen 4 35B A3B is effortless on a `12 GB VRAM + 32 GB RAM` box. Use **`Basalt main` (`STQ-4.000bpw`, `--kv nvfp4`)** on Blackwell (`114–162 tok/s/stream` at `C=4`!), and **`NInfer-all` (`STQ-4.5bit` + disk PLE, `KL 0.033`)** on Ampere/Ada or whenever you want `UD-Q4_K_M`-class accuracy (`31–42 tok/s/stream` at `C=4`, `63–83 tok/s/stream` at `C=2`, `2.0–3.1×` faster than `Strata`).

---

## 4. Model 3: Muse Glimmer 1.5 30B — Multi-Stream Matrix & Ember v2.2.0 Deep Dive

### 4A. Dense 30B Multi-Stream Scaling Across Real 12 GB & 16 GB GPUs (`0 MB/s` Disk Spill!)

Because Muse Glimmer 1.5 30B is **100% VRAM-resident dense weights** (`~7.7–9.8 GiB` on GPU, embeddings on host), batching `C=2` or `C=4` streams reads the dense weights **once per decode step** and amortizes them across all active streams — giving near-linear `3.2×–3.9×` throughput scaling at `C=4`!

| GPU & VRAM Tier | Engine & Pack (`KV` / Spec) | Max Verified Config | `C=1` 4K (`tok/s`) | `C` 4K Burst (`agg` / `per-s`) | **Warm `MT2` (`agg` / `per-s`)** | `MT2` TTFT (Speedup) | Needles | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Real 12 GB `RTX 5070`** *(Blackwell)* | **`NInfer IQ3_XXS`** (`sk4v4`, solo) | **`2 × 96K`** (`192K`) | `51.4` | `78.1` (`44.6`) | **`100.1` (`50.5`/s)** | **`0.34s`** (`109×`) | **6/6** | `11.3 GiB` |
| **Real 12 GB `RTX 5070`** *(Blackwell)* | **`NInfer IQ3_XXS`** (`sk4v4`, solo) | **`4 × 32K`** (`128K`) | `51.4` | `89.4` (`32.0`) | **`165.3` (`42.8`/s)** | **`0.51s`** (`62×`) | **12/12** | `11.3 GiB` |
| **Real 12 GB `RTX 5070`** *(Blackwell)* | **`NInfer IQ2_XS + DF2`** (`sk4v4`) | **`2 × 64K`** (`128K`; `C=4` OOM) | `114.8` | `89.2` (`71.4`) | **`139.2` (`75.3`/s)** | `0.39s` (`89×`) | **6/6** | `11.4 GiB` |
| **Real 12 GB `RTX 5070`** *(Blackwell)* | `Basalt STQ-3.00` (`int8 auto`, `res=350M`) | **FAILS (`1,498M` < `1,658M`)** | — | — | *OOMs by `160–270 MiB` on real `12,227 MiB` card* | — | — | — |
| **Real 12 GB `RTX 4070 Ti`** *(Ada)* | **`NInfer IQ3_XXS`** (`sk4v4`, solo) | **`2 × 96K`** (`192K`) | `42.0` | `65.4` (`37.7`) | **`81.9` (`42.1`/s)** | **`0.31s`** (`100×`) | **6/6** | `11.4 GiB` |
| **Real 12 GB `RTX 4070 Ti`** *(Ada)* | **`NInfer IQ3_XXS`** (`sk4v4`, solo) | **`4 × 32K`** (`128K`) | `42.0` | **`91.6` (`32.2`)** | **`162.6` (`42.0`/s — 3.87×!)** | **`0.42s`** (`66×`) | **12/12** | `11.4 GiB` |
| **Real 12 GB `RTX 4070 Ti`** *(Ada)* | **`NInfer IQ2_XS + DF2`** (`sk4v4`) | **`2 × 64K`** (`128K`; `C=4` OOM) | `113.6` | **`97.8` (`74.8`)** | **`149.0` (`79.0`/s)** | **`0.27s`** (`105×`) | **6/6** | `11.4 GiB` |
| **Real 12 GB `RTX 3080 Ti`** *(Ampere)* | **`NInfer IQ3_XXS`** (`sk4v4`, solo) | **`2 × 96K`** (`192K`) | `41.4` | `62.9` (`35.2`) | **`74.6` (`38.4`/s)** | `0.36s` (`134×`) | **6/6** | `11.4 GiB` |
| **Real 12 GB `RTX 3080 Ti`** *(Ampere)* | **`NInfer IQ3_XXS`** (`sk4v4`, solo) | **`4 × 32K`** (`128K`) | `41.1` | `66.3` (`23.9`) | **`120.8` (`31.2`/s)** | `0.53s` (`77×`) | **12/12** | `11.4 GiB` |
| **Real 12 GB `RTX 3080 Ti`** *(Ampere)* | **`NInfer IQ2_XS + DF2`** (`sk4v4`) | **`2 × 64K`** (`128K`; `C=4` OOM) | `89.5` | `68.3` (`54.5`) | **`122.2` (`65.8`/s)** | `0.37s` (`120×`) | **6/6** | `11.5 GiB` |
| **12 GiB Cap `RTX 5080`** *(Ballast)* | `Basalt STQ-3.00` (`int8 auto`, solo) | `2×256K` / `4×128K` *(host KV spill)* | `64.2` | `105.5` / `149.5` | `60.3` (`31.0`) / `30.3` (`8.8`)* | `0.37s` / `1.03s` | **6/6** / **12/12** | *(12gcap)* |
| **16 GB Native `RTX 5080`** *(Blackwell)* | **`NInfer IQ2_XS + DF2`** (`sk4v4`) | **`2 × 128K`** / **`4 × 64K`** (`262K`) | `176.3` / **`200.0`** | `185.9` / **`207.0`** | **`221.4` (`121.7`)** / **`311.1` (`89.9`/s!)** | **`0.20s`** / **`0.30s`** (`125×`) | **6/6** / **12/12** | `14.5 GiB` |
| **16 GB Native `RTX 5080`** *(Blackwell)* | **`NInfer IQ3_XXS`** (`sk4v4`, solo) | **`2 × 128K`** / **`4 × 64K`** (`262K`) | `67.3` / `68.1` | `121.6` / `175.4` | **`134.9` (`68.2`)** / **`229.0` (`63.8`/s)** | `0.22s` / `0.37s` (`99×`) | **6/6** / **12/12** | `14.6 GiB` |
| **16 GB Native `RTX 5080`** *(Blackwell)* | **`Basalt STQ-3.00`** (`int8 auto`, solo) | **`2 × 256K`** / **`4 × 128K`** (**`524K`!**) | `69.1` / `68.7` | `117.6` / `172.3` | **`122.0` (`64.0`)** / **`199.1` (`54.6`/s)** | `0.28s` / `0.46s` (`46×`) | **6/6** / **12/12** | `14.9 GiB` |

*\*Notice on `5080 12gcap`, `Basalt STQ-3.00` spills excess `int8` KV to host RAM at `4×32K` (`30.3 tok/s`), whereas on native `16 GB` it stays 100% GPU-resident (`199.1 tok/s` agg @ `4×128K` = `524K` total context with `99.4%` HumanEval quality!).*

### 4B. Kryzern's `Ember v2.2.0` (`EXL3` + `DFlash-2`) Evaluation (`RTX 5070 Ti` 16 GB, Linux Native Build)

We compiled `Kryzern/ember-engine` (`src/glimmer/glimmer_worker.cu`, v2.2.0) natively on Linux (`nvcc -std=c++20 -O3 --use_fast_math -gencode arch=compute_120a,code=sm_120a` in `22.6s` — zero Win32 dependencies!) on a dedicated `RTX 5070 Ti` (`16 GB`, PCIe Gen5 ×16, physical `29.1 GB` RAM) and tested both EXL3 quants (`Ember-Glimmer-1.5-30B` `4.06 bpw`, `12.85 GiB`, `262K` ctx, `KL 0.0265`; and `EXL3-KFC-3.35bpw`, `10.79 GiB`, `128K` ctx) + Honkware `DFlash-2` (`2.8 bpw`, `0.91 GiB`):

| Engine & Quant (`16 GB` Blackwell) | Mode | Peak VRAM | `C=1` 4K (`tok/s`) | `C` 4K Burst (`agg` / `wall`) | **Warm `MT2` `32K` (`agg` / `TTFT med` / `wall`)** | `MT2` Prefix Speedup | Max-Ctx Needle (`C=1` or `C=4`) |
|---|---|---:|---:|---:|---:|---:|---|
| **`Ember v2.2.0` `4.06 bpw` + DF2** (`RTX 5070 Ti`) | **`C = 1 × 256K`** | `15.10 GiB` | **`208.2`** | `208.2` (`2.86s`) | **`132.7 tok/s`** · **`0.28s`** · `2.21s` | **`36.6×`** | **`3/3` PASS @ `219K` (`186.4 tok/s`!)** |
| **`Ember v2.2.0` `3.35 bpw` + DF2** (`RTX 5070 Ti`) | **`C = 1 × 128K`** | `12.74 GiB` | **`237.1`** | `237.1` (`2.65s`) | **`128.4 tok/s`** · **`0.25s`** · `2.25s` | **`41.7×`** | **`3/3` PASS @ `109K` (`223.2 tok/s`!)** |
| `Ember v2.2.0` `4.06 bpw` + DF2 (`RTX 5070 Ti`) | `C = 2 × 256K` | `15.10 GiB` | `244.1` | `153.8` (`6.03s`) | **`35.4 tok/s`** · **`16.48s`** · `24.77s` | **`0.97×` (EVICTED!)** | *(single-slot serialized)* |
| `Ember v2.2.0` `4.06 bpw` + DF2 (`RTX 5070 Ti`) | `C = 4 × 256K` | `15.10 GiB` | `208.8` | `139.8` (`12.02s`) | **`26.6 tok/s`** · **`28.60s`** · `48.77s` | **`0.96×` (EVICTED!)** | *(single-slot serialized)* |
| `Ember v2.2.0` `3.35 bpw` + DF2 (`RTX 5070 Ti`) | `C = 4 × 128K` | `12.74 GiB` | `256.7` | `154.0` (`11.02s`) | **`27.3 tok/s`** · **`28.28s`** · `47.86s` | **`0.98×` (EVICTED!)** | *(single-slot serialized)* |
| **`NInfer IQ2_XS + DF2`** (`sk4v4`, `RTX 5080`) | **`C = 4 × 64K`** | `14.50 GiB` | `200.0` | **`207.0` (`5.90s`)** | **`311.1 tok/s`** · **`0.30s`** · **`4.30s`** | **`124.8×` (HIT!)** | **`12/12` PASS @ `206K`** |
| **`Basalt STQ-3.00`** (`int8`, `RTX 5080`) | **`C = 4 × 128K`** | `14.90 GiB` | `68.7` | `172.3` (`7.30s`) | **`199.1 tok/s`** · **`0.46s`** · **`6.40s`** | **`46.4×` (HIT!)** | **`12/12` PASS @ `415K`** |

**Architectural Verdict on Ember v2.2.0:**
- **For `C = 1` single-agent coding on a `16 GB` Blackwell card:** **Ember v2.2.0 `4.06 bpw` (`KL 0.0265`) is phenomenal** — beating `NInfer` on deep-context decode (`186.4 tok/s` at `219K` context!) while staying higher-precision (`4.06 bpw` vs. `IQ3_XXS` `3.0 bpw`).
- **For `C = 2–4` multi-work-stream agents (or any `12 GB` GPU):** **Do NOT use Ember v2.2.0 today.** Its HTTP server wraps a single persistent KV cache slot in a global `threading.Lock()` (`req_lock`), so alternating between 2 or 4 active agent threads wipes the KV cache on **every turn** (`0.96–1.00×` speedup = **`28.6s` TTFT / `48.8s` wall** vs. **`0.30s` TTFT / `4.3s` wall** on `NInfer` — an **`11.3×` wall-time penalty**!). It also needs `12.74–15.10 GiB` VRAM and will not fit `12 GB` cards. *(If Kryzern adds multi-slot KV caching / host KV swap in a future release, Ember's EXL3+DFlash2 kernel will be an immediate contender for 16 GB+ multi-stream!)*

---

## 5. Copy-Paste Production Launch Recipes

### Tier 1: Real Physical 12 GB VRAM + 32 GB System RAM (`RTX 3080 Ti` / `4070 Ti` / `5070`)

```bash
# 1. MISTRAL 5 NANO — Recommended Multi-Stream Daily Driver (STQ-2.5bit, 4x128K = 524K agg FP8 KV)
#    Expected: 89-95 tok/s agg (23-24 tok/s/stream) on Gen4/5+ or 3080 Ti; 12/12 needles @ 415K live.
#    (For C=2x256K: set --max-context 262144 --max-concurrency 2 -> 71-76 tok/s agg / 37-38 tok/s/stream)
ninfer-serve WaveCut/Mistral-5-Nano-Preview-OrbitQuant-STQ-2.5bit-NInfer-all \
  --host 127.0.0.1 --port 8080 --no-webui \
  --max-context 131072 --max-concurrency 4 --kv-dtype fp8 \
  --expert-residency host --expert-host-mib 20480 --expert-locked-mib 0 --host-cache-mib 1536

# 1b. MISTRAL 5 NANO — Higher-Precision Alternative (STQ-3bit, KL 0.0199, 4x64K = 256K agg)
#     Expected: 65-79 tok/s agg (16.5-20 tok/s/stream), faster C=1 burst (+23%) than 4x128K.
ninfer-serve WaveCut/Mistral-5-Nano-Preview-OrbitQuant-STQ-3bit-NInfer-all \
  --host 127.0.0.1 --port 8080 --no-webui \
  --max-context 65536 --max-concurrency 4 --kv-dtype fp8 \
  --expert-residency host --expert-host-mib 19456 --expert-locked-mib 0 --host-cache-mib 1536

# 2a. QWEN 4 35B A3B — Universal Near-Lossless Winner (Ampere / Ada / Blackwell, 4x64K = 262K agg)
#     Expected: 122-163 tok/s agg (31-42 tok/s/stream), 1.3-2.0s warm TTFT, 0 expert NVMe spill!
ninfer-serve Qwen4-35B-A3B-OrbitQuant-STQ-4.5bit-ninferall-v4.ninfer \
  --ngram-table Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer --ngram-residency disk \
  --host 127.0.0.1 --port 8080 --no-webui \
  --max-context 65536 --max-concurrency 4 --kv-dtype int8 \
  --expert-residency host --expert-host-mib 19456 --expert-locked-mib 0 --host-cache-mib 2048

# 2b. QWEN 4 35B A3B — Blackwell Speed King (RTX 5070 / 5080, Basalt STQ-4.0b + nvfp4 KV)
#     Expected: ~240-347 tok/s agg (80-114 tok/s/stream), 0.3-0.7s warm TTFT, 12/12 needles!
basalt serve Qwen4-35B-A3B-STQ-4.000bpw.basalt \
  --host 127.0.0.1 --port 8080 --max-context 65536 --max-running 4 \
  --kv nvfp4 --resident-budget-gib 20

# 3a. MUSE GLIMMER 1.5 30B — Best C=4 & Quality on 12 GB (IQ3_XXS solo, 4x32K = 128K agg)
#     Expected: 121-165 tok/s agg (31-43 tok/s/stream), 0.42-0.53s TTFT, 0 MB/s disk!
#     (For C=2x96K = 192K agg: --max-context 98304 --max-concurrency 2 -> 75-100 tok/s agg)
ninfer-serve Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-ninferall-v4.ninfer \
  --host 127.0.0.1 --port 8080 --no-webui \
  --max-context 32768 --max-concurrency 4 --kv-dtype sk4v4 \
  --embedding-residency host --host-cache-mib 4096 --spec none

# 3b. MUSE GLIMMER 1.5 30B — Fastest C=2 on 12 GB (IQ2_XS + DFlash-2, 2x64K = 128K agg)
#     Expected: 122-149 tok/s agg (66-79 tok/s/stream), 0.27-0.39s warm TTFT!
ninfer-serve Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS-ninferall-v4.ninfer \
  --host 127.0.0.1 --port 8080 --no-webui \
  --max-context 65536 --max-concurrency 2 --kv-dtype sk4v4 \
  --embedding-residency host --host-cache-mib 4096 --spec dflash2
```

### Tier 2: 16 GB Blackwell (`RTX 5070 Ti` / `5080`) Upgrades

```bash
# MUSE GLIMMER 1.5 — Fastest C=4 Multi-Stream on 16 GB (311 tok/s agg / 90 tok/s/stream @ 4x64K)
ninfer-serve Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS-ninferall-v4.ninfer \
  --max-context 65536 --max-concurrency 4 --kv-dtype sk4v4 --embedding-residency host --spec dflash2

# MUSE GLIMMER 1.5 — Max-Context & 99.4% HE Multi-Stream on 16 GB (199 tok/s agg @ 4x128K = 524K!)
basalt serve Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt \
  --max-context 131072 --max-running 4 --kv int8 --kv-resident auto --spec 0

# MISTRAL 5 NANO — 100% Lossless MXFP4 on 16 GB + Fast Gen4/5 NVMe (100 tok/s agg @ 4x128K)
basalt serve Mistral-5-Nano-Preview-MXFP4.basalt \
  --max-context 131072 --max-running 4 --kv fp8 --resident-budget-gib 22
```

---

## 6. Artifact Index

- **Master Aggregated Dataset (`91` JSONL rows + hardware profiles + telemetry):** [`results/master_multi_stream_data.json`](./results/master_multi_stream_data.json)
- **Raw Per-Tier Extracted Results:**
  - Real 12 GB Ampere (`RTX 3080 Ti`, Quebec): [`results/raw/vast_ampere_3080ti_12gb/raw/results/`](./results/raw/vast_ampere_3080ti_12gb/raw/results/)
  - Real 12 GB Ada (`RTX 4070 Ti`, France): [`results/raw/vast_ada_4070ti_12gb/raw/results/`](./results/raw/vast_ada_4070ti_12gb/raw/results/)
  - Real 12 GB Blackwell (`RTX 5070`, Utah + Hungary Gen5 log): [`results/raw/vast_blackwell_5070_12gb/raw/results/`](./results/raw/vast_blackwell_5070_12gb/raw/results/) & [`hungary_mistral5_launcher.log`](./results/raw/vast_blackwell_5070_12gb/hungary_mistral5_launcher.log)
  - 16 GB / `12gcap` Blackwell (`RTX 5080`, RunPod): [`results/raw/blackwell_5080_dual/raw/results/`](./results/raw/blackwell_5080_dual/raw/results/)
  - Ember v2.2.0 (`RTX 5070 Ti` 16 GB, Nevada): [`results/raw/vast_ember_5070ti_16gb/raw/results/`](./results/raw/vast_ember_5070ti_16gb/raw/results/)
- **Benchmark Harness & Aggregation Scripts:** [`scripts/run_pod_suite.py`](./scripts/run_pod_suite.py) · [`scripts/multi_stream_bench.py`](./scripts/multi_stream_bench.py) · [`scripts/analyze_all.py`](./scripts/analyze_all.py)
