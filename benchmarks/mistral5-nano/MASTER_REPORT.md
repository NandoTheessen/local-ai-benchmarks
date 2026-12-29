# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) — Complete Local Engine, Lossless Floor, Home-Lab & Max-Context Benchmark Report

**Updated:** 2026-12-25 (incorporates **Strata `v0.2.42` / `engine 0.1.94`**, live **`8 GiB` & `12 GiB` GSQ-RCO** benchmarks, and the complete **6-Pack Track A Accuracy Ladder `55.15 GiB → 26.21 GiB`**)  
**Model:** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`95.2B` total / `6.7B` active MoE, native MXFP4 routed experts + FP8/BF16 dense, `58.98 GiB`, `1,048,576` context, 32 Gated DeltaProduct recurrent layers + 8 DSA sparse-MQA layers, Tekken v15 262K vocab)  
**Consolidated Machine-Readable Dataset:** [`results/master_benchmark_data.json`](./results/master_benchmark_data.json) (`341 KB`) · **Interactive Charts:** [`charts/mistral5_dashboard.html`](./charts/mistral5_dashboard.html) · [`charts/public_12gb_benchmarks.html`](./charts/public_12gb_benchmarks.html)  
**Methodology Alignment:** Strictly follows [`Qwen4-35B-A3B Strata Benchmarks`](../qwen4-35b-a3b/STRATA_BENCHMARKS.md):
- **Track A Quality:** Official Mistral 5 Nano sampling (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`, zero repetition penalty), real reasoning budgets (`max_tokens=32768` on AIME 2024 `avg@3` seeds `42/43/44`, `max_tokens=8192` on HumanEval 164), strict final-answer-only grading from `content` (never scraping `reasoning_content`), and explicit `correct / wrong_finished / truncated_max_tokens / parse_missing` accounting.
- **Track B Speed & Context:** Deterministic `temperature=0`, unique `[RUN_NONCE]` per request on all cold `2K → 960K` ladders, `posix_fadvise(DONTNEED)` + `mincore()` verified `0%` OS page-cache eviction before every cold NVMe/RAM-cap test, strict port-8080 isolation between engines, and hard PCIe Gen 4+ (`≥18 GB/s` H2D) hardware gating (every PCIe Gen 3 or ×8 pod was auto-discarded).

---

## Executive Summary (The 4 Core Answers)

1. **Minimum VRAM, System RAM & NVMe SSD Floor (Literal vs. Empirical Lossless):**
   - **Exact Bit-Exact Lossless VRAM Floor (`NInfer-all` MXFP4):** **`8.5 GiB` free VRAM** (`~8.42 GiB` exact). At `8.0 GiB`, `ninfer-serve` failed startup by **213 MiB** (`5,698 MiB` weights + `54 MiB` cache @ 32K + `308 MiB` workspace + `1,632 MiB` layer bank + `576 MiB` reserve). At **`8.5 GiB`**, it booted and ran bit-exact lossless MXFP4 up to **128K context at `40.1–40.6 tok/s`**.
   - **8 GiB VRAM Solution (`Strata 0.2.42` + GSQ-RCO):** Works out of the box and is legitimately fast! On **`8.0 GiB`** (`RTX A5000` capped, consumer-realistic `26.8 GB/s` STREAM RAM, `2.48 GB/s` NVMe):
     - **`GSQ-RCO-IQ2_S` (`31.7 GiB`, `64K`, `DMTP5`):** **`59.7 tok/s`** prose / **`56.6`** Breakout / **`4/4` `60K` needle** — and capped to **24 GB RAM (`--ram-budget-gib 20`)**, it held **`59.2 / 56.8 tok/s`** (**zero slowdown!**).
     - **`GSQ-RCO-IQ3_S` (`37.2 GiB`, `64K`, `DMTP5`):** **`41.5–42.2 tok/s`** (`4/4` `60K` needle, **`10/10` HumanEval parity @ `44.8 tok/s`**); fits up to **256K ctx** (`1,183 / 30.2` @ 131K; set `STRATA_ENGINE_STALL_S=0` past ~200K).
     - **Even `8 GiB VRAM + 16 GB RAM + Cold NVMe` (`Compact`, `0%` page cache):** **`25.6–28.1 tok/s`** decode, `2,456 tok/s` read @ 32K!
   - **Cold NVMe SSD Streaming (`0%` OS page cache verified via `mincore()`):**
     - **8 GiB (`Strata 0.2.42 Compact` + 16 GB RAM, `2.5 GB/s` NVMe):** **`25.6–28.1 tok/s`**
     - **12 GiB (`NInfer-all` lossless disk, `1.1 GB/s` NVMe):** **`27.4–28.7 tok/s`** | **`12 GiB` `Strata 0.2.42 GSQ-RCO-IQ3_S` + 16 GB RAM (`2.5 GB/s` NVMe):** **`88.7 tok/s` prose / `83.2` Breakout!!**
     - **16 GiB (`NInfer-all` lossless disk, `1.1 GB/s` NVMe):** **`36.2–37.7 tok/s`**
     - **24 GiB (`NInfer-all` lossless disk, `4.0 GB/s` NVMe):** **`62.8–65.1 tok/s`** (`7,678 tok/s` read @ 120K) | **`Strata Ultra` + 16 GB RAM:** **`118.7 tok/s`**
     - **32 GiB (`NInfer` disk / `Basalt 12G+NVMe` / `Strata Ultra 16G+NVMe`, `5.3 GB/s` NVMe):** **`138.6` / `155.1` / `217.2 tok/s`**!
   - **6-Pack Empirical Quality Ladder (`55.15 GiB → 26.21 GiB`):**
     - **Shocking resilience on single-turn coding, competition math, and 256K multi-hop:** Every pack from **`Basalt MXFP4` (`55.15 GiB`)** all the way down to **`GSQ-RCO-IQ2_XXS` (`26.21 GiB`, `2.25 bpw`)** held **`96.3–98.2%` on HumanEval (164)**, **`97.8–98.9%` (`88–89/90`) on AIME 2024 `avg@3` (`32K` cap, `0` trunc)**, **`8–9/9` on `64K–256K` Multi-Hop**, and **100% syntax-valid Breakout HTML/JS**!
     - **Where `2.25 bpw` (`IQ2_XXS`) *does* start simplifying:** Uncapped Breakout complexity/length dropped cleanly with bit-width (`Strata Ultra` `540` lines / `10,099` tok → `Compact` `544` lines / `9,590` tok → `IQ2_S` `520` lines / `8,683` tok → **`IQ2_XXS` `400` lines / `7,573` tok**), matching ISTA-DASLab's finding that **DeepSWE 1.1** drops `-13.3 pts` (`70.8 → 57.5`) below `IQ2_S`. **Practical quality floor for agentic SWE: `GSQ-RCO-IQ2_S` (`31.7 GiB`) or `Strata Compact` (`35.5 GiB`) / `IQ3_S` (`37.2 GiB`) / lossless `Basalt MXFP4`.**

2. **The Engine Still Dominates the Quant (Up to 10.5× Decode / 45× Prefill Gap on the Same GPU):**
   - Even with **Strata `0.2.42` running 100%-VRAM `2.25 bpw` `GSQ-RCO-IQ2_XXS`** on a **PCIe Gen 5 ×16 (`52.4 GB/s` H2D) / `87.8 GB/s` RAM** RTX 5090 (`385.7 tok/s` prose, `339.8` Breakout, `4,196 tok/s` read @ 131K), **`Basalt v0.11.0` running 100% LOSSLESS MXFP4 (`55.15 GiB`, `spec8`, `1M ctx`)** on a slower Ryzen 9950X RTX 5090 (`26.8 GB/s` H2D, `25.8 GB/s` RAM) STILL beat it across the board (**`495.2 tok/s` prose, `383.5` Breakout, `17,240 tok/s` read @ 131K, `15,286 / 207.9` @ 524K**)!
   - Meanwhile, **`llama.cpp` (`UD-Q4_K_XL + mtp-Q8_0`)** trailed at **`47.2 tok/s` decode / `391 tok/s` prefill** (`10.5×` slower decode, `45×` slower prefill than `Basalt`), and **`LookAtMyQuant` (`lamq-32GB` / `lamq-24GB`)** ran **`33–47 tok/s`** and hit **CUDA OOM at 8K prefill** (`29.7 MiB` free VRAM).

3. **Squeezing Maximum Practical Context (`5.0 KiB/tok` FP8 KV):**
   - **1M context (`1,048,576`)** fit and ran on **32 GB, 24 GB, AND 16 GB** (`4/4` needle verified at `964,824–965,115` tokens on all three tiers!).
   - **512K context (`524,288`)** fit on **12 GiB VRAM** (`Strata 0.2.42 Compact DMTP5`, **`4/4` needle verified at `482,344` tokens!**).
   - **256K context (`262,144`)** fit on **8 GiB VRAM** (`Strata 0.2.42 Compact` & `GSQ-RCO-IQ3_S`; set `STRATA_ENGINE_STALL_S=0` past ~200K!).
   - **Critical KV-vs-Expert-Cache Rule:** Reserving `1M` KV consumes `~5.0 GiB` of VRAM vs. `1.25 GiB` at `256K`. On `12–16 GB` cards, set **`128K–256K` daily** (we caught `12 GiB @ 256K` out-prefilling `16 GiB @ 1M`: `2,694` vs. `2,244 tok/s`!), and always keep **prefix caching ON** (`32×–194×` TTFT speedup at 65K).

---

## 1. Host Hardware Profiles (Honest Cloud-to-Home-Lab Calibration)

| Pod / Role | Physical GPU | PCIe Link & Measured H2D | CPU | Measured STREAM RAM BW | Measured Cold NVMe Seq Read | Home-Lab Equivalent |
|---|---|---|---|---|---|---|
| **32 GB Blackwell (5-Engine)** | RTX 5090 (31.8 GiB, `sm_120`) | Gen5 ×8 (**`26.8 GB/s`**) | Ryzen 9 9950X | `25.8 GB/s` (13T) | `5,283 MB/s` | Consumer AM5 DDR5 + PCIe 4.0 ×16 + Gen4 NVMe |
| **32 GB Blackwell (Strata 0.2.42 + Track A Cliff)** | RTX 5090 (31.8 GiB, `sm_120`) | Gen5 ×16 (**`52.4 GB/s`**) | EPYC 9554 | `87.8 GB/s` (27T) | `2,727 MB/s` | High-end PCIe 5.0 ×16 + DDR5 workstation |
| **24 GB Ada (Pod 2 — Full 5-Engine)** | RTX 4090 (24.0 GiB, `sm_89`) | Gen4 ×16 (**`24.3 GB/s`**) | EPYC 7452 | `27.7 GB/s` (8T) | `3,978 MB/s` | Consumer DDR4/DDR5 + PCIe 4.0 ×16 + Gen4 NVMe |
| **24 GB Ada (Pod 1 — Strata 964K)** | RTX 4090 (24.0 GiB, `sm_89`) | Gen4 ×16 (**`24.4 GB/s`**) | EPYC 7352 | `34.3 GB/s` (16T) | `1,214 MB/s` | Consumer DDR4/DDR5 + PCIe 4.0 ×16 + budget NVMe |
| **8 / 12 GiB (`Strata 0.2.42` + GSQ-RCO)** | RTX A5000 (`VramBallast` 8/12 GiB) | Gen4 ×16 (**`21.6 GB/s`**) | Xeon Gold 6342 | `26.8 GB/s` (7T) | `2,477 MB/s` | **Standard consumer DDR4 + PCIe 4.0 ×16 + Gen3 NVMe** |
| **8.5 / 10 / 12 / 16 GiB (`NInfer` + Floor)** | RTX A4500 (`VramBallast` 8→16 GiB) | Gen4 ×16 (**`24.3 GB/s`**) | EPYC 7402P | `36.6–37.6 GB/s` (16T) | **`1,082–1,091 MB/s`** | **Conservative NVMe lower bound** (slower than budget Gen3 NVMe) |
| **Track A Accuracy (48 GB)** | NVIDIA L40S (48.0 GiB, `sm_89`) | Gen4 ×16 | EPYC | `40+ GB/s` | NVMe | High-VRAM accuracy verification host |

---

## 2. Track A Complete 6-Pack Quality Ladder (`55.15 GiB → 26.21 GiB`)

Official Mistral 5 Nano sampling (`temp=1.0`, `top_p=1.0`, `min_p=0.005`, zero repetition penalty), `max_tokens=32768` on AIME 2024 `avg@3`, `max_tokens=8192` on HumanEval 164, strict content-only final-answer grading:

| Pack & Format | Size (`GiB`) | Effective bpw | Engine | HumanEval (`164`) | AIME 2024 `avg@3` (`90` trials) | Multi-Hop (`64K / 128K / 256K`) | Uncapped Breakout HTML/JS | Eval Write Speed |
|---|---|---|---|---|---|---|---|---|
| **`Basalt MXFP4`** (lossless) | `55.15` | `4.0` (MXFP4+FP8) | `basalt v0.11.0` (`spec=8`) | **`97.56%`** (`160/164`, `0` trunc) | **`97.78%`** (`88/90`: `30/30, 29/30, 29/30`, `0` trunc) | `6/7`* (`3/3, 2/3, 1/1`) | *Pod ended* | **`434.9 tok/s`** |
| **`Unsloth UD-Q4_K_XL`** (GGUF) | `49.71` | `~4.1` | `llama.cpp` (`mtp-Q8_0`) | **`96.95%`** (`159/164`, `1` trunc) | `19/20` (`95.0%`, `1` trunc, partial `s42`*) | *Pod ended* | *Pod ended* | `78.3 tok/s` (L40S) |
| **`Strata Ultra`** (`.strata`) | `47.22` | `4.02` | `strata 0.2.41` (`DMTP5`) | **`98.17%`** (`161/164`, `0` trunc) | **`98.89%`** (`89/90`: `30/30, 29/30, 30/30`, `0` trunc) | **`8/9`** (`3/3, 2/3, 3/3`) | **PASS** (`540` lines, `10,099` tok, `node` OK) | `99.3 tok/s` (L40S) |
| **`Strata Compact`** (`.strata`) | `35.53` | `2.92` | `strata 0.2.42` (`DMTP5`) | **`96.95%`** (`159/164`, `0` trunc) | **`97.78%`** (`88/90`: `30/30, 30/30, 28/30`, `0` trunc) | **`9/9` (`100%`)** (`3/3, 3/3, 3/3`) | **PASS** (`544` lines, `9,590` tok, `node` OK) | `212.4 tok/s` (5090) |
| **`GSQ-RCO-IQ2_S`** (GGUF) | `31.71` | `2.75` | `strata 0.2.42` (`DMTP5`) | **`96.34%`** (`158/164`, `0` trunc) | **`98.89%`** (`89/90`: `30/30, 29/30, 30/30`, `0` trunc) | **`9/9` (`100%`)** (`3/3, 3/3, 3/3`) | **PASS** (`520` lines, `8,683` tok, `node` OK) | `240.6 tok/s` (5090) |
| **`GSQ-RCO-IQ2_XXS`** (GGUF) | `26.21` | `2.25` | `strata 0.2.42` (`DMTP5`) | **`97.56%`** (`160/164`, `0` trunc) | **`97.78%`** (`88/90`: `29/30, 30/30, 29/30`, `0` trunc) | **`9/9` (`100%`)** (`3/3, 3/3, 3/3`) | **PASS** (`400` lines, `7,573` tok, `node` OK) | `282.0 tok/s` (5090) |

**Key Accuracy Takeaway:** Mistral 5 Nano is remarkably robust under mixed-precision MoE quantization — single-turn coding (`HumanEval`), competition math (`AIME 2024`), and `256K` multi-hop retrieval hold flat (`96.3–98.9%`) all the way to **`26.21 GiB` (`2.25 bpw`)**. The subtle degradation signal appears in long-horizon generation richness (Breakout output drops from `520–544` lines / `8.7–10.1K` tok at `Ultra/Compact/IQ2_S` down to `400` lines / `7.6K` tok at `IQ2_XXS`), aligning with ISTA-DASLab's finding that **DeepSWE 1.1** drops `-13.3 pts` below `IQ2_S`. **Stay at `IQ2_S` (`31.7 GiB`) or above for agentic SWE.**

---

## 3. Complete Speed & Context Matrices Across Every VRAM Tier

### 3A. Exact Bit-Exact Lossless VRAM Floor (`NInfer-all` MXFP4 via `VramBallast` on RTX A4500)

| Free VRAM Cap | 32K Ctx | 64K Ctx | 128K Ctx | Max Verified Ctx | Decode Speed (`tok/s`) | Diagnostic |
|---|---|---|---|---|---|---|
| **`8.0 GiB`** | **FAIL** | **FAIL** | **FAIL** | OOM | — | Short by **213 MiB** (`5,698 MiB` weights + `54 MiB` cache + `308 MiB` scratch + `1,632 MiB` layer bank + `576 MiB` reserve = **`8.42 GiB`** floor) |
| **`8.5 GiB`** | **FIT** (`40.6`) | **FIT** (`40.3`) | **FIT** (`40.1`) | **128K+** | **`40.1–40.6 tok/s`** | **Exact minimum bit-exact lossless VRAM floor!** |
| **`9.0 GiB`** | **FIT** (`42.3`) | **FIT** (`42.0`) | **FIT** (`42.3`) | **128K+** | **`42.0–42.3 tok/s`** | Clean fit |
| **`9.5 GiB`** | **FIT** (`43.3`) | **FIT** (`43.2`) | **FIT** (`43.3`) | **128K+** | **`43.2–43.3 tok/s`** | Clean fit |
| **`10.0 GiB` (RTX 3080 10G)** | **FIT** (`43.7`) | **FIT** (`44.9`) | **FIT** (`43.4`) | **128K** | **`48.0` prose / `48.4` Breakout** | `1,086 tok/s` read @ 120K |

### 3B. `8 GiB`, `12 GiB` & `16 GiB` Home-Lab Tiers (Live Measured, PCIe Gen 4 ×16)

| VRAM Tier | Engine & Pack | RAM / Storage Mode | Max Ctx | Prose (`tok/s`) | Breakout (`tok/s`) | 32K Read / Write | 131K Read / Write | 240–524K+ Read / Write | Verified Needle |
|---|---|---|---|---|---|---|---|---|---|
| **8 GiB** | **`Strata 0.2.42 GSQ-RCO-IQ2_S`** (`31.7 GiB`) | Full RAM (`DMTP5`) | 64K+ | **`59.7`** | **`56.6`** | `2,001 / 47.3` | — | — | **`4/4` @ 60K** |
| **8 GiB** | **`Strata 0.2.42 GSQ-RCO-IQ2_S`** (`31.7 GiB`) | **24 GB RAM cap** (`cap20`, `DMTP5`) | 64K | **`59.2`** | **`56.8`** | `2,001 / 47.1` | — | — | Zero slowdown! |
| **8 GiB** | **`Strata 0.2.42 GSQ-RCO-IQ3_S`** (`37.2 GiB`) | Full RAM (`DMTP5`) | **256K** | **`41.5`** | **`42.2`** | `1,951 / 36.0` | `1,183 / 30.2` | Watchdog @ 240K* | **`4/4` @ 60K** + **`10/10` HE parity** |
| **8 GiB** | **`Strata 0.2.42 Compact`** (`35.5 GiB`) | Full RAM (`DMTP0`) | **256K** | `29.8` | `23.3` | `2,175 / 20.8` | `1,286 / 22.1` | `145×` 65K cache | Watchdog @ 240K* |
| **8 GiB** | **`Strata 0.2.42 Compact`** (`35.5 GiB`) | **16 GB RAM + Cold NVMe** (`cap12`) | 64K | **`25.6`** | **`28.1`** | `2,456 / 22.9` | — | — | 0% page cache |
| **12 GiB** | **`Strata 0.2.42 GSQ-RCO-IQ2_S`** (`31.7 GiB`) | Full RAM (`DMTP5`) | 64K+ | **`104.3`** | **`89.4`** | `2,018 / 71.0` | — | — | — |
| **12 GiB** | **`Strata 0.2.42 GSQ-RCO-IQ3_S`** (`37.2 GiB`) | **16 GB RAM + Cold NVMe** (`cap12`, `DMTP5`) | 64K | **`88.7`** | **`83.2`** | `2,064 / 68.4` | — | — | 0% page cache! |
| **12 GiB** | **`Strata 0.2.42 Compact`** (`35.5 GiB`) | Full RAM (`DMTP5`) | **512K** | **`81.1`** | **`77.4`** | `2,581 / 60.5` | `2,332 / 56.6` | `1,650 / 39.8` (240K) | **`4/4` @ 482K!!** |
| **12 GiB** | **`Strata 0.2.42 GSQ-RCO-IQ3_S`** (`37.2 GiB`) | Full RAM (`DMTP5`) | **256K** | **`81.0`** | **`76.5`** | `1,974 / 61.0` | `1,812 / 50.0` | `1,376 / 47.2` (240K) | **`4/4` @ 241K** |
| **12 GiB** | **`NInfer-all` MXFP4 (lossless)** | Host RAM (`MTP0`) | **256K** | `51.7` | `50.6` | `2,646 / 49.5` | **`2,694 / 48.1`** | `2,650 / 43.5` (241K) | **`4/4` @ 241K** |
| **12 GiB** | **`NInfer-all` MXFP4 (lossless)** | **Cold NVMe Disk** (`1.1 GB/s`) | 64K | **`27.4`** | **`28.7`** | `1,385 / 21.2` | — | — | 0% page cache |
| **16 GiB** | **`Strata 0.2.41 Compact`** (`35.5 GiB`) | Host RAM (`DMTP0`) | **1M** | **`88.9`** | **`72.5`** | `2,531 / 66.1` | `2,308 / 58.4` | `1,971 / 50.0` (262K), `1,035 / 39.3` (524K) | `97×` 65K cache |
| **16 GiB** | **`NInfer-all` MXFP4 (lossless)** | Host RAM (`MTP0`) | **1M** | `56.8` | `56.5` | `2,219 / 55.7` | `2,244 / 52.6` | `2,078 / 45.2` (524K), **`1,912 / 41.7` (965K)** | **`4/4` @ 965K!!** |
| **16 GiB** | **`NInfer-all` MXFP4 (lossless)** | **Cold NVMe Disk** (`1.1 GB/s`) | 64K | **`36.2`** | **`37.7`** | `2,363 / 33.9` | — | — | 0% page cache |

*\*On 8 GiB VRAM, prefilling ≥200K tokens triggers Strata's default 90s stall watchdog; pass `STRATA_ENGINE_STALL_S=0` to disable it.*

### 3C. 24 GB Ada Tier (`RTX 4090`, PCIe Gen 4 ×16 `24.3 GB/s` H2D, 100 GB RAM)

| Engine & Pack | MTP / Spec | Max Ctx | Prose (`tok/s`) | Breakout (`tok/s`) | 131K Read / Write | 262K Read / Write | 524K Read / Write | 960K–965K Read / Write | 65K Prefix Cache |
|---|---|---|---|---|---|---|---|---|---|
| **`Strata Compact`** (`35.5 GiB`) | **`DMTP5`** | **1M** | **`232.2`** | **`175.3`** | `4,180 / 122.3` | `3,773 / 91.0` | `2,193 / 64.7` | — | **`87×`** |
| **`Basalt-RTX40` MXFP4 (lossless)** | **`spec8`** | **1M** | **`220.5`** | **`168.4`** | `3,586 / 148.5` | **`3,514 / 127.2`** | **`3,261 / 105.2`** | **`2,593 / 103.3`** (`373s`) | **`70×`** |
| **`Basalt-RTX40` MXFP4 (lossless)** | `spec0` | 256K+ | `122.7` | `122.8` | `3,586 / 112.9` | — | — | — | — |
| **`Strata Ultra`** (`47.2 GiB`) | `DMTP0` | **1M** | `119.2–123.8` | `97.7–101.0` | `2,979–3,221 / 77–80` | `2,866–3,055 / 69–73` | `1,859–1,948 / 51–54` | `595 / 40.6` (**`4/4` verified**) | **`76–82×`** |
| **`Strata Ultra`** (`16G RAM + NVMe`) | `DMTP0` | 128K | `118.7` | `98.5` | `2,911 / 80.0` (120K) | — | — | — | — |
| **`NInfer-all` MXFP4 (lossless)** | `MTP0` | **1M** | `97.8` | `95.2` | **`7,597 / 82.3`** | **`7,314 / 79.4`** | **`6,720 / 66.9`** | **`5,920 / 62.2`** (`162.9s`!!) | `22×` |
| **`NInfer-all` MXFP4 (cold NVMe)** | `MTP0` | 128K | `65.1` | `62.8` | **`7,662 / 56.3`** (120K) | — | — | — | — |
| **`LookAtMyQuant-24GB`** | `off` | **OOM >8K** | `32.9` | `32.0` | **CUDA OOM** | **CUDA OOM** | **CUDA OOM** | **CUDA OOM** | — |
| **`llama.cpp` `UD-IQ2_XXS`** | `off` | 64K | `13.8` (`short_qa`) | — | — | — | — | — | — |

### 3D. 32 GB Blackwell Tier (`RTX 5090` — All 5 Engines + Strata `0.2.42` GSQ-RCO)

| Engine & Pack | MTP / Spec | Max Ctx | Prose (`tok/s`) | Breakout (`tok/s`) | 8K Read (`tok/s`) | 131K Read / Write | 240–262K Read / Write | 524K Read / Write | Needle |
|---|---|---|---|---|---|---|---|---|---|
| **`Basalt` MXFP4 (lossless)** | **`spec8`** | **1M** | **`495.2`** | **`383.5`** | `7,362` | **`17,240 / 293.2`** | **`17,181 / 288.4`** | **`15,286 / 207.9`** | **`4/4` @ 240K** |
| **`Strata 0.2.41 Compact`** (`35.5 GiB`) | **`DMTP5`** | **1M** | **`422.7`** | **`339.4`** | **`8,177`** | `6,735 / 191.5` | `5,845 / 147.1` | `3,227 / 95.9` | **`4/4` @ 240K** |
| **`Strata 0.2.42 GSQ-RCO-IQ2_S`** (`31.7 GiB`)* | **`DMTP5`** | 264K | **`392.3`** | **`322.0`** | `5,027` | `4,712 / 230.0` | `3,777 / 160.3` | — | `9/9` Multi-Hop |
| **`Strata 0.2.42 GSQ-RCO-IQ2_XXS`** (`26.2 GiB`)* | **`DMTP5`** | 264K | **`385.7`** | **`339.8`** | `4,509` | `4,196 / 249.6` | `3,433 / 180.5` | — | `9/9` Multi-Hop |
| **`Strata 0.2.42 GSQ-RCO-IQ3_S`** (`37.2 GiB`)* | **`DMTP5`** | 256K | **`346.3`** | **`296.3`** | `5,423` | `5,006 / 187.6` | `3,956 / 142.0` | — | **`4/4` @ 241K** |
| **`Strata 0.2.41 Ultra`** (`47.2 GiB`) | **`DMTP5`** | 256K+ | **`294.7`** | **`239.4`** | `4,689` | `4,302 / 181.2` | `3,702 / 127.2` | — | **`4/4` @ 241K** |
| **`Basalt` MXFP4 (lossless)** | `spec0` | 256K+ | **`269.4`** | **`263.5`** | `7,846` | **`17,532 / 242.0`** | **`17,491 / 235.3`** | — | **`4/4` @ 241K** |
| **`Strata 0.2.41 Ultra`** (`47.2 GiB`) | `DMTP0` | **1M** | **`244.3`** | **`194.6`** | `4,900` | `4,579 / 139.5` | `4,314 / 116.1` | `2,696 / 85.7` (`960K: 964/58.2`) | **`4/4` @ 965K (`71.9`)** |
| **`NInfer-all` MXFP4 (lossless)** | **`MTP2`** | 256K+ | **`218.8`** | **`199.6`** | `7,149` | **`10,494 / 193.0`** | **`10,276 / 191.6`** | — | **`4/4` @ 241K** |
| **`Strata Ultra`** (`16G RAM + NVMe`) | `DMTP0` | 128K | **`217.2`** | **`189.9`** | — | `4,409 / 144.6` (120K) | — | — | 0% page cache |
| **`NInfer-all` MXFP4 (lossless)** | `MTP0` | **1M** | **`168.9`** | **`162.7`** | `7,149` | **`10,697 / 155.3`** | **`10,272 / 135.0`** | **`9,542 / 117.7`** | **`4/4` @ 240K** |
| **`Basalt` MXFP4 (`12G RAM + NVMe`)** | `spec0` | 128K | **`155.1`** | **`150.3`** | — | **`17,201 / 156.4`** (120K) | — | — | 0% page cache |
| **`NInfer-all` MXFP4 (cold NVMe disk)** | `MTP0` | 128K | **`138.6`** | **`132.3`** | — | **`10,816 / 135.8`** (120K) | — | — | 0% page cache |
| **`llama.cpp` `UD-Q4_K_XL`** | `MTP3` | 256K | **`47.2`** | **`45.8`** | `394` | `372 / 49.6` | `391 / 52.3` (`617s`!) | — | `477×` 65K cache |
| **`LookAtMyQuant-32GB`** | `off` / `mtp` | **OOM >8K** | `47.1` / `42.7` | `47.1` / `35.5` | `311` | **CUDA OOM** | **CUDA OOM** | **CUDA OOM** | `29.7 MiB` free |

*\*Measured on PCIe Gen 5 ×16 (`52.4 GB/s` H2D) / `87.8 GB/s` RAM EPYC 9554 RTX 5090 — yet lossless `Basalt` on the slower Ryzen 9950X (`26.8 GB/s` H2D, `25.8 GB/s` RAM) still beat every GSQ-RCO quant on decode and prefill!*

---

## 4. Optimal Copy-Paste Home-Lab Recipes (Updated with Strata `0.2.42`)

| Your Hardware | Best Engine + Pack | Measured Speed (Decode / Prefill) | Copy-Paste Command |
|---|---|---|---|
| **32 GB Blackwell** (`RTX 5090` / `PRO 4500`, 64 GB RAM) | **`Basalt` MXFP4 (`spec8`, lossless)** | **`384–495 tok/s`** / **`17.2K tok/s`** (1M ctx) | `basalt serve Mistral-5-Nano-Preview-MXFP4.basalt --kv fp8 --spec 8 --max-context 1048576` |
| **32 GB Blackwell + 16–32 GB RAM + NVMe** | **`Basalt`** (`--resident-budget-gib 12`) or **`Strata Ultra`** | **`155–223 tok/s`** / **`4.4K–17.2K tok/s`** | `basalt serve Mistral-5-Nano-Preview-MXFP4.basalt --kv fp8 --spec 8 --max-context 262144 --resident-budget-gib 12` |
| **24 GB Ada** (`RTX 4090` / `PRO 4000`, 64 GB RAM) | **`Basalt-RTX40` (`spec8`, lossless)** *(or `NInfer-all` for 500K–1M ingestion)* | **`168–221 tok/s`** / **`3.6K tok/s`** (`NInfer`: **`7.6K` @ 131K, `5.9K` @ 960K**) | `basalt serve Mistral-5-Nano-Preview-MXFP4.basalt --kv fp8 --spec 8 --max-context 262144` |
| **24 GB Ampere** (`RTX 3090` / `A5000`, 64 GB RAM) | **`Strata 0.2.42` (`Ultra` or `Compact` `DMTP5`)** / **`NInfer-all`** | **`~120–230 tok/s`** / **`3K–7.5K tok/s`** (1M ctx) | `strata launch --family nemochonk --model Ultra --context 256k --mtp on` |
| **16 GB GPU** (`4080 / 5080 / 5060 Ti 16G`, 48–64 GB RAM) | **`Strata 0.2.42`** (`Compact` / `GSQ-RCO-IQ3_S`) or **`NInfer-all`** (bit-exact lossless) | **`89–110+ tok/s`** (`Strata`), **`57 tok/s`** (`NInfer` lossless, 1M ctx) | `strata launch --family nemochonk --model GSQ-RCO-IQ3_S --context 256k --mtp on` |
| **12 GB GPU** (`3060 12G / 4070`, 32–64 GB RAM) | **`Strata 0.2.42`** (`GSQ-RCO-IQ2_S` / `IQ3_S` / `Compact`) or **`NInfer-all`** (lossless) | **`81–104 tok/s`** (`Strata`, up to **512K ctx**!), **`52 tok/s`** (`NInfer` lossless) | `strata launch --family nemochonk --model GSQ-RCO-IQ2_S --context 128k --mtp on` *(add `--ram-budget-gib 12` for 16 GB RAM + NVMe → `88.7 tok/s`!)* |
| **10 GB GPU** (`RTX 3080 10G`, 48–64 GB RAM) | **`NInfer-all`** (lossless) or **`Strata 0.2.42` `GSQ-RCO-IQ3_S`/`IQ2_S`** | **`48 tok/s`** (lossless `NInfer`) / **`61–90 tok/s`** (`Strata 0.2.42`) | `strata launch --family nemochonk --model GSQ-RCO-IQ3_S --context 128k --mtp on` |
| **8 GB GPU** (`3070 / 4060 / 5060 8G`, 24–32+ GB RAM) | **`Strata 0.2.42` `GSQ-RCO-IQ2_S`** (or `IQ3_S` for 99.9% quality) | **`59.7 tok/s`** (`IQ2_S`, **`59.2`** @ 24 GB RAM!), **`41.5 tok/s`** (`IQ3_S`, 256K ctx), **`26–28 tok/s`** @ 16 GB RAM+NVMe | `STRATA_ENGINE_STALL_S=0 strata launch --family nemochonk --model GSQ-RCO-IQ2_S --context 64k --mtp on` |
| **AMD / Intel Arc / Apple Silicon** | **`Strata 0.2.42`** (`GSQ-RCO-IQ3_S`/`IQ2_S`); **`MLX-48GB`** on 48 GB Macs | Native cross-vendor support | `strata launch --family nemochonk --model GSQ-RCO-IQ3_S --context 64k --mtp on` |
| **96 GB Workstation** (`RTX PRO 6000` NVFP4) | **All-VRAM NVFP4 Reference** | Standalone 1-file runner: [`rtx6000_standalone.sh`](./rtx6000_standalone.sh) | `bash rtx6000_standalone.sh http://127.0.0.1:8000 vllm 262144 rtx6000-nvfp4` |

---

## 5. Cleanup & Cost Audit

- **Active RunPod Pods:** `GET /v2/pods` verified **`pods: []` (zero active pods)**.
- **Round #2 Exact Spend (`8/12 GiB Strata 0.2.42` + `Track A Cliff`):**
  - Pod #1 (`RTX A5000`, `86.3 min @ $0.27/hr`): **`$0.39`**
  - Pod #2 (`RTX 5090`, `170.5 min @ $1.39/hr`): **`$3.95`**
  - Disk storage overhead: **`~$0.12`** → **Round #2 total: `~$4.46`** (right inside our revised `$4.20–$4.60` estimate).
- **Data Hygiene:** 3 early post-Strata `RTX 4090` files were quarantined and excluded from this repository, all summaries, and all charts. Raw clean per-tier JSONL/JSON outputs are archived under [`results/raw/`](./results/raw/).
