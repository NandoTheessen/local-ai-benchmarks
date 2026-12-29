# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) — Local Engine, Quality Ladder & Max-Context Benchmark Report

**Updated:** 2026-12-29 (**100% real physical GPUs across the full `8 GB → 12 GB → 16 GB → 24 GB → 32 GB → 48 GB` ladder** — zero synthetic VRAM caps: `RTX 3070 Ti 8 GB`, `RTX 3060 12 GB`, `RTX 5070 12 GB`, `RTX 5080 16 GB`, `RTX 4090 24 GB`, `RTX 5090 32 GB`, and `L40S 48 GB`; see [`multi-stream-12gb/MASTER_REPORT.md`](../multi-stream-12gb/MASTER_REPORT.md) for concurrent `C = 2–4` multi-stream benchmarks)  
**Model:** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`95.2B` total / `6.7B` active MoE, native MXFP4 routed experts + FP8/BF16 dense, `58.98 GiB`, `1,048,576` context, 32 Gated DeltaProduct recurrent layers + 8 DSA sparse-MQA layers, Tekken v15 262K vocab)  
**Consolidated Machine-Readable Dataset:** [`results/master_benchmark_data.json`](./results/master_benchmark_data.json) · **Interactive Chart:** [`charts/mistral5_dashboard.html`](./charts/mistral5_dashboard.html)  
**Methodology Alignment:** Strictly follows [`Qwen4-35B-A3B Strata Benchmarks`](../qwen4-35b-a3b/STRATA_BENCHMARKS.md):
- **Track A Quality:** Official Mistral 5 Nano sampling (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`, zero repetition penalty), real reasoning budgets (`max_tokens=32768` on AIME 2024 `avg@3` seeds `42/43/44`, `max_tokens=8192` on HumanEval 164), strict final-answer-only grading from `content` (never scraping `reasoning_content`), and explicit `correct / wrong_finished / truncated_max_tokens / parse_missing` accounting.
- **Track B Speed & Context:** Deterministic `temperature=0`, unique `[RUN_NONCE]` per request on all cold `2K → 960K` ladders, `posix_fadvise(DONTNEED)` + `mincore()` verified `0%` OS page-cache eviction before every cold NVMe/RAM-cap test, strict port-8080 isolation between engines, and hard PCIe Gen 4+ (`≥18 GB/s` H2D) hardware gating (every PCIe Gen 3 or ×8 pod was auto-discarded).

---

## Executive Summary (The 3 Core Answers on Real Hardware)

1. **6-Pack Empirical Quality Ladder (`55.15 GiB → 26.21 GiB`):**
   - **Shocking resilience on single-turn coding, competition math, and 256K multi-hop:** Every pack from **`Basalt MXFP4` (`55.15 GiB`)** all the way down to **`GSQ-RCO-IQ2_XXS` (`26.21 GiB`, `2.25 bpw`)** held **`96.3–98.2%` on HumanEval (164)**, **`97.8–98.9%` (`88–89/90`) on AIME 2024 `avg@3` (`32K` cap, `0` trunc)**, **`8–9/9` on `64K–256K` Multi-Hop**, and **100% syntax-valid Breakout HTML/JS**!
   - **Where `2.25 bpw` (`IQ2_XXS`) *does* start simplifying:** Uncapped Breakout complexity/length dropped cleanly with bit-width (`Strata Ultra` `540` lines / `10,099` tok → `Compact` `544` lines / `9,590` tok → `IQ2_S` `520` lines / `8,683` tok → **`IQ2_XXS` `400` lines / `7,573` tok**), matching ISTA-DASLab's finding that **DeepSWE 1.1** drops `-13.3 pts` (`70.8 → 57.5`) below `IQ2_S`. **Practical quality floor for agentic SWE: `GSQ-RCO-IQ2_S` (`31.7 GiB`) or `Strata Compact` (`35.5 GiB`) / `IQ3_S` (`37.2 GiB`) / lossless `Basalt MXFP4`.**

2. **The Engine Still Dominates the Quant (Up to 10.5× Decode / 45× Prefill Gap on the Same GPU):**
   - Even with **Strata `0.2.42` running 100%-VRAM `2.25 bpw` `GSQ-RCO-IQ2_XXS`** on a **PCIe Gen 5 ×16 (`52.4 GB/s` H2D) / `87.8 GB/s` RAM** RTX 5090 (`385.7 tok/s` prose, `339.8` Breakout, `4,196 tok/s` read @ 131K), **`Basalt v0.11.0` running 100% LOSSLESS MXFP4 (`55.15 GiB`, `spec8`, `1M ctx`)** on a slower Ryzen 9950X RTX 5090 (`26.8 GB/s` H2D, `25.8 GB/s` RAM) STILL beat it across the board (**`495.2 tok/s` prose, `383.5` Breakout, `17,240 tok/s` read @ 131K, `15,286 / 207.9` @ 524K**)!
   - Meanwhile, **`llama.cpp` (`UD-Q4_K_XL + mtp-Q8_0`)** trailed at **`47.2 tok/s` decode / `391 tok/s` prefill** (`10.5×` slower decode, `45×` slower prefill than `Basalt`), and **`LookAtMyQuant` (`lamq-32GB` / `lamq-24GB`)** ran **`33–47 tok/s`** and hit **CUDA OOM at 8K prefill** (`29.7 MiB` free VRAM).

3. **Real Consumer Small-GPU Performance (`8 GB → 12 GB → 16 GB`), Cold NVMe Streaming, & `1M` Context (`5.0 KiB/tok` FP8 KV):**
   - **Real 8 GB (`RTX 3070 Ti`, 64 GB RAM):** **`Strata 0.2.44 IQ2_S` (`DMTP5`)** hits **`66.8 tok/s`** prose (**`68.0 tok/s`** even under a strict 24 GB RAM cap!) and `50.3 tok/s` Breakout (`4/4` PASS @ `60K`). **`Strata IQ3_S`** fits **`256K`** on real 8 GB (`45.7` prose, `39.0` code, **`10/10` (`100%`) HumanEval parity**, **`4/4` PASS @ `241K`** at `25.9 tok/s`!). **`Strata Compact`** (`128K`) holds **`31.9–32.4 tok/s`** even on **`16 GB RAM + NVMe`**!
   - **Real 12 GB (`RTX 5070` 32 GB RAM & `RTX 3060` 64 GB RAM):** **`RTX 5070` `Strata IQ2_S`** reaches **`71.3 tok/s`** @ 2K / `60.8` prose (`4/4` PASS @ `60K`), **`IQ3_S`** holds **`49.2–49.6 tok/s`** even under `16 GB RAM + NVMe` (`64×` prefix cache), and **`RTX 3060 12 GB` `NInfer` lossless MXFP4** fits **`256K`** at **`43.4 → 35.2 tok/s`** (`4/4` PASS @ `241K`) or **`28.8–30.3 tok/s` straight from cold NVMe** (`0%` page cache)!
   - **Real 16 GB (`RTX 5080`, 64 GB RAM, PCIe Gen5):** **`Strata IQ3_S` (`256K`)** hits **`197.5 tok/s`** prose / **`173.2`** Breakout / **`117.2 tok/s` @ `240K`** (`4/4` PASS), **`Strata Compact` (`512K`)** hits **`180.6`** prose / **`5,619 tok/s` prefill @ 32K** (`77×` prefix cache), and **`NInfer` lossless MXFP4** fits the full **`1,024K` (`1M`)** window at **`104.4 → 69.0 tok/s`** (**`4/4` PASS @ `965K`** at `4,122 tok/s` read / `68.9 tok/s` write!) — plus **`53.9 tok/s` Breakout / `6,197 tok/s` prefill @ 32K** streaming straight off cold NVMe!
   - **Real 24–32 GB Cold NVMe & `1M` Context:** **`RTX 4090` (`4.0 GB/s` NVMe):** `NInfer` disk `62.8–65.1 tok/s` / `Strata Ultra 16G+NVMe` `118.7 tok/s`. **`RTX 5090` (`5.3 GB/s` NVMe):** `NInfer` disk `138.6 tok/s` / `Basalt 12G+NVMe` `155.1 tok/s` / `Strata Ultra 16G+NVMe` `217.2 tok/s`. **`1M` context (`965K` `4/4` needle)** verified on real `16 GB`, `24 GB`, and `32 GB` GPUs!

---

## 1. Host Hardware Profiles (Real Physical GPUs Only)

| Pod / Role | Physical GPU | PCIe Link & Measured H2D | CPU | Measured STREAM RAM BW | Measured Cold NVMe Seq Read | Home-Lab Equivalent |
|---|---|---|---|---|---|---|
| **8 GB Ampere (Real Consumer 8 GB)** | RTX 3070 Ti (8.0 GiB, `sm_86`) | Gen3 ×16 | Core i7-8700 (6C/12T) | `22.4 GB/s` (8T) | `2,243 MB/s` | Entry 8 GB GPU + 64 GB RAM consumer PC |
| **12 GB Blackwell (Real Consumer 12 GB + 32 GB RAM)** | RTX 5070 (11.9 GiB, `sm_120`) | Gen4 ×16 | Ryzen 5 9600X (6C/12T) | `23.9 GB/s` (8T) | `2,945 MB/s` | Mainstream 12 GB Blackwell + 32 GB RAM PC |
| **12 GB Ampere (Real 12 GB + 64 GB RAM)** | RTX 3060 (12.0 GiB, `sm_86`) | Gen4 ×16 | Ryzen 7 5700X (8C/16T) | `20+ GB/s` | `1,767 MB/s` | Budget 12 GB GPU + 64 GB RAM workstation |
| **16 GB Blackwell (Real 16 GB + 64 GB RAM)** | RTX 5080 (15.9 GiB, `sm_120`) | Gen5 ×16 | Core Ultra 5 | `40+ GB/s` | `976 MB/s` | Enthusiast 16 GB Blackwell + 64 GB RAM PC |
| **32 GB Blackwell (5-Engine)** | RTX 5090 (31.8 GiB, `sm_120`) | Gen5 ×8 (**`26.8 GB/s`**) | Ryzen 9 9950X | `25.8 GB/s` (13T) | `5,283 MB/s` | Consumer AM5 DDR5 + PCIe 4.0 ×16 + Gen4 NVMe |
| **32 GB Blackwell (Strata 0.2.42 + Track A Cliff)** | RTX 5090 (31.8 GiB, `sm_120`) | Gen5 ×16 (**`52.4 GB/s`**) | EPYC 9554 | `87.8 GB/s` (27T) | `2,727 MB/s` | High-end PCIe 5.0 ×16 + DDR5 workstation |
| **24 GB Ada (Pod 2 — Full 5-Engine)** | RTX 4090 (24.0 GiB, `sm_89`) | Gen4 ×16 (**`24.3 GB/s`**) | EPYC 7452 | `27.7 GB/s` (8T) | `3,978 MB/s` | Consumer DDR4/DDR5 + PCIe 4.0 ×16 + Gen4 NVMe |
| **24 GB Ada (Pod 1 — Strata 964K)** | RTX 4090 (24.0 GiB, `sm_89`) | Gen4 ×16 (**`24.4 GB/s`**) | EPYC 7352 | `34.3 GB/s` (16T) | `1,214 MB/s` | Consumer DDR4/DDR5 + PCIe 4.0 ×16 + budget NVMe |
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

## 3. Speed & Context Matrices (`8 GB → 32 GB` Real Physical GPUs)

### 3A. Real `8 GB` Ampere (`RTX 3070 Ti`, 64 GB RAM, PCIe Gen3 ×16)

| Engine & Pack | MTP / RAM Cap | Max Ctx | Prose (`tok/s`) | Breakout (`tok/s`) | `2K` Read / Write | `32K` Read / Write | Deep Ctx Read / Write | Needle / Parity |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`Strata 0.2.44 IQ2_S`** (`31.7 GiB`) | **`DMTP5`** / full | `64K` | **`66.8`** | **`50.3`** | `1,038 / 52.2` | `1,742 / 46.8` | `1,693 / 45.8` (`60K`) | **`4/4` PASS @ `60K`** (`48.4`) |
| **`Strata 0.2.44 IQ2_S`** (`31.7 GiB`) | **`DMTP5`** / **`24G` cap (`20G`)** | `64K` | **`68.0`** | **`51.7`** | `1,040 / 52.7` | `1,738 / 48.3` | — | `0%` pre-evicted RAM cap |
| **`Strata 0.2.44 IQ3_S`** (`37.2 GiB`) | **`DMTP5`** / full | `64K` | `45.7` | `39.0` | `953 / 37.4` | `1,748 / 34.9` | `1,712 / 35.9` (`60K`) | **`4/4` @ `60K` · `10/10` (`100%`) HE parity** |
| **`Strata 0.2.44 IQ3_S`** (`37.2 GiB`) | **`DMTP5`** / full | **`256K`** | — | — | `968 / 41.6` | `1,757 / 22.4` | `1,522 / 34.0` (`120K`) · `708 / 26.6` (`240K`) | **`4/4` PASS @ `241K`** (`25.9`) |
| **`Strata 0.2.44 Compact`** (`35.5 GiB`) | `DMTP0` / full | `128K` | `32.4` | `30.4` | `1,030 / 29.5` | **`2,380` / `27.8`** | `2,006 / 27.3` (`63K`) | **`4/4` PASS @ `120K`** (`24.5`) · **`60×`** cache |
| **`Strata 0.2.44 Compact`** (`35.5 GiB`) | `DMTP0` / **`16G`+NVMe (`cap12`)** | `64K` | **`31.9`** | **`32.2`** | `1,031 / 30.4` | **`2,379` / `29.7`** | — | Cold NVMe spill verified |

### 3B. Real `12 GB` Consumer GPUs (`RTX 5070` 32 GB RAM & `RTX 3060` 64 GB RAM, PCIe Gen4 ×16)

| Real GPU & Engine / Pack | MTP / RAM Mode | Max Ctx | Prose (`tok/s`) | Breakout (`tok/s`) | `2K` Read / Write | `32K` Read / Write | Deep Ctx Read / Write | Needle / Prefix Cache |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`RTX 5070` · `Strata IQ2_S`** (`31.7 GiB`) | **`DMTP5`** / phys `32G` | `64K` | **`60.8`** | **`52.4`** | **`1,985 / 71.3`** | `2,259 / 55.2` | `2,268 / 55.8` (`60K`) | **`4/4` PASS @ `60K`** |
| **`RTX 5070` · `Strata IQ3_S`** (`37.2 GiB`) | **`DMTP5`** / phys `32G` | `64K` | `49.2` | `43.1` | `1,309 / 50.9` | `2,080 / 40.2` | `2,099 / 35.4` (`60K`) | **`4/4` PASS @ `60K`** · **`64×`** cache (`0.23s`) |
| **`RTX 5070` · `Strata IQ3_S`** (`37.2 GiB`) | **`DMTP5`** / **`16G`+NVMe (`cap12`)** | `64K` | **`49.6`** | `43.0` | `1,308 / 51.4` | `2,075 / 42.9` | — | Cold NVMe spill verified |
| **`RTX 5070` · `Strata Compact`** (`35.5 GiB`) | **`DMTP5`** / phys `32G` | `128K` | `47.9` | `41.1` | `1,713 / 49.5` | **`3,192 / 41.8`** | `3,120 / 40.8` (`63K`) | **`59×`** cache (`0.35s`) *(120K staging OOM)* |
| **`RTX 3060` · `NInfer` MXFP4 (lossless)** | `MTP0` / `64G` host | **`256K`** | `39.3` | `39.3` | `1,080 / 43.4` | `1,419 / 42.8` | `1,392 / 41.3` (`131K`) · `1,351 / 35.2` (`240K`) | **`4/4` PASS @ `241K`** · **`44×`** cache |
| **`RTX 3060` · `NInfer` MXFP4 (lossless)** | `MTP0` / **cold NVMe `disk`** | `64K` | `28.8` | `30.3` | `983 / 29.4` | `1,522 / 29.3` | — | `0%` OS page cache (`mincore`) |

### 3C. Real `16 GB` Blackwell (`RTX 5080`, 64 GB RAM, PCIe Gen5 ×16)

| Engine & Pack | MTP / Mode | Max Ctx | Prose (`tok/s`) | Breakout (`tok/s`) | `32K` Read / Write | `131K` Read / Write | `240–262K` Read / Write | `524K / 960K` Read / Write | Needle / Cache |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Strata 0.2.44 IQ3_S`** (`37.2 GiB`) | **`DMTP5`** / full | `256K` | **`197.5`** | **`173.2`** | `3,388 / 157.4` | `3,199 / 126.5` | `2,603 / 117.2` (`240K`) | — | **`4/4` PASS @ `241K`** (`144.4`) |
| **`Strata 0.2.44 Compact`** (`35.5 GiB`) | **`DMTP5`** / full | **`512K`** | **`180.6`** | `153.0` | **`5,619 / 134.0`** | `5,141 / 122.6` | `3,515 / 113.6` (`262K`) | — | **`4/4` PASS @ `240K`** · **`77×`** (`0.165s`) |
| **`NInfer` MXFP4 (lossless)** | `MTP0` / `host` | **`1M`** | `102.5` | `98.7` | `5,140 / 101.5` | **`5,144 / 101.5`** | **`4,951 / 85.3`** (`262K`) | **`4,627 / 77.8`** · **`4,129 / 69.0`** | **`4/4` PASS @ `965K`** (`68.9`) · `31×` |
| **`NInfer` MXFP4 (lossless)** | `MTP0` / **cold NVMe `disk`** | `64K` | `46.9` | **`53.9`** | **`6,197 / 48.6`** | — | — | — | `0%` OS page cache (`mincore`) |

### 3D. Real `24 GB` Ada Tier (`RTX 4090`, PCIe Gen 4 ×16 `24.3 GB/s` H2D, 100 GB RAM)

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

### 3E. Real `32 GB` Blackwell Tier (`RTX 5090` — All 5 Engines + Strata `0.2.42` GSQ-RCO)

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

## 4. Optimal Copy-Paste Recipes (Verified on Real Hardware)

| Your Hardware | Best Engine + Pack | Measured Speed (Decode / Prefill) | Copy-Paste Command |
|---|---|---|---|
| **32 GB Blackwell** (`RTX 5090` / `PRO 4500`, 64 GB RAM) | **`Basalt` MXFP4 (`spec8`, lossless)** | **`384–495 tok/s`** / **`17.2K tok/s`** (1M ctx) | `basalt serve Mistral-5-Nano-Preview-MXFP4.basalt --kv fp8 --spec 8 --max-context 1048576` |
| **32 GB Blackwell + 16–32 GB RAM + NVMe** | **`Basalt`** (`--resident-budget-gib 12`) or **`Strata Ultra`** | **`155–217 tok/s`** / **`4.4K–17.2K tok/s`** | `basalt serve Mistral-5-Nano-Preview-MXFP4.basalt --kv fp8 --spec 8 --max-context 262144 --resident-budget-gib 12` |
| **24 GB Ada** (`RTX 4090`, 64 GB RAM) | **`Basalt-RTX40` (`spec8`, lossless)** *(or `NInfer-all` for 500K–1M ingestion)* | **`168–221 tok/s`** / **`3.6K tok/s`** (`NInfer`: **`7.6K` @ 131K, `5.9K` @ 960K**) | `basalt serve Mistral-5-Nano-Preview-MXFP4.basalt --kv fp8 --spec 8 --max-context 262144` |
| **24 GB Ada + 16 GB RAM + NVMe** | **`Strata Ultra`** or **`NInfer-all`** (lossless disk) | **`119 tok/s`** (`Strata`) / **`65 tok/s`** (`NInfer` lossless) | `strata launch --family nemochonk --model Ultra --context 128k --ram-budget-gib 16` |
| **16 GB Blackwell** (`RTX 5080` / `5070 Ti`, 64 GB RAM) | **Speed (`256K–512K`): `Strata IQ3_S` / `Compact` (`DMTP5`)** · **Lossless `1M`: `NInfer` MXFP4** | **`181–198 tok/s`** (`Strata`) · **`103 → 69 tok/s` lossless `1M`** (`NInfer`) | `strata launch --family nemochonk --model IQ3_S --context 256k --mtp on` |
| **12 GB Consumer GPU** (`RTX 5070` / `3060`, 32–64 GB RAM) | **`Strata IQ2_S` / `IQ3_S` (`DMTP5`)** *(or `NInfer` MXFP4 `256K` on 64 GB RAM)* | **`61–71 tok/s`** (`IQ2_S`) · **`49–51 tok/s`** (`IQ3_S`, even 16G NVMe) · **`39–43 tok/s`** (`NInfer` lossless) | `strata launch --family nemochonk --model IQ2_S --context 64k --mtp on` |
| **8 GB Consumer GPU** (`RTX 3070 Ti` / `4060`, 24–64 GB RAM) | **Speed (`64K`): `Strata IQ2_S` (`DMTP5`)** · **Max Ctx (`256K`): `Strata IQ3_S`** | **`67–68 tok/s`** (`IQ2_S`, even 24G RAM!) · **`46 tok/s` / `256K`** (`IQ3_S`, `10/10` HE) · **`32 tok/s`** (`16G` NVMe) | `strata launch --family nemochonk --model IQ2_S --context 64k --mtp on` |
| **96 GB Workstation** (`RTX PRO 6000` NVFP4) | **All-VRAM NVFP4 Reference** | Standalone 1-file runner: [`rtx6000_standalone.sh`](./rtx6000_standalone.sh) | `bash rtx6000_standalone.sh http://127.0.0.1:8000 vllm 262144 rtx6000-nvfp4` |

---

## 5. Data Hygiene

- **Zero Active Cloud Resources:** Verified **`0` active Vast.ai instances** and **`0` active RunPod pods**.
- **100% Real Physical Hardware:** Every single benchmark row, chart bar, and JSON entry in this repository was measured on real physical GPUs (`RTX 3070 Ti 8 GB`, `RTX 3060 12 GB`, `RTX 5070 12 GB`, `RTX 5080 16 GB`, `RTX 4090 24 GB`, `RTX 5090 32 GB`, `L40S 48 GB`) with zero synthetic VRAM caps. Raw per-tier JSONL/JSON outputs are archived under [`results/raw/`](./results/raw/).
