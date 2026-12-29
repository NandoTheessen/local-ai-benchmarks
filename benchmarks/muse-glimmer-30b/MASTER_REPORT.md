# Meta Muse Glimmer 1.5 30B — Complete Local Engine, Small-GPU & Max-Context Benchmark Report

**Completed:** 2026-12-26 (updated 2026-12-29 with real physical `8 GB RTX 3070 Ti`, `12 GB RTX 5070`, and `16 GB RTX 5080 Basalt` runs)  
**Model:** [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache 2.0 · `29.6B` dense + `2.8B` DFlash-2 drafter · `39` SWA-2048 + `13` Full Global NoPE layers · `1,048,576` max context)  
**Consolidated Machine-Readable Dataset:** [`results/master_benchmark_data.json`](./results/master_benchmark_data.json) (`4` Track A quality suites, `25` Track B speed/context runs across `8` real physical GPU tiers — zero synthetic VRAM caps)  
**Interactive Charts:** [`charts/glimmer15_benchmark_dashboard.html`](./charts/glimmer15_benchmark_dashboard.html)  
**Companion Dossiers:** [`PUBLIC_BENCHMARKS.md`](./PUBLIC_BENCHMARKS.md) · [`BENCHMARK_PLAN.md`](./BENCHMARK_PLAN.md) · [`mistral5-nano/MASTER_REPORT.md`](../mistral5-nano/MASTER_REPORT.md) · [`qwen4-35b-a3b/MASTER_REPORT.md`](../qwen4-35b-a3b/MASTER_REPORT.md)

---

## Executive Summary (The 5 Core Answers)

1. **Zero Quality Cliff Down to `7.72–9.75 GiB` (Clean-Room BF16 Packs Only — Zero Meta QAT Junk):**
   - **`Basalt STQ 3.00bpw-Attn3.50` (`9.75 GiB` GPU, `int8` KV):** **`99.39%` HumanEval (`163/164`)**, **`93.33%` AIME 2024 (`28/30`, high effort)**, **`9/9` Multi-Hop (`64K / 128K / 256K`)**, and **Breakout HTML/JS PASS** (`4,924` tok in `15.0s` @ **`340.2 tok/s`**) — `0` truncations, `0` parse errors.
   - **`ISTA-DASLab GSQ-RCO IQ3_XXS` (`9.24 GiB` GPU, `int8` KV):** **`98.17%` HumanEval (`161/164`)**, **`93.33%` AIME 2024 (`28/30`)**, **`9/9` Multi-Hop**, **Breakout PASS** (`3,594` tok @ `245.5 tok/s`).
   - **`ISTA-DASLab GSQ-RCO IQ2_XS` (`7.72 GiB` GPU, `int8` KV):** **`97.56%` HumanEval (`160/164`)**, **`9/9` Multi-Hop (`64K–256K`)**, **Breakout PASS** (`3,057` tok @ `216.0 tok/s`). At `7.72 GiB` (small enough for a 10 GB card with room to spare!), single-turn coding drops only `-0.61 pp` vs. `IQ3_XXS` while long-context retrieval stays **100%**.
   - **4-Bit KV (`sk4v4`) Retrieval Verdict:** **`6/6 (100%)` Multi-Hop PASS** (`3/3 @ 128K`, `3/3 @ 256K`) on `IQ3_XXS`, plus **4/4 Needle+3Hop PASS at `121K` (10 GB), `242K` (12 GB), and `483K` (16 GB)**. On tight 10–16 GB cards, `sk4v4` doubles usable context with **zero measured multi-hop retrieval loss** and dramatically accelerates `NInfer` deep-context decode.

2. **Real Small-Hardware Champions (`8 GB → 10 GB → 12 GB → 16 GB`):**
   - **Real 8 GB (`RTX 3070 Ti`):** **`Strata` (`IQ2_XS`, `q8_0`, hybrid 11-layer CPU+GPU FFN)** fits **`64K` context** in `7.27 GiB` VRAM, running **`4.0 tok/s`** prose / `2.2 tok/s` code / `10.1` pp @ `2K` — empirically demonstrating the dense 30B 8 GB VRAM cliff (on 8 GB GPUs, sparse MoE **Mistral 5 Nano** runs **`46–68 tok/s`**, `15×–20×` faster!).
   - **Real 10 GB (`RTX 3080 10G`):** **`NInfer-all` (`IQ2_XS`, `sk4v4`, solo)** fits **`128K` context** and holds an almost flat **`70.4 → 67.7 → 54.5 tok/s`** from `2K` to `121K` (`4/4` PASS, `1,276 → 1,080 tok/s` prefill, **`160×`** prefix cache). **`Strata` (`IQ2_XS`, `q8_0`)** doubles context to **`256K`** on 10 GB (`4/4` PASS @ `242K`, `584` pp / `6.7 tok/s` tg).
   - **Real 12 GB Ampere & Blackwell (`RTX 3080 Ti` & `RTX 5070`):**
     - **Fastest 12 GB (`256K`):** **`NInfer-all` (`IQ2_XS + DFlash`, `sk4v4`)** runs **`152.8 tok/s`** code / **`96.0 tok/s` @ `242K`** (`RTX 3080 Ti`, `4/4` PASS) and **`147.1 tok/s`** code / **`100.4 tok/s` @ `242K`** (`RTX 5070`, `162×` prefix cache, `4/4` PASS — **`4.9×–8.7×` faster** than `Strata` at `242K`). On `64K`, `NInfer int8` hits **`151.5 tok/s`** code on `RTX 5070`.
     - **Max Context & Quality on 12 GB Blackwell (`512K`!):** **`Basalt main` (`STQ 3.00`, `spec=0`, `int8 auto`)** fits **`512K`** on a real `12 GB RTX 5070` (`11.30 GiB` VRAM) with **`2,829 tok/s`** prefill @ `2K` (`49.9 tok/s` prose) and **`4/4` PASS @ `482K`** (`888` pp / `8.3` tg)! On Ampere `3080 Ti`, `NInfer IQ3_XXS solo` (`sk4v4`) fits `256K` at `67.9 → 51.9 tok/s` (`4/4` PASS).
   - **Real 16 GB Blackwell (`RTX 5080 16G`):** **`Basalt main` (`STQ 3.00`, `spec=16`, `int8 auto`)** is the undisputed 16 GB king — fitting **`512K`** in `15.03 GiB` VRAM at **`406.7 tok/s` Breakout code**, **`139.2 tok/s` prose**, **`4,084 tok/s` prefill @ `2K`**, **`203.5 tok/s` @ `32K`**, **`123.5 tok/s` @ `262K`**, and **`4/4` PASS @ `482K` (`1,484` pp / `137.3 tok/s`!)** with `99.4%` HumanEval quality! **`NInfer-all` (`IQ3_XXS + DFlash`, `sk4v4`)** is the universal 16 GB runner-up at `241.1 tok/s` code and flat `135.7 tok/s` @ `483K` (`4/4` PASS).

3. **24 GB Ampere & 32 GB Blackwell — Completely Different Engine Winners!**
   - **24 GB Ampere (`RTX 3090`):** **`Strata` (`IQ3_XXS + DFlash`, `q8_0`, `512K` fit)** crushes `NInfer-all` (`int8`) across every depth from `2K` to `483K`: **`278.8` vs. `208.9 tok/s`** code (`+33%`), **`138.1` vs. `75.8`** @ `32K` (`1.8×`), **`86.6` vs. `37.1`** @ `131K` (`2.3×`), **`50.8` vs. `19.7`** @ `262K` (`2.6×`), and **`77.6 tok/s` (`4/4` PASS) @ `483K`**. `NInfer-all` wins only if you need a full **`1,024K` (1M)** window on 24 GB. `llama.cpp` trailed at `179.8 tok/s` code / `70–79 tok/s` @ `2–32K`, and **`alesha-pro/Strata` (`sm_86`)** built cleanly with CUDA 13 but **rejects `GSQ-RCO` GGUFs** (`expected Q4_K: selector_hidden`).
   - **32 GB Blackwell (`RTX PRO 4500 Blackwell`, `1M` ctx on all 3 engines, ALL `4/4` PASS @ `965K`!):**
     - **Overall & Decode King:** **`Basalt main` (`STQ 3.00`, `int8`, `spec=16`)** — **`347.2 tok/s`** code, **`115.6`** prose, **`152.9`** @ `65K`, **`107.4`** @ `262K`, **`70.1`** @ `524K`, **`53.0 tok/s`** @ `960K`, and **`112.4 tok/s`** on `965K` Needle+3Hop (`4/4` PASS) — **`5.05×–5.79×` faster than `NInfer-all` at `960K–965K`!**
     - **Prefill King:** **`Strata` (`IQ3_XXS + DFlash`, `q8_0`)** — **`5,632 tok/s`** @ `2K` (`1.57×` vs. Basalt, `2.86×` vs. NInfer), **`4,624 tok/s`** @ `65K`, **`3,592 tok/s`** @ `131K`, **`1,682 tok/s`** @ `524K`, and **`1,048 tok/s` / `87.4 tok/s`** on `965K` Needle+3Hop (`4/4` PASS).

4. **The Deep-Context DFlash-2 Reversal Mystery — Solved Empirically (`Basalt` vs. `NInfer`):**
   - On **`NInfer-all` (`int8` KV)**, DFlash-2 turns **net-negative by `131K` context** (`-19%` @ `131K`, `-29%` @ `262K`, `-39%` @ `524K`, and **`-63%` @ `960K`**: `10.5` ON vs. `28.2 tok/s` OFF — turning `--spec none` makes NInfer **`2.69×` faster at `960K`!**).
   - On **`Basalt main` (`STQ 3.00`, `int8` KV)** on the **exact same GPU**, DFlash-2 **NEVER goes negative**: **`+471%` (`5.71×`)** on code, **`+150%`** @ `2K`, **`+109%`** @ `131K`, **`+118%`** @ `262K`, **`+67%`** @ `524K`, and still **`+57%` (`1.57×`) @ `960K`** (`53.0` vs. `33.7 tok/s`).

5. **100% Max-Context Retrieval Reliability (`20 / 20` Real-Hardware Runs Passed `4/4` Needles):**
   - Every single max-context Needle+3Hop verification across every real GPU (`10 / 12A / 12B / 16 / 24 / 32 GB`), every engine (`Basalt`, `NInfer`, `Strata`), every pack (`STQ 3.00`, `IQ3_XXS`, `IQ2_XS`), and every KV format (`int8`, `q8_0`, `q4_1`, `sk4v4`) passed **4/4 (`all_ok: True`)** — all the way up to **`965,018` tokens**.

---

## 1. Host Hardware Profiles

Every pod was fingerprinted via [`telemetry.py`](./scripts/telemetry.py) (`nvidia-smi`, `lscpu`, OMP STREAM RAM copy, cold `posix_fadvise`-evicted NVMe read):

| Tier | Physical GPU | Driver & SM | PCIe Link | CPU | Measured STREAM RAM BW | Cold NVMe Read | Billable Time & Cost |
|---|---|---|---|---|---:|---:|---|
| **`real_8gb`** | **RTX 3070 Ti** (`8,192 MiB`) | `595.91.07` (`sm_86`) | Gen3 ×16 | Core i7-8700 (6C/12T) | `22.4 GB/s` (8T) | `2,243 MB/s` | Shared Vast.ai `8 GB` box (`$0.189/hr`) |
| **`real_10gb`** | **RTX 3080** (`10,240 MiB`) | `580.95.05` (`sm_86`) | Gen4 ×16 | Ryzen 7 5700X (8C) | `19.9 GB/s` (8T) | `4,330 MB/s` | `46.7m @ $0.17/hr = $0.13` |
| **`real_12gb`** | **RTX 3080 Ti** (`12,288 MiB`) | `580.65.06` (`sm_86`) | Gen4 ×16 | Threadripper 7960X (24C) | `48.2 GB/s` (8T) | `4,525 MB/s` | `63.0m @ $0.18/hr = $0.19` |
| **`real_12gb_bw`** | **RTX 5070** (`12,227 MiB`) | `615.71.09` (`sm_120`) | Gen4 ×16 | Ryzen 5 9600X (6C/12T) | `23.9 GB/s` (8T) | `2,945 MB/s` | Shared Vast.ai `12 GB` box (`$0.189/hr`) |
| **`blackwell_16gb`** | **RTX 5080** (`16,303 MiB`) | `580.65.06` / `595.107` (`sm_120`) | Gen3 ×16 / Gen5 ×16 | EPYC 7663 / Ultra 5 | `37.3 GB/s` | `3,283 MB/s` | RunPod `$0.33` + Vast.ai `Basalt` (`$0.242/hr`) |
| **`ampere_24gb`** | **RTX 3090** (`24,576 MiB`) | `580.65.06` (`sm_86`) | Gen4 ×16 | AMD EPYC ES (32 vCPU) | `46.9 GB/s` (27T) | `2,547 MB/s` | `80.6m @ $0.22/hr = $0.30` |
| **`blackwell_32gb`** | **RTX PRO 4500 Blackwell** (`32,623 MiB`) | `595.112.07` (`sm_120`) | Gen4 ×16 (`26.0 GB/s` H2D) | EPYC 7443P (24C) | `35.9 GB/s` (8T) | `4,728 MB/s` | `358.9m @ $0.72/hr = $4.31` |

---

## 2. Track A — Clean-Room Quality Ladder & 4-Bit KV Check

Official Meta Muse Glimmer 1.5 sampling (`temperature=1.0`, `top_p=0.95`, `top_k=64`, pinned `current_date="2026-12-26"`), strict content-only final-answer grading (`to=self` reasoning never scraped), measured on `RTX PRO 4500 Blackwell`:

| Clean-Room Pack & KV | GPU Weights | Engine | **HumanEval (164, `low`)** | **AIME 2024 (30, `high`, `32K` cap)** | **Multi-Hop (`64K / 128K / 256K`)** | **Uncapped Breakout HTML/JS** | Eval Speed (`HE` / `AIME` / `Breakout`) |
|---|---:|---|---:|---:|---:|---|---|
| **`Basalt STQ 3.00-Attn3.50`** (`int8`) | `9.75 GiB` | `basalt main` (`spec16`) | **`99.39%`** (`163/164`, `1` wrong, `0` trunc, `0` err) | **`93.33%`** (`28/30`, `2` wrong, `0` trunc, `0` parse_miss, `4,991` avg tok) | **`9/9` (`100%`)** (`3/3`, `3/3`, `3/3`) | **PASS** (`4,924` tok, `386` lines, `node` OK, `15.0s`) | **`297.8` / `209.0` / `340.2 tok/s`** |
| **`GSQ-RCO-IQ3_XXS`** (`int8`) | `9.24 GiB` | `ninfer-all` (`df-auto`) | **`98.17%`** (`161/164`, `3` wrong, `0` trunc, `0` err) | **`93.33%`** (`28/30`, `2` wrong, `0` trunc, `0` parse_miss, `4,941` avg tok) | **`9/9` (`100%`)** (`3/3`, `3/3`, `3/3`) | **PASS** (`3,594` tok, `409` lines, `node` OK, `14.8s`) | `205.7` / `128.6` / `245.5 tok/s` |
| **`GSQ-RCO-IQ2_XS`** (`int8`) | **`7.72 GiB`** | `ninfer-all` (`df-auto`) | **`97.56%`** (`160/164`, `4` wrong, `0` trunc, `0` err) | *(skipped per lean plan)* | **`9/9` (`100%`)** (`3/3`, `3/3`, `3/3`) | **PASS** (`3,057` tok, `282` lines, `node` OK, `14.3s`) | `195.1` / — / `216.0 tok/s` |
| **`GSQ-RCO-IQ3_XXS`** (**`sk4v4` 4-bit KV**) | `9.24 GiB` | `ninfer-all` (`df-auto`) | *(paired to `IQ3_XXS`)* | *(paired to `IQ3_XXS`)* | **`6/6` (`100%`)** (`3/3 @ 128K`, `3/3 @ 256K`, `0` trunc) | *(paired to `IQ3_XXS`)* | — |

**Key Quality Takeaways:**
- **`Basalt STQ 3.00-Attn3.50`** is the surprise Track A winner: despite slightly higher published KLD than `STQ 3.50`, it beat `IQ3_XXS` on HumanEval (`99.39%` vs. `98.17%`), tied on AIME 2024 (`93.33%`) and Multi-Hop (`9/9`), generated the richest Breakout game (`4,924` tok), and ran **`+45%` to `+63%` faster** across every single eval!
- **`GSQ-RCO-IQ2_XS` (`7.72 GiB`)** is completely viable for `8–12 GB` cards: `97.56%` HumanEval and `9/9` Multi-Hop, with the same mild simplification pattern we observed on Mistral 5 Nano `IQ2_XXS` (Breakout dropped from `409` lines / `3,594` tok on `IQ3_XXS` to `282` lines / `3,057` tok on `IQ2_XS`).
- **`sk4v4` 4-bit KV** passed `6/6` Multi-Hop at `128K` & `256K` AND `4/4` Needle+3Hop on every tight card (`121K` / `242K` / `483K`), validating it as the default context-doubler on `10–16 GB` GPUs.

---

## 3. Track B — Complete Speed & Context Matrices (`8 GB → 32 GB` Real Physical GPUs)

All Track B tests use deterministic `temperature=0`, unique `[RUN_NONCE]` per ladder point (cold prefill, zero cache hits), honest prose (`story_500w`) + code (`breakout_3k`) workloads, Turn-2 prefix-cache timing, and `~92%` max-context 4-fact Needle+3Hop verification.

### 3A. Small-Hardware Tiers: Real `8 GB` (`RTX 3070 Ti`), `10 GB` (`RTX 3080`), & `12 GB` (`RTX 3080 Ti` + `RTX 5070`)

| Hardware Tier | Engine, Pack & KV | DFlash | Max Ctx Fit | Peak VRAM | Prose / Code (`tg`) | `2K` (`pp` / `tg`) | `32K` (`pp` / `tg`) | `65K` (`pp` / `tg`) | `131K` (`pp` / `tg`) | Max-Ctx Needle (`~92%`) | Prefix Cache |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **Real 8 GB (`3070 Ti`)** | `Strata` `IQ2_XS` (`q8_0`, 11L CPU FFN) | off | **64K** | `7.27 GiB` | `4.0` / `2.2` | `10.1` / `3.4` | — | — | — | *(CPU-bound; use MoE on 8 GB)* | — |
| **Real 10 GB (`3080`)** | **`NInfer-all` `IQ2_XS` (`sk4v4`)** | off | **128K** | `9.25 GiB` | `58.6` / `57.9` | **`1,276` / `70.4`** | **`1,247` / `68.9`** | **`1,172` / `67.7`** | **`1,080` / `54.5`** (`121K`) | **4/4 PASS @ 121K** | **`160×`** (`54.4s→0.34s`) |
| **Real 10 GB (`3080`)** | `NInfer-all` `IQ2_XS` (`int8`) | off | **64K** | `9.25 GiB` | **`58.8`** / `57.8` | `1,250` / `69.9` | `1,207` / `64.7` | `1,135` / `49.7` (`61K`) | — | **4/4 PASS @ 61K** | `118×` (`25.8s→0.22s`) |
| **Real 10 GB (`3080`)** | **`Strata` `IQ2_XS` (`q8_0`)** | off | **256K** | `9.06 GiB` | `51.0` / `52.1` | `792` / `50.0` | `771` / `28.3` | `728` / `17.7` | `669` / `9.8` | **4/4 PASS @ 242K** (`584` / `6.7`) | `96×` (`90.3s→0.94s`) |
| **Real 12 GB (`5070` BW)** | **`NInfer-all` `IQ2_XS` (`sk4v4`)** | **`df7`** | **256K** | `11.27 GiB` | **`58.5`** / **`147.1`** | `1,345` / `102.4` | `1,347` / **`120.4`** | `1,275` / **`92.5`** | `1,151` / **`93.9`** | **4/4 PASS @ 241K** (`990` / **`93.6`**; `242K`: **`100.4`**!) | **`162×`** (`51.6s→0.32s`) |
| **Real 12 GB (`5070` BW)** | `NInfer-all` `IQ2_XS` (`int8`) | `df7` | **64K** | `11.16 GiB` | `53.9` / **`151.5`** | `1,348` / `104.7` | `1,351` / `101.9` | — | — | **4/4 PASS @ 60K** (`1,290` / `80.7`) | `81×` |
| **Real 12 GB (`5070` BW)** | **`Basalt` `STQ 3.00` (`int8 auto`)** | `spec0` | **512K!** | `11.30 GiB` | `49.9` / `48.8` | **`2,829`** / `48.2` | **`2,575`** / `47.5` | **`2,274`** / `45.4` | **`1,838`** / `29.3` | **4/4 PASS @ 482K** (`888` / `8.3`; `262K`: `1,318/15.1`) | `84×` (`29.5s→0.35s`) |
| **Real 12 GB (`5070` BW)** | `Strata` `IQ2_XS` (`q8_0`) | `on` | **256K** | `11.08 GiB` | `51.1` / `142.7` | `1,611` / `73.8` | `1,648` / `28.4` | `1,506` / `23.2` | `1,267` / `11.5` | **4/4 PASS @ 241K** (`996` / `20.3`) | `32×` |
| **Real 12 GB (`3080 Ti`)** | **`NInfer-all` `IQ2_XS` (`sk4v4`)** | **df-auto** | **256K** | `11.44 GiB` | `46.2` / **`152.8`** | `1,057` / **`93.9`** | — | `1,038` / **`82.0`** | `997` / **`91.5`** | **4/4 PASS @ 242K** (`904` / **`96.0`**!) | — |
| **Real 12 GB (`3080 Ti`)** | **`NInfer-all` `IQ3_XXS` (`sk4v4`)** | off | **256K** | `11.27 GiB` | **`56.9`** / `55.8` | **`1,429`** / `67.9` | **`1,386`** / `67.0` | **`1,307`** / `54.3` | **`1,170`** / `65.0` | **4/4 PASS @ 242K** (`992` / `51.9`) | — |
| **Real 12 GB (`3080 Ti`)** | `NInfer-all` `IQ2_XS` (`int8`) | df-auto | **64K** | `11.31 GiB` | `36.8` / `125.7` | `919` / `90.5` | `912` / `59.0` | `919` / `59.2` (`61K`) | — | **4/4 PASS @ 61K** | `86×` (`33.2s→0.39s`) |
| **Real 12 GB (`3080 Ti`)** | **`Strata` `IQ2_XS` (`q8_0`)** | **on** | **256K** | `11.20 GiB` | `50.2` / `142.0` | `838` / `83.3` | `816` / `50.2` | `768` / `42.7` | `709` / `24.3` | **4/4 PASS @ 242K** (`628` / `28.6`) | `111×` (`86.6s→0.78s`) |
| **Real 12 GB (`3080 Ti`)** | `Strata` `IQ3_XXS` (`q4_1`) | off | **256K** | `11.12 GiB` | `53.1` / `51.1` | `844` / `49.4` | `818` / `44.0` | `780` / `32.9` | `730` / `27.2` | **4/4 PASS @ 242K** (`490` / `25.1`) | **`132×`** (`84.4s→0.64s`) |

### 3B. Mid-Range & Workstation Tiers: Real `16 GB` (`RTX 5080`), Real `24 GB` (`RTX 3090`), & Real `32 GB` (`RTX PRO 4500 Blackwell`)

| Hardware Tier | Engine, Pack & KV | DFlash | Max Ctx Fit | Peak VRAM | Prose / Code (`tg`) | `2K` (`pp` / `tg`) | `65K` (`pp` / `tg`) | `131K` (`pp` / `tg`) | `262K` (`pp` / `tg`) | `524K` (`pp` / `tg`) | Max-Ctx Needle (`~92%`) | Prefix Cache |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **Real 16 GB (`RTX 5080`)** | **`Basalt` `STQ 3.00` (`int8 auto`)** | **`spec16`** | **512K** | `15.03 GiB` | **`139.2` / `406.7`** | **`4,084` / `163.1`** | **`3,532` / `145.2`** | **`2,904` / `146.6`** | **`2,140` / `123.5`** | — | **4/4 PASS @ 482K** (**`1,484` / `137.3`**!) | `84×` (`20.1s→0.24s`) |
| **Real 16 GB (`RTX 5080`)** | **`NInfer-all` `IQ3_XXS` (`sk4v4`)** | **`df7`** | **512K** | `14.47 GiB` | `87.8` / `241.1` | `2,236` / `154.0` | `2,180` / `134.3` | `1,975` / `138.1` | `1,662` / **`135.3`** | — | **4/4 PASS @ 483K** (`1,285` / `135.7`) | — |
| **Real 16 GB (`RTX 5080`)** | `NInfer-all` `IQ3_XXS` (`int8`) | `df7` | **256K** | `14.80 GiB` | **`91.5`** / `235.0` | `2,260` / `144.1` | `2,165` / `74.4` | `1,919` / `82.3` | — | — | **4/4 PASS @ 242K** (`1,618` / `86.2`) | **`137×`** (`30.4s→0.22s`) |
| **Real 16 GB (`RTX 5080`)** | `Strata` `IQ3_XXS` (`q8_0`) | `on` | **512K** | `14.83 GiB` | `76.6` / `223.0` | **`2,784`** / `116.3` | **`2,560`** / `41.9` | **`2,213`** / `21.8` | **`1,734`** / `18.6` | — | **4/4 PASS @ 483K** (`1,269` / `25.6`) | `34×` (`25.9s→0.76s`) |
| **Real 24 GB (`RTX 3090`)** | **`Strata` `IQ3_XXS` (`q8_0`)** | **`on`** | **512K** | `22.78 GiB` | **`75.2` / `278.8`** | `1,429` / **`125.6`** | `1,343` / **`80.2`** | **`1,289` / `86.6`** | **`1,030` / `50.8`** | — | **4/4 PASS @ 483K** (`797` / **`77.6`**!) | **`107×`** (`49.2s→0.46s`) |
| **Real 24 GB (`RTX 3090`)** | **`NInfer-all` `IQ3_XXS` (`int8`)** | `df-auto` | **1,024K** | `22.06 GiB` | `55.2` / `208.9` | **`1,431`** / `91.9` | `1,397` / `75.8` (`32K`) | `1,128` / `37.1` | `892` / `19.7` | `653` / `12.9` | *(stopped at 524K)* | — |
| **Real 24 GB (`RTX 3090`)** | `llama.cpp` `IQ3_XXS` (`q8_0`) | `df15` | 64K (base) | `12.88 GiB` | `47.0` / `179.8` | `1,258` / `70.4` | `1,271` / `79.0` (`32K`) | — | — | — | *(1-row baseline)* | — |
| **Real 32 GB (`PRO 4500`)** | **`Basalt` `STQ 3.00` (`int8`)** | **`spec16`** | **1,024K** | **`20.50 GiB`** | **`115.6` / `347.2`** | `3,586` / **`151.2`** | `3,225` / **`152.9`** | `2,769` / **`113.3`** | `2,167` / **`107.4`** | `1,515` / **`70.1`** | **4/4 PASS @ 965K** (`1,009` / **`112.4`**!) | `88×` (`21.8s→0.25s`) |
| **Real 32 GB (`PRO 4500`)** | `Basalt` `STQ 3.00` (`int8`) | `off` | **1,024K** | `18.04 GiB` | `61.6` / `60.8` | `3,574` / `60.4` | — | `2,779` / `54.1` | `2,184` / `49.2` | `1,525` / `41.9` | `960K`: `1,015` / `33.7` | — |
| **Real 32 GB (`PRO 4500`)** | **`Strata` `IQ3_XXS` (`q8_0`)** | **`on`** | **1,024K** | `25.64 GiB` | `74.7` / `272.7` | **`5,632`** / `100.8` | **`4,624`** / `101.1` | **`3,592`** / `67.7` | **`2,603`** / `67.4` | **`1,682`** / `59.1` | **4/4 PASS @ 965K** (**`1,048`** / `87.4`) | `35×` (`14.5s→0.41s`) |
| **Real 32 GB (`PRO 4500`)** | `NInfer-all` `IQ3_XXS` (`int8`) | `df-auto` | **1,024K** | `24.63 GiB` | `76.3` / `253.2` | `1,970` / `122.5` | `1,848` / `66.7` | `1,633` / `50.1` | `1,320` / `36.8` | `956` / `24.1` | **4/4 PASS @ 965K** (`655` / `19.4`) | **`142×`** (`35.7s→0.25s`) |
| **Real 32 GB (`PRO 4500`)** | `NInfer-all` `IQ3_XXS` (`int8`) | `off` | **1,024K** | `22.46 GiB` | `62.3` / `61.5` | `1,985` / `75.2` | — | `1,631` / `61.7` | `1,319` / `52.1` | `957` / `39.5` | `960K`: `657` / `28.2` | — |

---

## 4. Deep-Context DFlash-2 Reversal — `Basalt` vs. `NInfer-all` (Same 32 GB Blackwell GPU)

| Workload / Context Depth | `NInfer` (`int8`, DF ON) | `NInfer` (`int8`, DF OFF) | **`NInfer` DFlash Gain** | `Basalt` (`int8`, `spec=16`) | `Basalt` (`int8`, `spec=0`) | **`Basalt` DFlash Gain** |
|---|---:|---:|---:|---:|---:|---:|
| **`breakout_3k` (code)** | `253.2 tok/s` | `61.5 tok/s` | **`+312%` (`4.12×`)** | **`347.2 tok/s`** | `60.8 tok/s` | **`+471%` (`5.71×`)** |
| **`story_500w` (prose)** | `76.3 tok/s` | `62.3 tok/s` | `+22%` (`1.22×`) | **`115.6 tok/s`** | `61.6 tok/s` | **`+88%` (`1.88×`)** |
| **`2K` cold ladder** | `122.5 tok/s` | `75.2 tok/s` | `+63%` (`1.63×`) | **`151.2 tok/s`** | `60.4 tok/s` | **`+150%` (`2.50×`)** |
| **`131K` cold ladder** | `50.1 tok/s` | **`61.7 tok/s`** | **`-19%` (REVERSED)** | **`113.3 tok/s`** | `54.1 tok/s` | **`+109%` (`2.09×`)** |
| **`262K` cold ladder** | `36.8 tok/s` | **`52.1 tok/s`** | **`-29%` (REVERSED)** | **`107.4 tok/s`** | `49.2 tok/s` | **`+118%` (`2.18×`)** |
| **`524K` cold ladder** | `24.1 tok/s` | **`39.5 tok/s`** | **`-39%` (REVERSED)** | **`70.1 tok/s`** | `41.9 tok/s` | **`+67%` (`1.67×`)** |
| **`960K` cold ladder** | `10.5 tok/s` | **`28.2 tok/s`** | **`-63%` (`2.69×` slower!)** | **`53.0 tok/s`** | `33.7 tok/s` | **`+57%` (`1.57×`)** |

**Actionable Rule:**
- On **`Basalt` (Blackwell)**, **ALWAYS keep `--spec 16` ON** — it stays `1.57×–5.71×` faster all the way to 1M tokens.
- On **`NInfer-all` with `int8` KV**, use `--spec dflash2` for short/coding sessions (`≤64K`), and **switch to `--spec none` (or `--kv-dtype sk4v4`, which cuts global KV read bandwidth in half and kept `NInfer` at `135.7 tok/s` at `483K` on 16 GB!)** for deep `≥128K` context work.

---

## 5. 3-Way Local Showdown: Muse Glimmer 1.5 30B vs. Mistral 5 Nano vs. Qwen4-35B-A3B

Combining our directly measured benchmarks from this suite and [`mistral5-nano/MASTER_REPORT.md`](../mistral5-nano/MASTER_REPORT.md) with primary-source AA v5.0.2 scores ([`PUBLIC_BENCHMARKS.md`](./PUBLIC_BENCHMARKS.md)):

| Dimension | **Muse Glimmer 1.5 30B** (Dense 30B) | **Mistral 5 Nano** (`95B-A7B` MoE) | **Qwen4-35B-A3B** (MoE + Engram) |
|---|---|---|---|
| **AA v5.0.2 / DeepSWE v1.1** | **34** / **74.1%** *(66K tok/task)* | **35.6** / **70.8%** | 24.7–25 / 63.0% *(205K tok/task)* |
| **Our Track A (`HumanEval` / `AIME 2024` / `256K MH`)** | **`99.4%` (`STQ 3.00`) / `93.3%` / `9/9`** | **`97.6–98.2%` / `97.8–98.9%` / `9/9`** | **`94.5–95.1%` / `93.3–94.4%` / `6/6` (`126K`)** *(see [`qwen4-35b-a3b/MASTER_REPORT.md`](../qwen4-35b-a3b/MASTER_REPORT.md))* |
| **Total Disk + RAM Footprint** | **`10–15 GB` total (ONLY `16 GB` RAM needed!)** | **`32–59 GB`** *(needs `32–64 GB` RAM or fast NVMe)* | `~20–35 GB` |
| **8 GB GPU (`RTX 3070 Ti`)** | `4.0` prose / `2.2` code (`Strata`, `64K`, hybrid CPU FFN) | **`66.8–68.0` prose / `50.3` code (`Strata IQ2_S`) · `256K` (`IQ3_S`)** | **`97 tok/s` (`Strata Compact v3`, `3070`)** |
| **10 GB GPU (`RTX 3080 10G`)** | **`70.4 → 54.5 tok/s`** up to **`128K`** (`NInfer sk4v4`); **`256K`** on `Strata` | *(See 8 GB / 12 GB)* | — |
| **12 GB GPU (`RTX 3080 Ti` / `5070`)** | **`147–153 tok/s` code, `96–100 tok/s` @ `242K`** (`NInfer sk4v4`); **`512K` fit** (`Basalt 5070`) | **`60.8` prose / `71.3` @ 2K** (`Strata IQ2_S 5070`); **`39–43 tok/s` lossless `256K`** (`NInfer 3060`) | `195 tok/s` (`Strata Compact v3`) · **`316` C=4 (`Basalt 5070`)** |
| **16 GB GPU (`RTX 5080 16G`)** | **`406.7 tok/s` code, `137.3 tok/s` @ `482K` (`512K` fit!)** (`Basalt STQ 3.00`) | **`197.5` prose / `173` code** (`Strata IQ3_S`); **`104 → 69 tok/s` lossless `1M`** (`NInfer`) | `81 tok/s` (`Ada`) / `439` C=4 (`Basalt`) |
| **24 GB GPU (`RTX 3090` / `4090`)** | **`278.8 tok/s` code, `77.6 tok/s` @ `483K`** (`Strata 3090`); **`1M` fit** (`NInfer`) | `175–232 tok/s` (`Strata` / `Basalt 4090`, `1M` fit) | — |
| **32 GB Blackwell (`PRO 4500` / `5090`)** | **`347.2 tok/s` code, `112.4 tok/s` @ `965K`** (`Basalt PRO 4500`); **`5,632 tok/s` pp** (`Strata`) | `384–495 tok/s` (`Basalt 5090`), **`17,240 tok/s` pp** (sparse DSA!) | — |
| **Where Each Model Wins** | **#1 for `10–16 GB` GPUs & `16–32 GB` RAM rigs** (100% VRAM-resident, massive DFlash-2 coding bursts, no 64 GB RAM tax, native video+image) | **#1 for `8 GB` GPUs with `32–64 GB` RAM, or `≥512K` prefill speed** (sparse DSA prefill is `5–10×` faster past `256K`, higher AIME ceiling) | **Ultra-fast MoE when `3B` active matters on CPU/Apple Silicon** (trails both on AA v5.0.2 by `~10` pts) |

---

## 6. Optimal Copy-Paste Home-Lab Recipes

| Your Hardware | Best Engine & Pack | Measured Speed & Ctx | Copy-Paste Launch Command |
|---|---|---|---|
| **32 GB Blackwell** (`RTX 5090` / `PRO 4500`) | **`Basalt main` `STQ 3.00-Attn3.50` (`int8`, `spec=16`)** *(or `Strata IQ3_XXS` if you prioritize `5.6K tok/s` prefill)* | **`347 tok/s` code · `112 tok/s` @ `965K` · `1M` ctx · `99.4%` HE** | `basalt serve Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt --kv int8 --spec 16 --max-context 1048576` |
| **16 GB Blackwell** (`RTX 5080` / `5070 Ti`) | **`Basalt main` `STQ 3.00-Attn3.50` (`int8 auto`, `spec=16`)** *(or `NInfer IQ3_XXS sk4v4` on non-Blackwell)* | **`406.7 tok/s` code · `137.3 tok/s` @ `482K` · `512K` ctx · `99.4%` HE** | `basalt serve Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt --kv int8 --kv-resident auto --spec 16 --max-context 524288` |
| **24 GB Ampere / Ada** (`RTX 3090` / `4090` / `A5000`) | **`Strata` `GSQ-RCO-IQ3_XXS` (`q8_0`, DFlash ON)** *(switch to `NInfer --spec none` for `1M` ctx)* | **`279 tok/s` code · `87 tok/s` @ `131K` · `78 tok/s` @ `483K` · `512K` ctx** | `strata launch --family glimmer --model GSQ-RCO-IQ3_XXS --context 512k --kv q8_0 --draft on --vision off` |
| **12 GB Ampere / Blackwell** (`RTX 3080 Ti` / `5070`) | **Fastest (`256K`): `NInfer` `IQ2_XS` (`sk4v4`, `dflash2`)** · **Max Ctx (`512K` BW): `Basalt` `STQ 3.00` (`spec=0`)** | **`147–153 tok/s` code · `96–100 tok/s` @ `242K` · `256K` ctx** · *(`Basalt 5070`: `512K` fit, `2.8K` pp, `4/4` @ `482K`)* | `ninfer-serve WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS-NInfer-all --max-context 262144 --kv-dtype sk4v4 --embedding-residency host --spec dflash2` |
| **10 GB GPU** (`RTX 3080 10G`) | **Speed (`128K`): `NInfer` `IQ2_XS` (`sk4v4`, solo)** · **Max Ctx (`256K`): `Strata` `IQ2_XS` (`q8_0`, solo)** | **`70 → 55 tok/s` @ `2K–121K` (`128K`)** · *(`Strata`: `256K` fit, `51 tok/s` short → `7 tok/s` @ `242K`)* | `ninfer-serve WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS-NInfer-all --max-context 131072 --kv-dtype sk4v4 --embedding-residency host --spec none` |

---

## 7. RunPod Cost & Zero-Pod Hygiene Audit

- **Active RunPod Pods:** `python3 scripts/runpod_ctl.py verify-zero` confirmed **`Matching active pods: []`** (zero active pods).
- **Scheduled 15-Min Watcher:** Deleted cleanly (`deleted: true` on `glimmer15-15m-gpu-watcher-v1`).
- **Exact Completed-Run Spend (`5` pods):**
  - `real_10gb` (`RTX 3080`, `ddjsfhe1r6djnv`, `46.7 min @ $0.17/hr`): **`$0.13`**
  - `real_12gb` (`RTX 3080 Ti`, `gta4gv4nk1ygmz`, `63.0 min @ $0.18/hr`): **`$0.19`**
  - `blackwell_16gb` (`RTX 5080`, `xylmvg8upttapt`, `51.4 min @ $0.39/hr`): **`$0.33`**
  - `ampere_24gb` (`RTX 3090`, `r1pwhzclhde1by`, `80.6 min @ $0.22/hr`): **`$0.30`**
  - `blackwell_32gb` (`RTX PRO 4500`, `mefaovmv9nslup`, `358.9 min @ $0.72/hr`, Track A + 1M ctx): **`$4.31`**
  - **Completed Runs Subtotal:** **`$5.26`**
- **Aborted / Diagnostic Pods (transparent accounting):**
  - Pre-restart pods (`eqtet2666clayq` ~9m `$0.03`, `mjt7ailjn3ol88` ~9m `$0.11`, crash-looping `fb3ixv83hm8n5d` ~3m `$0.01`), `nvml.h` fix pod (`djwr32qkg9ciw3` 8.5m `$0.05`), and defective CUDA-0 RTX 5090 host (`6ephesexhz8qtd` 41m `$0.47`) → **`~$0.67`**
- **Grand Total RunPod Spend (All Runs + Overhead):** **`~$5.93`** (cleanly within our `$6.00` budget).
