# Qwen4-35B-A3B Engine & Compression Shootout: `Strata` vs. `llama.cpp` vs. `Basalt` (8 GB → 48 GB)

**Measured:** December 24, 2026 · **Strata:** `v0.2.41` (engine `0.1.93`) · **`llama.cpp`:** commit `dd3417bdc` · **Model:** `strata-engine/Qwen4-35B-A3B-Strata` (`Compact v2`, `Compact v3`, `Balanced v3`) & `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M`, `UD-IQ4_XS`)  
**Zero Strata/Qwen4 RunPod pods remaining** (all 7 pods terminated and verified via `DELETE /v2/pods/{id}` → `HTTP 204`).

---

## 1. Executive Summary

1. **The Hugging Face README (`v2`) vs. Actual Install (`v3`) Bombshell:**  
   The HF README for `strata-engine/Qwen4-35B-A3B-Strata` still lists `v2` pack sizes (`Compact` = **11.49 GB**, `Balanced` = **22.64 GB**). Current Strata (`v0.2.41` / `0.1.93`) silently pins **`v3` QAT** packs (`Compact v3` = **15.26 GB**, `Balanced v3` = **24.87 GB**, plus `PLE-Q4.gguf` `11.52 GB` + `MTP` `0.38 GB`). Our accuracy shootout proves **why**:
   - **`Compact v2` (11.49 GB)** collapses on multi-step reasoning: **`38.89%`** on AIME 2024 `avg@3` (`11.67/30`, `0/90` truncated) and **`86.59%`** on HumanEval (`142/164`) — even though it still aces `6/6` on 126K Multi-Hop retrieval and writes valid Breakout HTML.
   - **`Compact v3` (15.26 GB)** restores **+44.4 percentage points on AIME (`83.33%`, `25.0/30`, `0/90` trunc)** and matches 4-bit on HumanEval (**`93.29%`**, `153/164`) — while running at **`97.1 tok/s` on a real 8 GB RTX 3070** and **`195.1 tok/s` on a real 12 GB RTX 3080 Ti**.
   - **`Balanced v3` (24.87 GB)** effectively **ties full 4-bit `UD-Q4_K_M`**: **`94.51%`** HumanEval (`155/164`), **`94.44%`** AIME 2024 `avg@3` (`28.33/30`: `27`, `29`, `29`, `0/90` trunc), and **`6/6`** 126K Multi-Hop — at **`1.7×` faster HumanEval throughput** (`454` vs. `269 tok/s`).
2. **Strata Shatters the Old "24 GB Floor" — With Important PCIe & Context Caveats:**  
   Under `llama.cpp`, 24 GB VRAM was the hard floor for true GPU speed (`16 GB` stalled at `25.7–80.6 tok/s`, capped at 32K). Under **Strata `Compact v3`**, even a real **8 GB `RTX 3070`** delivers **`97.1 tok/s` Breakout / `64.3 tok/s` @ 29K / `2,776 tok/s` read** (beating the Mac mini M4 Pro by **1.5× on decode and 5× on prefill**), and a real **12 GB `RTX 3080 Ti`** delivers **`195.1 tok/s` Breakout / `94.8 tok/s` @ 29K**.
3. **Engine vs. Quantization Isolated (Same GGUF, Same `RTX 4090` PCIe 4 Host):**  
   Running the *exact same* Unsloth `UD-IQ4_XS` GGUF on the *exact same* PCIe 4 `RTX 4090`, Strata beats `llama.cpp` by **+45.5% on Breakout (`353.1` vs. `242.7 tok/s`)**, **+48% on prose (`199.2` vs. `134.5`)**, and **+89% at 100K deep decode (`240.2` vs. `127.0`)** — surpassing our Dec 17 €16,000 `RTX PRO 6000` on `llama.cpp` (`297–333 tok/s`).
4. **Why Engines Differ by 5×–30× (`llama.cpp` vs. `Strata` vs. `Basalt`):**  
   Each engine solves a completely different layer of Qwen4-35B-A3B's MoE + PLE bottleneck — detailed in Section 2 below.

---

## 2. Why There Is a Massive Performance Gap Between Engines (`llama.cpp` vs. `Strata` vs. `Basalt`)

`Qwen4-35B-A3B` is uniquely sensitive to engine design because it packs **56.4B total parameters** (35B MoE backbone with only ~3B active/token + **11.5 GB Per-Layer Embedding / N-Gram table** + hybrid DeltaNet/full-attention layers). Running it across `llama.cpp`, `Strata`, and `Basalt` produces **2× to 30× speed gaps on the exact same GPU** for five concrete architectural reasons:

```mermaid
flowchart LR
    subgraph L["llama.cpp (Universal Baseline: CPU/Mac/30-50 Series)"]
        L1["Static Layer-Coarse Offload (-ncmoe N)"]
        L2["Spilled layers execute on CPU RAM BW"]
        L3["Standard GGUF Q4 / IQ4 + MTP 3"]
        L1 --> L2 --> L3
    end

    subgraph S["Strata v0.2.41 (CUDA 30/40/50 Series)"]
        S1["Per-Expert Dynamic VRAM LRU Cache"]
        S2["profile.bin Hot-Expert Pre-Placement + O_DIRECT PLE"]
        S3["v3 QAT 2.5-3.5bpw Packs + MTP + N-Gram Lookup"]
        S1 --> S2 --> S3
    end

    subgraph B["Basalt v0.11 (Blackwell sm_120/121 Only)"]
        B1["Native Hardware NVFP4 Tensor Cores (sm_120)"]
        B2["VRAM/RAM Expert Cache + Elastic INT8/NVFP4 KV"]
        B3["DFlash 2 Block-Diffusion Drafter + Suffix Drafting (dL ~6.9)"]
        B1 --> B2 --> B3
    end

    L -- "+45% to +89% same-GGUF (24GB)\n+3x to +8x on 8-12GB" --> S
    S -- "+2x to +4x on Blackwell 50-series\n(sm_120 FP4 + DFlash 2)" --> B
```

### The 5 Architectural Causes of the Gap

| Bottleneck / Mechanism | `llama.cpp` (`dd3417bdc`) | `Strata` (`v0.2.41` / `0.1.93`) | `Basalt` (`v0.11.0`, Blackwell only) | Practical Impact |
|---|---|---|---|---|
| **1. VRAM Overflow Strategy (8–16 GB)** | **Static whole-layer offload (`-ncmoe N`)**: entire MoE layers (`10–12` of `40` on 16 GB; `20–32` on 8–12 GB) run on **host CPU**, capping GPU util at 12–71%. | **Dynamic per-expert GPU LRU cache (`--expert-cache auto`)**: keeps the hottest individual routed experts in VRAM across *all* 40 layers, streaming only cold misses over PCIe. | **Per-expert VRAM cache + dual-bus DDR5/PCIe tiering**, keeping dense/attention & hot experts on GPU while streaming cold misses. | Eliminates the 16 GB CPU cliff on high-PCIe cards (`195 tok/s` on 12 GB `3080 Ti`), *provided* PCIe isn't choked (`Gen 4 ×16` beats `Gen 3` / `×8` massively!). |
| **2. Hot-Expert Profiling & PLE I/O** | PLE (`11.5 GB`) lives in host RAM via `mmap`; no per-expert placement profile. | Ships pre-calibrated **`profile.bin`** hot-expert tables + **`--ple-io direct`** (`O_DIRECT` streaming) + fused CUDA MoE kernels. | Reads `IQ4_NL` PLE directly from NVMe or RAM (`--ple-io ram`) with calibrated expert placement. | Explains why `Strata UD-IQ4_XS` (no `profile.bin`) started cold at `1,701–4,855 tok/s` prefill before jumping to **`9,408 tok/s`** warm, while `Compact v3` started hot at `7,177–8,647 tok/s`. |
| **3. Quantization & Hardware Math** | Generic GGUF `UD-Q4_K_M` (`23.7 GB`) / `UD-IQ4_XS` (`20.5 GB`) dequantized in software kernels. | Mixed-bit **QAT `v3` packs** (`Compact v3` = `15.26 GB`, `Balanced v3` = `24.87 GB`) shrink both VRAM footprint and memory-bandwidth bytes per token. | **Native Blackwell `sm_120` hardware `NVFP4` Tensor Cores** (E2M1 + UE4M3 block scales, calibrated with GPTQ error feedback) + int8 dense projections. | Native `sm_120` FP4 hardware gives Blackwell 50-series **2×–3×** raw step speed over software 4-bit dequant on Ampere/Ada — *but does not run on RTX 30/40 series or Mac*. |
| **4. Speculative Decoding Multiplier** | **MTP 3** (`--spec-draft-n-max 3`): up to **3** sequential draft tokens/step (~`1.5×–1.8×` on code, hurts prose on Mac). | **MTP (`--spec 3`) + Prompt/Suffix Lookup (`--lookup-max-t 12`)**: still drafts up to 12 lookup tokens even with `--mtp off` (`39–59%` accept on Breakout!). | **DFlash 2 parallel block-diffusion drafter** (8-token parallel blocks, `dL ≈ 2.1–2.4` prose, **`6.8–7.0` structured**) + lossless suffix drafting (`--suffix-draft`). | On structured code/JSON, `DFlash 2` (`~6.9` accepted tok/step) multiplies raw GPU step speed by **~3×–4×** over `llama.cpp` MTP 3 and **~2×** over Strata MTP! |
| **5. KV Cache & Long-Context Scaling** | Static `--ctx-size` reservation (`q8_0` / `f16` KV); 16 GB cards OOM past `32K`. | Dynamic **`--kv-grow` + `int8` KV**; runs **`128K`** even on a 16 GB `RTX 2000 Ada` (`100K` Needle in `49 s`) and keeps `243 tok/s` @ `100K` on 4090 (+89% vs `llama.cpp`). | **Elastic `int8` / `NVFP4` KV** (FWHT-256 rotated FP4 KV) with checkpointed prompt caching (`66K–256K+` on 12–16 GB). | On 16 GB `RTX 2000 Ada`, `--context 128k` shrunk Strata's expert cache enough that `llama.cpp -ncmoe 12` (`32K`) beat it on decode (`80.6` vs `40.1`), while Strata doubled prefill and unlocked 100K context! |

> **Critical Takeaway for Readers:** Comparing a `llama.cpp` number on an RTX 4090 directly against a `Basalt` number on an RTX 5080 is **not** a GPU hardware comparison — it is comparing three completely different inference architectures (`static CPU layer offload + MTP 3` vs. `per-expert VRAM cache + QAT v3` vs. `Blackwell hardware NVFP4 + DFlash 2 block drafting`).

---

## 3. Accuracy Shootout (`RTX 6000 Ada` 48 GB, Fixed Audit-Clean Harness)

**Host:** Secure `NVIDIA RTX 6000 Ada Generation` (48 GB), Dual `AMD EPYC 9354` (128t), `442.1 GB/s` STREAM Triad.  
**Methodology (fixing all Dec 17 audit issues):**
- **HumanEval (164 tasks):** Thinking OFF, `temp=0`, `max_tokens=4096` (0 truncations across all 656 runs), real Python unit-test execution.
- **AIME 2024 (30 tasks × 3 seeds `[42, 43, 44]` = 90 runs/model):** Official Qwen4/Strata thinking settings (`temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`), `effort=high`, **`max_tokens=32768`**, strict `content`-only `\boxed{}` extraction (never scraping truncated `reasoning_content`), explicitly separating `correct / wrong_finished / truncated`.
- **64K & 126K Multi-Hop (6 trials/model):** True random non-patterned integers (fixing Audit M3's `+19` progression), `effort=low`, `temp=1.0`, strict `RESULT: <CODE> | <SUM>` parser.
- **Breakout HTML/JS:** Exact 93-token prompt, `temp=0`, `max_tokens=16384`, verified with `node --check` and closing `</html>`.

| Variant | Weight Size (excl. 11.5 GB PLE) | HumanEval (164, `temp=0`) | AIME 2024 `avg@3` (`32K / temp=1.0`) | Per-Seed AIME (`42 / 43 / 44`) | Wrong / Truncated | Avg AIME Tok | 64K & 126K Multi-Hop | Uncapped Breakout (`node --check`) |
|---|---:|---:|---:|---|---:|---:|---:|---|
| **`Strata Compact v2`** *(HF README)* | 11.49 GB | **142/164 (`86.59%`)** @ `487.4 tok/s` | **11.67/30 (`38.89%`)** | `11 / 13 / 11` | `55` wrong · **`0` trunc** | — | **6/6 (`100%`)** (`8.2–9.1K` read) | ✓ (`279`L, `2,367` tok @ `337.9`) |
| **`Strata Compact v3`** *(Current default)* | 15.26 GB | **153/164 (`93.29%`)** @ `483.4 tok/s` | **25.00/30 (`83.33%`)** | `26 / 23 / 26` | `15` wrong · **`0` trunc** | `6,846` @ `267.0` | **5/6 (`83.3%`)** *(3/3 @ 126K)* | ✓ (`400`L, `3,972` tok @ `339.4`) |
| **`Strata Balanced v3`** | 24.87 GB | **155/164 (`94.51%`)** @ `454.3 tok/s` | **28.33/30 (`94.44%`)** | `27 / 29 / 29` | `5` wrong · **`0` trunc** | `5,676` @ `253.8` | **6/6 (`100%`)** (`7.3–7.9K` read) | ✓ (`661`L, `5,654` tok @ `321.2`) |
| **`llama.cpp UD-Q4_K_M`** *(same pod)* | 23.66 GB | **156/164 (`95.12%`)** @ `268.7 tok/s` | **`28.00/30` (`93.33%` avg@2)** *(75/80 = `93.75%` incl. partial `s44`)* | `27 / 29 / 19 of 20*` | `1` wrong · `4` trunc *(of 80)* | — | *(6/6 on Dec 17)* | *(✓ `416`L on Dec 17)* |
| *Prior Dec 17 `BF16` (PRO 6000, clipped)* | *112.8 GB* | *154/164 (`93.90%`)* | *`24/30` (`80.0%`, clipped @ `6144` → `23/23 = 100%` finished)* | *`temp=0` single seed* | *`0` wrong · `7` trunc (C1)* | *`2,774` (clipped)* | *6/6 (`100%`)* | *✓ (`809`L, `33.9 s`)* |

*\*`llama.cpp UD-Q4_K_M` completed HumanEval (164/164) and 80/90 AIME runs (`s42: 27/30`, `s43: 29/30`, `s44: 19/20`) before the run host stopped; verbatim logs are archived in [`results/strata/accuracy/raw/`](./results/strata/accuracy/raw/).*

**Key Accuracy Insights:**
- **`Compact v2` (11.49 GB) should be avoided for reasoning:** Despite passing `6/6` on 126K Multi-Hop and generating working Breakout HTML, it loses **−6.7 to −8.5 pts on HumanEval** and **−55.6 pts on AIME 2024** (`38.9%`), making basic arithmetic errors (`41×89=3659`) and looping to 25K tokens.
- **`Compact v3` (15.26 GB) is the genuine 8–12 GB sweet spot:** `+44.4 pts` on AIME (`83.33%`) and `93.29%` HumanEval (`0` truncations). Its sole Multi-Hop miss (`64K #1`) still located all 6 hidden numbers (`6nums=True`) and it aced `3/3` at `126K`.
- **`Balanced v3` (24.87 GB) achieves 4-bit parity at Strata speed:** `94.51%` HumanEval, **`94.44%` AIME 2024** (`29/30` on 2 of 3 seeds, `0/90` truncations), `6/6` Multi-Hop, and **1.69× faster HumanEval** than `llama.cpp UD-Q4_K_M`.
- **Audit C1 Vindicated:** Lifting the `6,144`-token cap to `32,768` + official `temp=1.0` jumped `UD-Q4_K_M` AIME 2024 from the artificially clipped `80.0%` (`24/30`) straight to **`93.3–93.8%`** (only 1 genuine wrong finished answer out of 80 runs!).

---

## 4. Speed, Prefill & Offload Benchmarks (8 GB → 12 GB → 16 GB → 24 GB)

Every single speed run below was verified programmatically via [`summarize_strata.py`](./scripts/strata/summarize_strata.py): **`cache_n == 0`** (zero prompt-cache hits across all 403 speed rows), **`0.0 GB` host swap**, and **active-only GPU power** (`gpu_util_pct > 5`, filtering out server startup/load idle samples).

### 4a. Real Physical GPUs Head-to-Head (`MTP ON` / `MTP 3` Primary Comparison)

| Physical GPU & Host | Engine & Pack | Ctx | Breakout 3K (`acc%`) | Story (Prose) | 8K Read / Write | Prefill Scaling (`8K → Max`) | Deep Decode (`29K / 100K`) | Needle 3/3 (TTFT) | Active Power (Med / Max) | Peak VRAM / RAM |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **RTX 3070 (8 GB)** · Comm · PCIe 4 ×8 · EPYC 7B12 (`20.5 GB/s`) | **`Strata Compact v3`** | 32K | **`97.1`** (`93%`) | `49.0` | `2,721 / 69.8` | `2,718 → 2,776` (29K) | **`64.3`** | 29K ✓ (`10.4 s`) · HE10 `10/10` | `150 / 210 W` (`99%`) | `7.21 GiB` / `34.5 G` |
| **RTX 3070 (8 GB)** · *(same pod, MTP OFF)* | `Strata Compact v3` | 32K | `66.1` (`59%`) | `41.0` | `2,574 / 54.5` | `2,736 → 2,815` (29K) | `51.2` | 29K ✓ (`10.5 s`) | `152 / 212 W` (`98%`) | `7.19 GiB` / `28.8 G` |
| **RTX 3070 (8 GB)** · *(same pod — thrash bug!)* | `Strata Compact v2` | 32K | `56.6` (`93%`) | `12.2` | `2,397 / 25.6` | `2,491 → 2,757` (29K) | `14.4` | 29K ✓ (`10.9 s`) | **`79 / 207 W`** (`100%`) | `7.20 GiB` / `46.2 G` |
| **RTX 3080 Ti (12 GB)** · Comm · PCIe 4 ×16 · EPYC 7663 (`63.3 GB/s`) | **`Strata Compact v3`** | 32K | **`195.1`** (`93%`) | `60.6` | `2,442 / 90.0` | `2,443 → 2,375` (29K) | **`94.8`** | 29K ✓ (`12.5 s`) · HE10 `10/10` | `249 / 298 W` (`97%`) | `11.15 GiB` / `25.1 G` |
| **RTX 3080 Ti (12 GB)** · *(same pod, MTP OFF)* | `Strata Compact v3` | 32K | `120.8` (`45%`) | `63.0` | `2,530 / 74.8` | `2,607 → 2,513` (29K) | `73.9` | 29K ✓ (`11.4 s`) | `248 / 296 W` (`96%`) | `11.12 GiB` / `24.2 G` |
| **RTX 3080 Ti (12 GB)** · *(same pod)* | `Strata Compact v2` | 32K | `215.6` (`91%`) | `105.8` | `4,179 / 123.2` | `4,200 → 4,440` (29K) | `130.6` | 29K ✓ (`6.6 s`) | `290 / 296 W` (`98%`) | `11.14 GiB` / `22.9 G` |
| **RTX A4000 (15 GiB ECC)** · Sec · **PCIe 3 ×16** · Xeon 6133 | `Strata Compact v3` | 32K | `46.0` (`93%`) | `20.7` | `2,068 / 25.5` | `2,206 → 2,313` (29K) | `29.0` | 29K ✓ (`12.8 s`) | `121 / 138 W` (`100%`) | `13.93 GiB` / `53.6 G` |
| **RTX A4000 (15 GiB ECC)** · *(same pod — fits VRAM)* | `Strata Compact v2` | 32K | `116.1` (`90%`) | `73.1` | `1,935 / 64.5` | `1,946 → 2,068` (29K) | `76.3` | 29K ✓ (`14.3 s`) | `124 / 140 W` (`100%`) | `13.67 GiB` / `51.4 G` |
| **RTX A4000 (15 GiB ECC)** · *(same pod)* | `Strata Balanced v3` | 32K | `31.6` (`91%`) | `10.9` | `1,590 / 16.2` | `1,755 → 1,815` (29K) | `16.5` | 29K ✓ (`16.3 s`) | `118 / 133 W` (`100%`) | `13.96 GiB` / `69.4 G` |
| **RTX 2000 Ada (16 GB, 70 W)** · Sec · **PCIe 4 ×8** · EPYC 7443 (`97.3 GB/s`) | `Strata Compact v3` | **128K** | `40.1` (`92%`) | `18.5` | **`1,785 / 21.9`** | **`2,166 → 1,800`** (100K) | `21.1 / 19.8` | 29K `15.5 s` · **100K `49.0 s`** | `50 / 70 W` (`100%`) | `14.87 GiB` / `74.2 G` |
| **RTX 2000 Ada (16 GB, 70 W)** · *(same pod)* | `Strata Compact v2` | **128K** | `28.8` (`90%`) | `14.8` | `1,400 / 16.6` | `1,539 → 1,443` (100K) | `17.3 / 15.3` | 29K `18.5 s` · 100K `67.2 s` | `41 / 69 W` (`61%`) | `14.86 GiB` / `72.7 G` |
| **RTX 2000 Ada (16 GB, 70 W)** · *(same pod)* | `Strata Balanced v3` | 32K | `24.8` (`90%`) | `13.3` | `1,044 / 15.1` | `997 → 1,070` (29K) | `17.2` | 29K ✓ (`28.8 s`) | `39 / 67 W` (`82%`) | `15.33 GiB` / `76.2 G` |
| **RTX 2000 Ada (16 GB, 70 W)** · *(same pod, same host!)* | **`llama.cpp UD-IQ4_XS`** (`-ncmoe 12`, `-t 6`) | 32K | **`80.6`** (`90%`) | **`44.1`** | `1,017 / 55.7` | `1,004 → 975` (29K) | **`50.8`** | 29K ✓ (`30.1 s`) | `60 / 63 W` (`71%`) | `15.37 GiB` / `39.1 G` |
| **RTX 4090 (24 GB)** · Sec · **PCIe 4 ×16** · EPYC 7282 (`48.2 GB/s`) | `llama.cpp UD-IQ4_XS` (`-ncmoe 0`, MTP 0) | 128K | `140.6` | `141.1` | `5,145 / 134.4` | `4,940 → 6,365` (100K) | `121.9 / 96.2` | 100K ✓ (`15.0 s`) | `275 / 402 W` (`88%`) | `21.33 GiB` / `71.9 G` |
| **RTX 4090 (24 GB)** · *(same pod!)* | **`llama.cpp UD-IQ4_XS`** (`-ncmoe 0`, MTP 3) | 128K | **`242.7`** (`88%`) | `134.5` | `5,504 / 166.5` | `5,043 → 5,508` (100K) | `160.6 / 127.0` | 100K ✓ (`18.3 s`) | `259 / 345 W` (`77%`) | `22.87 GiB` / `65.5 G` |
| **RTX 4090 (24 GB)** · *(exact same GGUF!)* | **`Strata UD-IQ4_XS`** | 128K | **`353.1`** (`94%`) | **`199.2`** | `4,742* / 248.9` | `1,701→4,855*` · **`9,408`** warm | **`241.2 / 240.2`** | 100K ✓ (**`10.8 s`**) | `232 / 342 W` (`100%`) | `21.57 GiB` / `98.4 G` |
| **RTX 4090 (24 GB)** · *(same pod!)* | **`Strata Compact v3`** | 128K | **`361.4`** (`92%`) | **`228.4`** | **`6,774 / 261.5`** | **`7,177 → 8,472`** (100K) | **`263.5 / 243.4`** | 100K ✓ (**`11.7 s`**) | `329 / 353 W` (`99%`) | `21.78 GiB` / `80.8 G` |
| **RTX 4090 (24 GB)** · *(same pod!)* | `Strata Compact v2` | 128K | `357.6` (`92%`) | `230.0` | `7,060 / 265.1` | `7,708 → 8,849` (100K) | `254.4 / 233.0` | 100K ✓ (`11.2 s`) | `329 / 364 W` (`95%`) | `22.72 GiB` / `62.4 G` |
| **RTX 4090 (24 GB)** · *(same pod — spills ~3 GB)* | `Strata Balanced v3` | 128K | `266.5` (`92%`) | `116.3` | `5,404 / 132.1` | `5,552 → 5,840` (100K) | `131.1 / 126.2` | 100K ✓ (`17.5 s`) | `264 / 287 W` (`69%`) | `22.88 GiB` / `97.1 G` |

*\*On `Strata UD-IQ4_XS`, `summarize_8k #1` ran cold at `1,399 tok/s` while warming unprofiled experts, then `#2` jumped to **`8,085 tok/s`** (`cache_n=0`); similarly `ctx_2k..100k` warmed experts at `817–4,855 tok/s` before `needle_100k` hit **`9,408 tok/s`** (`10.8 s`, `cache_n=0`).*

### 4b. Engineering Edge Cases & Synthetic VRAM-Capped Fallback Lessons
1. **8 GB `Compact v2 + MTP ON` Thrash Bug (`RTX 3070`):** Adding the 0.38 GB MTP draft head + verification buffers pushed `Compact v2` against the 8 GB ceiling (`7,655 / 8,192 MiB`), causing severe PCIe expert thrashing on diverse tokens (`14.4 tok/s` @ 29K, GPU power plunged `150 W → 79 W` at `100%` SM wait). `Compact v3 + MTP ON` did **not** thrash (`64.3–97.1 tok/s`, `150 W`).
2. **Why `RTX 3080 Ti (12 GB)` Beat `RTX A4000 (15 GiB)` and `RTX 2000 Ada (16 GB)` on `Compact v3`:**
   - `RTX 3080 Ti` (`912 GB/s` VRAM, **PCIe 4 ×16**, `--context 32k`) hit **`195.1` / `94.8 tok/s`**.
   - `RTX A4000` (`448 GB/s` VRAM, **PCIe 3 ×16**, Xeon 6133, `--context 32k`) stalled at `46.0` / `29.0 tok/s` on `Compact v3` (15.26 GB spilling over PCIe 3), then jumped `2.5×` to `116.1` / `76.3 tok/s` on `Compact v2` (11.49 GB fitting 100% in VRAM).
   - `RTX 2000 Ada` (`224 GB/s` VRAM, **PCIe 4 ×8**, `--context 128k`) ran `Compact v3` at `40.1` / `21.1` / `19.8 @ 100K` because `128K` context + `PCIe 4 ×8` + `224 GB/s` squeezed both expert cache and streaming bandwidth — while still delivering **2× faster prefill** (`2,166` vs. `1,004 tok/s`) and **100K context (`3/3` in `49.0 s`)** where `llama.cpp` cannot fit past `32K`.
3. **Synthetic CUDA Ballast Warning (`speed-capped-12-8gb` on `RTX A4000` 16 GB):**  
   Holding 4 GB of VRAM via a PyTorch ballast tensor fooled Strata's `--expert-cache auto` planner (which inspects `total_memory = 16 GB` rather than `free_memory = 12 GB`), causing `capped_12gb Compact v3` to oversubscribe VRAM and crawl at `12.0 tok/s` (`74 W` PCIe stall) — whereas **real physical 12 GB (`RTX 3080 Ti`)** reported `12,288 MiB` total and flew at **`195.1 / 94.8 tok/s`**. Capped-12 GB `Balanced v3` (`97.1` Breakout / `51.0` @ 29K) and capped-8 GB `Compact v2` (`98.6` / `76.1`) remained usable because they planned explicit streaming tiers cleanly. **Always prefer physical GPUs over synthetic ballast when benchmarking dynamic VRAM caches.**

---

## 5. Blackwell-Only Reference: `Basalt` (`jesdga95/basalt`) & Viral `732 tok/s` Laptop Fact-Check

> **Attribution Notice:** Unlike Sections 3–4 (which we executed directly on RunPod with our own harness), the Basalt speeds below are **primary-source community submissions** pulled directly from [`jesdga95/basalt/docs/community/runs/qwen4-35b-a3b/`](https://github.com/jesdga95/basalt) (`n = 265` runs, `basalt-bench --community`, `--kv int8`, `66K` ctx, `NVFP4` + `DFlash 2`). Basalt runs **exclusively on NVIDIA Blackwell (`sm_120` / `sm_121`)** — not RTX 30/40 series or Mac.

### 5a. Verified Single-GPU Blackwell Ladder (`jesdga95/basalt`, `NVFP4`)
| Blackwell GPU (`sm_120` / `sm_121`) | VRAM | Runs (`n`) | Prose (Med) | Conv (Med) | Struct / Code (Med) | Prefill 16K (Med) |
|---|---:|---:|---:|---:|---:|---:|
| **RTX 5060 / 5060 Laptop** | 8 GB | 4 / 3 | `93` / `122` | `92` / `139` | `228` / `297` | `5,682` / `5,876` |
| **RTX 5070 Ti Laptop** | 12 GB | 4 | `161.1` | `173.9` | `403.7` | `5,473` |
| **RTX 5070 (Desktop)** | 12 GB | 12 | `184.6` | `206.2` | `515.0` | `9,760` |
| **RTX 5060 Ti** | 16 GB | 30 | `151.3` | `185.5` | `407.4` | `7,558` |
| **RTX 5070 Ti (Desktop)** | 16 GB | 38 | `247.9` | `301.1` | `710.8` | `11,521` |
| **RTX 5080 (Desktop)** | 16 GB | 34 | **`280.2`** *(200–376)* | **`336.0`** | **`778.5`** *(555–993)* | **`14,445`** *(up to 19.8K)* |
| **RTX 5090 Laptop / PRO 4000** | 24 GB | 5 / 5 | `246` / `242` | `288` / `292` | `632` / `607` | `11,360` / `11,694` |
| **RTX PRO 4500 Blackwell** | 32 GB | 3 | `318.2` | `414.6` | `852.2` | `15,105` |
| **RTX 5090 (Desktop)** | 32 GB | 32 | **`444.2`** | **`526.5`** | **`1,241.5`** | **`22,161`** |
| **RTX PRO 6000 Blackwell** | 96 GB | 5 | `457.9` | `520.5` | `1,233.6` | `22,875` |
| **DGX Spark (`GB10`)** | 122 GB | 6 | `86.8` | `112.1` | `243.1` | `7,075` |

- **Basalt Published `NVFP4` Quality vs. BF16** (`docs/precision/qwen4-35b-a3b.md`, 205,459 assistant tokens): Overall KLD **`0.0721`** (`93.71%` Top-1), Code KLD **`0.0144`** (`97.63%` Top-1), Reasoning KLD **`0.0188`** (`97.76%` Top-1), Chat `0.0970`, Multilingual `0.1273`. DFlash 2 verification is bitwise lossless on greedy decode.

### 5b. Fact-Check: Viral "`732 tok/s` on a 12 GB RTX 5070 Ti Laptop" Tweet (`@lemonDefi1` / `@fawnunwrap`)
While **Basalt on a real 12 GB `RTX 5070 Ti Laptop` is legitimately fast** (`150–189 tok/s` prose, `387–468 tok/s` structured), frame-by-frame inspection of `@fawnunwrap`'s Dec 11 video exposed 5 major red flags:
1. **Pre-populated HUD at `00:00`:** Before Enter is pressed (`tg=0`, `0.00s`), the bottom bar already shows `ttft=0.09s | hit=97.5% | pcie=0.0%` and stays frozen identically through `tg=12,850` (and output file is pre-named `gargantua_700_final.html`).
2. **Impossible `hit=97.5%` + `pcie=0.0%`:** Stock `RadixArk/Qwen4-35B-A3B-NVFP4` is `46.90 GB` on disk; a `2.5%` VRAM cache miss rate on 12 GB cannot produce `0.0%` PCIe traffic.
3. **Token-count inflation:** `28,904 bytes` of SVG with zero `<think>` block is `2.25 bytes/token` vs. ~`3.5–4.2 bytes/token` real BPE (~7–8K real tokens, not `12,850`).
4. **Copy-paste SVG benchmark gaming:** ~200 nearly identical `<ellipse>`/`<path>` lines push `DFlash 2 + Suffix-15` to `dL=8.5` tokens/step (~86 raw GPU steps/s).
5. **Unpublished code + `14,422 tok/s` implied TTFT:** Promised GitHub repo never shipped 13 days later, and `1,298` tok in `0.09 s` is 2×–2.5× above verified `RTX 5070 Ti Laptop` prefill (`5,318–8,445 tok/s`).

### 5c. Ampere (`1× RTX 3090`) Ceiling & 3 Universal Local-Rig Traps — Alexey Fateev (`@superalesha`) Reference

> **Attribution Notice:** External primary-source benchmark from Alexey Fateev's open-source [`alesha-pro/inference-optimization-playbook`](https://github.com/alesha-pro/inference-optimization-playbook/blob/main/cases/qwen4-35b-a3b.md) (`148` tested hypotheses across `8` models on `1–4× RTX 3090` + `EPYC 7642` 8-ch DDR4, plus [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata) commit `6328e2f1e` & `mw00/project-maya` PR `#1579`). Not independently re-run on our harness; exact workload splits and memory math verified from the repo.

#### Why `1× RTX 3090` Can Reach `265–1,004 tok/s` on `Qwen4-35B-A3B`
Using **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, `3.25 bpw`, `14.03 GB` GPU weights)** — a non-uniform mixed-precision GGUF that achieves **`100.2%` 5-benchmark recovery vs. BF16** (`95.0%` AIME25, `63.7%` DeepSWE 1.1; better 5-seg PPL `8.369` than `23 GB UD-Q4_K_XL`'s `8.538`) — **all `10,240/10,240` routed experts fit 100% resident in 24 GB VRAM (`0` PCIe misses)** while leaving **~9 GB free** for `256K` INT8 KV + a `213 MiB` **`DFlash 2`** drafter + CPU vision (`0 MiB` VRAM):

- **Bandwidth physics (`RTX 3090`, `936.1 GB/s` peak):** `GSQ-RCO-IQ3_XXS` reads only **`2.098 GB/step`** (`1.720 GB` dense + `0.378 GB` for 8 active experts) vs. `2.509 GB/step` for `UD-IQ4_XS` → theoretical single-token floor of `2.24 ms/step`.
- **Single-stream decode (`1× RTX 3090`, custom `Strata` fork + `DFlash 2` + 5 fused INT8 TC `IQ2/IQ3` prefill kernels):**
  - **Prose:** **`265 tok/s`** · **Code:** **`298 tok/s`** · **JSON:** **`409 tok/s`**
  - **JSON edit:** **`981 tok/s`** · **Agentic edit (high suffix/DFlash 2 reuse):** **`1,004 tok/s`** *(and **`264–952 tok/s`** even at **256K** context!)*
  - **Prefill:** `pp8192` rose from `2,248 → 5,021 tok/s` (`261K` full prompt at `3,447 tok/s`), `66/66` greedy match (`rel L2 ~8e-8`).
  - **Continuous batching:** `550 tok/s` (24 slots, `1× 3090`) / `1,026–1,072 tok/s` (`2× 3090`).
- **Context note on the headline `1,004 tok/s`:** It is a legitimate single-stream peak on **agentic code edits** (where `DFlash 2` accepts high multi-token spans), *not* plain prose (`265 tok/s`) or greenfield coding (`298 tok/s`) — still **`~2×` faster** than stock `llama.cpp` on `RTX 3090` (`130` prose / `225` Breakout) and shows how much headroom remains on Ampere when combining `14 GB` non-uniform quants + `DFlash 2` + custom `sm_86` kernels.
- *(Side note on `GSQ-RCO-IQ3_XXS` + 1M context on a 12 GB `RTX 3060` (`@DogukanUrker` / `@lemonDefi1`): 1M `q4_0` KV really does fit in 12 GB (`5.63 GiB` across Qwen4's 10 full-attention layers) with `--n-cpu-moe 40`, yielding `33–47 tok/s` on short prompts — but the viral demo tested an **empty `0.1%` context (`~800` tok)** using **`17.5 GB` RAM** on a 32 GB PC (`41 GB` SSD n-gram table) and unverified `q4_0` KV; actually prefilling 1M tokens at `130 tok/s` would take `>2 h 14 min`.)*

#### Core Equation & 3 Local-Rig Traps (Independently Validated by Our Own Runs)
Fateev summarizes local MoE performance as:  
**`Decode time = constant GPU step + (misses/token × cost of 1 miss)`** — and flags three traps that throw away **50–80%** of consumer-rig speed, each directly corroborated by anomalies in our own RunPod runs:

1. **Trap #1 — Streaming Cold MoE Experts Over Slow PCIe Instead of Fitting in VRAM or Computing Cold Misses on Fast CPU RAM:**
   - `PCIe 3.0 ×16` delivers `~13 GB/s` vs. `82 GB/s` on 8-channel DDR4. **Confirmed in our data:** on `PCIe 3` `RTX A4000 (15 GiB)`, spilling `Compact v3` collapsed to `46.0 tok/s`, and on `PCIe 4 ×8` `RTX 2000 Ada` (`97.3 GB/s` EPYC), `llama.cpp` CPU-offload decoded `2×` faster than Strata PCIe streaming (`80.6` vs. `40.1 tok/s`) — whereas fitting `14 GB` (`GSQ-RCO`) or `15.3 GB` (`Compact v3`) 100% inside a 24 GB GPU drops bus misses to **0**. *(For 100B–600B offloaded MoEs, decode misses belong on CPU RAM while prefill should batch-DMA weights once per large block.)*
2. **Trap #2 — Maxing Out CPU Threads & Relying Only on Static Profiles:**
   - Oversubscribing CPU threads across CCX/NUMA boundaries chokes memory controllers and L3 caches (**confirmed in our RTX 5080 test:** `-t 16` halved decode `18.4 → 9.2 tok/s`, `-t 24` fell to `4.0 tok/s`; always sweep `6, 8, 12, 16` threads). Also watch DDR4 thermal throttling (uncooled DIMMs dropped GLM decode `22.7 → 6.6 tok/s`) and use live decaying VRAM expert caches (`94–98%` hit rate) for weaker-skew MoEs where static lists barely beat random (`64%` vs. `61%`).
3. **Trap #3 — Tuning on Short 24–30 Token Microbenches & Oversized Speculative Draft Windows:**
   - **Short-prompt quality/speed traps:** On Qwen4, a `q8` decode branch (`MAYA_Q4_GPU_DECODE_Q8=1`) passed a 24-token KL check (`0.0033`) while blowing up at 2,048 tokens (`0.186–0.217` KL) — paralleling our `-fa off` finding where short 0K tests look fine before collapsing at 32K. Always gate flags on 2K+ KL and multi-turn replays.
   - **Match draft width to VRAM residency:** Wide `DFlash 2` / MTP windows shine when 100% resident in VRAM (`RTX 3090/4090`), but on offloaded MoEs every extra draft token wakes cold experts over PCIe/RAM — **directly explaining why `Compact v2 + MTP ON` thrashed on our 8 GB `RTX 3070` (`50.8 → 14.4 tok/s`)**! And because real 2-turn coding agent sessions are **77–81% decode** with only `250–400` median re-read tokens, pinning KV/prompt snapshots (`--cache-ram 4096`) beats obsessing over cold 128K prefill.

---

## 6. Recommended Copy-Paste `strata launch` Commands

```bash
# Install Strata Terminal (Linux / WSL2 / Windows — CUDA RTX 30/40/50 series)
# See https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata

# 8 GB or 12 GB GPU (e.g., RTX 3070, 3080 Ti, 4070) — Compact v3 @ 32K (keep 32K for max expert cache!)
strata launch --family qwen4-35b-a3b --model Compact --ple q4 \
  --context 32k --kv int8 --vision off --parallel 1 --mtp on --port 8080

# 16 GB GPU (PCIe Gen 4 x16 recommended) — Compact v3 @ 32K (fastest decode) or 128K (long context)
strata launch --family qwen4-35b-a3b --model Compact --ple q4 \
  --context 32k --kv int8 --vision off --parallel 1 --mtp on --port 8080

# 24 GB GPU (RTX 3090 / 4090) — Compact v3 @ 128K (max speed: 361 tok/s) OR Balanced v3 (max accuracy: 94.4% AIME)
strata launch --family qwen4-35b-a3b --model Compact --ple q4 \
  --context 128k --kv int8 --vision off --parallel 1 --mtp on --port 8080

# 32 GB+ GPU (RTX 5090 / PRO 4500 / 6000) — Balanced v3 @ 128K (full 4-bit accuracy parity + 454 tok/s code)
strata launch --family qwen4-35b-a3b --model Balanced --ple q4 \
  --context 128k --kv int8 --vision off --parallel 1 --mtp on --port 8080
```

---

## 7. Forensic Audit Errata of Prior Dec 16–17 `llama.cpp` Benchmarks

A full forensic audit of all 7 prior raw tarballs identified 6 critical and 5 moderate methodology/reporting issues, now corrected or transparently annotated in [`MASTER_REPORT.md`](./MASTER_REPORT.md):

- **C1 (AIME 2024 `6144`-token truncation):** Both Dec 17 `BF16` and `UD-Q4_K_M` clipped `7/30` problems at `max_tokens=6144` (`effort=high`, `temp=0`), and regex scraped trailing integers from truncated reasoning (`1` BF16 & `2` Q4 false passes). On finished (`stop`) runs: BF16 was `23/23 (100%)`, Q4 was `22/23 (95.7%)`, and Q4 thought `+45.6%` longer (not `+22%`). Fixed in our new `32K / temp=1.0 avg@3` shootout.
- **C2 (False PLE CPU vs. VRAM `300 vs 297 tok/s` claim):** Raw PRO 6000 `health.jsonl` shows `max_vram = 28,939 MiB` in *both* `s2-b4096` and `s2-ple-cpu` (2 MiB difference). `llama.cpp` kept the 11.5 GB PLE table in CPU RAM in both runs; PLE-in-VRAM was never actually benchmarked.
- **C3 (16 GB `RTX 5080` & `RTX 2000 Ada` confounds):** `RTX 5080`'s `25.7 tok/s` was capped at `max_tokens=1000` (not `3000`); Ada's `breakout_mtp3_3k` hit prompt cache (`52/56` tokens reused); `71.5 GB/s` STREAM BW came from the OOMed Ada pod while actual MTP 3 Ada pod `f0vdfq` measured `28.8 GB/s` (5080 was hurt by `7.7 GB/s` 1-thread BW + Community contention). Resolved via our clean `cache_n == 0` `RTX 2000 Ada` rematch (`80.6 tok/s`, `97.3 GB/s` EPYC).
- **C4 (KLD/PPL token count 2× overstated):** `-c 512 --chunks 40` evaluates only the second half of each chunk (**`10,200` evaluated tokens** for KLD, `10,240` for PPL — not `20,480`), and `code_corpus.txt` was `llama.cpp/src/*.cpp`.
- **C5 (RTX PRO 6000 +48% prefill split):** Two PRO 6000 pods (`9,163` Zen 4 EPYC 9554 vs. `13,555` Zen 5 EPYC 9355) were previously spliced into one row; now explicitly attributed.
- **C6 (Table 3b Mac mini RunPod `/1M tok` math bug — off by 3.2×):** Previous Table 3b divided RunPod PRO 4500's 3-yr cost (`€3,497`) by Mac mini's `316M` tokens (`€11.05 / €2.76`) instead of PRO 4500's `1,019M` tokens (`€3.43 / €0.86`). Fixed in [`MASTER_REPORT.md`](./MASTER_REPORT.md).
- **M1–M2:** Resolved `RTX 4090` Xeon/PCIe 3 confound (`242.7 tok/s` on PCIe 4 EPYC cleanly beats PCIe 4 `RTX 3090`'s `224.7 tok/s`); fixed PRO 4500 Section 2b `f16` vs. `q8_0` prefill comparison to matched `-b 4096 -ub 2048` (`4,500` vs. `4,463 tok/s`).
