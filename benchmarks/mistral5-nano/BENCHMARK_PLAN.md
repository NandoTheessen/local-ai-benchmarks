# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) — Home-Lab & Lossless Benchmark Plan

**Target Model:** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)  
**Architecture:** 95.2B total / 6.7B active MoE · 72 logical sublayers (32 Gated DeltaProduct recurrent + 8 NoPE sparse-MQA/DSA + 28 MoE [512 experts/layer, top-10, latent-768] + 4 dense FFN) · 1,048,576 max context · Tekken v15 (262,144 vocab) · native **MXFP4** routed experts + FP8/BF16 dense (`58.98 GiB` total) · built-in 3-step MTP + Pixtral vision.

---

## Core Research Questions (What This Study Must Answer)

1. **Minimum VRAM & System RAM for Lossless Running**
   - **Literal lossless** (bit-exact upstream MXFP4 experts + exact BF16/MXFP8 dense via `NInfer-all v4`, `Basalt`, or `strata-nemochonk` on raw HF safetensors):
     - What is the exact minimum **all-VRAM** footprint? (`~52–59 GiB` text weights + KV + scratch → `64–80+ GB` GPU / 2×32 GB / 96–128 GB Mac.)
     - What is the exact minimum **VRAM + System RAM** footprint to run **100% lossless** with zero SSD reads? (`~6–7 GiB` fixed trunk on GPU + `44.6 GiB` routed MXFP4 experts across VRAM+RAM → **8–12 GB VRAM + 64 GB RAM**, or **24–32 GB VRAM + 32–48 GB RAM**.)
     - **Lossless via NVMe SSD (tight RAM — 16 GB or 32 GB RAM):** With only 6.7B active params (`~0.94 GB/tok` MXFP4, `~0.64 GB/tok` Compact), NVMe streaming (`Strata` Mode C, `NInfer --expert-residency disk`, `lamq`, `llama.cpp`) is interactive (~6–20+ tok/s when hot experts sit in VRAM+RAM) — explicitly measured with `mincore()`-verified `posix_fadvise` cache eviction, cold `32K–256K` prefill, and MTP OFF vs. ON!
   - **Empirically lossless floor** (how far can we compress `59 GiB → 47.2 → 35.5 → 32.5 → 24.0 GiB` before real accuracy on HumanEval, AIME 2024 `avg@3`, or 256K–1M multi-hop actually drops?):
     - `Native MXFP4` (`58.98 GiB`, reference)
     - `Strata Ultra` (`47.22 GiB`, 4.02 bpw experts, reported KLD `0.0097`, `0/3,274` flips)
     - `Unsloth UD-Q4_K_XL` (`49.71 GiB`, native MXFP4 experts + dynamic K-quant dense)
     - `Strata Compact` (`35.53 GiB`, 2.92 bpw experts, reported KLD `0.0418`, `3/3,274` flips)
     - `LookAtMyQuant-32GB` (`32.46 GB` resident, Row-Trellis) & `LookAtMyQuant-24GB` (`24.03 GB` resident, 1.75–2.5 bpw experts)
     - *(Optional comparison)* `Unsloth UD-IQ2_XXS` (`24.92 GiB`) / `Xylolabs GSQ-RCO IQ3_S` (`41.15 GiB`) / `Basalt MXFP4` (`55.15 GiB`)

2. **Home Labs of Varying Quality (`8 / 12 / 16 / 24 / 32 GB VRAM` × `16 / 32 / 64 GB RAM`)**
   - Every home lab is defined by **VRAM × System RAM × RAM Bandwidth (DDR4 vs. DDR5) × PCIe Gen × NVMe**.
   - Every pod logs a full **`host_profile.json`** (GPU, CUDA/driver, PCIe Gen × width, CPU cores/quota, STREAM-style RAM bandwidth GB/s, NVMe seq/rand read MB/s) so cloud pod numbers translate honestly into real home DDR4 (~35–50 GB/s) and DDR5 (~65–90 GB/s) PCs.
   - Where RunPod lacks a physical 8 GB or 12 GB GPU in stock, we check live stock first, prefer real hardware, and explicitly label any VRAM-capped (`--vram-gib`) or RAM-capped (`--ram-gib`, `--expert-host-mib`, cold `posix_fadvise` eviction) home-lab simulation.

3. **What People Can Reasonably Expect & How to Max Out Each Setup**
   - For each VRAM × RAM tier, deliver:
     - **Honest speed range** (cold first turn vs. warm expert profile / prefix-cached multi-turn agent loop, prefill tok/s & TTFT, decode tok/s at short & deep context).
     - **Best engine per GPU arch:** `Strata` vs. `NInfer-all` vs. `Basalt` (Blackwell) / `Basalt-RTX40` (Ada) vs. `llama.cpp` vs. `LookAtMyQuant` (plus `botdevhq` MLX-48GB v4 for 48 GB Macs, since Strata Metal requires 64 GB+ Macs).
     - **Critical tuning ablations:**
       - **MTP / `DMTP5` OFF vs. ON** (proving where drafting speeds up vs. where RAM/SSD expert miss expansion makes drafting *slower*!).
       - **Lossless-in-RAM vs. Compressed-in-VRAM** on 24 GB & 32 GB cards (`Strata Ultra` / `NInfer` hybrid vs. `LookAtMyQuant-24GB` / `UD-IQ2_XXS` all-VRAM).
       - **Warm Expert Profile + Prefix Cache** (realistic Day-30 coding session vs. cold single prompt).
       - **Thread tuning & Elastic VMM** (`--elastic 1`).

4. **Squeezing Max Practical Context Across Every Tier (Cheap KV Advantage)**
   - **Verified KV + State Math** (from `params.json` + Strata `nemochonk_fit.py` + `ncx_arch.hpp`):
     - 32 GDP recurrent layers: **`~0.03 GiB` fixed** (`0.24 GiB` with 8-slot draft verify history) — $O(1)$, does **not** grow with context!
     - 8 DSA sparse-MQA layers (`n_kv_heads=1, head_dim=256` + `128`-dim indexer K; **9 layers** when MTP/DMTP5 is enabled = `+12.5%`):
       - **FP8 KV:** `5.00 KiB/tok` (`0.62 GiB` @ 128K · **`1.25 GiB` @ 256K** · **`2.50 GiB` @ 512K** · **`5.00 GiB` @ 1M**)
       - **Q8_0 KV:** `5.25 KiB/tok` (`0.66 GiB` @ 128K · `1.31 GiB` @ 256K · `2.62 GiB` @ 512K · `5.25 GiB` @ 1M)
       - **BF16 KV:** `10.00 KiB/tok` (`1.25 GiB` @ 128K · `2.50 GiB` @ 256K · `5.00 GiB` @ 512K · `10.00 GiB` @ 1M)
   - **Fixed non-expert VRAM floor:** `~6.4–7.2 GiB` (`4.95 GiB` Strata trunk / `5.6–6.3 GiB` NInfer trunk + CUDA ctx + GDP state + scratch; Strata has a dedicated compact 8 GB workspace verified at `7.41 GiB` total @ `128K`).
   - **What we probe on EVERY tier:**
     1. **Hard fit ceiling:** Largest `--ctx` that boots & completes real prefill + decode without OOM (`64K → 128K → 256K → 512K → 1M`).
     2. **KV-vs-Experts speed penalty:** Does pushing from `128K → 512K → 1M` starve hot-expert VRAM on 8–16 GB cards — and does Elastic VMM (`--elastic 1`) recover short-prompt speed?
     3. **Real retrieval accuracy at max context:** 3-fact needle + 5-hop redirect + scattered-sum test at each tier's practical ceiling (not just empty `--ctx` allocation!).

---

## Tier-by-Tier Hardware & Context Matrix

| Home-Lab Tier | Realistic RAM / SSD Profiles Tested | Target Max Context Ladder | Packs & Engines Tested | Key Question Answered |
|---|---|---|---|---|
| **32 GB Blackwell** (`RTX 5090` / `RTX PRO 4500`) — *also runs Track A Accuracy Shootout* | **64 GB RAM** (full) + **32 GB RAM** (capped) + **NVMe spill** | `256K → 512K → 1M` | **`Basalt`** (MXFP4) vs. **`Strata Ultra/Compact`** vs. **`NInfer`** (`host`/`disk`) vs. **`llama.cpp`** (`UD-Q4_K_XL`) vs. **`LookAtMyQuant-32GB/24GB`** | **Track A Accuracy Shootout** (cheapest high-speed eval host — no 96 GB card needed!) + best-in-class enthusiast engine shootout + 1M context feasibility. |
| **24 GB Enthusiast** (`RTX 3090` / `RTX 4090`) | **64 GB RAM** (full) + **32 GB RAM** (capped) | `256K → 512K → 1M` (hybrid) vs. max fit on all-VRAM | **`Strata Ultra/Compact`** vs. **`NInfer`** (`host`) vs. **`LookAtMyQuant-24GB`** (100% VRAM!) vs. **`llama.cpp`** (`UD-IQ2_XXS` & `UD-Q4_K_XL`) + `Basalt-RTX40` (4090) | **The big 24 GB dilemma:** Lossless/Ultra in RAM (`512K–1M` ctx) vs. 1.75–2.5 bpw 100%-in-VRAM? |
| **16 GB Midrange** (`RTX 2000 Ada` / `RTX 5080` / `4080` / `4060 Ti 16G`) | **64 GB RAM** + **32 GB RAM** + **16 GB RAM (NVMe)** | `128K → 256K → 512K → 1M` | **`Strata Compact/Ultra`** vs. **`NInfer`** (`host`/`disk`) vs. **`Basalt-RTX40`** (Ada) vs. **`llama.cpp`** (`UD-Q2_K_XL` / `UD-IQ2_XXS`) | Does 16 GB + 64 GB RAM run lossless comfortably? Where is the 32 GB RAM & 16 GB NVMe cliff? |
| **12 GB Mainstream** (`RTX 3060 12G` / `4070` / `A2000 12G` or capped 12 GB if unstocked) | **64 GB RAM** + **32 GB RAM** + **16 GB RAM (NVMe)** | `64K → 128K → 256K → 512K` | **`Strata Compact/Ultra`** (MTP OFF vs ON) vs. **`NInfer`** (`host`/`disk`) vs. **`LookAtMyQuant-24GB` (`12gb` preset)** vs. **`llama.cpp`** | Fact-checking Strata's *"12 GB recommended"* claim & measuring KV-vs-Expert trade-off at 256K–512K. |
| **8 GB Entry / Laptop** (real 8 GB if stocked, else explicitly labeled `8 GiB` capped on 12/16 GB card) | **64 GB RAM** + **32 GB RAM** + **16 GB RAM (NVMe)** | `32K → 64K → 128K → 256K` | **`Strata Compact/Ultra`** (compact 8 GB workspace, DMTP5 OFF) vs. **`NInfer`** (`host`/`disk`, ~5.6 GiB trunk) | Can an 8 GB card run **lossless MXFP4** via RAM? What's the max context (`128K`? `256K`?) and real tok/s? |
| *(Optional Local)* **48 GB Mac mini M4 Pro** | 48 GB Unified | `64K → 128K → 256K` | **`botdevhq/Mistral-5-Nano-95B-MLX-48GB` (v4)** vs. **`LookAtMyQuant-24GB`** vs. **`DwarfStar` (`ds4`)** | Best 48 GB Mac recipe (explicitly noting Strata Metal needs 64 GB+). |

---

## Evaluation & Measurement Rules (Strict Anti-Bug Contract)

Carrying over every guardrail agreed on after auditing our Dec 17 Qwen 4 harness:

1. **Official Sampling for Quality Evals:** `temperature=1.0`, `top_p=1.0`, `min_p=0.005`, **zero repetition penalty** (`repetition_penalty=1.0`, `frequency_penalty=0.0`, `presence_penalty=0.0`).
2. **Real Reasoning Budgets (No Premature Cutoffs):**
   - **AIME 2024 (`30 problems × 3 fixed seeds [42, 43, 44] = avg@3`):** `reasoning_effort="high"` (optionally `"max"` on reference), **`max_tokens=32768`**, `ctx >= 40960`.
   - **HumanEval (`164 tasks`):** `reasoning_effort="low"`, **`max_tokens=8192`** (Mistral 5 Nano always thinks briefly before answering).
   - **Deep Multi-Hop + Scattered-Sum (`64K / 128K / 256K` + max-ctx stretch):** `reasoning_effort="low"`, **`max_tokens=4096`**.
   - **Uncapped Breakout HTML/JS:** `reasoning_effort="low"`, **`max_tokens=16384`**, verified with `node --check` + `</html>`.
3. **Final-Answer-Only Grading:** Extract answers strictly from `message.content` (never regex-scrape stray integers from unfinished `reasoning_content`). Report **`correct` / `wrong_finished` / `truncated_max_tokens` / `parse_missing`** separately and persist full raw outputs for every non-pass.
4. **Honest Speed Measurement:**
   - Use **`temperature=0, seed=42`** on speed runs so output lengths & token trajectories match across hardware tiers.
   - Prepend a unique **`[RUN_NONCE: <uuid>]`** header to every cold prefill prompt so always-on engine prefix caches (`Strata`, `NInfer`, `Basalt`) cannot silently inflate prefill tok/s — and measure Prefix Cache separately on a dedicated Turn-2 follow-up!
   - Record **both** native engine `timings` and client-side streaming TTFT / prefill / decode metrics, plus 2-second `nvidia-smi` power/VRAM/util/temp + RSS + disk MB/s telemetry (`telemetry.py`).
   - Use `posix_fadvise(POSIX_FADV_DONTNEED)` + `mincore()` verification before every NVMe/cold-disk test.
5. **RunPod Hygiene:** Always check live GPU inventory before creating pods, wrap runs in guaranteed cleanup, and verify `pods: []` after completion.

---

## Script Layout (`mistral5-nano/scripts/`)

- `scripts/runpod_ctl.py` — Live GPU stock/pricing checker (`inventory`), pod create/wait/status/delete with post-delete verification.
- `scripts/pod_setup.sh` — Modular installer for `Strata`, `NInfer-all`, `Basalt` / `Basalt-RTX40`, `llama.cpp`, `lookatmyquant[cuda]`, and fast `hf` downloads + CUDA 13 Blackwell check.
- `scripts/telemetry.py` — 2s GPU/RAM/disk `HealthMonitor`, generalized page-cache eviction (`mincore`-verified), and `probe_host_hardware()` (PCIe, RAM BW, NVMe speed).
- `scripts/client.py` — Engine-agnostic OpenAI streaming/non-streaming client (`strata`, `ninfer`, `basalt`, `llama`, `lamq`, `vllm`, `mlx`) with universal TTFT/decode math & nonce injection.
- `scripts/prepare_datasets.py` — Downloads HumanEval 164, AIME 2024, Tekken `tokenizer.json`, and builds a clean `>1.1M`-token technical corpus for exact-token long-context tests up to `1M`.
- `scripts/quality_eval.py` — Track A accuracy shootout (HumanEval 164, AIME 2024 `avg@3`, Multi-Hop 64K/128K/256K/512K/1M, Uncapped Breakout).
- `scripts/speed_and_ctx_bench.py` — Track B home-lab speed, tuning ablations (MTP/DMTP5, warm profile, RAM caps), and max-context ladder + retrieval probe.
