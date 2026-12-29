# Meta Muse Glimmer 1.5 30B — Lean Home-Lab & Max-Context Benchmark Plan

**Status:** Revised lean plan (stripped Meta QAT packs, FP16/MXFP8 bloat, and pointless KV-precision matrices).  
**Target Model:** [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`29.6B` dense · `39` SWA-2048 + `13` full global NoPE layers · `2` KV heads · `1,048,576` max context · DFlash-2 drafter · Apache 2.0)  
**Background Dossier:** [`PUBLIC_BENCHMARKS.md`](./PUBLIC_BENCHMARKS.md)  
**Methodology Parity:** Same Track A / Track B harness & guardrails as [`mistral5-nano/MASTER_REPORT.md`](../mistral5-nano/MASTER_REPORT.md) and [`qwen4-35b-a3b/STRATA_BENCHMARKS.md`](../qwen4-35b-a3b/STRATA_BENCHMARKS.md).

---

## What We Cut (And Why)

- **No Meta QAT checkpoints (`Meta NVFP4`, `Meta INT4`, `UD-Q4_K_XL`, `muse-inference`):** Already proven inferior by public KLD & user testing (`0.05–0.07` KLD vs. clean-room BF16 quants that are both smaller and sharper).
- **No `FP16` / `BF16` / `MXFP8` / `Q8_0` bloat:** Nobody buys a 30B local model to burn 30–60 GB of VRAM on weights when 3.0–3.5 bpw clean-room quants fit 12–16 GB cards at 99%+ fidelity.
- **No `FP16` KV or `INT8` vs. `FP8` KV shootouts:** `int8` / `fp8` KV (`~6.5–6.9 KiB/tok`) is already proven lossless (`ΔKLD = 0.0002`). We run **`int8` KV by default** everywhere, and only test **`4-bit` KV (`q4`/`nvfp4`)** on tight `12–16 GB` runs if `int8` OOMs before `256K–512K`.

---

## 1. The 5 Clean-Room Packs (All Quantized Directly From BF16)

| # | Pack | GPU Text Size *(excl. CPU embd)* | Engines | Role |
|---:|---|---:|---|---|
| 1 | **`Basalt STQ 3.50bpw-Attn4.00`** | `~11.2 GiB` *(11.9 text)* | `Basalt main` | **Top-quality clean-room reference** (`KLD 0.0353`, best 16–32 GB Blackwell pack) |
| 2 | **`Basalt STQ 3.00bpw-Attn3.50`** | `~9.75 GiB` *(10.5 text)* | `Basalt main` | **16 GB Blackwell all-in sweet spot** (+ DFlash-2 + up to 512K via `--kv-resident auto`) |
| 3 | **`ISTA-DASLab GSQ-RCO IQ3_XXS`** | **`9.24 GiB`** (`9.94 GB`) | **`NInfer-all`, `Strata`, `alesha-pro/Strata`, `llama.cpp`** | **Universal cross-engine champion** (`99.7%` BF16 recovery on AIME25/GPQA/LCB v6; 12–24 GB) |
| 4 | **`ISTA-DASLab GSQ-RCO IQ2_XS`** *(or `IQ2_S` `8.48 GiB`)* | **`7.72 GiB`** (`8.30 GB`) | **`NInfer-all`, `Strata`, `alesha-pro/Strata`, `llama.cpp`** | **12 GB + DFlash-2 / 8 GB floor** (`95.9%` ISTA recovery; `IQ2_S` = `98.1%`) |
| 5 | **`Basalt STQ 2.50bpw-Attn3.00`** *(or `STQ 2.00` `6.83 GiB` for 8 GB)* | `~8.28 GiB` *(or `6.83 GiB`)* | `Basalt main` | **12 GB Blackwell** (`STQ 2.50`) or **8 GB pure-VRAM probe** (`STQ 2.00`) |

*(Optional 6th pack only if desired: **`EXL3-KFC 3.35bpw`** (`10.8 GiB` GPU, `0.0256` mean KLD) via `buun-llama-cpp` / `ExLlamaV3`.)*

---

## 2. Core Engines Compared (4 Engines, Zero Noise)

1. **`Basalt` (`main` with Dense STQ `PAIR1` + `--kv-resident auto`)** — Blackwell (`sm_120`), plus `Basalt-RTX40` on Ada (`sm_89`) if we run a 4090 pod.
2. **`NInfer-all`** — All NVIDIA (`sm_86 / sm_89 / sm_120`), runs `GSQ-RCO` natively with DFlash-2 up to `1M` context.
3. **`Strata`** — Upstream `Niko1221/Strata` (`strata-glimmer`, cross-vendor + RAM overflow on 8–12 GB) + `alesha-pro/Strata` (`sm_86` Ampere fork, `256K` in `12–16 GB`).
4. **`llama.cpp`** — Universal baseline on the exact same `GSQ-RCO` GGUFs (`-ngl` partial offload on 8 GB).

---

## 3. Track A — Quality Cliff Check (Only the 4–5 Packs Above)

Direct apples-to-apples with [`mistral5-nano/MASTER_REPORT.md`](../mistral5-nano/MASTER_REPORT.md):
- **HumanEval (`164`):** `reasoning_effort="low"`, `max_tokens=8192`.
- **AIME 2024 (`30 × 3 seeds = avg@3`):** `reasoning_effort="high"`, `max_tokens=32768`, `ctx >= 40960`.
- **Deep Multi-Hop + Scattered-Sum (`64K / 128K / 256K`):** `reasoning_effort="low"`, `max_tokens=4096` — plus one **4-bit KV vs. `int8` KV sanity check** at `256K` on the winning 12–16 GB pack.
- **Uncapped Breakout HTML/JS (`max_tokens=16384`):** `node --check` + `</html>` + line/token richness check (catches low-bit simplification like Mistral 5 Nano's `IQ2_XXS` drop).
- **Sampling & Hygiene:** Official `temperature=1.0`, `top_p=0.95`, `top_k=64`, zero rep penalty; pin `current_date` in `chat_template_kwargs`; grade strictly from `to=user` final `content` (never `to=self` reasoning).

---

## 4. Track B — Smallest Hardware × Highest Context × Best Engine (2 RunPod Hosts, ~$3–$4 Total)

| Tier | Pod / Cap | Engines & Packs | Max Context Target | Key Question Answered |
|---|---|---|---|---|
| **32 GB Blackwell** *(also hosts Track A)* | **Pod #1: `RTX 5090`** (`32 GB`, `~$1.39/hr`, `~1.5–2 hr`) | `Basalt` (`STQ 3.50/3.00`) vs. `NInfer-all` (`IQ3_XXS`) vs. `Strata` (`IQ3_XXS`) vs. `llama.cpp` | `2K → 128K → 256K → 512K → 1M` | Fastest engine + exact **DFlash-2 deep-context crossover** (`64K → 1M` ON vs. OFF) |
| **16 GB Blackwell** | Pod #1 (`VramBallast 16 GiB`) | `Basalt` (`STQ 3.00` + `--kv-resident auto`) vs. `NInfer-all` (`IQ3_XXS`) vs. `Strata` (`IQ3_XXS`) | `64K → 128K → 256K → 512K → 1M` | Best 16 GB recipe & real cost of host-RAM KV spill at `256K–512K` |
| **12 GB Blackwell** | Pod #1 (`VramBallast 12 GiB`) | `Basalt` (`STQ 2.50` solo / `STQ 2.00` + DF + `--kv-resident auto`) vs. `NInfer-all` (`IQ2_XS`) vs. `Strata` (`IQ2_XS`) | `32K → 64K → 128K → 256K → 512K` | Highest usable context & speed on 12 GB |
| **8–10 GB Floor** | Pod #1 (`8.0 / 9.0 / 10.0 GiB` Blackwell) + Pod #2 (`8.0 / 10.0 GiB` Ampere/Ada) | `Basalt` (`STQ 2.00` `~6.83 GiB` GPU + `--kv-resident auto`), `Strata` RAM overflow (`IQ2_XS`), `llama.cpp` (`-ngl` partial offload, DFlash OFF vs ON) | `16K → 32K → 64K → 128K` | **Can 8 GB run Glimmer 1.5 at all?** Pure-VRAM `STQ 2.00` vs. RAM spill |
| **24 / 16 / 12 GB Non-Blackwell** | **Pod #2: `RTX 3090` or `RTX A5000`** (`24 GB`, `~$0.27–$0.44/hr`, `~1.5 hr`) *(or `RTX 4090` `~$0.59/hr`)* | **`alesha-pro/Strata`** (`sm_86`) vs. `Niko1221/Strata` vs. `NInfer-all` vs. `llama.cpp` on **`GSQ-RCO IQ3_XXS` & `IQ2_XS`** | `64K → 128K → 256K → 512K → 1M` | Best pre-Blackwell engine (`24 / 16 / 12 GB`) & fact-checking `alesha-pro/Strata`'s `272–324 tok/s` / `256K in 12 GB` claims |

**Speed Hygiene:** Deterministic `temp=0, seed=42`, unique `[RUN_NONCE]` per cold prompt, separate Turn-2 prefix cache test, hard PCIe Gen 4+ host gate, `host_profile.json` + 2s telemetry, and **3 clean workloads** (`prose`, `code/Breakout`, `long_qa` + 4-fact needle verification at each tier's max context).
