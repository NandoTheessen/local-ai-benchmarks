# Meta Muse Glimmer 1.5 30B — Public Benchmarks & Ecosystem Dossier

**Compiled:** 2026-12-26 (primary-source survey prior to building our benchmark suite)  
**Target Model:** [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (released **2026-12-18** by Meta Superintelligence Labs · **Apache 2.0** + Muse Glimmer Usage Policy)  
**Direct Local Peers:** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Nano) & `Qwen4-35B-A3B` (Qwen4 Nano)

---

## 1. Architecture & Memory Physics (Why Benchmarking Differs From Mistral 5 Nano & Qwen4)

Verified directly from [`meta-models/Muse-Glimmer-1.5-30B/config.json`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/raw/main/config.json) and [`meta-models/Muse-Glimmer-1.5-30B-assistant/config.json`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/raw/main/config.json):

| Spec | **Muse Glimmer 1.5 30B** (Meta) | **Mistral 5 Nano** (`NemoChonk-95B-A7B`) | **Qwen4-35B-A3B** (Alibaba) |
|---|---|---|---|
| **Topology** | **Dense** (`29.6B` total; `26.51B` non-embd text + `1.34B` embd + `1.8B` vision) | **Sparse MoE** (`95.2B` total / `6.7B` active) | **Sparse MoE** (`35B` + `20B` Engram + `2B` MTP / `~3B` active) |
| **Layers & Attention** | `52` layers: `39` SWA (`window=2048`, NeoX RoPE $\theta=500\text{k}$) + **`13` Full Global Attention** (`NoPE`, `rope_theta=0`), GQA `32Q / 2KV` (`head_dim=128`), gated attention, `hidden=6656`, SwiGLU `19,968` | `72` sublayers: `32` GDP recurrent + `8` DSA sparse-MQA (`1 KV`, `head_dim=256`) + `28` MoE + `4` dense | Hybrid recurrent/linear + `10` QSA sparse attention layers |
| **Vocab & Embeddings** | `202,048` BPE (`tie_word_embeddings=false`, BF16 `token_embd` = **`2.50 GiB` / `2.69 GB`**) | Tekken v15 (`262,144`) | `248K+` + Engram table |
| **Max Context** | **1,048,576 (`1M+`)** | **1,048,576 (`1M`)** | **1,048,576 (`1M`)** |
| **Modalities** | Text + **Image + Video** (`ViT-G/14`, `50L`, `1.8B`, `1.55–3.59 GiB`) | Text + Image (Pixtral) | Text + Image + Video |
| **Speculative Drafter** | Official **DFlash-2** (`~2.8B`, `5` SWA layers, `block_size=16`, taps layers `[1, 13, 25, 37, 49]`, `1.74–1.88 GiB` Q4/NVFP4) | Built-in 3-step MTP / DMTP-5 (`1.0 GiB`) | Built-in MTP / DFlash-2 |
| **Official Sampling** | `temperature=1.0`, `top_p=0.95`, `top_k=64`, `reasoning_effort ∈ {low, medium, high, xhigh}` (default `xhigh`) | `temp=1.0`, `top_p=1.0`, `min_p=0.005` (`low/high/max`) | `temp=1.0` (`low..xhigh`) |
| **License** | **Apache 2.0** (+ Usage Policy) | Mistral 5 Ecosystem Open-Weight License | Apache 2.0 |

### Exact Verified KV Cache Formula (13 Global Dense + 39 Fixed SWA-2048 Layers)

- **39 Sliding-Window Layers (Fixed $O(1)$):** `39 × 2048 × 2 KV × 128 dim × 2 (K+V) × 2 B (FP16) ≈ 80 MiB` (`0.08 GiB` — does **not** grow with context).
- **13 Global Attention Layers (Linear $O(N)$ in context, Quadratic $O(N^2)$ attention compute):**

| KV Cache Precision | Exact Cost / Token | `128K` Ctx | `256K` Ctx | `512K` Ctx | `1M` (`1,048,576`) Ctx | Public Quality Note |
|---|---:|---:|---:|---:|---:|---|
| **`FP16 / BF16`** | `13.00 KiB/tok` | `1.62 GiB` | `3.25 GiB` | `6.50 GiB` | **`13.00 GiB`** | Reference precision |
| **`INT8` (`q8_0` / `int8`)** | `6.60–6.90 KiB/tok` | `0.86 GiB` | `1.73 GiB` | `3.45 GiB` | **`6.90 GiB`** | **Practically lossless** (Basalt 417-conv paired check: `ΔKLD = +0.0002`, `ΔTop-1 = −0.02 pp`) |
| **`FP8` (E4M3)** | `6.50 KiB/tok` | `0.81 GiB` | `1.63 GiB` | `3.25 GiB` | **`6.50 GiB`** | Fast on Ada/Blackwell |
| **`NVFP4` / `Q4_1` / `sk4v4`** *(global only, SWA stays FP16)* | `3.50–3.70 KiB/tok` | `0.46 GiB` | `0.93 GiB` | `1.85 GiB` | **`3.70 GiB`** | Meta official recipe; **Basalt warns of noticeable KLD drop** (`0.0493 → 0.0538`; long-ctx `0.0456 → 0.0567`) |

### Two Crucial Architectural Consequences for Local Benchmarking

1. **No MoE Expert-Offload Free Lunch — VRAM Fit Rules Everything:** Unlike Mistral 5 Nano (`6.7B` active) or Qwen4 (`3B` active), Muse Glimmer 1.5 reads **100% of its 26.51B transformer weights on every forward pass**. Spilling layers to CPU/RAM collapses decode speed. Conversely, keeping `token_embd` (`2.50 GiB` BF16 / `722 MiB` NVFP4) in pinned host RAM costs virtually zero speed, allowing **sub-4-bit trellis & GSQ-RCO quants (`6.8–11.2 GiB` GPU weights) to fit 100% in VRAM on 12 GB and 16 GB cards** — and potentially even an 8 GB card!
2. **Dense Global Attention at 512K–1M Reverses DFlash-2's Speedup:** Because Glimmer's 13 global layers use **full dense attention** (unlike Mistral 5 Nano's sparse DSA or Qwen4's sparse QSA), reading 1M dense keys per step is heavy. NInfer-all measured that at `1M` context, verifying 4 drafted tokens against 1M dense keys actually **slowed decode by −21% on RTX 5090, −26% on RTX 4090, and −35% on RTX 3090** vs. plain `--spec none`! Finding the exact context crossover point for DFlash-2 is essential.

---

## 2. Public Quality Benchmarks — 3-Way Head-to-Head

Compiled directly from [`meta-models/Muse-Glimmer-1.5-30B/README.md`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and [`mistralai/NemoChonk-Nano-95B-A7B-Preview/README.md`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (both reporting on **Artificial Analysis Intelligence Index v5.0.2**), plus ISTA-DASLab's published BF16 baselines and our own measured Mistral 5 Nano results ([`mistral5-nano/MASTER_REPORT.md`](../mistral5-nano/MASTER_REPORT.md)):

| Category & Benchmark | **Muse Glimmer 1.5 30B** (`xhigh`, Dense 30B) | **Mistral 5 Nano** (`max`, MoE 95B-A7B) | **Qwen4-35B-A3B** (`xhigh`, MoE 35B-A3B) | Muse Glimmer 1.0 (`high`) | Primary Source |
|---|---:|---:|---:|---:|---|
| **AA Intelligence Index v5.0.2** | **34** | **35.6** | 24.7–25 | 6 | Meta & Mistral model cards |
| **AA Output Tokens / Task (↓)** | **66.2K** *(3.1× leaner than Qwen4)* | — | 205.1K | 26.1K | Meta model card |
| **DeepSWE v1.1** (`mini_swe_agent_v2`) | **74.1%** *(Meta)* / 67.3% *(ISTA 1-run)* | **70.8%** *(ISTA-DASLab)* | 63.0% | 4.4% | Meta card; ISTA-DASLab |
| **Terminal-Bench 4.1 (AA)** | **34.9%** | 32.8% *(25.8% Vibe)* | 21.2% | 0.5% | Meta & Mistral cards |
| **FrontierCode 2.0 (AA)** | 26.2% | **28.2%** | 16.1% | 1.3% | Meta & Mistral cards |
| **AutomationBench (AA)** | 65.0% | **70.2%** | 57.9% | 6.8% | Meta & Mistral cards |
| **GDP.pdf (AA)** | **26.8** | 23.6 | 15.6 | 10.0 | Meta & Mistral cards |
| **Terminal-Bench-Science 0.1 (AA)** | **18.1** | **18.1** | 5.2 | 0.0 | Meta & Mistral cards |
| **HLE Diamond (AA)** | **24.7** | **24.6** | 11.1 | 9.1 | Meta & Mistral cards |
| **Agent's Last Exam (ALE v1.1)** | **39.7%** | — | 28.9% | 13.2% | Meta model card |
| **DeepSearchQA** | **90.7%** | — | 88.6% | 85.3% | Meta model card |
| **AA-Briefcase v1.1** | **1547 Elo** | 54.6 *(pct)* | 1485 Elo / 49.4 | 480 Elo | Meta & Mistral cards |
| **MLCR (AA)** | **23.3** | — | 5.6 | — | Meta model card |
| **OSWorld v2.1 (Multimodal Agent)** | **32.1%** | — | 17.2% | 1.9% | Meta model card |
| **VideoMME v2 / MMMU-Pro** | **66.0% / 80%** | — | 62.8% / 76% | 52.3% / 74% | Meta model card |
| **AIME 2025 (`avg@16`, BF16)** | **100.00%** | — *(AIME 2024: 97.8–98.9%)* | — | — | ISTA-DASLab eval |
| **GPQA-Diamond (`avg@3`, BF16)** | **90.74%** | — | — | — | ISTA-DASLab eval |
| **LiveCodeBench v6 (`avg@3`, BF16)** | **91.05%** | — | — | — | ISTA-DASLab eval |
| **Siren AgentDojo attack pass@5 (↓)** | **1.3%** *(benign 95.9%)* | — | 6.5% *(benign 95.6%)* | 32.2% | Meta model card |

**Headline Takeaway:** On paper, **Muse Glimmer 1.5 30B goes toe-to-toe with Mistral 5 Nano (95B)** — edging it out on DeepSWE v1.1 (`74.1` vs `70.8`), Terminal-Bench 4.1 (`34.9` vs `32.8`), and GDP.pdf (`26.8` vs `23.6`), tying on HLE Diamond (`24.7` vs `24.6`) and Terminal-Bench-Science (`18.1`), and trailing slightly on AutomationBench (`65.0` vs `70.2`) and FrontierCode (`26.2` vs `28.2`) — while beating `Qwen4-35B-A3B` across almost every agentic/coding benchmark using **68% fewer output tokens**, in a **10–18 GiB total footprint** (3× smaller than Mistral 5 Nano!).

---

## 3. Public Quantization Quality Benchmarks (The "QAT vs. Clean-Room PTQ" Surprise)

Five independent primary sources have published quantization fidelity benchmarks against `meta-models/Muse-Glimmer-1.5-30B` BF16:

### 3A. Official Meta QAD/QAT Checkpoints vs. Unsloth Dynamic v3.1 GGUF
Sources: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and [`unsloth.ai/docs/models/muse-glimmer`](https://unsloth.ai/docs/models/muse-glimmer) (10-domain KLD + 128K long-context Top-1):

| Pack | Source / Method | File Size | Mean KLD vs BF16 (↓) | Avg Top-1 (↑) | 128K Top-1 (↑) | Key Finding |
|---|---|---:|---:|---:|---:|---|
| `Q8_0` (Unsloth) | PTQ from BF16 | `27.58 GiB` (`29.61 GB`) | `0.0054` | `98.60%` | `98.74%` | Near-BF16 reference |
| `UD-Q6_K_XL` (Unsloth) | PTQ from BF16 | `24.44 GiB` (`26.25 GB`) | `0.0066` | `98.33%` | `98.74%` | Within 0.3 pp of Q8_0 |
| `UD-Q5_K_XL` / `UD-Q5_K_M` | PTQ from BF16 | `20.28 / 17.88 GiB` | `0.0105 / 0.0142` | `97.49% / 96.96%` | — | Strong 24 GB+ PTQ |
| **`UD-IQ4_XS` (Unsloth)** | **PTQ from BF16** | **`14.60 GiB` (`15.68 GB`)** | **`0.0311`** | **`94.87%`** | **`96.77%`** | **2× lower KLD than Meta QAT!** |
| `NVFP4` (Meta QAT, 8-bit act / FP4 act) | Meta QAD/QAT | `15.24 GiB` (`16.36 GB`) | `0.0555 / 0.0720` | `92.57% / 91.19%` | — | Meta claims `-1.3%` task avg loss |
| `UD-Q4_K_XL` / `Meta INT4-Q4_K` | Meta INT4 QAT → GGUF | `14.61 GiB` (`15.69 GB`) | `0.0668 / 0.0668` | `91.21% / 91.18%` | — | Unsloth matches 99.90% QAT weights vs Meta's 96.59% (DFlash: 99.92% vs 77.57%); Meta claims `-2.0%` task loss |
| `UD-IQ3_M` (Unsloth) | PTQ from BF16 | `12.44 GiB` (`13.35 GB`) | `0.0545` | `92.52%` | — | 16 GB budget option |
| `UD-IQ2_XXS` (Unsloth) | PTQ from BF16 | `10.00 GiB` (`10.74 GB`) | `0.1085` | `88.87%` | `93.85%` | 12 GB extreme GGUF |

### 3B. ISTA-DASLab GSQ-RCO Non-Uniform GGUFs (Actual Downstream Reasoning & Coding Tasks!)
Source: [`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (`xhigh`, official sampling, `llama.cpp`; `token_embd` `2.69 GB` BF16 stays in CPU RAM):

| Variant | Avg bpw (non-embd) | **GPU VRAM Weights** | File Size | AIME 2025 (`avg@16`) | GPQA-D (`avg@3`) | LiveCodeBench v6 (`avg@3`) | Task Avg | Recovery | DeepSWE 1.1 (1 run) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base BF16** | `16.00` | `53.02 GB` | `55.7 GB` | `100.00` | `90.74` | `91.05` | `93.93` | `100.0%` | `67.26` |
| `GSQ-RCO IQ3_S` | `3.24` | `10.75 GB` (`10.01 GiB`) | `12.52 GiB` | `99.38` | `88.72` | `90.29` | `92.80` | `98.8%` | `72.57` |
| **`GSQ-RCO IQ3_XXS`** | **`3.00`** | **`9.94 GB` (`9.24 GiB`)** | **`11.76 GiB`** | **`98.96`** | **`90.40`** | **`91.62`** | **`93.66`** | **`99.7%`** | **`69.03`** |
| `GSQ-RCO IQ2_S` | `2.75` | `9.12 GB` (`8.48 GiB`) | `10.99 GiB` | `98.96` | `87.21` | `90.29` | `92.15` | `98.1%` | `61.95` |
| `GSQ-RCO IQ2_XS` | `2.50` | `8.30 GB` (`7.72 GiB`) | `10.23 GiB` | `97.50` | `86.87` | `85.90` | `90.09` | `95.9%` | `65.48` |

### 3C. Basalt Packs — Official NVFP4 vs. MXFP8 vs. Dense STQ (`PAIR1`) Trellis Quants
Sources: [`jesdga/Muse-Glimmer-1.5-Basalt`](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt), [`florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt`](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt), and [`jesdga95/basalt/docs/precision/museglimmer.md`](https://github.com/jesdga95/basalt/blob/main/docs/precision/museglimmer.md) (`basalt-quality-v2`, 417 self-generated BF16 conversations, 322,164 assistant tokens):

| Basalt Pack | Text Weights (`GiB`) | Disk Size (`GiB`, incl. DFlash + Vision) | **Overall KLD (↓)** | **Top-1 (↑)** | **PPL Ratio (↓)** | Code KLD | Reason KLD | Long-Ctx KLD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MXFP8` (from BF16, `--kv int8`) | `26.80` | `30.14` | **`0.0084`** | **`97.19%`** | — | — | — | — |
| **`STQ 3.50bpw-Attn4.00`** (`--kv fp16/int8`) | **`11.93`** *(~11.2 GPU)* | `15.32` | **`0.0353`** | **`94.27%`** | **`1.0386`** | **`0.0182`** | **`0.0054`** | **`0.0270`** |
| Official `NVFP4` (`--kv int8`) | `14.59` | `17.98` | `0.0493` | `93.09%` | `1.0707` | `0.0267` | `0.0116` | `0.0456` |
| Official `NVFP4` (**`--kv nvfp4`**) | `14.59` | `17.98` | `0.0538` | `92.74%` | `1.0770` | `0.0311` | `0.0132` | `0.0567` |
| **`STQ 3.00bpw-Attn3.50`** | **`10.47`** *(~9.75 GPU)* | `13.86` | `0.0638` | `92.43%` | `1.0689` | `0.0325` | `0.0107` | `0.0450` |
| `STQ 2.50bpw-Attn3.00` | `9.00` *(~8.28 GPU)* | `12.39` | `0.1201` | `89.61%` | `1.1404` | `0.0614` | `0.0209` | `0.0807` |
| `STQ 2.00bpw-Attn2.50` | **`7.54`** *(~6.83 GPU)* | `10.93` | `0.2489` | `84.90%` | `1.3121` | `0.1316` | `0.0485` | `0.1649` |

### 3D. ExLlamaV3 (`EXL3-KFC` & `Honkware EXL3`) — Highest PTQ Fidelity per GiB on Paper
Sources: [`spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw`](https://huggingface.co/spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw) (`sealed_140` 286K tok + `sealed_long_8k` post-2048) & [`Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw):

| EXL3 Build | Core GPU GiB *(incl. 2.50 GiB BF16 embd)* | Est. GPU w/ CPU embd | Med KLD (↓) | Mean KLD (↓) | Conf Flip (↓) | 8K Long Med KLD (↓) |
|---|---:|---:|---:|---:|---:|---:|
| **`EXL3-KFC 5.10bpw`** | `18.42` | `~15.92` | **`0.000642`** | **`0.00291`** | **`0.221%`** | **`0.000586`** *(beats Bartowski Q6_K by 3.39 GiB!)* |
| **`EXL3-KFC 4.35bpw`** | `16.23` | `~13.73` | **`0.001541`** | **`0.00671`** | **`0.610%`** | **`0.001368`** *(beats UD-Q5_K_M by 1.65 GiB!)* |
| **`EXL3-KFC 3.35bpw`** | **`13.30`** | **`~10.80`** | **`0.005726`** | **`0.02559`** | **`2.278%`** | **`0.005056`** *(beats UD-IQ4_XS by 1.30 GiB!)* |
| `Honkware EXL3 4.0bpw` | `15.18` | `~12.68` | `0.003599` | `0.01473` | `1.359%` | `0.003373` |
| `Honkware EXL3 3.0bpw` | `12.25` | `~9.75` | `0.014184` | `0.05362` | `4.435%` | `0.012874` |
| `Honkware EXL3 2.5bpw` | `~10.8` *(8.3 GiB VRAM)* | `~8.30` | *(wiki2: 0.0655)* | *(self-gen: 0.1234)* | — | — |

---

## 4. Public Engine, Speed, Hardware & Max-Context Benchmarks

Nine active engine stacks support Muse Glimmer 1.5 30B as of Dec 26, 2026:

### 4A. NVIDIA 32 GB Blackwell (`RTX 5090` / `RTX PRO 6000`)

| Engine & Pack | KV & Context | Plain Decode (`--spec 0`) | **DFlash-2 Decode** | Prefill (`tok/s`) | Primary Source |
|---|---|---:|---:|---:|---|
| **`Basalt v0.11.0`** `NVFP4` (`17.98 GiB`, 400W 5090) | `int8` / `nvfp4` (**1M fits!**) | `89–91` | **`292` conv · `199` prose · `999→1,805` struct** | **`11,715` (4K) · `10,268` (16K) · `5,295` (128K)** | `jesdga95/basalt` v0.10/v0.11 |
| **`NInfer-all`** `NVFP4` (`17.98 GiB`, 575–600W 5090) | `F16` / `int8` / `sk4v4` | `96–117` | **`281` (4K) · `266` (64K) · `465` code · `151` story** | **`9,750` (4K)** · `7,900` (64K) | `iamwavecut/ninfer-all` docs |
| **`NInfer-all`** `GSQ-RCO IQ3_XXS` (`15.13 GiB`, 600W 5090) | `F16` (1M ctx tested!) | `134` (4K) · `123` (64K) · **`54.1` (1M!)** | `274` (4K) · `242` (64K) · **`42.9` (1M — DFlash −21%!)** | `4,320` (4K) · `4,010` (64K) · **`1,390` (1M, 12m)** | `iamwavecut/ninfer-all` docs |
| **`Strata v0.2.38`** (`strata-glimmer` `UD-Q4_K_XL` / `IQ3_S` / `IQ2_XS`) | `auto` | `91 / 94 / 110` | **`210 / 180 / 183` chat · `441–1,635` edits** | — | `Niko1221/Strata` v0.2.38 |
| **`muse-inference`** (Meta official PyTorch/Helion, `NVFP4`/`INT4`) | `nvfp4` / `q4_1` | `~75` | **`259–272`** (128 tok) · **`162–183`** (128K) | `5,400–12,900` | Meta / community tests |
| **`llama.cpp` / Unsloth** (`UD-Q4_K_XL` + DFlash) | `f16` / `q4_1` | — | `200–300` *(claimed peak)* | — | Unsloth guide |

### 4B. NVIDIA 24 GB Enthusiast (`RTX 4090` Ada & `RTX 3090` Ampere)

| GPU | Engine & Pack | KV & Context | Plain (`tok/s`) | **DFlash-2 (`tok/s`)** | Prefill (`tok/s`) | Primary Source |
|---|---|---|---:|---:|---:|---|
| **RTX 4090 (24 GB)** | **`NInfer-all`** `NVFP4` (`17.8 GiB` VRAM) | `F16` (128K) / `sk4v4` | `68.1` (4K) · `64.9` (64K) | **`173` (4K) · `185` (64K) · `257` code · `84` story** | `2,410` (4K) · `2,238` (64K) | `iamwavecut/ninfer-all` |
| **RTX 4090 (24 GB)** | **`NInfer-all`** `GSQ-RCO IQ3_XXS / IQ2_S / IQ2_XS` | `F16` (64K) / `int8` (**1M!**) | `75 / 81 / 87` · **`42.0` (1M!)** | **`140 / 174 / 178`** (4K) · **`31.1` (1M, −26%)** | `3,381` (4K) · **`1,150` (1M, 14.5m)** | `iamwavecut/ninfer-all` |
| **RTX 4090 (24 GB)** | **`Strata v0.2.38`** `IQ2_XS / IQ3_S / UD-Q4_K_XL` | `auto` | `85 / 68 / 52` | **`191 / 156 / 137` chat** · up to `1,172` edits | — | `Niko1221/Strata` v0.2.38 |
| **RTX 3090 (24 GB)** | **`alesha-pro/Strata`** (`sm_86` fork, `GSQ-RCO IQ3_XXS`) | `int8` (up to `256K`) | **`65.2`** | **`272.5` code · `324.3` math · `305.3` ret** | `2,067` (9K) · `1,509` (256K) | `alesha-pro/Strata` |
| **RTX 3090 (24 GB)** | **`alesha-pro/Strata`** (`sm_86` fork, Meta `Packed INT4`) | `int8` | — | **`236.6` code · `300.0` math · `267.6` ret** | `1,657–1,823` | `alesha-pro/Strata` |
| **RTX 3090 (24 GB)** | **`NInfer-all`** `NVFP4` / `IQ3_XXS` | `F16` (64K) / `int8` (**1M!**) | `57` / `71` · **`22.6` (1M!)** | `128` (4K) · `226` code · **`14.7` (1M, −35%)** | `1,530` (4K) · **`515` (1M, 32m)** | `iamwavecut/ninfer-all` |
| **RTX 3090 (24 GB)** | `llama.cpp` (`Q4_K` / `IQ3_XXS` + DFlash-15) | `f16` | `50.2` (`IQ3_XXS`) | `156–221` (`Q4_K`) / `114–149` (`IQ3_XXS`) | `848–1,373` | `alesha-pro` baseline |
| **RTX 3090 (24 GB)** | `muse-inference` (Meta INT4 + DFlash-15) | `q4_1` | — | `151–206` | `1,303–2,236` | `alesha-pro` baseline |

### 4C. Small Hardware — 16 GB, 12 GB & 8 GB VRAM (The Core Frontier!)

| VRAM Tier | Engine & Pack | KV & Context | Peak VRAM | Plain (`tok/s`) | **DFlash-2 (`tok/s`)** | Prefill (`tok/s`) | Source / Caveat |
|---|---|---|---:|---:|---:|---:|---|
| **16 GB Blackwell** (`RTX 5070 Ti`) | **`Basalt main`** **`STQ 3.00bpw-Attn3.50`** | `int8` (`128K` VRAM / **`512K`** `--kv-resident auto`) | `~14.4 GiB` | **`60.0`** | **`159.4` conv · `120.5` prose · `572.6` struct** | `2,419` (16K) | `florian862-art` (beats 2×16G NVFP4!) |
| **16 GB Blackwell** (`RTX 5070 Ti`) | **`Basalt fork`** (`nan0bug00`) `GSQ-RCO IQ3_XXS` | `fp8` (`256K` pure VRAM + Vision dyn!) | `14.0 GiB` | — | `78.7` prose · `121.6` code · `102.0` @ 37K | `1,761–1,902` | `StopTryharding` |
| **16 GB Blackwell** (`RTX 5060 Ti`) | **`Strata v0.2.38`** `IQ2_XS / IQ3_S` | `auto` | — | `42 / 34` | `64 / 58` chat · `401–461` edits | — | `Niko1221/Strata` |
| **16 GB Ada** (`RTX 4080S`) | **`NInfer-all`** `GSQ-RCO IQ3_XXS` | `F16` (`64K` / `128K` + vision stream) | `15.0 GiB` | `68.8` (4K) · `63.8` (64K) | **`139.8`** (4K) · **`123.3`** (64K) | `2,200` (4K) · `1,840` (110K) | `iamwavecut/ninfer-all` |
| **16 GB Ada** (`RTX 4080`) | **`Basalt-RTX40`** `IQ3_S` (AtomicChat) | `nvfp4` (`256K` + `--spec 8`) | — | — | up to **`131.3`** | up to `2,199` | `FahadAlAlawi` (1 number only) |
| **16 GB Budget** *(sim on 3090)* | **`alesha-pro/Strata`** `GSQ-RCO IQ3_XXS / IQ3_S` | `int8` (**`256K`**, 6/6 needle!) | **`14.10 / 14.89 GB`** | — | **`210.9 / 183.9`** @ 256K! | `1,509 / 1,572` | Budget-capped on 3090 |
| **12 GB Blackwell** (`RTX 5060 Ti` sim for `5070 12G`) | **`BlackwellXceed-Dense (bxd)`** `VTQ Win12G-DFlash` | `int8` (`4K–32K` tested; 0% spill) | **`10.53 GiB`** | `33.9` (`Win12G` HQ) | **`74.7` prose · `160.0` code · `295.9` struct** | `1,570` (4K) · `1,381` (32K) | `karwin7664` (`×1.5` on 5070 12G) |
| **12 GB Blackwell** | **`Basalt main`** `STQ 2.50` (`--spec 0`) / `STQ 2.00` (`--spec 16`) | `int8` (`--kv-resident auto` **up to 512K**!) | `~10.3 / ~11.5 GiB` | *Untested!* | *Untested!* | *Untested!* | Published Dec 24, no 12G benches yet |
| **12 GB Ampere** (`RTX 3060 12G`) | **`NInfer-all`** `GSQ-RCO IQ2_XS` / `IQ2_S` | `F16` (`64K` `IQ2_XS` / `32K` `IQ2_S`) | `11.4 / 11.5 GiB` | `30.1 / 28.7` | **`42.9`** (4K) · `28.3` (64K) | `581–597` | `iamwavecut/ninfer-all` |
| **12 GB Ampere** (`RTX 3060 12G`) | **`Strata v0.2.38`** `GSQ-RCO IQ2_XS` | `auto` | — | `26` | **`43` chat** · `52–251` edits | — | `Niko1221/Strata` |
| **12 GB Budget** *(sim on 3090)* | **`alesha-pro/Strata`** `IQ3_XXS` (solo) / `IQ2_XS` (+DF) | `q4` (**`256K`** solo / **`128K`** +DF, 6/6 needle!) | **`11.76 / 11.68 GB`** | **`54.9 / 59.4`** @ 256K | **`206.7`** @ 128K! | `1,419–1,603` | Budget-capped on 3090 |
| **11 GB Turing** (`RTX 2080 Ti`) | **`Strata v0.2.38`** `GSQ-RCO IQ2_XS` | `auto` | — | `28` | `28` chat · `31–164` edits | — | `Niko1221/Strata` |
| **12 GB AMD** (`RX 6700 XT`) | **`Strata v0.2.38`** `GSQ-RCO IQ2_XS` | `128K` (0 OOM) | — | `9` | `28` chat | — | `Niko1221/Strata` |
| **8 GB VRAM** (`RTX 3070 / 4060 / 5060 8G`) | **NO ENGINE BENCHMARKED YET** | — | — | *Reddit rumors: `3–19 tok/s` layer offload* | *Untested!* | *Untested!* | **Major gap:** `STQ 2.00` (`6.83 GiB` GPU) & `Strata` RAM overflow untested! |

### 4D. Non-NVIDIA & Apple Silicon Highlights (For Context)
- **Apple M5 Max (128 GB):** `muse-inference` `55.6 tok/s` (128 tok) / `45.8 tok/s` (128K); `Strata v0.2.38` `43–53 tok/s` (`IQ2_XS`), `83–187` edits.
- **AMD Radeon AI PRO R9700 (32 GB):** `Strata v0.2.38` `133 tok/s` chat / `240–512` edits (`IQ2_XS`); **`Radiance 2.12.1`** (`IQR-S-V4` + `i8` head + DFlash-2) `98.8–103.5 tok/s` with **2.1M tokens (`2× 1M`) of `i8` KV cache** in 27.44 GiB!
- **Intel Arc Pro B70 (32 GB):** `Strata v0.2.38` `94–102 tok/s` chat (`IQ2_XS`).

---

## 5. The 6 Concrete Gaps Public Benchmarks Have NOT Answered Yet

1. **No Unified Cross-Engine Speed & Context Shootout:** Every engine author tested different prompts, different power limits, different sampling/temperatures, and different context depths. Nobody has run **`Basalt` (`NVFP4` & `STQ`) vs. `NInfer-all` (`NVFP4` & `GSQ-RCO`) vs. `Strata` (upstream `strata-glimmer` + `alesha-pro` `sm_86`) vs. `Basalt-RTX40` vs. `ExLlamaV3` / `buun-llama-cpp` (`EXL3-KFC`) vs. `BlackwellXceed-Dense (bxd VTQ)` vs. `llama.cpp` vs. `muse-inference`** on the exact same cold-nonce `2K → 1M` ladder.
2. **The QAT vs. Clean-Room PTQ Quality Paradox:** Unsloth, Basalt STQ, and EXL3-KFC all show Meta's official QAT `NVFP4`/`INT4` has **higher KLD vs. BF16** than smaller PTQ/trellis quants (`STQ 3.50`, `UD-IQ4_XS`, `EXL3-KFC 3.35/4.35`), yet **nobody has compared them head-to-head on real downstream tasks** (HumanEval 164, AIME 2024/2025, 64K–512K Multi-Hop, Uncapped Breakout HTML/JS) — nor measured whether `STQ 2.50/2.00` or `VTQ Win12G` (which only reported KLD/SQNR!) survive real coding & math.
3. **4-Bit KV Cache (`NVFP4` / `Q4_1` / `sk4v4`) vs. `INT8` KV Retrieval Accuracy Cliff:** Basalt's KLD warning against `--kv nvfp4` contradicts Meta's official recipe and `alesha-pro/Strata`'s 12 GB 256K `q4` claim. Nobody has run multi-hop / scattered-sum retrieval at `128K–1M` comparing `FP16` vs. `INT8` vs. `FP8` vs. `NVFP4/Q4_1` KV!
4. **8 GB & 10 GB VRAM Floor (True Minimum Hardware):** Does `Basalt STQ 2.00bpw-Attn2.50` (`~6.83 GiB` GPU weights with auto `token_embd` RAM offload + `--kv-resident auto`) actually boot and run **100% GPU weights on an 8 GB card**?! How fast is `Strata` / `llama.cpp` partial layer offload on 8 GB, and does DFlash-2 rescue dense-model RAM offloading by amortizing weight transfers over 8–16 verified tokens?
5. **12 GB & 16 GB Max-Context & Host-KV Spilling Reality:** Can `12 GB` actually run `256K–512K` (`Basalt STQ + --kv-resident auto` vs. `alesha-pro/Strata` `q4` vs. `NInfer` `IQ2_XS`) and can `16 GB` reach **`512K–1M`** without collapsing to unusable speeds?
6. **Exact DFlash-2 Context Crossover & Draft-Width Tuning:** NInfer proved DFlash-2 flips to a **−21% to −35% slowdown at 1M context** (and `15` drafts loses to `7` or `7 / --draft-min-p 0.7` at 64K on non-repetitive prose). Where is the exact context & task crossover on every engine (`Basalt --spec 16` vs `NInfer 7/adaptive` vs `Strata` vs `llama.cpp`)?
