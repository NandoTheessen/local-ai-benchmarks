# Qwen4-35B-A3B Master Benchmark Report: Engines (`llama.cpp` vs. `Strata` vs. `Basalt`), Quality Shootout, 8 Hardware Tiers & "What Is Actually Worth It?"

**Measured:** December 16–17, 2026 (`llama.cpp` commit `dd3417bdc`, `unsloth/Qwen4-35B-A3B-GGUF`) & December 24, 2026 (`Strata v0.2.41` / engine `0.1.93`, `strata-engine/Qwen4-35B-A3B-Strata`, plus clean `llama.cpp` rematches on 16 GB, 24 GB & 48 GB).  
**Zero Qwen4 / Strata RunPod pods remaining** (all benchmark pods terminated & verified `HTTP 204`).

---

## 1. Quality Shootout: `BF16` vs. `UD-Q4_K_M` vs. `Strata` (`Compact v2`, `Compact v3`, `Balanced v3`)

### 1a. Fixed-Harness Accuracy Shootout (Dec 24, 2026 · Same `RTX 6000 Ada` 48 GB Pod · `0` Truncations on Strata)

Fixes the Dec 17 AIME `max_tokens=6144` truncation bug (Audit C1) and uses Qwen/Strata's official thinking sampling (`temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`, `max_tokens=32768`, `avg@3` seeds `[42, 43, 44]`, strict `content`-only `\boxed{}` grading) plus true random-integer Multi-Hop prompts (Audit M3):

| Model / Pack | Backbone Size *(excl. 11.5 GB PLE)* | HumanEval (164, `temp=0`, `4K` cap) | AIME 2024 `avg@3` (`32K`, `temp=1.0`, `high`) | Per-Seed (`42 / 43 / 44`) | Wrong / Truncated | 64K & 126K Multi-Hop *(random ints)* | Breakout HTML (`node --check`) |
|---|---:|---:|---:|---|---:|---:|---|
| **`Strata Compact v2`** *(HF README)* | 11.49 GB | **142/164 (`86.59%`)** @ `487.4 tok/s` | **11.67/30 (`38.89%`)** | `11 / 13 / 11` | `55` wrong · `0` trunc | **6/6 (`100%`)** | ✓ (`279`L, `337.9 tok/s`) |
| **`Strata Compact v3`** *(Installed default)* | 15.26 GB | **153/164 (`93.29%`)** @ `483.4 tok/s` | **25.00/30 (`83.33%`)** | `26 / 23 / 26` | `15` wrong · `0` trunc | **5/6 (`83.3%`)** *(3/3 @ 126K)* | ✓ (`400`L, `339.4 tok/s`) |
| **`Strata Balanced v3`** | 24.87 GB | **155/164 (`94.51%`)** @ `454.3 tok/s` | **28.33/30 (`94.44%`)** | `27 / 29 / 29` | `5` wrong · `0` trunc | **6/6 (`100%`)** | ✓ (`661`L, `321.2 tok/s`) |
| **`llama.cpp UD-Q4_K_M`** *(same pod)* | 23.66 GB | **156/164 (`95.12%`)** @ `268.7 tok/s` | **`28.00/30` (`93.33%` avg@2)** *(75/80 = `93.75%` incl. partial `s44`)* | `27 / 29 / 19 of 20*` | `1` wrong · `4` trunc *(of 80)* | *(6/6 on Dec 17)* | *(✓ `416`L on Dec 17)* |

*\*`llama.cpp UD-Q4_K_M` finished HumanEval (164/164) and 80/90 AIME runs before a local server restart stopped the pod; verbatim logs archived in [`results/strata/accuracy/raw/`](./results/strata/accuracy/raw/).*

### 1b. Prior `BF16` (112.8 GB) vs. `UD-Q4_K_M` (35.2 GB) Shootout (Dec 17, 2026 · Same `RTX PRO 6000` 96 GB Pod)

Deterministic decoding (`temp=0, seed=42`), annotated with Dec 24 forensic audit corrections:

| Evaluation | `BF16` (112.8 GB · ~73 GiB VRAM) | `UD-Q4_K_M` (35.2 GB · ~28 GiB VRAM) | Delta / Verdict |
|---|---:|---:|---|
| **WikiText-2 Perplexity** (`10,200` eval tok · `-c 512 --chunks 40`)¹ | `6.665 ± 0.176` | Ratio `0.9957` (ΔPPL `-0.028`) · Mean KLD **`0.053`** · Same Top-1 **`91.20%`** | Practically lossless prose |
| **C++ Code Perplexity** (`10,200` eval tok · `llama.cpp/src/*.cpp`)¹ | `1.917 ± 0.039` | Ratio `0.9985` (ΔPPL `-0.003`) · Mean KLD **`0.031`** · Same Top-1 **`96.54%`** | **96.5% identical top token on code** |
| **HumanEval (all 164 Python tasks)** | **154 / 164 (`93.90%`)** @ `227.9 tok/s` | **153 / 164 (`93.29%`)** @ **`341.0 tok/s`** | **−0.6% (1 task diff), +50% faster** *(151 both pass, 8 both fail; 1 Q4 task hit old `1024` cap)* |
| **AIME 2024 (30 math · clipped @ `6144` tok, Audit C1)**² | **24 / 30 (`80.0%`)** raw · **`23/23 (100%)`** finished (`7` trunc) | **24 / 30 (`80.0%`)** raw · **`22/23 (95.7%)`** finished (`7` trunc) | **Old tie was clipped at `6,144` tok**; Q4 thought `+45.6%` longer on finished runs. Clean `32K / temp=1.0` run in Table 1a hits **`93.3–94.4%`**! |
| **64K & 128K Multi-Hop (5-hop chain + 6-sum)** | **6 / 6 (`100%`)** (`f16` KV) @ `2,655` read / `199` write | **6 / 6 (`100%`)** (`f16` KV: `10,131` read / `284` write) · **6 / 6 (`100%`)** (`q8_0` KV: `10,002` read / `248` write) | **Zero degradation** on 4-bit **or** `q8_0` KV at 128K! |
| **Uncapped Breakout HTML/JS (`node --check`)** | Complete (`809` lines, 7,352 tok, `33.9 s`, `</html>` ✓, JS ✓) | Complete (`416` lines, 4,027 tok, **`12.2 s`**, `</html>` ✓, JS ✓) | Both finish cleanly & pass JS syntax |
| **`llama-bench` Read 8K (0K → 128K)** | `3,177 → 2,936 tok/s` | **`13,555 → 9,661 tok/s`** *(Zen 5 EPYC 9355 pod)* | **3.3×–4.3× faster prefill** |
| **`llama-bench` Write 256 (0K → 128K)** | `126.4 → 109.3 tok/s` | **`187.1 → 149.2 tok/s`** | **1.4×–1.5× faster decode** |

*¹Audit C4 fix: `llama-perplexity -c 512 --chunks 40` evaluates only the second half of each chunk (`10,200` evaluated tokens for KLD, `10,240` for PPL — previously misstated as `20,480`).  
²Audit C1 fix: Both models hit `finish="length"` on `7/30` problems at `max_tokens=6144`, and the old regex scraped random integers from truncated reasoning (`1` BF16 and `2` Q4 false passes). Table 1a above supersedes this with `max_tokens=32768` + official `temp=1.0`.*

**Headline Quality Verdict:**
- **96 GB `BF16` still isn't worth it:** 4-bit `UD-Q4_K_M` (`95.1%` HumanEval, `~93.8%` AIME) and **`Strata Balanced v3`** (`24.87 GB`, `94.5%` HumanEval, **`94.4%` AIME `avg@3`**) match frontier accuracy at a fraction of the VRAM and **1.7×–4× higher throughput**.
- **Strata `v2` vs. `v3` warning:** Never judge Strata by the outdated HF README (`Compact v2`, `11.49 GB`), which collapses to **`38.9%`** on AIME 2024. The current **`Compact v3` (`15.26 GB`)** installed by `strata launch` recovers **+44.4 points (`83.3%` AIME, `93.3%` HumanEval)** and makes 8–12 GB GPUs genuinely viable.

---

## 2. Hardware & Engine Ladder (`llama.cpp` vs. `Strata` vs. `Basalt`)

German street prices verified **17 Dec 2026** (Geizhals / billiger.de / hwindex / PCPrice.Watch). All Dec 24 Strata & rematch runs verified `cache_n == 0`, `0.0 GB` swap, active-only GPU power (`gpu_util > 5`).

### 2a. Measured `llama.cpp` Hardware Tiers (Dec 16–24, 2026)

| Hardware Tier | VRAM / UM | Quant & Offload | Read 8K (0K → Max) | Write No-Draft (0K → Max) | Breakout 3K (MTP 3) | Long-Context Needle (3/3 ✓) | Peak VRAM | Med / Peak Power | DE Street Price (Dec 2026) | RunPod Rate |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|
| **RTX PRO 6000 Blackwell** *(Zen 5 EPYC 9355 / Zen 4 EPYC 9554)*¹ | 96 GB VRAM | `UD-Q4_K_M` (`-ncmoe 0`) | `13,555` (Zen 5) / `9,163` (Zen 4) → `6,568` (256K) | `183–187 → 122` (256K) | **297–333 tok/s** (10.3 s) | **250K in 33.0–34.1 s** | 33.7 GiB | 250–385 / 482 W | **~€15,669–18,875** | $1.69–2.69/hr |
| **RTX PRO 4500 Blackwell** | 32 GB VRAM | `UD-Q4_K_M` (`-ncmoe 0`) | `5,782 → 3,693` (256K `q8`) | `135.8 → 106.5` (128K `f16`) / `42.9` (256K `q8`) | **214.5 tok/s** (14.2 s) | **128K in 27.6 s · 250K in 61.5 s** | 31.0 GiB | **174 / 204 W** | **~€4,925+ new** | **$0.34–0.72/hr** |
| **RTX 4090** *(EPYC 7282 **PCIe 4** rematch · Dec 24)*² | 24 GB VRAM | `UD-IQ4_XS` (`-ncmoe 0`) | `5,043 → 5,508` (100K `q8` srv) | `140.6 → 96.2` (100K `q8` srv) | **`242.7 tok/s`** *(clean PCIe 4!)* | **100K in 18.3 s** (`127.0` write) | 22.9 GiB | **259 / 345 W** | **~€2,800–2,977 used** | **$0.34–0.89/hr** |
| **RTX 4090** *(old Xeon 6133 **PCIe 3** host · Dec 17)*² | 24 GB VRAM | `UD-IQ4_XS` (`-ncmoe 0`) | `5,972 → 4,296` (128K `q8`) | `151.1 → 86.7` (128K `q8`) | `191.6 tok/s` *(PCIe 3 bottlenecked)* | **100K in 25.2 s** | 23.4 GiB | 194 / 336 W | *(same GPU)* | *(same)* |
| **RTX 3090** *(TR 5995WX PCIe 4)* | 24 GB VRAM | `UD-IQ4_XS` (`-ncmoe 0`) | `5,438 → 3,444` (128K `q8`) | `129.7 → 57.7` (128K `q8`) | **224.7 tok/s** *(194.6 `Q4_K_M`)* | **100K in 28.3 s** | 23.3 GiB | 305 / 313 W | **~€1,500–1,559 used** | **$0.22–0.50/hr** |
| **Mac mini M4 Pro** | 48 GB UM | `UD-Q4_K_M` (PLE CPU/SSD) | `549 → 399` (256K `f16`) | `42.7 → 27.2` (256K `f16`) | **66.6 tok/s** (45.4 s) | **250K in 9m 54s** | 37.5 GiB RSS | **~40–65 W wall** | **~€1,919 used** *(M5 Pro from €2,459)* | n/a |
| **RTX 2000 Ada** *(Sec EPYC 7443 `97.3 GB/s` · Dec 24 rematch)*³ | 16 GB VRAM | `UD-IQ4_XS` (`-ncmoe 12`, `-t 6`) | `1,004 → 975` (29K `q8` srv) | `47.1 → 38.1` (29K srv) | **`80.6 tok/s`** *(clean `cache_n=0` · Dec 17 pod `28.8 GB/s`: `71.1`)* | **29K in 30.1 s** *(32K cap)* | 15.4 GiB | **60 / 63 W** | ~€800 new | **$0.24/hr Sec** |
| **RTX 5080** *(Comm `38.7 GB/s` RAM, `7.7 GB/s` 1t)*³ | 16 GB VRAM | `UD-IQ4_XS` (`-ncmoe 12`, `-t 8`) | `744 → 742` (2K) · `558` real 8K | **`18.4 → 17.6`** *(9.2 @ `-t 16`!)* | **`25.7 tok/s`** *(`1K` cap, Audit C3)* | *(32K cap)* | 15.5 GiB | 58 / 83 W *(`12%` med GPU)* | **~€1,850+ new** | $0.39/hr Comm |

*¹Audit C5 fix: Prefill split reflects two distinct EPYC host generations (`9,163` Zen 4 vs `13,555` Zen 5) because PLE lookups run in host RAM.  
²Audit M1 fix: On a clean PCIe 4 EPYC host, RTX 4090 jumps from `191.6` to **`242.7 tok/s`** under `llama.cpp` MTP 3, beating PCIe 4 RTX 3090 (`224.7 tok/s`) as expected.  
³Audit C3 fix: `RTX 5080` `25.7 tok/s` was capped at `max_tokens=1000` (not 3K); Dec 17 Ada pod `f0vdfq` (`71.1 tok/s`) had `28.8 GB/s` STREAM BW (`71.5 GB/s` came from the OOMed pod) and a `52/56`-tok prompt cache hit on `breakout_3k`. Our Dec 24 `cache_n=0` `RTX 2000 Ada` rematch (`97.3 GB/s` EPYC) verifies **`80.6 tok/s`** Breakout 3K / `50.8 tok/s` @ 29K.*

### 2b. Measured `Strata v0.2.41` Hardware Tiers (8 GB → 24 GB · Dec 24, 2026)

| Physical GPU & Host | Strata Pack | Ctx | Breakout 3K (MTP ON) | Story (Prose) | Prefill (`8K → Max`) | Deep Decode (`29K / 100K`) | Needle 3/3 | Active Power | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| **RTX 3070 (8 GB)** · PCIe 4 ×8 · `20.5 GB/s` | **`Compact v3`** (`15.26 GB`) | 32K | **`97.1 tok/s`** | `49.0` | `2,718 → 2,776` (29K) | **`64.3`** | 29K in `10.4 s` | `150 / 210 W` | `7.21 GiB` |
| **RTX 3080 Ti (12 GB)** · PCIe 4 ×16 · `63.3 GB/s` | **`Compact v3`** (`15.26 GB`) | 32K | **`195.1 tok/s`** | `60.6` | `2,443 → 2,375` (29K) | **`94.8`** | 29K in `12.5 s` | `249 / 298 W` | `11.15 GiB` |
| **RTX 3080 Ti (12 GB)** *(same pod)* | `Compact v2` (`11.49 GB` · *low math!*) | 32K | `215.6 tok/s` | `105.8` | `4,200 → 4,440` (29K) | `130.6` | 29K in `6.6 s` | `290 / 296 W` | `11.14 GiB` |
| **RTX A4000 (15 GiB ECC)** · **PCIe 3 ×16** · Xeon 6133 | `Compact v3` *(spills over PCIe 3)* | 32K | `46.0 tok/s` | `20.7` | `2,206 → 2,313` (29K) | `29.0` | 29K in `12.8 s` | `121 / 138 W` | `13.93 GiB` |
| **RTX 2000 Ada (16 GB, 70 W)** · **PCIe 4 ×8** · `97.3 GB/s` | `Compact v3` *(128K ctx!)* | **128K** | `40.1 tok/s` | `18.5` | **`2,166 → 1,800`** (100K) | `21.1 / 19.8` | **100K in `49.0 s`** | `50 / 70 W` | `14.87 GiB` |
| **RTX 4090 (24 GB)** · PCIe 4 ×16 · `48.2 GB/s` | **`UD-IQ4_XS`** *(exact same GGUF!)* | 128K | **`353.1 tok/s`** *(+45.5%)* | **`199.2`** *(+48%)* | `1,701→4,855` cold · **`9,408`** warm | **`241.2 / 240.2`** *(+89%)* | **100K in `10.8 s`** | `232 / 342 W` | `21.57 GiB` |
| **RTX 4090 (24 GB)** *(same pod)* | **`Compact v3`** (`15.26 GB`) | 128K | **`361.4 tok/s`** | **`228.4`** | **`7,177 → 8,472`** (100K) | **`263.5 / 243.4`** | **100K in `11.7 s`** | `329 / 353 W` | `21.78 GiB` |
| **RTX 4090 (24 GB)** *(same pod)* | `Balanced v3` (`24.87 GB`, spills) | 128K | `266.5 tok/s` | `116.3` | `5,552 → 5,840` (100K) | `131.1 / 126.2` | 100K in `17.5 s` | `264 / 287 W` | `22.88 GiB` |

### 2c. Why Engines Differ So Massively (`llama.cpp` vs. `Strata` vs. `Basalt`)

1. **8–16 GB VRAM Offload Architecture:** `llama.cpp` uses **static layer-coarse offload (`-ncmoe N`)**, running entire MoE layers on CPU RAM (`25.7–80.6 tok/s` on 16 GB, unusable on 8–12 GB). **Strata** uses a **dynamic per-expert VRAM LRU cache + `profile.bin` hot-expert pre-placement + `O_DIRECT` PLE**, keeping the hottest experts from *all* 40 layers in VRAM (`97.1 tok/s` on 8 GB `RTX 3070`, `195.1 tok/s` on 12 GB `RTX 3080 Ti`). *Caveat:* when spilling over narrow/slow PCIe (`PCIe 3 ×16` on A4000 or `PCIe 4 ×8` + `128K` ctx on 70 W `RTX 2000 Ada`), Strata's streaming stalls (`40–46 tok/s`) — so on a low-bandwidth 16 GB card paired with a fast `97 GB/s` EPYC CPU, `llama.cpp -ncmoe 12` (`32K`) actually decoded faster (`80.6` vs. `40.1`), while Strata doubled prefill and unlocked `100K–128K` context.
2. **Same-Host Engine Advantage (24 GB `RTX 4090`, Exact Same `UD-IQ4_XS` GGUF):** Strata beat `llama.cpp` by **+45.5% Breakout (`353.1` vs `242.7`)**, **+48% prose (`199.2` vs `134.5`)**, and **+89% at 100K deep decode (`240.2` vs `127.0`)** via fused CUDA MoE kernels, dynamic `int8` KV (`--kv-grow`), and combined MTP + n-gram lookup drafting.
3. **Blackwell-Only Ceiling (`jesdga95/basalt` Community Suite Reference, `sm_120` only):** On RTX 50-series / RTX PRO Blackwell GPUs, **`Basalt`** adds **native hardware `NVFP4` Tensor Cores** + **`DFlash 2` parallel block-diffusion drafting** (`draft_len ≈ 6.9` on structured code vs. `3` max on MTP 3). Verified single-GPU community medians in `jesdga95/basalt` (`basalt-bench --community`, `NVFP4`, `66K`, not measured on our harness):
   - **RTX 5070 Ti Laptop (12 GB, `n=4`):** `161` prose / `174` conv / **`404` struct** / `5.5K` PF16K *(note: the viral `732 tok/s` laptop tweet is staged/inflated — see [`STRATA_BENCHMARKS.md` §5b](./STRATA_BENCHMARKS.md#5b-fact-check-viral-732-toks-on-a-12-gb-rtx-5070-ti-laptop-tweet-lemondefi1--fawnunwrap))*
   - **RTX 5080 (16 GB, `n=34`):** **`280` prose** / `336` conv / **`779` struct** / `14.4K` PF16K *(~15×–30× faster than `llama.cpp` on the same 16 GB GPU!)*
   - **RTX 5090 (32 GB, `n=32`) / RTX PRO 6000 (96 GB, `n=5`):** **`444–458` prose** / **`1,234–1,242` struct** / `22.2–22.9K` PF16K.
4. **Ampere (`1× RTX 3090`) Ceiling & 3 Universal Local-Rig Traps (`@superalesha` Reference, `alesha-pro/inference-optimization-playbook`):** Even without Blackwell FP4 Tensor Cores, fitting **`ISTA-DASLab GSQ-RCO-IQ3_XXS` (`14.03 GB` GPU, `100.2%` 5-benchmark recovery vs. BF16, `2.098 GB/step`)** 100% in a single **24 GB `RTX 3090`** leaves ~9 GB free for `256K` INT8 KV + `213 MiB` **`DFlash 2`**. On his custom `Strata` fork + 5 fused INT8 TC `IQ2/IQ3` prefill kernels (`5,021 tok/s` `pp8192`), single-stream decode reaches **`265` prose / `298` code / `409` JSON / `981` JSON edit / `1,004 tok/s` agentic edit** (`264–952` @ `256K`, external reference). His 148-hypothesis playbook's core equation (`Decode time = constant GPU step + misses × cost of 1 miss`) and 3 traps directly explain our own anomalies: **(1)** avoid PCIe 3 / narrow-PCIe cold-expert copying (`RTX A4000` `46 tok/s`, `RTX 2000 Ada` `40 tok/s`), **(2)** never blind-max CPU threads across NUMA/CCX (`RTX 5080` `-t 16` halved speed `18.4 → 9.2`), and **(3)** never tune on 24–30 tok microbenches or run wide speculative drafts on offloaded MoEs (`RTX 3070` 8 GB `Compact v2 + MTP` thrash `50.8 → 14.4`, plus short-prompt KL / `-fa off` traps) — full details in [`STRATA_BENCHMARKS.md` §5c](./STRATA_BENCHMARKS.md#5c-ampere-1-rtx-3090-ceiling--3-universal-local-rig-traps--alexey-fateev-superalesha-reference).

> **Forensic Audit Note (Audit C2 — Do NOT Cite Old PLE Claim):** The earlier claim that moving the 11.5 GB PLE table from VRAM to CPU cost "`300 vs 297 tok/s` (~0%)" was invalid — raw PRO 6000 `health.jsonl` confirms `llama.cpp` kept PLE in CPU RAM in *both* runs (`28,939 MiB` VRAM in both). PLE-in-VRAM was never benchmarked.

### 2d. Mid-Session Speed (50% Full of Recommended Max Context, `llama.cpp` ≥ 4-Bit)

| Hardware Tier | Rec. Max Ctx *(≥ 4-bit, MTP 3)* | **50% Depth** | Measured Write @ 50% *(no draft, `llama-bench`)* | Measured Read @ 50% *(8K `llama-bench`)* | Measured MTP 3 @ Deep Context *(server)* |
|---|---:|---:|---:|---:|---|
| **RTX 5080 / RTX 2000 Ada (16 GB)** | **32K** (`UD-IQ4_XS`, `-ncmoe 12`, `q8_0` KV) | **16K** | 5080: `18.4 → 17.6` *(0→32K)* · Ada: `47.1 → 38.1` *(0→29K srv)* | 5080: `744 → 742` *(2K)* · Ada: `1,004 → 975` *(8K–29K srv)* | **Ada rematch (`cache_n=0`):** `80.6` Breakout · **`55.7` @ 16K** · **`50.8` @ 29K** *(5080 `25.7` was `1K` cap only)* |
| **Mac mini M4 Pro (48 GB)** | **256K** (`UD-Q4_K_M`, `f16`/`q8_0` KV) | **128K** | **`32.7 tok/s`** *(exact @ 128K)* | `~450 tok/s` | **`46.0–49.7 tok/s`** *(measured even at full **250K**!)* |
| **RTX 3090 (24 GB)** *(PCIe 4 TR)* | **160K** *(tested 100K srv / 128K bench, `UD-IQ4_XS`, `q8_0` KV)* | **64K–80K** | **`75.9 tok/s`** *(exact @ 64K)* | **`3,836 tok/s`** | **`130.1 tok/s`** *(measured @ **100K** filled!)* |
| **RTX 4090 (24 GB)** *(PCIe 4 EPYC rematch)* | **160K** *(tested 100K srv / 128K bench, `UD-IQ4_XS`, `q8_0` KV)* | **64K–80K** | **`102.6 tok/s`** *(exact @ 64K, bench)* | **`5,508 tok/s`** *(100K srv)* | **`127.0 tok/s`** `llama.cpp` / **`240.2 tok/s` Strata** *(both @ **100K** filled!)* |
| **RTX PRO 4500 (32 GB)** | **256K** (`UD-Q4_K_M` `q8_0` KV) / **200K** (`f16` KV) | **128K / 100K** | **`106.3`** (`f16`) / **`65.1`** (`q8_0`) *(exact @ 128K)* | **`4,500`** (`f16`) / **`4,463`** (`q8_0`) *(matched `-b 4096 -ub 2048`, Audit M2)* | **`125.2 tok/s`** *(exact @ **125K**, `f16` KV)* · `77.9` (@ **250K** `q8_0`) |
| **RTX PRO 6000 (96 GB)** | **256K** (`UD-Q4_K_M`, `f16` KV) | **128K** | **`144.5–149.2 tok/s`** *(exact @ 128K)* | **`6,574`** (Zen 4) / **`9,661`** (Zen 5) | **`284 tok/s`** *(measured @ **64K–128K** multi-hop, `f16` KV)* |

---

## 3. "What Is Actually Worth It?": Buy Local vs. On-Demand Cloud & API at **8 Hours/Day** (Germany, Dec 2026, €0.35/kWh)

With an hourly GPU pod, you pay for **all 8 hours the pod stays up** during your workday (even while reading answers or editing code), whereas local hardware only draws active watts during inference.

**Auditable Assumptions & Formulas (Stand: 17 Dec 2026, DE):**
- **Prices:** Geizhals / billiger.de / hwindex / PCPrice.Watch (17 Dec 2026). **FX:** `1 USD = €0.92`.
- **Electricity:** **`€0.35/kWh`** midpoint (German household range `34–37 ct/kWh`).
- **Hours:** Workdays = `220 d × 8 h = 1,760 h/yr` (`5,280 h / 3 yr`); Daily = `365 d × 8 h = 2,920 h/yr` (`8,760 h / 3 yr`).
- **Blended Local Power (~25% active / 75% idle):** RTX 3090 `162 W`, RTX 4090 `132 W`, RTX PRO 4500 `121 W`, RTX PRO 6000 `175 W`, Mac mini `21 W` *(Audit C6 caveat: Nvidia figures are GPU-only `nvidia-smi` watts & GPU-only Capex assuming an existing PC, whereas Mac mini figures are full-system wall watts & complete-PC Capex).*
- **Formulas:**
  - `Yearly Power (€) = (Avg_W / 1,000) × Hours/yr × €0.35`
  - `3-Yr Local Total (€) = Capex + 3 × Yearly Power`
  - `Break-Even Hours vs. Cloud = Capex / (Cloud_€/hr − Power_€/hr)` (`Work-Yrs = Hours / 1,760`; `Months = Work-Yrs × 12`; `Daily-Yrs = Hours / 2,920`)

### 3a. Total Cost & Break-Even: Buy Local vs. RunPod Hourly Cloud (8 h/day)

| Option | Upfront Capex (DE, Dec 2026) | Yearly Cost (Workdays · 1,760 h) | Yearly Cost (Daily · 2,920 h) | 3-Yr Total @ €0.35/kWh (Workdays / Daily) | Break-Even vs. Same-Tier Secure (Workdays / Daily) | Break-Even vs. Comm (Workdays / Daily) |
|---|---:|---:|---:|---:|---|---|
| **RunPod RTX 3090 (24 GB)** · `$0.22` Comm / `$0.50` Sec (`€3.68/8h`) | €0 | **€356** / **€810** | **€591** / **€1,343** | €1,069–2,429 / €1,773–4,030 | Baseline (`€2,429` / `€4,030` Sec) | Comm cheapest *when in stock* (`LOW` avail) |
| **RunPod RTX PRO 4500 (32 GB, 256K)** · `$0.34` Comm / `$0.72` Sec (`€5.30/8h`) | €0 | **€551** / **€1,166** | **€913** / **€1,934** | €1,652–3,497 / €2,740–5,803 | Baseline (`€3,497` / `€5,803` Sec) | **Now beats buying PRO 4500 on 3 work-yrs!** |
| **RunPod RTX 4090 (24 GB)** · `$0.34` Comm / `$0.89` Sec (`€6.55/8h`) | €0 | **€551** / **€1,441** | **€913** / **€2,391** | €1,652–4,323 / €2,740–7,173 | Baseline (`€4,323` / `€7,173` Sec) | Secure 4090 still more expensive than buying over 3 yrs |
| **RunPod RTX PRO 6000 (96 GB)** · `$1.69` Comm / `$2.69` Sec (`€19.80/8h`) | €0 | **€2,736** / **€4,356** | **€4,540** / **€7,226** | €8,209–13,067 / €13,620–21,679 | Baseline (`€13,067` / `€21,679` Sec) | Brutal if left running 8 h/d: **burst only** |
| **Buy Used RTX 3090 (24 GB)** · existing PC *(162 W GPU avg)* | ~€1,500–1,559 | €100 power | €166 power | **€1,799–1,858 / €1,997–2,056** *(34–37 ct: €1,791–1,875 / €1,983–2,084)* | **2.1–2.2 y** (`3,719–3,866 h`, `25–26 mo`) / **1.3 y** (`15–16 mo`) | **5.9–6.1 y** / **3.5–3.7 y** |
| **Buy Used RTX 4090 (24 GB)** · existing PC *(132 W GPU avg)* | ~€2,800–2,977 | €81 power | €135 power | **€3,044–3,221 / €3,205–3,382** *(34–37 ct: €3,037–3,235 / €3,193–3,405)* | **2.1–2.2 y** (`3,624–3,853 h`, `25–26 mo`) / **1.2–1.3 y** (`15–16 mo`) | **6.0–6.3 y** / **3.6–3.8 y** |
| **Buy Used Mac mini M4 Pro (48 GB)** · complete PC *(21 W wall avg)* | ~€1,919 | **€13 power** | **€21 power** | **€1,958 / €1,983** *(34–37 ct: €1,957–1,960 / €1,982–1,987)* | **1.7 y** (`2,930 h`, `20 mo`) / **1.0 y** (`12 mo`) vs. Sec PRO 4500 | **3.6 y** / **2.2 y** vs. Comm PRO 4500 |
| **Buy New Mac mini M5 Pro (48 GB)** · complete PC *(~21 W est.)* | from €2,459 | **€13 power** | **€21 power** | **€2,498 / €2,523** *(34–37 ct: €2,497–2,500 / €2,522–2,527)* | **2.1 y** (`3,754 h`, `26 mo`) / **1.3 y** (`15 mo`) vs. Sec PRO 4500 | **4.6 y** / **2.8 y** vs. Comm PRO 4500 |
| **Buy New RTX PRO 4500 (32 GB)** · GPU only *(121 W GPU avg)* | ~€4,925+ | €75 power | €124 power | **€5,149 / €5,296** *(34–37 ct: €5,142–5,161 / €5,285–5,317)* | **FLIP: 4.5 y** (`7,943 h`, `54 mo`) / **2.7 y** (`33 mo`) | **10.4 y** / **6.2 y** |
| **Buy New RTX PRO 6000 (96 GB)** · GPU only *(175 W GPU avg)* | ~€15,669–18,875 | €108 power | €179 power | **€15,992–19,198 / €16,206–19,412** *(34–37 ct: €15,983–19,217 / €16,190–19,442)* | **FLIP (workdays): 3.7–4.4 y** (`6,492–7,820 h`, `44–53 mo`) / **2.2–2.7 y** (`27–32 mo`) | **6.0–7.2 y** / **3.6–4.3 y** |

*(Note on 8–16 GB GPUs with Strata/Basalt: an existing 8–12 GB gaming GPU like an RTX 3070/3080 Ti now runs Qwen 4 smoothly via Strata `Compact v3` at `97–195 tok/s` with €0 new Capex, and on Blackwell 50-series `RTX 5080` runs `280–779 tok/s` on Basalt — reversing the old `llama.cpp`-only verdict that 16 GB cards were useless for Qwen 4!)*

### 3b. Cost per 1M Output Tokens & Break-Even vs. Serverless Per-Token API

Using measured `llama.cpp` MTP 3 code-decode speeds (plus Strata 4090 row) and active median power, with `25%` active inference across 3 work-years (`1,320 active h = 4,752,000 active s`):
- `Marginal Power €/1M Output Tokens = (Active_W / 1,000) × €0.35 × (1,000,000 / tok_s / 3,600)`
- `All-In 3-Yr €/1M Output Tokens = 3-Yr Workday Total / (tok_s × 4,752,000 / 1,000,000)`
- `3-Yr Break-Even Volume vs. API = 3-Yr Workday Total / API_€_per_1M`

| Hardware | Active Power / MTP 3 Speed | Marginal Power €/1M Out Tok | 3-Yr Output @ 25% Active | All-In Local €/1M Out Tok | RunPod Secure €/1M (8 h/d / 100% Burst) | 3-Yr Break-Even vs. API @ €0.50 / 1M | 3-Yr Break-Even vs. API @ €1.00 / 1M |
|---|---|---:|---:|---:|---:|---:|---:|
| **Used RTX 3090 (24 GB)** *(`llama.cpp`)* | `305 W` / `224.7 tok/s` | `€0.13` | `1,068M tok` | **€1.69–1.74** | `€2.27` / `€0.57` | `3.60–3.72B` (`100–103M/mo`) | `1.80–1.86B` (`50–52M/mo`) |
| **Used RTX 4090 (24 GB)** *(PCIe 4 `llama.cpp`)* | `259 W` / `242.7 tok/s` | `€0.10` | `1,153M tok` | **€2.64–2.79** | `€3.75` / `€0.94` | `6.09–6.44B` (`169–179M/mo`) | `3.04–3.22B` (`85–89M/mo`) |
| **Used RTX 4090 (24 GB)** *(PCIe 4 **`Strata`**)* | `329 W` / **`361.4 tok/s`** | **`€0.09`** | **`1,717M tok`** | **€1.77–1.88** | `€2.52` / `€0.63` | `6.09–6.44B` | `3.04–3.22B` |
| **Used Mac mini M4 Pro (48 GB)** | `~52.5 W` / `66.6 tok/s` | `€0.08` | `316M tok` | **€6.19** | **`€3.43`** / `€0.86` *(PRO 4500 actual `1,019M` tok, Audit C6)* | `3.92B` (`109M/mo`) | `1.96B` (`54M/mo`) |
| **New Mac mini M5 Pro (48 GB)** *(M4 Pro baseline)* | `~52.5 W` / `66.6 tok/s` | `€0.08` | `316M tok` | **€7.89** | **`€3.43`** / `€0.86` *(PRO 4500 actual `1,019M` tok, Audit C6)* | `5.00B` (`139M/mo`) | `2.50B` (`69M/mo`) |
| **New RTX PRO 4500 (32 GB)** | `174 W` / `214.5 tok/s` | `€0.08` | `1,019M tok` | **€5.05** *(loses to Sec!)* | **`€3.43`** / `€0.86` | `10.30B` (`286M/mo`) | `5.15B` (`143M/mo`) |
| **New RTX PRO 6000 (96 GB)** | `~317.5 W` / `~315 tok/s` | `€0.10` | `1,497M tok` | **€10.68–12.83** *(loses to Sec!)* | **`€8.73`** / `€2.18` | `31.99–38.40B` (`888–1,067M/mo`) | `15.99–19.20B` (`444–533M/mo`) |

*(Audit C6 fix: Mac mini rows previously divided RunPod PRO 4500's 3-yr cost `€3,497` by Mac mini's `316M` tokens = `€11.05/€2.76` instead of PRO 4500's actual `1,019M` tokens = **`€3.43 / €0.86`**, a 3.2× error. On pure €/1M-token basis, renting PRO 4500 beats Mac mini, whereas on total 3-yr calendar spend for 8 h/day availability, Mac mini `€1,958–2,498` still beats RunPod PRO 4500 `€3,497`.)*

---

## 4. Artifact Index

- **Strata + 3-Engine Shootout & Forensic Audit Report:** [`STRATA_BENCHMARKS.md`](./STRATA_BENCHMARKS.md)
  - Accuracy Logs & Summary: [`results/strata/accuracy/raw/`](./results/strata/accuracy/raw/) (`accuracy_summary_from_logs.json`, `accuracy-part1.log`, `accuracy-part2-resume.log`)
  - Real Physical Speed Pods: [`speed-real-8gb/raw/`](./results/strata/speed-real-8gb/raw/) (`RTX 3070`) · [`speed-real-12gb/raw/`](./results/strata/speed-real-12gb/raw/) (`RTX 3080 Ti`) · [`speed-16gb/raw/`](./results/strata/speed-16gb/raw/) (`RTX A4000` PCIe 3) · [`speed-16gb-rematch/raw/`](./results/strata/speed-16gb-rematch/raw/) (`RTX 2000 Ada` same-host rematch) · [`speed-24gb/raw/`](./results/strata/speed-24gb/raw/) (`RTX 4090` PCIe 4 same-host rematch) · [`speed-capped-12-8gb/raw/`](./results/strata/speed-capped-12-8gb/raw/) (synthetic ballast comparison)
  - Unified Harness & Summarizer: [`scripts/strata/`](./scripts/strata/) (`summarize_strata.py`, `bench_strata_accuracy.py`, `bench_strata_speed.py`, `strata_harness.py`, `telemetry.py`)
- **BF16 vs. 4-Bit Quality Shootout (Dec 17):** [`results/bf16-vs-q4/raw/results/`](./results/bf16-vs-q4/raw/results/) (`humaneval_summary.json`, `aime_summary.json`, `kld_summary.json`, `multihop_results.json`, `breakout-BF16-f16KV.html`, `breakout-Q4-f16KV.html`) · [`scripts/bf16-vs-q4/`](./scripts/bf16-vs-q4/)
- **RTX PRO 6000 Full Speed Suite:** [`RTX6000_PRO_BENCHMARKS.md`](./RTX6000_PRO_BENCHMARKS.md) · [`llama-bench.csv`](./results/rtx6000-pro/llama-bench.csv) · [`server-tests.csv`](./results/rtx6000-pro/server-tests.csv) · [`scripts/rtx6000-pro/`](./scripts/rtx6000-pro/)
- **Smaller GPU Tiers (Dec 16–17):** [`16GB_OFFLOAD_NOTES.md`](./16GB_OFFLOAD_NOTES.md) · [`pro4500/raw/`](./results/smaller-gpus/pro4500/raw/) · [`rtx4090/raw/`](./results/smaller-gpus/rtx4090/raw/) · [`rtx3090/raw/`](./results/smaller-gpus/rtx3090/raw/) · [`rtx5080-retest/raw/`](./results/smaller-gpus/rtx5080-retest/raw/) · [`secure16gb/runner_tail.log`](./results/smaller-gpus/secure16gb/runner_tail.log) · [`secure16gb-mtp3/raw/`](./results/smaller-gpus/secure16gb-mtp3/raw/) · [`scripts/smaller-gpus/`](./scripts/smaller-gpus/)
