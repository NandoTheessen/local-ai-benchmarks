# Local AI Benchmarks

Reproducible, primary-data benchmarks for running frontier-class open-weight LLMs locally on consumer and workstation hardware (**`8 GB → 96 GB` VRAM**, **`16 GB → 64 GB` System RAM**, cold NVMe streaming, and **`C = 2–4` concurrent multi-work-stream agent workloads**).

Every table in this repository is backed by raw per-run JSONL/JSON/CSV outputs, hardware fingerprints (GPU, PCIe generation/lanes, measured OMP STREAM RAM bandwidth, and cold `posix_fadvise`-evicted NVMe throughput), and reproducible evaluation scripts.

---

## Benchmark Suites

| # | Suite | Models & Architectures | Hardware Tiers Measured | Engines Compared | Reports, Data & Dashboards |
|---:|---|---|---|---|---|
| **1** | **[Multi-Work-Stream (`12 GB` & `16 GB` VRAM + `32 GB` RAM)](./benchmarks/multi-stream-12gb/MASTER_REPORT.md)** *(Dec 28, 2026)* | **Mistral 5 Nano** (`95B-A7B`), **Qwen 4 35B A3B**, **Muse Glimmer 1.5 30B** — `C = 1, 2, 4` concurrent multi-turn streams (`97` runs, `99.6%` needle recall) | Real physical **12 GB** (`RTX 3080 Ti`, `RTX 4070 Ti`, `RTX 5070` Gen3 & Gen5) + **16 GB** (`RTX 5080`, `RTX 5070 Ti`) + `32 GB` vs. `64 GB` RAM ablation | `NInfer-all`, `Basalt`, `Strata v0.2.44`, `Kryzern Ember v2.2.0` (`EXL3`) | [Report](./benchmarks/multi-stream-12gb/MASTER_REPORT.md) · [Master JSON](./benchmarks/multi-stream-12gb/results/master_multi_stream_data.json) · [Dashboard HTML](./benchmarks/multi-stream-12gb/charts/multi_stream_dashboard.html) · [Scripts](./benchmarks/multi-stream-12gb/scripts/) |
| **2** | **[Meta Muse Glimmer 1.5 30B](./benchmarks/muse-glimmer-30b/MASTER_REPORT.md)** *(Dec 26, 2026)* | **Dense `29.6B`** + `2.8B` DFlash-2 drafter (`1M` ctx, Apache 2.0) — 4 Track A clean-room quality suites + 24 Track B runs + DFlash-2 deep-context crossover proof | Real **`10 GB`** (`RTX 3080`), **`12 GB`** (`RTX 3080 Ti`), **`16 GB`** (`RTX 5080`), **`24 GB`** (`RTX 3090`), **`32 GB`** (`RTX PRO 4500 Blackwell`) + `8/12/16 GiB` caps | `Basalt main` (`STQ 3.00`), `NInfer-all` (`int8` & `sk4v4`), `Strata`, `llama.cpp` | [Report](./benchmarks/muse-glimmer-30b/MASTER_REPORT.md) · [Public Dossier](./benchmarks/muse-glimmer-30b/PUBLIC_BENCHMARKS.md) · [Master JSON](./benchmarks/muse-glimmer-30b/results/master_benchmark_data.json) · [Dashboard HTML](./benchmarks/muse-glimmer-30b/charts/glimmer15_benchmark_dashboard.html) · [Scripts](./benchmarks/muse-glimmer-30b/scripts/) |
| **3** | **[Mistral 5 Nano (`95B-A7B`)](./benchmarks/mistral5-nano/MASTER_REPORT.md)** *(Dec 25, 2026)* | **Sparse MoE `95.2B / 6.7B` active** (`1M` ctx, native MXFP4) — 6-pack Track A quality ladder (`55.15 → 26.21 GiB`), exact `8.5 GiB` lossless VRAM floor, cold NVMe streaming (`0%` page cache) | **`8–16 GiB`** (`RTX A5000` / `A4500` caps), **`24 GB`** (`RTX 4090`), **`32 GB`** (`RTX 5090` Gen5 ×8 & ×16), **`48 GB`** (`L40S`) | `Basalt`, `Strata 0.2.41/0.2.42`, `NInfer-all`, `llama.cpp`, `LookAtMyQuant` | [Report](./benchmarks/mistral5-nano/MASTER_REPORT.md) · [Master JSON](./benchmarks/mistral5-nano/results/master_benchmark_data.json) · [Full Dashboard](./benchmarks/mistral5-nano/charts/mistral5_dashboard.html) · [12 GB Chart](./benchmarks/mistral5-nano/charts/public_12gb_benchmarks.html) · [Scripts](./benchmarks/mistral5-nano/scripts/) |
| **4** | **[Qwen 4 35B A3B](./benchmarks/qwen4-35b-a3b/MASTER_REPORT.md)** *(Dec 16–24, 2026)* | **Sparse MoE `35B / 3B` active** + `11.5 GB` PLE — `BF16` vs. `UD-Q4_K_M` vs. `Strata v2/v3` quality shootout, 8–96 GB hardware ladder, forensic audit & TCO analysis | **`8 GB`** (`RTX 3070`), **`12 GB`** (`RTX 3080 Ti`), **`16 GB`** (`RTX A4000`, `RTX 2000 Ada`, `RTX 5080`), **`24 GB`** (`RTX 3090`, `4090`), **`32 GB`** (`PRO 4500`), **`48 GB`** (`6000 Ada` & `M4 Pro`), **`96 GB`** (`PRO 6000`) | `Strata v0.2.41`, `llama.cpp`, plus `Basalt` & `@superalesha` primary-source references | [Master Report](./benchmarks/qwen4-35b-a3b/MASTER_REPORT.md) · [Strata Deep Dive](./benchmarks/qwen4-35b-a3b/STRATA_BENCHMARKS.md) · [PRO 6000 Report](./benchmarks/qwen4-35b-a3b/RTX6000_PRO_BENCHMARKS.md) · [16 GB Notes](./benchmarks/qwen4-35b-a3b/16GB_OFFLOAD_NOTES.md) · [Scripts](./benchmarks/qwen4-35b-a3b/scripts/) |

---

## Hardware Quick-Pick Summary (Measured Winners)

| GPU VRAM Tier | Best Single-Stream Winner (`C = 1`) | Best Multi-Stream Winner (`C = 2–4` on `32 GB` RAM) | Key Finding |
|---|---|---|---|
| **8 GB** (`RTX 3070` / `4060` / `5060`) | **Qwen 4:** `Strata Compact v3` (`97 tok/s` code, `32K`) · **Mistral 5:** `Strata 0.2.42 IQ2_S` (`60 tok/s`, `64K`, even at `24 GB` RAM!) | *(Single-stream recommended on 8 GB)* | Exact bit-exact lossless MXFP4 floor for Mistral 5 Nano is **`8.5 GiB`** (`NInfer-all`, `40 tok/s` @ `128K`). |
| **10 GB** (`RTX 3080 10G`) | **Muse Glimmer 1.5:** `NInfer IQ2_XS` (`sk4v4`, `70 → 55 tok/s` up to `128K`, `4/4` PASS) · **Mistral 5:** `NInfer` lossless (`48 tok/s` @ `128K`) | *(12 GB+ recommended for `C = 2–4`)* | Glimmer `IQ2_XS` (`7.72 GiB`) fits 100% in 10 GB VRAM with `16 GB` system RAM (`97.6%` HumanEval). |
| **12 GB** (`RTX 3080 Ti` / `4070 Ti` / `5070`) | **Glimmer 1.5:** `NInfer IQ2_XS + DF2` (`153–235 tok/s` code, `96–111 tok/s` @ `121–242K`) · **Qwen 4:** `Strata Compact v3` (`195 tok/s`) · **Mistral 5:** `Strata IQ2_S` (`104 tok/s`, `512K` fit on `Compact`) | **Mistral 5:** `NInfer STQ-2.5bit` (`95 tok/s` agg @ `4×128K`) · **Qwen 4:** `NInfer STQ-4.5bit` (`122–163 tok/s` agg @ `4×64K`) or `Basalt` on Blackwell (`347 tok/s`) · **Glimmer 1.5:** `NInfer IQ3_XXS` (`121–165 tok/s` @ `4×32K`, `0 MB/s` disk!) | Dense 30B scales **`3.2×–3.9×`** at `C=4` with zero disk spill; real 12 GB cards have `~200–300 MiB` less usable VRAM than synthetic `12 GiB` caps. |
| **16 GB** (`RTX 5070 Ti` / `5080` / `4080`) | **Glimmer 1.5:** `Basalt STQ 3.00` (`350 tok/s` code, `88 tok/s` @ `483K`, `99.4%` HE) or **`Ember v2.2.0 EXL3 4.06bpw`** (`208 tok/s`, `186 tok/s` @ `219K`) | **Glimmer 1.5:** `NInfer IQ2_XS + DF2` (`311 tok/s` agg / `90`/s @ `4×64K`) or `Basalt STQ 3.00` (`199 tok/s` @ `4×128K = 524K`) · **Qwen 4:** `Basalt STQ 4.0b` (`439 tok/s` @ `4×64K`) | `Ember v2.2.0` wins `C=1` on 16 GB Blackwell, but its single-slot `req_lock` evicts 100% of KV on `C≥2` switches (`11.3×` wall-time penalty vs. `NInfer`). |
| **24 GB** (`RTX 3090` / `4090`) | **Qwen 4:** `Strata Compact v3` (`361 tok/s` on `4090`, `243 tok/s` @ `100K`) · **Glimmer 1.5:** `Strata IQ3_XXS + DF2` (`279 tok/s` on `3090`, `78 tok/s` @ `483K`) · **Mistral 5:** `Basalt-RTX40` (`221 tok/s` lossless, `1M` ctx) / `Strata Compact` (`232 tok/s`) | All three models fit comfortably with wide multi-slot KV budgets | On the exact same `UD-IQ4_XS` GGUF and `RTX 4090`, `Strata` beat `llama.cpp` by `+45.5%` on code and `+89%` at `100K` context. |
| **32 GB Blackwell** (`RTX PRO 4500` / `RTX 5090`) | **Mistral 5:** `Basalt MXFP4` (`495 tok/s` prose, `384` code, **`17.2K tok/s`** prefill, `1M` ctx) · **Glimmer 1.5:** `Basalt STQ 3.00` (`347 tok/s` code, **`112 tok/s` @ `965K`**, `4/4` PASS) | Upgrading **`32 GB → 64 GB` RAM** yields a larger multi-stream jump on Mistral 5 (`1.7×–2.6×`) than `12 → 16 GB` VRAM | On `NInfer` (`int8` KV), DFlash-2 turns net-negative past `131K` (`-63%` at `960K`); on `Basalt` (`STQ 3.00`), DFlash-2 stays **`+57%` faster even at `960K`**. |

---

## Track A Quality Highlights (Official Sampling, Strict Content-Only Grading)

All Track A runs use official model sampling (`temp=1.0`, zero repetition penalty), real reasoning budgets (`max_tokens=32768` on AIME 2024, `max_tokens=4096–8192` on HumanEval 164), strict final-answer-only grading from `content` (never scraping unfinished reasoning traces), and `node --check` verification on uncapped Breakout HTML/JS generation:

| Model & Pack | Weights | HumanEval (`164`) | AIME 2024 | Deep Multi-Hop | Breakout HTML/JS |
|---|---:|---:|---:|---:|---|
| **Muse Glimmer 1.5** — `Basalt STQ 3.00-Attn3.50` (`int8` KV) | `9.75 GiB` | **`99.39%`** (`163/164`) | **`93.33%`** (`28/30`, `0` trunc) | **`9/9`** (`64K–256K`) | PASS (`4,924` tok, `340 tok/s`) |
| **Muse Glimmer 1.5** — `GSQ-RCO IQ3_XXS` (`int8` / `sk4v4` KV) | `9.24 GiB` | **`98.17%`** (`161/164`) | **`93.33%`** (`28/30`, `0` trunc) | **`9/9`** (`int8`) · **`6/6`** (`sk4v4`) | PASS (`3,594` tok, `246 tok/s`) |
| **Muse Glimmer 1.5** — `GSQ-RCO IQ2_XS` (`int8` KV) | `7.72 GiB` | **`97.56%`** (`160/164`) | — | **`9/9`** (`64K–256K`) | PASS (`3,057` tok, `216 tok/s`) |
| **Mistral 5 Nano** — `Basalt MXFP4` (lossless) | `55.15 GiB` | **`97.56%`** (`160/164`) | **`97.78%`** (`88/90` `avg@3`) | `6/7`* | — |
| **Mistral 5 Nano** — `Strata Ultra` → `Compact` → `GSQ-RCO IQ2_S` → `IQ2_XXS` | `47.2 → 26.2 GiB` | **`96.34–98.17%`** | **`97.78–98.89%`** (`avg@3`, `0` trunc) | **`8–9/9`** (`64K–256K`) | PASS (`540 → 400` lines*) |
| **Qwen 4 35B A3B** — `Strata Balanced v3` / `llama.cpp UD-Q4_K_M` | `24.9 / 23.7 GB` | **`94.51%` / `95.12%`** | **`94.44%` / `93.33%`** (`avg@3`) | **`6/6`** (`64K–126K`) | PASS (`661` / `416` lines) |
| **Qwen 4 35B A3B** — `Strata Compact v3` vs. old `Compact v2` | `15.3` vs `11.5 GB` | **`93.29%`** vs. `86.59%` | **`83.33%`** vs. **`38.89%`** | `5/6` vs. `6/6` | PASS (`400` vs. `279` lines) |

*\*Note: Even where single-turn HumanEval and AIME stay flat at ultra-low bits (`2.25 bpw` Mistral 5 `IQ2_XXS`), uncapped Breakout code complexity visibly simplifies (`540 → 400` lines), matching published DeepSWE degradation below `IQ2_S`. Stay at `IQ2_S` (`31.7 GiB`) or above for agentic SWE.*

---

## Methodology & Hygiene Standards

1. **No Silent Prefix-Cache Inflation:** Every cold prefill prompt injects a unique `[RUN_NONCE: <uuid>]` header; prefix-cache speedups are measured separately on dedicated Turn-2 multi-turn workloads (`cache_n == 0` verified programmatically on cold sweeps).
2. **True Cold NVMe Measurement:** Every disk/RAM-cap streaming benchmark evicts the OS page cache with `posix_fadvise(POSIX_FADV_DONTNEED)` and verifies `0%` residency via `mincore()` before timing.
3. **Honest Cloud-to-Home-Lab Calibration:** Every host records `host_profile.json` (GPU model, driver/CUDA, PCIe generation & lanes, H2D bandwidth, CPU quota, multi-thread OMP STREAM RAM bandwidth, and cold NVMe read speed) plus live disk/swap telemetry so cloud numbers map transparently to real consumer rigs.
4. **Full Errata Transparency:** Earlier Dec 17 Qwen 4 measurement confounds (AIME `6,144`-token truncation, `RTX 4090` PCIe 3 host mismatch, `RTX 5080` `-t 16` thread thrash, PLE VRAM attribution, and TCO `/1M tok` math bug) are explicitly documented and fixed in [`benchmarks/qwen4-35b-a3b/STRATA_BENCHMARKS.md`](./benchmarks/qwen4-35b-a3b/STRATA_BENCHMARKS.md#7-forensic-audit-errata-of-prior-dec-1617-llamacpp-benchmarks).
5. **Zero Committed Secrets or Bloat:** All benchmark orchestration scripts read credentials strictly from environment variables (`RUNPOD_API_KEY`, `VAST_API_KEY`) or user-supplied `--key-file` flags at runtime. Large third-party model/tokenizer files, `.tar.gz` archives, and 1 Hz raw telemetry dumps are excluded; all aggregated datasets and per-run JSONL/CSV/JSON results are included directly.

---

## Repository Structure

```text
local-ai-benchmarks/
├── README.md
├── LICENSE
└── benchmarks/
    ├── qwen4-35b-a3b/          # Reports, CSVs, clean raw JSONL/JSON results, scripts
    ├── mistral5-nano/          # Reports, master JSON, 2 HTML dashboards, raw results, scripts
    ├── muse-glimmer-30b/       # Reports, public dossier, master JSON, HTML dashboard, raw results, scripts
    └── multi-stream-12gb/      # Report, master JSON, HTML dashboard, 5-tier raw results, scripts
```

### Viewing Interactive Dashboards

Each suite's `charts/*.html` dashboard is a zero-dependency standalone HTML/SVG page — view them live via GitHub Pages or open them locally after cloning:
- **Multi-Stream 12 GB & 16 GB Dashboard:** [Live Interactive Chart](https://nandotheessen.github.io/local-ai-benchmarks/benchmarks/multi-stream-12gb/charts/multi_stream_dashboard.html) · [Source HTML](./benchmarks/multi-stream-12gb/charts/multi_stream_dashboard.html)
- **Muse Glimmer 1.5 30B Dashboard:** [Live Interactive Chart](https://nandotheessen.github.io/local-ai-benchmarks/benchmarks/muse-glimmer-30b/charts/glimmer15_benchmark_dashboard.html) · [Source HTML](./benchmarks/muse-glimmer-30b/charts/glimmer15_benchmark_dashboard.html)
- **Mistral 5 Nano Full Dashboard (8–32 GB & 6-Pack Track A):** [Live Interactive Chart](https://nandotheessen.github.io/local-ai-benchmarks/benchmarks/mistral5-nano/charts/mistral5_dashboard.html) · [Source HTML](./benchmarks/mistral5-nano/charts/mistral5_dashboard.html)
- **Mistral 5 Nano Public 12 GB Chart:** [Live Interactive Chart](https://nandotheessen.github.io/local-ai-benchmarks/benchmarks/mistral5-nano/charts/public_12gb_benchmarks.html) · [Source HTML](./benchmarks/mistral5-nano/charts/public_12gb_benchmarks.html)

### Reproducing Benchmarks

Each suite under `benchmarks/<suite>/scripts/` contains its own self-contained setup, dataset/corpus preparation, quality/speed runner, and aggregation script. To run on your own local OpenAI-compatible server (`http://127.0.0.1:8080`) or cloud GPU pod:

```bash
# Example: run the standalone Mistral 5 Nano reference suite against a local OpenAI-compatible server
bash benchmarks/mistral5-nano/rtx6000_standalone.sh http://127.0.0.1:8000 vllm 262144 local-ref

# Example: run a single multi-stream (C=4 x 128K) benchmark against a local server on port 8080
python3 benchmarks/multi-stream-12gb/scripts/multi_stream_bench.py --help
```

---

## License

Benchmark reports, datasets, charts, and harness scripts in this repository are released under the [MIT License](./LICENSE). Evaluated model weights, inference engines, and upstream datasets (`HumanEval`, `AIME 2024`) remain subject to their respective upstream licenses.
