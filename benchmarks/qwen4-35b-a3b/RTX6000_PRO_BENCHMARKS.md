# Qwen4-35B on an NVIDIA RTX PRO 6000 Blackwell (96 GB, RunPod): Full Benchmarks & M4 Pro Mac mini Comparison

Measured December 17, 2026 on RunPod Secure Cloud (pod `lpb6pwe1i7h6v8`, terminated immediately after download; total billable time ~23.5 min ≈ **$1.05** at $2.69/hr). Speeds are in tokens per second.

## The short version (RTX PRO 6000 vs. 48 GB M4 Pro Mac mini)

- **Prefill (reading):** **13×–19× faster.** A 250,116-token prompt drops from **9 min 54 s** on the Mac mini to **34.1 s** (`f16`) / **33.0 s** (`q8_0`) — still finding **3 of 3** hidden facts.
- **Decode (writing, no drafts):** **~4.3× faster** — **183 tok/s** empty (vs. 42.7), **122 tok/s** at 256K filled (vs. 27.2).
- **MTP Speculative Decoding (drafts = 3) on code:** **297.0 tok/s** on Breakout (up from 158.7, **+87%**, 91% accepted; 3,000 tokens in **10.3 s** vs. **45.4 s** on Mac mini). Unlike on Mac mini (−7% / −15% on prose), Blackwell's surplus verify compute makes **drafts = 2 slightly faster on prose too (+9%, 156.4 → 170.0 tok/s)** and drafts = 3 nearly break-even (−1%).
- **Best tuning flags differ from Mac mini:** `-b 4096 -ub 2048` delivered **+18% faster 8K prefill** at 32K (`7,247 → 8,580 tok/s`) and 256K (`5,576 → 6,568 tok/s`), vs. only +3–4% for `-ub 1024` on Mac mini.
- **VRAM & PLE table surprise:** Even without `-ot per_layer_token_embd=CPU`, `llama.cpp` (`dd3417bdc`) kept the n-gram/PLE table off VRAM automatically — peak VRAM was only **23.4 GiB** at 32K and **33.7 GiB** at 256K `f16` KV (out of 95.6 GiB), with **0.00 GB swap**. Explicitly forcing Mac mini's `-ot per_layer_token_embd=CPU` gave virtually identical speeds (`300.0` vs. `297.0 tok/s` on Breakout).
- **Where the Mac mini actually wins:** **Boot latency** (1.2 s warm / 11.3 s cold vs. 8.8 s warm / 46.8 s cold over PCIe + container disk) and **power/cost** (~40–65 W, ~€2,200 vs. **230–446 W** GPU draw, ~€9,000–€10,000 card).

---

## Setup

| | RTX PRO 6000 (RunPod) | Mac mini M4 Pro (reference) |
|---|---|---|
| Hardware | NVIDIA RTX PRO 6000 Blackwell Server Edition (97,887 MiB GDDR7, 600 W TDP, PCIe Gen5 x16), AMD EPYC 9554 host (27.2 vCPU cgroup quota), 1.5 TiB host RAM | Apple M4 Pro, 48 GB unified memory, macOS 26.5.2 |
| Driver / Image | Driver `595.112.07`, CUDA `13.2` host / `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` | Metal (`MTL,BLAS`) |
| Model | `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M` (exact same 2 shards, `35,173,580,288` bytes, `56.38 B` params) | Identical |
| Software | `llama.cpp` commit `dd3417bdc` (built with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120`) | `llama.cpp` commit `dd3417b` |
| Common flags | `-ngl 99 -t 16` (`-t 16` beat default `-t 128`: `7,220` vs `6,883` pp2048) | `-ngl 99 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` |

---

## 1. Real prompts, before optimizing (32K ctx, no drafts, temp 0)

Averages of 3 runs (1 run for 29K hidden facts & High thinking):

| Prompt | Prompt tok | Mac First Word | **RTX First Word** | Mac Write | **RTX Write** | Speedup (Write) | Mac Total | **RTX Total** | RTX Peak Power / VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Quick question | 41 | 0.30 s | **0.17 s** | 43.0 | **168.3** | **3.9×** | 4.0 s | **1.20 s** | 265 W · 22.8 GiB |
| Short story | 49 | 0.28 s | **0.14 s** | 42.9 | **168.3** | **3.9×** | 14.4 s | **3.85 s** | 274 W · 22.8 GiB |
| Breakout (6,000-tok cap) | 93 | 0.38 s | **0.16 s** | 41.7 | **169.1** | **4.1×** | 2m 24s | **35.6 s** | 249 W · 22.8 GiB |
| Summarize 8K | 8,040 | 16.2 s | **1.09 s** | 41.0 | **166.6** | **4.1×** | 22.2 s | **2.50 s** | 356 W · 22.9 GiB |
| Hidden facts, 29K (3/3 ✓) | 29,318 | 59.5 s | **3.77 s** | 39.2 | **157.1** | **4.0×** | 1m 02s | **4.28 s** | 412 W · 22.9 GiB |
| Question, thinking High | 40 | 0.30 s | **0.14 s** | 42.6 | **173.2** | **4.1×** | 8.5 s | **2.02 s** | 249 W · 22.9 GiB |

---

## 2. Speed as the context fills (`llama-bench`, 3-run avg, no drafts)

**Baseline** (`-b 2048 -ub 512`, `f16` KV, flash attention auto/on):

| Context filled | RTX Read 2K | RTX Read 8K | RTX Write | Mac Read 8K | Mac Write | Read Speedup | Write Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty | 7,392.3 | 7,749.4 | **183.0** | 520.8 | 42.7 | **14.9×** | **4.3×** |
| 32K | 6,828.7 | 7,247.3 | **167.8** | 488.7 | 38.9 | **14.8×** | **4.3×** |
| 64K | 6,651.4 | 6,961.7 | **159.3** | 471.2 | 37.0 | **14.8×** | **4.3×** |
| 128K | 6,130.4 | 6,573.5 | **144.5** | 439.0 | 32.7 | **15.0×** | **4.4×** |
| 256K | 5,306.4 | 5,576.0 | **121.9** | 387.5 | 27.2 | **14.4×** | **4.5×** |

**Winning settings** (`-b 4096 -ub 2048`, auto-selected from Stage 2):

| Context filled | RTX Read 2K | RTX Read 8K | RTX Write | Read 8K vs. RTX Baseline | Mac Winner Read 8K | Read Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Empty | 8,185.4 | **9,163.0** | 181.6 | **+18.2%** | 548.8 | **16.7×** |
| 32K | 7,259.7 | **8,580.3** | 165.0 | **+18.4%** | 505.8 | **17.0×** |
| 64K | 6,796.5 | **7,989.7** | 154.7 | **+14.8%** | 487.9 | **16.4×** |
| 128K | 6,211.5 | **7,464.1** | 142.6 | **+13.5%** | 452.6 | **16.5×** |
| 256K | 5,353.5 | **6,567.9** | 120.3 | **+17.8%** | 399.2 | **16.5×** |

---

## 3. One setting at a time (`llama-bench`, Empty & 32K)

| Setting | Empty Read 2K | Empty Read 8K | Empty Write | 32K Read 2K | 32K Read 8K | 32K Write | 32K Read 8K vs. Base | 32K Write vs. Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`-b 2048 -ub 512`) | 7,392.3 | 7,749.4 | 183.0 | 6,828.7 | 7,247.3 | 167.8 | — | — |
| Flash attention off | 7,412.5 | 7,338.6 | 181.7 | 4,538.6 | 4,612.2 | 135.2 | **−36.4%** | **−19.4%** |
| `-ub 1024` | **9,686.8** | 8,844.3 | 181.3 | **7,860.9** | 8,210.6 | 166.6 | **+13.3%** | −0.7% |
| `-b 4096` | 7,424.1 | 7,547.1 | 181.0 | 6,563.9 | 7,044.8 | 164.5 | −2.8% | −2.0% |
| `-b 4096 -ub 1024` | 9,614.9 | 8,747.6 | 181.9 | 7,778.4 | 8,069.1 | 165.4 | +11.3% | −1.4% |
| `-b 4096 -ub 2048` | 8,185.4 | **9,163.0** | 181.6 | 7,259.7 | **8,580.3** | 165.0 | **+18.4%** | −1.7% |
| `q8_0` KV | 7,201.3 | 7,458.4 | 176.1 | 6,665.5 | 6,923.9 | 147.2 | −4.5% | **−12.3%** |
| PLE on CPU (`-ot per_layer_token_embd=CPU`) | 7,430.8 | 7,584.0 | 181.2 | 6,687.0 | 7,157.2 | 166.2 | −1.2% | −1.0% |

*Takeaways:* `-ub 1024` wins on shorter 2K prompts (`9,687 tok/s`), `-b 4096 -ub 2048` wins on large 8K+ prompts (`9,163` / `8,580 tok/s`), Flash Attention OFF still crashes at 32K (−36% read / −19% write), and `q8_0` KV hurts decode (−12%) on CUDA while saving only ~0.4–2.4 GiB on a 96 GB GPU.

---

## 4. Drafts (MTP speculative decoding)

Real server, `-b 4096 -ub 2048`, 131K ctx, thinking off:

| Setting | Story tok/s (accept) | Story time | Breakout 3K tok/s (accept) | Breakout 3K time | vs. Mac Breakout |
|---|---:|---:|---:|---:|---:|
| None | 156.4 | 4.24 s | 158.7 | 19.11 s | 3.8× (vs. 42.1) |
| Up to 2 | **170.0** (+9%, 40.2%) | **4.05 s** | 266.3 (+68%, 93.1%) | 11.45 s | 4.3× (vs. 62.4) |
| Up to 3 | 154.8 (−1%, 31.8%) | 4.39 s | **297.0** (+87%, 91.0%) | **10.27 s** | **4.5×** (vs. 66.6) |
| Up to 3 + PLE on CPU (Mac flags) | 161.9 (+4%, 31.8%) | 4.20 s | **300.0** (+89%, 91.0%) | **10.20 s** | **4.5×** |

---

## 5. Long chats & `--cache-ram` (100K tokens, up to 3 drafts)

Time to first word (`ttft`):

| Step | `--cache-ram 0` | `4096` | `8192` | Mac mini (`0` → `4096`) |
|---|---:|---:|---:|---|
| A1: First message, 100K tokens | 16.30 s | 12.95 s | 12.90 s | 3m 39s → 3m 38s |
| A2: Follow-up in same chat | 0.31 s | 0.29 s | 0.28 s | 0.28 s → 0.28 s |
| B1: Different short chat | 0.29 s | 1.36 s *(PCIe save)* | 1.50 s | 0.26 s → 0.47 s |
| A3: Back to 100K chat | **12.03 s** | **0.87 s** (**13.9× faster**) | **1.06 s** | **3m 39s → 0.53 s** |

---

## 6. Hidden facts in very long prompts (256K ctx, MTP 3, `--cache-ram 0`)

| Prompt | KV type | RTX First Word | RTX Read | RTX Write | RTX Peak VRAM / Power | Mac First Word | Prefill Speedup | Facts |
|---|---|---:|---:|---:|---|---:|---:|---|
| 125,117 tok | `f16` | **16.82 s** | 7,511.3 | **177.4** | 33.7 GiB · 378 W | 4m 38s | **16.5×** | **3 of 3** |
| 250,116 tok | `f16` | **34.14 s** | 7,354.9 | **185.0** | 33.7 GiB · 415 W | 9m 54s | **17.4×** | **3 of 3** |
| 125,117 tok | `q8_0` | **16.04 s** | 7,834.6 | 147.2 | 31.3 GiB · 411 W | 4m 58s | **18.6×** | **3 of 3** |
| 250,116 tok | `q8_0` | **32.97 s** | 7,631.5 | 137.5 | 31.3 GiB · 441 W | 10m 33s | **19.2×** | **3 of 3** |

---

## 7. Cold start vs. warm start & Follow-up after thinking

- **Cold vs. Warm start** (evicted via Linux `posix_fadvise(DONTNEED)`, verified `100% -> 0%` via `mincore`):
  - Cold server start: **46.83 s** (vs. **11.3 s** on Mac mini)
  - Warm server start: **8.84 s** (vs. **1.2 s** on Mac mini)
  - 8K summary after cold start: **1.79 s** (first run, 4,522 tok/s) → **0.98 s / 0.99 s** (repeats, 8,404 / 8,377 tok/s) — vs. ~15.2 s on Mac mini.
- **Follow-up after thinking (20K chat, MTP 3):**
  - Thoughts sent back: **0.22 s** first word (20 read, 20,866 reused), **248.5 tok/s** write.
  - Thoughts left out: **0.28 s** first word (598 read, 20,029 reused), **191.9 tok/s** write. *(Still faster to preserve thoughts, though Blackwell re-reads 598 tokens in just 60 ms vs. 1.2 s on Mac mini.)*

---

## 8. Power, thermals & memory (`health.jsonl`, 2-second sampling)

- **Swap used across all 22 benchmark groups:** **0.00 GB**.
- **Peak VRAM:** **22.8–28.4 GiB** up to 131K ctx, **33.7 GiB** at 256K `f16` KV (**31.3 GiB** `q8_0`) — less than **36%** of the RTX PRO 6000's 95.6 GiB VRAM.
- **GPU Power & Temp:** **36 W** idle (32 °C), **230–275 W** sustained decode (45–51 °C), **350–446 W** peak during long-context prefill / FA-off (59–67 °C).

## Recommended command for RTX PRO 6000 (96 GB)

```bash
llama-server \
  -m ~/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  -ngl 99 -t 16 -b 4096 -ub 2048 \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --ctx-size 262144 --parallel 1 --cache-ram 4096 --metrics \
  --offline --cors-origins localhost --host 127.0.0.1 --port 8080
```

*(Note: Keep `f16` KV — `q8_0` slows decode by 12–26% on CUDA and isn't needed with 96 GB VRAM. Use `--spec-draft-n-max 2` if you want a +9% boost on pure prose alongside +68% on code.)*

## Files

- `llama-bench.csv`: 66 rows (Stages 1–3 incl. `-b 4096 -ub 2048` & `PLE on CPU`)
- `server-tests.csv`: 45 rows (Baseline prompts + Stage 4 server suite)
- `rtx6000-artifacts.tar.gz` & `raw/`: full logs, raw JSONLs, telemetry (`health.jsonl`), outputs, and scripts
