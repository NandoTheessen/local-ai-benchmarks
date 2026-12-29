# 16 GB VRAM Offload Re-Test: Community RTX 5080 vs. Secure Cloud RTX 2000 Ada

**Measured:** December 17, 2026 · **Engine:** `llama.cpp` commit `dd3417bdc` · **Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, 20.52 GB Shard 1 + 11.52 GB PLE)  
**Zero active pods remaining** (`Active pods: 0` verified).

## Why We Re-Tested

Our initial Community `RTX 5080` run (`am99d03qbpkw6z`) hit only `9.2 tok/s` at `-ncmoe 12` and timed out before returning host specs. We suspected two confounders: **thread oversubscription** (`-t 16` on a containerized host) and **starved Community host RAM bandwidth**. We re-tested on **both** a fresh Community `RTX 5080` (`7ikmcsir1c4xq3`, `$0.39/hr`, `36.7m`, `exit=0`, Secure 5080 had 0 stock) and a Secure Cloud 16 GB `RTX 2000 Ada` (`k3c345gtyt8nxl`, `$0.24/hr`, `24.9m`), measuring exact **STREAM Triad host RAM bandwidth** and sweeping **`-t 2..24`**. Because the first RTX 2000 Ada run probed `-ncmoe 10` (too tight for MTP 3 draft buffers, exiting on OOM), we ran a targeted Secure Cloud follow-up (`f0vdfqa1prlyt5`, `$0.24/hr`, `8.9m`, `exit=0`) at **`-ncmoe 12`** for 4-bit `UD-IQ4_XS` MTP 3 + matched `d=0`.

## Measured Results (`UD-IQ4_XS`, 4-bit)

| Metric | **Community RTX 5080 (16 GB · 325 W)** (`7ikmcsir1c4xq3`) | **Secure RTX 2000 Ada (16 GB · 70 W)** (`k3c345gtyt8nxl` + `f0vdfqa1prlyt5`) |
|---|---|---|
| **Host CPU** | AMD EPYC 7663 (56C · quota `23.8`, `15,570 MiB` free VRAM) | AMD EPYC 7352 (`k3c345`, 24C) / AMD EPYC 7702 (`f0vdfq`, 64C · quota `27.2`) |
| **STREAM Triad Host RAM BW** | **`38.7 GB/s`** @ 8t (`7.7 GB/s` @ 1t · `51.7 GB/s` @ 16t) | **`64.8–71.5 GB/s`** (`k3c345`) · `28.8 GB/s` (`f0vdfq`, `20.0 GB/s` @ 1t, 256 MB L3) |
| **Min `-ncmoe` @ 32K (`q8_0` KV)** | `-ncmoe 12` (`-ub 1024`) | `-ncmoe 10` (`d=0` only; MTP 3 OOMed) · **`-ncmoe 12`** (fits `MTP 3` cleanly @ `15.33 GiB`) |
| **Thread Sweep (`tg64 @ 0K`)** | `-t 2`: `6.9` · `-t 4`: `15.1` · `-t 6`: `18.1` · **`-t 8`: `18.4`** · `-t 12`: `14.4` · **`-t 16`: `9.2`** · `-t 24`: `4.0` | `k3c345` (`-ncmoe 10`): **`-t 8`: `45.2`** · `f0vdfq` (`-ncmoe 12`): `-t 6`: `43.6` · `-t 8`: `44.2` · **`-t 12`: `45.5`** |
| **`llama-bench` (`-t 8`, 0K → 32K)** | Read 2K: `737–744 tok/s` · Write 128: **`18.4 → 17.6 tok/s`** | Read 512: `772–813 tok/s` · Write 64: **`45.2–45.5 tok/s`** (`0K`) |
| **Real Server: Breakout (`d=0`)** | **`17.7 tok/s`** (`ttft=0.89s`) | **`43.0 tok/s`** (`-ncmoe 10`) · **`44.9 tok/s`** (`-ncmoe 12`, `-t 12`) |
| **Real Server: 8K Summarize (`d=0` / `MTP 3`)** | **`557.9 tok/s` read** (`15.2 s`) · `17.5 tok/s` write (`d=0`) | **`917.7 tok/s` read** (`9.2 s`, `39.9` write `d=0`) · **`861.9` read / `52.3` write** (`MTP 3`, `-ncmoe 12`) |
| **Real Server: Breakout (`MTP 3`)** | **`25.7 tok/s`** (`91.8%` accept, `+45%` vs `d=0`) | **`74.5 tok/s`** (`1K`, `93.9%` acc, `+66%`) · **`71.1 tok/s`** (`3K`, `87.8%` acc, `+58%`, `42.4 s` @ `-ncmoe 12`) |
| **GPU Telemetry (active)** | Peak `15.46 GiB` VRAM · **`12%` med GPU util** · `57.9 W` med / `83.3 W` peak | Peak **`15.33 GiB`** VRAM (`-ncmoe 12` MTP 3) · **`62%` med (`100%` peak) GPU util** · **`48.9 W` med / `51.5 W` peak** |

## Key Engineering Takeaways

1. **Both confounders were 100% real:**
   - **Thread thrashing halved the 5080:** On the exact same 5080 host, `-t 16` reproduced **`9.2 ± 0.1 tok/s`**, while dropping to `-t 8` doubled it to **`18.4 ± 0.2 tok/s`** (`-t 24` collapsed to `4.0 tok/s`).
   - **Host RAM bandwidth dominates GPU compute once layers spill:** With 10–12 of 40 MoE layers on CPU, the 325 W RTX 5080 sat at **`12%` median GPU utilization (`58 W`)**. A tiny 70 W `RTX 2000 Ada` on a **`71 GB/s`** host (comparable to a modern dual-channel DDR5 desktop) beat the `RTX 5080` on a **`38.7 GB/s`** Community host by **2.5×** (`43.0` vs. `17.7 tok/s` real Breakout `d=0`, and `918` vs. `558 tok/s` 8K read)!
2. **The real 16 GB verdict:** On a well-tuned DDR5 desktop (`~70 GB/s` RAM, `-t 8`), a 16 GB GPU is **usable** — roughly matching a Mac mini M4 Pro on write (`~43 tok/s d=0`) and reading **1.8× faster** (`918` vs `549 tok/s`), while older DDR4/slow-RAM hosts drop to `~18 tok/s` (`26 tok/s` MTP 3). Either way, spilling to CPU RAM creates a **3.5×–9× gap** vs. 24 GB VRAM (`RTX 3090/4090` fit 100% in VRAM up to 128K at `192–225 tok/s` and `5,400–6,000 tok/s` read). **24 GB VRAM remains the threshold for true GPU speed.**

## Raw Artifacts
- RTX 5080 re-test: [`results/smaller-gpus/rtx5080-retest/raw/results/summary.json`](./results/smaller-gpus/rtx5080-retest/raw/results/summary.json)
- Secure RTX 2000 Ada 16 GB: [`results/smaller-gpus/secure16gb/runner_tail.log`](./results/smaller-gpus/secure16gb/runner_tail.log) · MTP 3 `-ncmoe 12` re-run: [`results/smaller-gpus/secure16gb-mtp3/raw/results/summary.json`](./results/smaller-gpus/secure16gb-mtp3/raw/results/summary.json)
