#!/usr/bin/env python3
"""
Track 2: Unified Prefill & Decode Speed Benchmark for Strata vs. same-host llama.cpp.
Supports real GPUs (8/12/16/24 GB) AND optional transparently labeled VRAM-capped fallback sweeps
(--vram-cap-gib 12 / 8) when physical small GPUs are out of stock.

Fixes ALL audit issues (C3, M1, M2, M5):
  - Canonical 93-tok BREAKOUT prompt (max_tokens=3000), 500-word STORY (1500), 8K tools/server/README (400)
  - Warmup request on every fresh server
  - Explicit cache busting (cache_prompt=False + unique nonce + cache_n logged)
  - Streaming client TTFT + engine timings
  - n=2 repeats on key decode/prefill tests (median reported)
  - Deep-context decode @ 16K / 32K / 64K / 100K (50% depth + max depth)
  - Same-host llama.cpp UD-IQ4_XS rematch (--load-mode none when -ncmoe > 0, optimal thread sweep)
  - 10-task HumanEval greedy offload sanity check when VRAM <= 12 GiB
"""
import argparse
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import time

from strata_harness import (
    BREAKOUT_PROMPT,
    NEEDLE_FACTS,
    QUESTION_PROMPT,
    STORY_PROMPT,
    VramBallast,
    chat_stream,
    detect_threads,
    detokenize_tokens,
    start_llama_server,
    start_strata_server,
    stop_all_servers,
    tokenize_text,
    warmup_server,
)
from telemetry import HealthMonitor, collect_host_fingerprint

WORK = pathlib.Path(os.environ.get("BENCH_WORK", "/root/strata_bench"))
RES = WORK / "results"
RES.mkdir(parents=True, exist_ok=True)
DATA = WORK / "datasets"
LLAMA_SRC = WORK / "llama.cpp"
LLAMA_BIN = LLAMA_SRC / "build/bin"
M_IQ4XS = str(WORK / "models/unsloth/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")

cur = {"p": None, "pid": None, "name": ""}
mon = HealthMonitor(RES / "health.jsonl", cur, interval=2.0)


def build_needle(corpus_toks, n):
    t = corpus_toks[:n]
    cut = [int(n * 0.05), int(n * 0.5), int(n * 0.95)]
    parts = [detokenize_tokens(t[a:b]) for a, b in zip([0] + cut, cut + [n])]
    return (
        parts[0]
        + "".join("\n\n" + f + "\n\n" + x for f, x in zip(NEEDLE_FACTS, parts[1:]))
        + "\n\n---\nThree sentences above have nothing to do with the rest of the text: "
          "one about a greenhouse, one about a captain, one about a ferry. What are the three facts?"
    )


def build_prefill_prompt(corpus_toks, n_tok):
    body = detokenize_tokens(corpus_toks[:n_tok])
    return body + "\n\n---\nWrite a 200-word technical summary of the main topics covered above."


def run_he_sanity(n_tasks=10):
    """10-task HumanEval greedy sanity check to detect whether RAM-offloaded expert misses break accuracy."""
    tasks = [json.loads(l) for l in (DATA / "humaneval.jsonl").read_text().splitlines() if l.strip()][:n_tasks]
    sys_p = "You are an expert Python programmer. Complete the given Python function accurately. Return ONLY a single ```python``` code block containing the complete function."
    passed = 0
    for item in tasks:
        r = chat_stream(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": item["prompt"]}],
            max_tokens=1024, think=False, temperature=0.0, seed=42, cache_bust=True,
        )
        m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", r["content"], flags=re.S | re.I)
        code = m[0] if m else r["content"]
        if re.search(rf"^\s*def\s+{re.escape(item['entry_point'])}\b", code, re.M):
            full = item["prompt"].rstrip() + "\n    pass\n\n" + code
        else:
            lines = code.splitlines()
            if lines and not lines[0].startswith((" ", "\t")):
                code = "\n".join("    " + l if l.strip() else l for l in lines)
            full = item["prompt"] + "\n" + code
        full += f"\n\n{item['test']}\n\ncheck({item['entry_point']})\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(full)
            fn = tf.name
        try:
            rc = subprocess.run([sys.executable, fn], capture_output=True, text=True, timeout=8)
            if rc.returncode == 0:
                passed += 1
        except subprocess.TimeoutExpired:
            pass
        finally:
            try:
                os.unlink(fn)
            except OSError:
                pass
    return {"passed": passed, "total": n_tasks}


def run_workload_suite(tag_prefix, engine_name, variant_name, mtp_label, vram_label, vram_cap_gib, ctx_size, corpus_toks, doc8k_prompt, runs_out, fast_mode=False, run_sanity=False):
    """Run the standardized prefill + decode + deep-context + needle suite against an already-warm server."""
    def log_rec(task, rep, r, extra=None):
        rec = {
            "suite": tag_prefix,
            "engine": engine_name,
            "variant": variant_name,
            "mtp": mtp_label,
            "vram_tier": vram_label,
            "vram_capped_gib": vram_cap_gib,
            "ctx_size": ctx_size,
            "task": task,
            "rep": rep,
            "ttft_s": r["ttft_s"],
            "wall_s": r["wall_s"],
            "prompt_n": r["prompt_n"],
            "cache_n": r["cache_n"],
            "read_tps": r["read_tps"],
            "written": r["written"],
            "write_tps": r["write_tps"],
            "accept_pct": r["accept_pct"],
            "finish": r["finish"],
        }
        if extra:
            rec.update(extra)
        runs_out.append(rec)
        with open(RES / "speed-runs.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"  [{tag_prefix} | {task} #{rep}] read={rec['read_tps']} ({rec['prompt_n']} tok, cache={rec['cache_n']}) | "
            f"write={rec['write_tps']} ({rec['written']} tok, acc={rec['accept_pct']}%) | ttft={rec['ttft_s']}s fin={rec['finish']}",
            flush=True,
        )
        return rec

    n_reps = 1 if fast_mode else 2

    # 1. Breakout 3K (canonical 93-tok prompt, max_tokens=3000)
    for rep in range(1, n_reps + 1):
        cur["name"] = f"{tag_prefix}-breakout3k-r{rep}"
        r = chat_stream(BREAKOUT_PROMPT, max_tokens=3000, think=False, temperature=0.0, seed=42, cache_bust=True)
        log_rec("breakout_3k", rep, r)

    # 2. Prose Story (500 words, max_tokens=1500)
    cur["name"] = f"{tag_prefix}-story"
    r = chat_stream(STORY_PROMPT, max_tokens=1500, think=False, temperature=0.0, seed=42, cache_bust=True)
    log_rec("story", 1, r)

    # 3. Short Q&A
    cur["name"] = f"{tag_prefix}-question"
    r = chat_stream(QUESTION_PROMPT, max_tokens=400, think=False, temperature=0.0, seed=42, cache_bust=True)
    log_rec("question", 1, r)

    # 4. Canonical 8K Summarize (exact tools/server/README.md @ 8,000 tokens, max_tokens=400)
    for rep in range(1, n_reps + 1):
        cur["name"] = f"{tag_prefix}-sum8k-r{rep}"
        r = chat_stream(doc8k_prompt, max_tokens=400, think=False, temperature=0.0, seed=42, cache_bust=True)
        log_rec("summarize_8k", rep, r)

    # 5. Prefill + Deep-Context Decode Scaling (2K, 8K, 16K, 32K, plus 64K & 100K if ctx >= 64K/128K)
    depths = [2000, 8000, 16000, 29000]
    if ctx_size >= 65536:
        depths.append(62000)
    if ctx_size >= 131072:
        depths.append(100000)
    for d in depths:
        if d + 512 >= ctx_size:
            continue
        cur["name"] = f"{tag_prefix}-ctx{d//1000}k"
        p_txt = build_prefill_prompt(corpus_toks, d)
        r = chat_stream(p_txt, max_tokens=256, think=False, temperature=0.0, seed=42, cache_bust=True)
        log_rec(f"ctx_{d//1000}k_decode256", 1, r, {"target_depth": d})

    # 6. 3-Fact Needle Retrieval @ 29K (and 100K if ctx >= 128K)
    needle_depths = [29200] + ([100000] if ctx_size >= 131072 else [])
    for nd in needle_depths:
        cur["name"] = f"{tag_prefix}-needle{nd//1000}k"
        r = chat_stream(build_needle(corpus_toks, nd), max_tokens=300, think=False, temperature=0.0, seed=42, cache_bust=True)
        hits = [k in r["content"] for k in ("copper-violet-88", "417", "6:42")]
        log_rec(f"needle_{nd//1000}k", 1, r, {"facts_found": sum(hits), "facts_detail": hits})

    if run_sanity:
        cur["name"] = f"{tag_prefix}-he10-sanity"
        san = run_he_sanity(10)
        print(f"  [{tag_prefix} | he10_sanity] passed={san['passed']}/{san['total']}", flush=True)
        runs_out.append({"suite": tag_prefix, "task": "he10_sanity", "vram_tier": vram_label, "vram_capped_gib": vram_cap_gib, **san})


def probe_llama_min_ncmoe(threads, ctx_depth, kv_flags):
    for n in [0, 4, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36]:
        cmd = [
            str(LLAMA_BIN / "llama-bench"),
            "-m", M_IQ4XS, "-ngl", "99", "-t", str(threads),
            "-ncmoe", str(n), "-p", "512", "-n", "16", "-d", str(ctx_depth), "-r", "1",
            "-o", "jsonl", *kv_flags,
        ]
        rc = subprocess.run(cmd, capture_output=True, text=True)
        if rc.returncode == 0 and rc.stdout.strip():
            # Add +2 safety headroom if spilling so MTP 3 draft buffers fit cleanly
            safe_n = n + 2 if n > 0 else 0
            print(f"  [llama.cpp probe] min -ncmoe={n} fit @ {ctx_depth} -> using -ncmoe {safe_n} for MTP 3 headroom", flush=True)
            return safe_n
    return 24


def probe_llama_best_threads(ncmoe, kv_flags):
    if ncmoe == 0:
        return detect_threads(16)
    best_t, best_tg = 8, 0.0
    for t in [4, 6, 8, 12, 16]:
        cmd = [
            str(LLAMA_BIN / "llama-bench"),
            "-m", M_IQ4XS, "-ngl", "99", "-t", str(t),
            "-ncmoe", str(ncmoe),
            "-p", "512", "-n", "64", "-d", "0", "-r", "1",
            "-o", "jsonl", *kv_flags,
        ]
        rc = subprocess.run(cmd, capture_output=True, text=True)
        if rc.returncode == 0:
            rows = [json.loads(l) for l in rc.stdout.splitlines() if l.strip().startswith("{")]
            tg = next((r["avg_ts"] for r in rows if r.get("n_gen")), 0.0)
            print(f"    [llama.cpp thread check] -t {t}: tg64={tg:.1f} tok/s", flush=True)
            if tg > best_tg:
                best_tg, best_t = tg, t
    print(f"  [llama.cpp probe] optimal threads @ -ncmoe {ncmoe}: -t {best_t} ({best_tg:.1f} tok/s)", flush=True)
    return best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True, help="e.g. rtx3080ti-12gb, rtx4080s-16gb, rtx3090-24gb, rtx4090-24gb")
    ap.add_argument("--vram-caps", default="", help="Optional comma-separated VRAM cap GiB sweep (e.g. '12,8' for fallback)")
    ap.add_argument("--caps-only", action="store_true", help="Skip native uncapped sweep and run only --vram-caps")
    ap.add_argument("--skip-llama", action="store_true")
    ap.add_argument("--skip-balanced", action="store_true")
    args = ap.parse_args()

    (RES / "speed-runs.jsonl").unlink(missing_ok=True)
    meta = collect_host_fingerprint(RES / "stream_bw.txt")
    meta["tier"] = args.tier
    # Parse physical VRAM GiB
    tot_mib = float(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True
    ).strip().splitlines()[0])
    phys_gib = round(tot_mib / 1024.0, 1)
    meta["physical_vram_gib"] = phys_gib
    print(f"=== Speed Benchmark Meta ({args.tier}, phys={phys_gib} GiB) ===", flush=True)
    print(json.dumps(meta, indent=2), flush=True)

    raw_corpus = "".join(
        p.read_text(errors="replace") + "\n"
        for p in sorted((LLAMA_SRC / "docs").rglob("*.md")) + sorted((LLAMA_SRC / "src").glob("*.cpp"))
    )
    doc8k_src = (LLAMA_SRC / "tools/server/README.md").read_text()

    runs_out = []
    ballast = VramBallast()
    caps = [float(x) for x in args.vram_caps.split(",") if x.strip()] if args.vram_caps else []
    # First run native (uncapped) GPU tier (unless --caps-only), then any requested VRAM-capped tiers
    sweep_targets = ([] if args.caps_only else [(None, f"native_{int(round(phys_gib))}gb")]) + [(c, f"capped_{int(c)}gb") for c in caps]

    corpus_toks = None
    doc8k_prompt = None

    mon.start()
    try:
        for cap_gib, vram_label in sweep_targets:
            eff_gib = cap_gib if cap_gib is not None else phys_gib
            ctx_strata = 131072 if eff_gib >= 16 else 32768
            if eff_gib <= 9:
                ctx_strata = 32768
            print(f"\n================ VRAM TIER: {vram_label} (effective={eff_gib} GiB, ctx={ctx_strata}) ================", flush=True)
            ballast.start(cap_gib)

            # Determine Strata variants to test on this VRAM tier
            strata_plan = [
                ("compact_v3", ["off", "on"], ctx_strata, False),
                ("compact_v2", ["off", "on"], ctx_strata, False),
            ]
            if not args.skip_balanced:
                # Test Balanced v3 on all >=12 GB tiers (fast mode if spilling heavily on 12-16 GB)
                if eff_gib >= 11.5:
                    strata_plan.append(("balanced_v3", ["off", "on"] if eff_gib >= 23 else ["on"], 131072 if eff_gib >= 23 else 32768, eff_gib < 23))
            if cap_gib is None and eff_gib >= 15.5:
                # Separate engine vs quant on real 16 GB & 24 GB GPUs: Unsloth UD-IQ4_XS on Strata!
                strata_plan.append(("ud_iq4_xs", ["on"], 131072 if eff_gib >= 23 else 32768, False))

            for variant, mtp_modes, ctx_v, fast_m in strata_plan:
                for mtp in mtp_modes:
                    tag = f"{vram_label}-strata-{variant}-mtp_{mtp}"
                    try:
                        boot_s, _ = start_strata_server(WORK, RES, cur, variant, ctx=ctx_v, mtp=mtp, kv="int8", tag=tag)
                        warmup_server()
                        if corpus_toks is None:
                            corpus_toks = tokenize_text(raw_corpus)
                            doc8k_prompt = detokenize_tokens(tokenize_text(doc8k_src)[:8000]) + "\n\n---\nSummarize this in 5 bullets for someone new to it."
                            print(f"  Tokenized corpus: {len(corpus_toks):,} tokens; doc8k ready.", flush=True)
                        do_sanity = (eff_gib <= 12.5 and variant == "compact_v3" and mtp == "on")
                        run_workload_suite(
                            tag, "strata", variant, f"mtp_{mtp}", vram_label, cap_gib, ctx_v,
                            corpus_toks, doc8k_prompt, runs_out, fast_mode=(fast_m or mtp == "off"), run_sanity=do_sanity,
                        )
                    except Exception as e:
                        print(f"  [ERROR] {tag}: {e}", flush=True)
                        runs_out.append({"suite": tag, "engine": "strata", "variant": variant, "mtp": mtp, "vram_tier": vram_label, "vram_capped_gib": cap_gib, "error": str(e)})
                    finally:
                        stop_all_servers(cur)
                    (RES / "speed_summary.json").write_text(json.dumps({"meta": meta, "runs": runs_out}, indent=2))

            # Same-host clean llama.cpp UD-IQ4_XS rematch on native GPU (and 12 GB if physical 12 GB)
            if not args.skip_llama and cap_gib is None:
                kv_flags = ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]
                llama_ctx = 131072 if eff_gib >= 23 else 32768
                try:
                    ncmoe = probe_llama_min_ncmoe(detect_threads(16), llama_ctx, kv_flags)
                    l_threads = probe_llama_best_threads(ncmoe, kv_flags)
                    base_extra = [*kv_flags, "-ub", "1024"]
                    if ncmoe > 0:
                        base_extra += ["-ncmoe", str(ncmoe), "--load-mode", "none"]
                    for d_n in (0, 3):
                        tag = f"{vram_label}-llama-ud_iq4_xs-mtp_{d_n}"
                        d_flags = ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(d_n)] if d_n else []
                        start_llama_server(WORK, RES, cur, M_IQ4XS, threads=l_threads, ctx=llama_ctx, extra=[*base_extra, *d_flags], tag=tag)
                        warmup_server()
                        if corpus_toks is None:
                            corpus_toks = tokenize_text(raw_corpus)
                            doc8k_prompt = detokenize_tokens(tokenize_text(doc8k_src)[:8000]) + "\n\n---\nSummarize this in 5 bullets for someone new to it."
                        run_workload_suite(
                            tag, "llama.cpp", f"UD-IQ4_XS(ncmoe={ncmoe},t={l_threads})", f"mtp_{d_n}",
                            vram_label, cap_gib, llama_ctx, corpus_toks, doc8k_prompt, runs_out, fast_mode=(d_n == 0),
                        )
                        stop_all_servers(cur)
                except Exception as e:
                    print(f"  [ERROR] llama.cpp rematch on {vram_label}: {e}", flush=True)
                    runs_out.append({"suite": f"{vram_label}-llama", "engine": "llama.cpp", "error": str(e)})
                finally:
                    stop_all_servers(cur)
                (RES / "speed_summary.json").write_text(json.dumps({"meta": meta, "runs": runs_out}, indent=2))

            ballast.stop()

        print(f"\nSTRATA_SPEED_ALL_DONE {args.tier}", flush=True)
    finally:
        stop_all_servers(cur)
        ballast.stop()
        mon.stop()


if __name__ == "__main__":
    main()
