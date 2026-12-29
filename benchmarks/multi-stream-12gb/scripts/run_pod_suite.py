#!/usr/bin/env python3
"""
End-to-end Remote Pod Multi-Stream Benchmark Orchestrator (12 GB VRAM + 32 GB System RAM).

Design principles:
  1. Honest 32 GB System RAM enforcement:
     - Runs RamBallast(target_avail_gib=26.5) whenever the pod has >32 GB RAM, so BOTH
       pinned process memory AND Linux OS page cache are genuinely capped to a 32 GB PC.
     - Evicts model files via posix_fadvise + mincore() before every cold NVMe-spill run.
  2. Real max-concurrent-context probing (C=2 and C=4):
     - Does NOT trust empty `--max-context` boot alone! Actually fills all C concurrent
       streams simultaneously to ~84% depth with unique slices & verifies unique needles.
  3. Clean disk hygiene:
     - Deletes heavy weights of each model family immediately after its suite finishes so
       peak pod disk usage stays <= 75 GB even on tight 100 GB Community nodes.
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import engines as E
from client import EngineClient
from multi_stream_bench import load_corpus, verify_concurrent_fit
from telemetry import RamBallast, evict_model_page_cache, host_mem_snapshot, probe_host_hardware


def detect_gpu_info():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    name, vram_mib, cc = [x.strip() for x in out.split(",")]
    return name, round(float(vram_mib) / 1024.0, 1), int(cc.replace(".", ""))


def probe_max_concurrent_ctx(starter_fn, engine, family, data_dir, candidates, concurrency, cur, label):
    """
    Find the highest per-stream context in `candidates` that BOTH boots cleanly AND survives
    a real simultaneous C-stream deep-fill check (~82% per-stream depth, unique slices).
    """
    tok, corpus = load_corpus(data_dir, family)
    for ctx in candidates:
        try:
            print(f"  [Probe {label} C={concurrency}] Trying per-stream ctx={ctx:,} (agg={ctx*concurrency:,})...", flush=True)
            starter_fn(ctx)
            client = EngineClient(E.URL, engine=engine, family=family)
            # Real simultaneous fill test (quick 64-tok decode at ~80% depth across all C streams!)
            check = verify_concurrent_fit(
                client, tok, corpus,
                concurrency=concurrency,
                per_stream_ctx=ctx,
                target_frac=0.80,
                max_gen=96,
                timeout=900,
            )
            if check.get("succeeded") == concurrency and (check.get("agg_decode_tps") or 0) > 0.1:
                print(
                    f"  [Probe {label} C={concurrency}] FIT @ {ctx:,}/stream "
                    f"(agg_live={check.get('aggregate_live_tokens_target'):,}, "
                    f"agg_tg={check.get('agg_decode_tps')} tok/s, needles_ok={check.get('all_needles_ok')})",
                    flush=True,
                )
                return ctx, check
            print(
                f"  [Probe {label} C={concurrency}] PARTIAL FAIL @ {ctx:,}: "
                f"{check.get('succeeded')}/{concurrency} errs={check.get('errors')}",
                flush=True,
            )
        except Exception as e:
            print(f"  [Probe {label} C={concurrency}] FAIL @ {ctx:,}: {str(e)[:220]}", flush=True)
        E.stop_all_servers(cur)
    return None, None


def run_ms_bench(work, res_dir, *, engine, family, run_id, gpu, vram_gb, pack, kv, concurrency, per_stream_ctx, notes=""):
    cmd = [
        sys.executable, str(work / "scripts/multi_stream_bench.py"),
        "--url", E.URL,
        "--engine", engine,
        "--family", family,
        "--out-dir", str(res_dir),
        "--data-dir", str(work / "datasets"),
        "--run-id", run_id,
        "--gpu", gpu,
        "--vram-gb", str(vram_gb),
        "--pack", pack,
        "--kv", kv,
        "--concurrency", str(concurrency),
        "--per-stream-ctx", str(per_stream_ctx),
        "--notes", notes,
    ]
    print(f"\n>>> MULTI-STREAM CASE: {run_id} (C={concurrency}, ctx/stream={per_stream_ctx:,})", flush=True)
    rc = subprocess.run(cmd)
    if rc.returncode != 0:
        raise RuntimeError(f"multi_stream_bench rc={rc.returncode} for {run_id}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tier", required=True, help="e.g. ampere_12gb, ada_12gb, blackwell_16gb, blackwell_12gb_cap")
    p.add_argument("--work", default="/root/msbench")
    p.add_argument("--ram-cap-gib", type=float, default=26.5, help="Target MemAvailable GiB (26.5 = realistic 32 GB Linux PC)")
    p.add_argument("--vram-cap-gib", type=float, default=None, help="Optional single VRAM ballast cap (None = real physical VRAM)")
    p.add_argument("--vram-modes", default="", help="Optional comma-separated VRAM modes per model pack, e.g. '12,native' (overrides --vram-cap-gib)")
    p.add_argument("--models", default="mistral5,qwen4,glimmer15")
    p.add_argument("--m5-packs", default="stq3,stq25,mxfp4,basalt", help="Subset of Mistral 5 packs to run")
    args = p.parse_args()

    wanted_models = {m.strip() for m in args.models.split(",") if m.strip()}
    wanted_m5 = {x.strip() for x in args.m5_packs.split(",") if x.strip()}
    if args.vram_modes.strip():
        vram_modes = [None if x.strip().lower() == "native" else float(x.strip()) for x in args.vram_modes.split(",") if x.strip()]
    else:
        vram_modes = [args.vram_cap_gib]

    work = pathlib.Path(args.work)
    res_dir, log_dir, models_dir, data_dir = work / "results", work / "logs", work / "models", work / "datasets"
    res_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    gpu_name, actual_vram, sm = detect_gpu_info()
    E.reclaim_build_disk(work)
    has_basalt = (work / "bin/basalt").exists() and sm in (89, 120, 121)

    print(
        f"=== Multi-Stream Suite | Tier={args.tier} | GPU={gpu_name} (phys {actual_vram} GiB, sm_{sm}) "
        f"| VRAM modes={vram_modes} | RAM cap={args.ram_cap_gib} GiB avail | Basalt={has_basalt} ===",
        flush=True,
    )
    probe_host_hardware(out_path=res_dir / "host_profile.json", disk_dir=str(work))

    errors_path = res_dir / "errors.jsonl"
    fit_summary_path = res_dir / "max_ctx_fits.jsonl"
    cur = {"p": None, "pid": None}
    ram_ballast = RamBallast()
    vram_ballast = E.VramBallast()

    def set_vram_mode(cap_gib):
        E.stop_all_servers(cur)
        ram_ballast.ensure_alive()
        if cap_gib is None:
            vram_ballast.stop()
            return actual_vram, gpu_name, f"{int(round(actual_vram))}g"
        vram_ballast.start(cap_gib)
        return cap_gib, f"{gpu_name} ({cap_gib:.0f}G cap)", f"{int(round(cap_gib))}gcap"

    def record_fit(label, family, engine, pack, kv, c, ctx, probe_res):
        with open(fit_summary_path, "a") as f:
            f.write(json.dumps({
                "label": label, "family": family, "engine": engine, "pack": pack, "kv": kv,
                "concurrency": c, "max_per_stream_ctx": ctx,
                "aggregate_ctx": (ctx * c) if ctx else 0,
                "probe_agg_decode_tps": probe_res.get("agg_decode_tps") if probe_res else None,
                "probe_needles_ok": probe_res.get("all_needles_ok") if probe_res else False,
            }) + "\n")

    def safe_step(step_name, fn):
        try:
            fn()
        except Exception as e:
            msg = str(e)
            print(f"  [ERROR in {step_name}]: {msg[:500]}", flush=True)
            with open(errors_path, "a") as ef:
                ef.write(json.dumps({"step": step_name, "error": msg[:2000], "t": time.time()}) + "\n")
        finally:
            E.stop_all_servers(cur)

    try:
        # Enforce honest 32 GB System RAM budget before loading any model
        if args.ram_cap_gib:
            ram_ballast.start(args.ram_cap_gib)

        mem_now = host_mem_snapshot()
        avail_ram_gib = mem_now.get("ram_avail_gib") or 26.0
        # Always enforce the target 32 GB System RAM ceiling (args.ram_cap_gib, default 26.5 GiB usable)
        # even when running on a shared multi-tenant host whose /proc/meminfo shows >96 GiB.
        # Explicitly set --expert-locked-mib 0 and bounded --host-cache-mib so NInfer never reads
        # raw host /proc/meminfo and trips the container's cgroup memory.max!
        budget_ram_gib = min(avail_ram_gib, args.ram_cap_gib) if args.ram_cap_gib else avail_ram_gib
        ninfer_host_mib_safe = int(max(12.0, min(19.5, budget_ram_gib - 6.5)) * 1024)
        ninfer_host_mib_tight = int(max(12.0, min(20.5, budget_ram_gib - 5.5)) * 1024)
        basalt_ram_gib = max(12, min(20, int(budget_ram_gib - 6.0)))
        print(
            f"  [Memory Budgets] Avail RAM={avail_ram_gib:.1f} GiB, Budget={budget_ram_gib:.1f} GiB -> "
            f"NInfer host_mib={ninfer_host_mib_safe}/{ninfer_host_mib_tight} MiB (locked=0, host_cache=1536 MiB), "
            f"Basalt resident={basalt_ram_gib} GiB",
            flush=True,
        )

        # =====================================================================
        # MODEL 1 (PRIMARY): MISTRAL 5 NANO (95B-A7B)
        # =====================================================================
        if "mistral5" in wanted_models:
            print("\n==================== MODEL 1: MISTRAL 5 NANO ====================", flush=True)

            def run_m5_stq3():
                mp = E.fetch_m5_ninfer(models_dir, "stq3")
                for vcap in vram_modes:
                    eff_vram, glbl, vtag = set_vram_mode(vcap)
                    for c, cands in ((2, [262144, 196608, 131072, 98304, 65536, 32768]),
                                     (4, [131072, 98304, 65536, 49152, 32768, 16384])):
                        evict_model_page_cache(mp)
                        ctx, chk = probe_max_concurrent_ctx(
                            lambda cx, cc=c, vt=vtag: E.start_ninfer(
                                work, log_dir, cur, mp, family="mistral5", ctx=cx,
                                max_concurrency=cc, kv_dtype="fp8", expert_residency="host",
                                expert_host_mib=ninfer_host_mib_safe, expert_locked_mib=0,
                                host_cache_mib=1536,
                                tag=f"m5-ninfer-stq3-{vt}-c{cc}-{cx//1024}k",
                            ),
                            "ninfer", "mistral5", data_dir, cands, c, cur, f"m5-stq3-{vtag}",
                        )
                        record_fit(f"m5-ninfer-stq3-{vtag}-c{c}", "mistral5", "ninfer", "orbitquant-stq-3bit", "fp8", c, ctx, chk)
                        if ctx:
                            run_ms_bench(
                                work, res_dir, engine="ninfer", family="mistral5",
                                run_id=f"m5-ninfer-stq3-{vtag}-c{c}-{ctx//1024}k",
                                gpu=glbl, vram_gb=eff_vram,
                                pack="orbitquant-stq-3bit", kv="fp8", concurrency=c, per_stream_ctx=ctx,
                                notes=f"vmode={vtag},host_mib={ninfer_host_mib_safe},ram_cap={args.ram_cap_gib}G",
                            )
                            # Also measure C=4 at tighter 64K/stream (256K agg) when 128K fit, to quantify speed vs ctx tradeoff
                            if c == 4 and ctx >= 131072:
                                E.start_ninfer(
                                    work, log_dir, cur, mp, family="mistral5", ctx=65536,
                                    max_concurrency=4, kv_dtype="fp8", expert_residency="host",
                                    expert_host_mib=ninfer_host_mib_safe, expert_locked_mib=0,
                                    host_cache_mib=1536,
                                    tag=f"m5-ninfer-stq3-{vtag}-c4-64k",
                                )
                                run_ms_bench(
                                    work, res_dir, engine="ninfer", family="mistral5",
                                    run_id=f"m5-ninfer-stq3-{vtag}-c4-64k",
                                    gpu=glbl, vram_gb=eff_vram,
                                    pack="orbitquant-stq-3bit", kv="fp8", concurrency=4, per_stream_ctx=65536,
                                    notes=f"vmode={vtag},host_mib={ninfer_host_mib_safe},ram_cap={args.ram_cap_gib}G,ctx_cap=256k_agg",
                                )
                E.stop_all_servers(cur)
                E.purge_dir(mp.parent)
            if "stq3" in wanted_m5:
                safe_step("m5-ninfer-stq3", run_m5_stq3)

            def run_m5_stq25():
                mp = E.fetch_m5_ninfer(models_dir, "stq25")
                for vcap in vram_modes:
                    eff_vram, glbl, vtag = set_vram_mode(vcap)
                    for c, cands in ((2, [262144, 196608, 131072, 98304, 65536, 32768]),
                                     (4, [131072, 98304, 65536, 49152, 32768, 16384])):
                        evict_model_page_cache(mp)
                        ctx, chk = probe_max_concurrent_ctx(
                            lambda cx, cc=c, vt=vtag: E.start_ninfer(
                                work, log_dir, cur, mp, family="mistral5", ctx=cx,
                                max_concurrency=cc, kv_dtype="fp8", expert_residency="host",
                                expert_host_mib=ninfer_host_mib_tight, expert_locked_mib=0,
                                host_cache_mib=1536,
                                tag=f"m5-ninfer-stq25-{vt}-c{cc}-{cx//1024}k",
                            ),
                            "ninfer", "mistral5", data_dir, cands, c, cur, f"m5-stq25-{vtag}",
                        )
                        record_fit(f"m5-ninfer-stq25-{vtag}-c{c}", "mistral5", "ninfer", "orbitquant-stq-2.5bit", "fp8", c, ctx, chk)
                        if ctx:
                            run_ms_bench(
                                work, res_dir, engine="ninfer", family="mistral5",
                                run_id=f"m5-ninfer-stq25-{vtag}-c{c}-{ctx//1024}k",
                                gpu=glbl, vram_gb=eff_vram,
                                pack="orbitquant-stq-2.5bit", kv="fp8", concurrency=c, per_stream_ctx=ctx,
                                notes=f"vmode={vtag},host_mib={ninfer_host_mib_tight},ram_cap={args.ram_cap_gib}G",
                            )
                E.stop_all_servers(cur)
                E.purge_dir(mp.parent)
            if "stq25" in wanted_m5:
                safe_step("m5-ninfer-stq25", run_m5_stq25)

            def run_m5_mxfp4():
                mp = E.fetch_m5_ninfer(models_dir, "mxfp4")
                for vcap in vram_modes:
                    eff_vram, glbl, vtag = set_vram_mode(vcap)
                    for c, cands in ((2, [262144, 131072, 98304, 65536, 32768]),
                                     (4, [131072, 65536, 49152, 32768, 16384])):
                        evict_model_page_cache(mp)
                        ctx, chk = probe_max_concurrent_ctx(
                            lambda cx, cc=c, vt=vtag: E.start_ninfer(
                                work, log_dir, cur, mp, family="mistral5", ctx=cx,
                                max_concurrency=cc, kv_dtype="fp8", expert_residency="host",
                                expert_host_mib=ninfer_host_mib_safe, expert_locked_mib=0,
                                host_cache_mib=1536,
                                tag=f"m5-ninfer-mxfp4-{vt}-c{cc}-{cx//1024}k",
                            ),
                            "ninfer", "mistral5", data_dir, cands, c, cur, f"m5-mxfp4-{vtag}",
                        )
                        record_fit(f"m5-ninfer-mxfp4-{vtag}-c{c}", "mistral5", "ninfer", "mxfp4-lossless", "fp8", c, ctx, chk)
                        if ctx:
                            run_ms_bench(
                                work, res_dir, engine="ninfer", family="mistral5",
                                run_id=f"m5-ninfer-mxfp4-{vtag}-c{c}-{ctx//1024}k",
                                gpu=glbl, vram_gb=eff_vram,
                                pack="mxfp4-lossless", kv="fp8", concurrency=c, per_stream_ctx=ctx,
                                notes=f"vmode={vtag},host_mib={ninfer_host_mib_safe},ram_cap={args.ram_cap_gib}G,nvme_tail",
                            )
                E.stop_all_servers(cur)
                E.purge_dir(mp.parent)
            if "mxfp4" in wanted_m5:
                safe_step("m5-ninfer-mxfp4", run_m5_mxfp4)

            if has_basalt and "basalt" in wanted_m5:
                def run_m5_basalt():
                    mp = E.fetch_m5_basalt(models_dir)
                    for vcap in vram_modes:
                        eff_vram, glbl, vtag = set_vram_mode(vcap)
                        for c, cands in ((2, [262144, 131072, 65536, 32768]),
                                         (4, [131072, 65536, 32768, 16384])):
                            evict_model_page_cache(mp)
                            ctx, chk = probe_max_concurrent_ctx(
                                lambda cx, cc=c, vt=vtag: E.start_basalt(
                                    work, log_dir, cur, mp, family="mistral5", ctx=cx,
                                    max_running=cc, kv="fp8", kv_resident="host",
                                    resident_budget_gib=basalt_ram_gib,
                                    tag=f"m5-basalt-mxfp4-{vt}-c{cc}-{cx//1024}k",
                                ),
                                "basalt", "mistral5", data_dir, cands, c, cur, f"m5-basalt-{vtag}",
                            )
                            record_fit(f"m5-basalt-mxfp4-{vtag}-c{c}", "mistral5", "basalt", "mxfp4-lossless", "fp8(host)", c, ctx, chk)
                            if ctx:
                                run_ms_bench(
                                    work, res_dir, engine="basalt", family="mistral5",
                                    run_id=f"m5-basalt-mxfp4-{vtag}-c{c}-{ctx//1024}k",
                                    gpu=glbl, vram_gb=eff_vram,
                                    pack="mxfp4-lossless", kv="fp8(host)", concurrency=c, per_stream_ctx=ctx,
                                    notes=f"vmode={vtag},resident_gib={basalt_ram_gib},ram_cap={args.ram_cap_gib}G",
                                )
                    E.stop_all_servers(cur)
                    E.purge_dir(mp.parent)
                safe_step("m5-basalt-mxfp4", run_m5_basalt)

            E.purge_dir(models_dir / "mistral5")

        # =====================================================================
        # MODEL 2: QWEN 4 35B A3B (MoE + Disk PLE — 0 GiB Expert SSD Spill!)
        # =====================================================================
        if "qwen4" in wanted_models:
            print("\n==================== MODEL 2: QWEN 4 35B A3B ====================", flush=True)

            def run_q4_ninfer():
                mp, ng = E.fetch_q4_ninfer(models_dir, "stq45")
                for vcap in vram_modes:
                    eff_vram, glbl, vtag = set_vram_mode(vcap)
                    for c, cands in ((2, [131072, 98304, 65536, 32768, 16384]),
                                     (4, [65536, 49152, 32768, 16384])):
                        ctx, chk = probe_max_concurrent_ctx(
                            lambda cx, cc=c, vt=vtag: E.start_ninfer(
                                work, log_dir, cur, mp, family="qwen4", ctx=cx,
                                max_concurrency=cc, kv_dtype="int8", expert_residency="host",
                                expert_host_mib=ninfer_host_mib_safe, expert_locked_mib=0,
                                host_cache_mib=2048,
                                ngram_table=ng, ngram_residency="disk",
                                tag=f"q4-ninfer-stq45-{vt}-c{cc}-{cx//1024}k",
                            ),
                            "ninfer", "qwen4", data_dir, cands, c, cur, f"q4-ninfer-stq45-{vtag}",
                        )
                        record_fit(f"q4-ninfer-stq45-{vtag}-c{c}", "qwen4", "ninfer", "orbitquant-stq-4.5bit", "int8", c, ctx, chk)
                        if ctx:
                            run_ms_bench(
                                work, res_dir, engine="ninfer", family="qwen4",
                                run_id=f"q4-ninfer-stq45-{vtag}-c{c}-{ctx//1024}k",
                                gpu=glbl, vram_gb=eff_vram,
                                pack="orbitquant-stq-4.5bit", kv="int8", concurrency=c, per_stream_ctx=ctx,
                                notes=f"vmode={vtag},ple=iq4nl_disk,ram_cap={args.ram_cap_gib}G",
                            )
                E.stop_all_servers(cur)
                E.purge_dir(mp.parent)
            safe_step("q4-ninfer-stq45", run_q4_ninfer)

            # Strata Qwen4 only runs on native (uncapped) physical VRAM to avoid the auto-planner ballast bug
            if None in vram_modes:
                def run_q4_strata(pack_name, tag_short):
                    eff_vram, glbl, vtag = set_vram_mode(None)
                    for c, cands in ((2, [131072, 65536, 32768, 16384]),
                                     (4, [65536, 32768, 16384])):
                        ctx, chk = probe_max_concurrent_ctx(
                            lambda cx, cc=c: E.start_strata(
                                work, log_dir, cur, family_cli="qwen4-35b-a3b", family="qwen4",
                                pack=pack_name, ctx=cx, parallel=cc, kv="int8", mtp="on", ple="q4",
                                ram_budget_gib=26,
                                tag=f"q4-strata-{tag_short}-{vtag}-c{cc}-{cx//1024}k",
                            ),
                            "strata", "qwen4", data_dir, cands, c, cur, f"q4-strata-{tag_short}-{vtag}",
                        )
                        record_fit(f"q4-strata-{tag_short}-{vtag}-c{c}", "qwen4", "strata", f"strata-{tag_short}", "int8", c, ctx, chk)
                        if ctx:
                            run_ms_bench(
                                work, res_dir, engine="strata", family="qwen4",
                                run_id=f"q4-strata-{tag_short}-{vtag}-c{c}-{ctx//1024}k",
                                gpu=glbl, vram_gb=eff_vram,
                                pack=f"strata-{tag_short}", kv="int8", concurrency=c, per_stream_ctx=ctx,
                                notes=f"vmode={vtag},ple=q4,ram_cap={args.ram_cap_gib}G",
                            )
                    E.stop_all_servers(cur)

                safe_step("q4-strata-balanced", lambda: run_q4_strata("Balanced", "bal-v3"))
                safe_step("q4-strata-compact", lambda: run_q4_strata("Compact", "cmp-v3"))
                E.purge_dir(pathlib.Path.home() / ".local/share/strata/Strata-data/models/qwen4-35b-a3b")

            if has_basalt and "basalt" in wanted_m5:
                def run_q4_basalt():
                    mp = E.fetch_q4_basalt(models_dir, "stq40")
                    for vcap in vram_modes:
                        eff_vram, glbl, vtag = set_vram_mode(vcap)
                        for c, cands in ((2, [131072, 65536, 32768]),
                                         (4, [65536, 32768, 16384])):
                            ctx, chk = probe_max_concurrent_ctx(
                                lambda cx, cc=c, vt=vtag: E.start_basalt(
                                    work, log_dir, cur, mp, family="qwen4", ctx=cx,
                                    max_running=cc, kv="nvfp4",
                                    resident_budget_gib=basalt_ram_gib,
                                    tag=f"q4-basalt-stq40-{vt}-c{cc}-{cx//1024}k",
                                ),
                                "basalt", "qwen4", data_dir, cands, c, cur, f"q4-basalt-stq40-{vtag}",
                            )
                            record_fit(f"q4-basalt-stq40-{vtag}-c{c}", "qwen4", "basalt", "stq-4.000bpw", "nvfp4", c, ctx, chk)
                            if ctx:
                                run_ms_bench(
                                    work, res_dir, engine="basalt", family="qwen4",
                                    run_id=f"q4-basalt-stq40-{vtag}-c{c}-{ctx//1024}k",
                                    gpu=glbl, vram_gb=eff_vram,
                                    pack="stq-4.000bpw", kv="nvfp4", concurrency=c, per_stream_ctx=ctx,
                                    notes=f"vmode={vtag},ple=direct,ram_cap={args.ram_cap_gib}G",
                                )
                    E.stop_all_servers(cur)
                    E.purge_dir(mp.parent)
                safe_step("q4-basalt-stq40", run_q4_basalt)

            E.purge_dir(models_dir / "qwen4")

        # =====================================================================
        # MODEL 3: MUSE GLIMMER 1.5 30B (Dense — Batching Amortizes Weights 100%!)
        # =====================================================================
        if "glimmer15" in wanted_models:
            print("\n==================== MODEL 3: MUSE GLIMMER 1.5 30B ====================", flush=True)

            def run_mg_iq3():
                mp = E.fetch_glimmer_ninfer(models_dir, "iq3xxs")
                for vcap in vram_modes:
                    eff_vram, glbl, vtag = set_vram_mode(vcap)
                    for c, cands in ((2, [131072, 98304, 65536, 49152, 32768, 16384]),
                                     (4, [65536, 49152, 32768, 24576, 16384])):
                        ctx, chk = probe_max_concurrent_ctx(
                            lambda cx, cc=c, vt=vtag: E.start_ninfer(
                                work, log_dir, cur, mp, family="glimmer15", ctx=cx,
                                max_concurrency=cc, kv_dtype="sk4v4",
                                embedding_residency="host", host_cache_mib=4096, spec="none",
                                tag=f"mg-ninfer-iq3xxs-solo-{vt}-c{cc}-{cx//1024}k",
                            ),
                            "ninfer", "glimmer15", data_dir, cands, c, cur, f"mg-iq3xxs-solo-{vtag}",
                        )
                        record_fit(f"mg-ninfer-iq3xxs-solo-{vtag}-c{c}", "glimmer15", "ninfer", "gsq-iq3xxs", "sk4v4(solo)", c, ctx, chk)
                        if ctx:
                            run_ms_bench(
                                work, res_dir, engine="ninfer", family="glimmer15",
                                run_id=f"mg-ninfer-iq3xxs-solo-{vtag}-c{c}-{ctx//1024}k",
                                gpu=glbl, vram_gb=eff_vram,
                                pack="gsq-iq3xxs", kv="sk4v4", concurrency=c, per_stream_ctx=ctx,
                                notes=f"vmode={vtag},spec=none,embd=host",
                            )
                E.stop_all_servers(cur)
                E.purge_dir(mp)
            safe_step("mg-ninfer-iq3xxs-solo", run_mg_iq3)

            def run_mg_iq2():
                mp = E.fetch_glimmer_ninfer(models_dir, "iq2xs")
                for vcap in vram_modes:
                    eff_vram, glbl, vtag = set_vram_mode(vcap)
                    for c, cands in ((2, [131072, 98304, 65536, 32768, 16384]),
                                     (4, [65536, 49152, 32768, 16384])):
                        ctx, chk = probe_max_concurrent_ctx(
                            lambda cx, cc=c, vt=vtag: E.start_ninfer(
                                work, log_dir, cur, mp, family="glimmer15", ctx=cx,
                                max_concurrency=cc, kv_dtype="sk4v4",
                                embedding_residency="host", host_cache_mib=4096, spec="dflash2",
                                tag=f"mg-ninfer-iq2xs-df-{vt}-c{cc}-{cx//1024}k",
                            ),
                            "ninfer", "glimmer15", data_dir, cands, c, cur, f"mg-iq2xs-df-{vtag}",
                        )
                        record_fit(f"mg-ninfer-iq2xs-df-{vtag}-c{c}", "glimmer15", "ninfer", "gsq-iq2xs", "sk4v4(df)", c, ctx, chk)
                        if ctx:
                            run_ms_bench(
                                work, res_dir, engine="ninfer", family="glimmer15",
                                run_id=f"mg-ninfer-iq2xs-df-{vtag}-c{c}-{ctx//1024}k",
                                gpu=glbl, vram_gb=eff_vram,
                                pack="gsq-iq2xs", kv="sk4v4", concurrency=c, per_stream_ctx=ctx,
                                notes=f"vmode={vtag},spec=dflash2,embd=host",
                            )
                E.stop_all_servers(cur)
                E.purge_dir(mp)
            safe_step("mg-ninfer-iq2xs-df", run_mg_iq2)

            if has_basalt and sm >= 120:
                def run_mg_basalt():
                    mp = E.fetch_glimmer_basalt(models_dir)
                    for vcap in vram_modes:
                        eff_vram, glbl, vtag = set_vram_mode(vcap)
                        for c, cands in ((2, [262144, 131072, 65536, 32768]),
                                         (4, [131072, 65536, 32768, 16384])):
                            ctx, chk = probe_max_concurrent_ctx(
                                lambda cx, cc=c, vt=vtag: E.start_basalt(
                                    work, log_dir, cur, mp, family="glimmer15", ctx=cx,
                                    max_running=cc, kv="int8", kv_resident="auto", spec=0,
                                    tag=f"mg-basalt-stq300-{vt}-c{cc}-{cx//1024}k",
                                ),
                                "basalt", "glimmer15", data_dir, cands, c, cur, f"mg-basalt-stq300-{vtag}",
                            )
                            record_fit(f"mg-basalt-stq300-{vtag}-c{c}", "glimmer15", "basalt", "stq-3.00", "int8(auto)", c, ctx, chk)
                            if ctx:
                                run_ms_bench(
                                    work, res_dir, engine="basalt", family="glimmer15",
                                    run_id=f"mg-basalt-stq300-{vtag}-c{c}-{ctx//1024}k",
                                    gpu=glbl, vram_gb=eff_vram,
                                    pack="stq-3.00", kv="int8(auto)", concurrency=c, per_stream_ctx=ctx,
                                    notes=f"vmode={vtag},spec=0,kv_resident=auto",
                                )
                    E.stop_all_servers(cur)
                    E.purge_dir(mp.parent)
                safe_step("mg-basalt-stq300", run_mg_basalt)

            E.purge_dir(models_dir / "glimmer15")

        print(f"\n=== ALL MULTI-STREAM PHASES COMPLETE FOR {args.tier} ===", flush=True)
    finally:
        E.stop_all_servers(cur)
        vram_ballast.stop()
        ram_ballast.stop()


if __name__ == "__main__":
    main()
