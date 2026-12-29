#!/usr/bin/env python3
"""
Remote Pod Benchmark Driver for Meta Muse Glimmer 1.5 30B (Lean High-Signal Matrix).

Supported --tier values:
  - blackwell_32gb  : Lean Track A (IQ3_XXS vs STQ 3.00 vs IQ2_XS + 4-bit KV check)
                      + 32 GB 1M context ceiling & DFlash-2 deep-context crossover (4K -> 1M)
  - blackwell_16gb  : Real 16 GB Blackwell (RTX 5080): Basalt STQ 3.00 (+ --kv-resident auto)
                      vs NInfer IQ3_XXS vs Strata IQ3_XXS vs 1-row llama.cpp
                      + 12 GiB Blackwell VramBallast + 8 GiB STQ 2.00 probe
  - real_12gb       : Real 12 GB GPU (RTX 3080 Ti / 4070 Ti): alesha-pro/Strata (sm_86),
                      upstream Strata, NInfer-all, 1-row llama.cpp on IQ3_XXS solo + IQ2_XS + DFlash
  - real_10gb       : Real 10 GB GPU (RTX 3080): Strata vs NInfer vs alesha-pro/Strata on IQ2_XS
  - real_8gb        : Real 8 GB GPU (RTX 3070): Strata hybrid CPU+GPU FFN vs llama.cpp -ngl
  - ampere_24gb     : 20-24 GB Ampere (RTX 3090 / A4500 / A5000): alesha-pro/Strata vs upstream Strata
                      vs NInfer-all vs 1-row llama.cpp (+ 12 GiB Ampere VramBallast)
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
from telemetry import probe_host_hardware


def detect_gpu_info():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    name, vram_mib, cc = [x.strip() for x in out.split(",")]
    return name, round(float(vram_mib) / 1024.0, 1), int(cc.replace(".", ""))


def run_speed(work, out_dir, *, engine, run_id, tier, gpu, vram_gb, pack, dflash, kv, max_ctx, notes="", ladder=None, skip_workloads=False, skip_prefix_cache=False, skip_needle=False, prefill_limit=300.0):
    cmd = [
        sys.executable, str(work / "scripts/speed_and_ctx_bench.py"),
        "--url", E.URL, "--engine", engine, "--data-dir", str(work / "datasets"),
        "--out-dir", str(out_dir), "--run-id", run_id, "--tier", tier,
        "--gpu", gpu, "--vram-gb", str(vram_gb), "--pack", pack, "--dflash", dflash,
        "--kv", kv, "--max-ctx", str(max_ctx), "--notes", notes,
        "--prefill-wall-limit-s", str(prefill_limit), "--skip-host-probe",
    ]
    if ladder:
        cmd += ["--ladder", ladder]
    if skip_workloads:
        cmd.append("--skip-workloads")
    if skip_prefix_cache:
        cmd.append("--skip-prefix-cache")
    if skip_needle:
        cmd.append("--skip-needle")
    print(f"\n>>> SPEED CASE: {run_id}", flush=True)
    rc = subprocess.run(cmd)
    if rc.returncode != 0:
        raise RuntimeError(f"speed_and_ctx_bench rc={rc.returncode} for {run_id}")


def run_quality(work, out_dir, *, engine, label, phases="humaneval,multihop,breakout", depths="64000,128000,256000", aime_seeds="42"):
    cmd = [
        sys.executable, str(work / "scripts/quality_eval.py"),
        "--url", E.URL, "--engine", engine, "--label", label,
        "--data-dir", str(work / "datasets"), "--out-dir", str(out_dir / "quality"),
        "--phases", phases, "--multihop-depths", depths, "--aime-seeds", aime_seeds,
    ]
    print(f"\n>>> QUALITY CASE: {label} ({phases})", flush=True)
    rc = subprocess.run(cmd)
    if rc.returncode != 0:
        raise RuntimeError(f"quality_eval rc={rc.returncode} for {label}")


def probe_ctx(starter_fn, engine, candidates, cur, label):
    for ctx in candidates:
        try:
            starter_fn(ctx)
            r = EngineClient(E.URL, engine=engine).chat("Say OK.", max_tokens=16, reasoning_effort="low", temperature=0, cold_nonce=True)
            if r.get("written_n"):
                print(f"  [MaxCtx {label}] FIT @ {ctx:,}", flush=True)
                return ctx
        except Exception as e:
            print(f"  [MaxCtx {label}] FAIL @ {ctx:,}: {str(e)[:160]}", flush=True)
            E.stop_all_servers(cur)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tier", required=True, choices=[
        "blackwell_32gb", "blackwell_16gb", "real_12gb", "real_10gb", "real_8gb", "ampere_24gb",
    ])
    p.add_argument("--work", default="/root/glimmerbench")
    p.add_argument("--include-stq200", action="store_true", help="Also probe Basalt STQ 2.00bpw on 8 GiB")
    p.add_argument("--skip-steps", default="", help="Comma-separated step names to skip (for clean resume)")
    args = p.parse_args()
    skip_steps = {s.strip() for s in args.skip_steps.split(",") if s.strip()}

    work = pathlib.Path(args.work)
    res_dir, log_dir, models_dir = work / "results", work / "logs", work / "models"
    res_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    gpu_name, actual_vram, sm = detect_gpu_info()
    print(f"=== Muse Glimmer 1.5 Tier={args.tier} | GPU={gpu_name} ({actual_vram} GiB, sm_{sm}) ===", flush=True)
    probe_host_hardware(out_path=res_dir / "host_profile.json", disk_dir=str(work))

    errors_path = res_dir / "errors.jsonl"
    cur = {"p": None, "pid": None}
    ballast = E.VramBallast()

    def safe_step(step_name, fn):
        if step_name in skip_steps:
            print(f"  [SKIP step {step_name}]", flush=True)
            return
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
        # =====================================================================
        # 1. BLACKWELL 32 GB (RTX PRO 4500 / 5090): Track A + 1M Ctx + DFlash Crossover
        # =====================================================================
        if args.tier == "blackwell_32gb":
            ggufs = E.ensure_gsq_rco_gguf(models_dir, quants=("IQ3_XXS", "IQ2_XS"), with_dflash=True)
            ninfer_iq3 = E.ensure_ninfer_gsq(models_dir, "IQ3_XXS")
            ninfer_iq2 = E.ensure_ninfer_gsq(models_dir, "IQ2_XS")
            stq300 = E.ensure_basalt_stq(models_dir, "3.00bpw-Attn3.50")

            # Track A Quality: IQ3_XXS (reference), STQ 3.00 (+ AIME avg@1), IQ2_XS, plus 4-bit KV check at 256K!
            safe_step("tracka-iq3xxs-int8", lambda: (
                E.start_ninfer(work, log_dir, cur, ninfer_iq3, ctx=266240, kv_dtype="int8", spec="dflash2", tag="qa-iq3xxs-int8"),
                run_quality(work, res_dir, engine="ninfer", label="gsq-iq3xxs-int8", phases="humaneval,multihop,breakout,aime", aime_seeds="42"),
            ))
            safe_step("tracka-stq300-int8", lambda: (
                E.start_basalt(work, log_dir, cur, stq300, ctx=266240, spec=16, kv="int8", tag="qa-stq300-int8"),
                run_quality(work, res_dir, engine="basalt", label="basalt-stq300-int8", phases="humaneval,multihop,breakout,aime", aime_seeds="42"),
            ))
            safe_step("tracka-iq2xs-int8", lambda: (
                E.start_ninfer(work, log_dir, cur, ninfer_iq2, ctx=266240, kv_dtype="int8", spec="dflash2", tag="qa-iq2xs-int8"),
                run_quality(work, res_dir, engine="ninfer", label="gsq-iq2xs-int8", phases="humaneval,multihop,breakout"),
            ))
            # Targeted 4-bit KV retrieval check at 128K & 256K (answers whether 4-bit KV breaks multi-hop!)
            safe_step("tracka-iq3xxs-sk4v4", lambda: (
                E.start_ninfer(work, log_dir, cur, ninfer_iq3, ctx=266240, kv_dtype="sk4v4", spec="dflash2", tag="qa-iq3xxs-sk4v4"),
                run_quality(work, res_dir, engine="ninfer", label="gsq-iq3xxs-sk4v4", phases="multihop", depths="128000,256000"),
            ))

            # Track B 32 GB: 1M context ceiling + DFlash-2 deep-context crossover (ON vs OFF)
            safe_step("32gb-basalt-stq300-spec16-maxctx", lambda: (
                (ctx := probe_ctx(lambda c: E.start_basalt(work, log_dir, cur, stq300, ctx=c, spec=16, kv="int8", tag=f"b32-stq300-s16-{c//1024}k"),
                                  "basalt", [1048576, 524288, 262144], cur, "basalt-stq300-s16"))
                and run_speed(work, res_dir, engine="basalt", run_id=f"32gb-basalt-stq300-spec16-{ctx//1024}k",
                              tier="32gb", gpu=gpu_name, vram_gb=actual_vram, pack="stq-3.00", dflash="spec16", kv="int8", max_ctx=ctx,
                              ladder="2048,65536,131072,262144,524288,960000", prefill_limit=900.0),
            ))
            safe_step("32gb-basalt-stq300-spec0-crossover", lambda: (
                E.start_basalt(work, log_dir, cur, stq300, ctx=1048576, spec=0, kv="int8", tag="b32-stq300-s0-1m"),
                run_speed(work, res_dir, engine="basalt", run_id="32gb-basalt-stq300-spec0-1024k",
                          tier="32gb", gpu=gpu_name, vram_gb=actual_vram, pack="stq-3.00", dflash="off", kv="int8", max_ctx=1048576,
                          ladder="2048,131072,262144,524288,960000", skip_prefix_cache=True, skip_needle=True, prefill_limit=900.0),
            ))
            safe_step("32gb-ninfer-iq3xxs-df-maxctx", lambda: (
                (ctx := probe_ctx(lambda c: E.start_ninfer(work, log_dir, cur, ninfer_iq3, ctx=c, kv_dtype="int8", spec="dflash2", tag=f"n32-iq3-df-{c//1024}k"),
                                  "ninfer", [1048576, 524288, 262144], cur, "ninfer-iq3-df"))
                and run_speed(work, res_dir, engine="ninfer", run_id=f"32gb-ninfer-iq3xxs-df-{ctx//1024}k",
                              tier="32gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq3xxs", dflash="df-auto", kv="int8", max_ctx=ctx,
                              ladder="2048,65536,131072,262144,524288,960000", prefill_limit=900.0),
            ))
            safe_step("32gb-ninfer-iq3xxs-spec0-crossover", lambda: (
                E.start_ninfer(work, log_dir, cur, ninfer_iq3, ctx=1048576, kv_dtype="int8", spec="none", tag="n32-iq3-s0-1m"),
                run_speed(work, res_dir, engine="ninfer", run_id="32gb-ninfer-iq3xxs-spec0-1024k",
                          tier="32gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq3xxs", dflash="off", kv="int8", max_ctx=1048576,
                          ladder="2048,131072,262144,524288,960000", skip_prefix_cache=True, skip_needle=True, prefill_limit=900.0),
            ))
            safe_step("32gb-strata-iq3xxs-maxctx", lambda: (
                (ctx := probe_ctx(lambda c: E.start_strata(work, log_dir, cur, pack="GSQ-RCO-IQ3_XXS", ctx=c, dflash="on", kv="q8_0", tag=f"s32-iq3-{c//1024}k"),
                                  "strata", [1048576, 524288, 262144], cur, "strata-iq3"))
                and run_speed(work, res_dir, engine="strata", run_id=f"32gb-strata-iq3xxs-df-{ctx//1024}k",
                              tier="32gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq3xxs", dflash="on", kv="q8_0", max_ctx=ctx,
                              ladder="2048,65536,131072,262144,524288", prefill_limit=600.0),
            ))

            # Basalt --kv-resident auto on 16 GiB & 12 GiB Blackwell VRAM caps (so STQ 3.00 is covered at 32G/16G/12G!)
            ballast.start(16.0)
            safe_step("16gb-cap-basalt-stq300-auto", lambda: (
                (ctx := probe_ctx(lambda c: E.start_basalt(work, log_dir, cur, stq300, ctx=c, spec=16, kv="int8", kv_resident="auto", tag=f"b16c-stq300-{c//1024}k"),
                                  "basalt", [524288, 262144, 131072, 65536], cur, "basalt-16gc-stq300"))
                and run_speed(work, res_dir, engine="basalt", run_id=f"16gb-cap-basalt-stq300-spec16-{ctx//1024}k",
                              tier="16gb_cap_bw", gpu=f"{gpu_name} (16G cap)", vram_gb=16.0, pack="stq-3.00", dflash="spec16", kv="int8(auto)", max_ctx=ctx,
                              ladder="2048,32768,65536,131072,262144,524288"),
            ))
            ballast.start(12.0)
            safe_step("12gb-cap-basalt-stq300-auto", lambda: (
                (ctx := probe_ctx(lambda c: E.start_basalt(work, log_dir, cur, stq300, ctx=c, spec=0, kv="int8", kv_resident="auto", tag=f"b12c-stq300-{c//1024}k"),
                                  "basalt", [524288, 262144, 131072, 65536], cur, "basalt-12gc-stq300"))
                and run_speed(work, res_dir, engine="basalt", run_id=f"12gb-cap-basalt-stq300-spec0-{ctx//1024}k",
                              tier="12gb_cap_bw", gpu=f"{gpu_name} (12G cap)", vram_gb=12.0, pack="stq-3.00", dflash="off", kv="int8(auto)", max_ctx=ctx,
                              ladder="2048,32768,65536,131072,262144"),
            ))
            ballast.stop()

        # =====================================================================
        # 2. REAL 16 GB BLACKWELL (RTX 5080): Full 16 GB + 12 GiB Cap + 8 GiB Probe
        # =====================================================================
        elif args.tier == "blackwell_16gb":
            ggufs = E.ensure_gsq_rco_gguf(models_dir, quants=("IQ3_XXS", "IQ2_XS"), with_dflash=True)
            ninfer_iq3 = E.ensure_ninfer_gsq(models_dir, "IQ3_XXS")
            ninfer_iq2 = E.ensure_ninfer_gsq(models_dir, "IQ2_XS")
            stq300 = E.ensure_basalt_stq(models_dir, "3.00bpw-Attn3.50")

            # Real 16 GB Blackwell: Basalt STQ 3.00 (pure VRAM & --kv-resident auto) vs NInfer vs Strata vs 1-row llama.cpp
            safe_step("16gb-basalt-stq300-maxctx", lambda: (
                (ctx := probe_ctx(lambda c: E.start_basalt(work, log_dir, cur, stq300, ctx=c, spec=16, kv="int8", kv_resident="auto", tag=f"b16-stq300-{c//1024}k"),
                                  "basalt", [524288, 262144, 131072, 65536], cur, "basalt-16g-stq300"))
                and run_speed(work, res_dir, engine="basalt", run_id=f"16gb-basalt-stq300-spec16-{ctx//1024}k",
                              tier="16gb", gpu=gpu_name, vram_gb=actual_vram, pack="stq-3.00", dflash="spec16", kv="int8(auto)", max_ctx=ctx,
                              ladder="2048,32768,65536,131072,262144,524288"),
            ))
            safe_step("16gb-ninfer-iq3xxs-maxctx", lambda: (
                (ctx := probe_ctx(lambda c: E.start_ninfer(work, log_dir, cur, ninfer_iq3, ctx=c, kv_dtype="int8", spec="dflash2", draft_tokens=7, tag=f"n16-iq3-{c//1024}k"),
                                  "ninfer", [524288, 262144, 131072, 65536], cur, "ninfer-16g-iq3"))
                and run_speed(work, res_dir, engine="ninfer", run_id=f"16gb-ninfer-iq3xxs-df7-{ctx//1024}k",
                              tier="16gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq3xxs", dflash="df7", kv="int8", max_ctx=ctx,
                              ladder="2048,32768,65536,131072,262144"),
            ))
            safe_step("16gb-ninfer-iq3xxs-sk4v4", lambda: (
                (ctx := probe_ctx(lambda c: E.start_ninfer(work, log_dir, cur, ninfer_iq3, ctx=c, kv_dtype="sk4v4", spec="dflash2", draft_tokens=7, tag=f"n16-iq3-q4-{c//1024}k"),
                                  "ninfer", [1048576, 524288, 262144, 131072], cur, "ninfer-16g-iq3-sk4v4"))
                and run_speed(work, res_dir, engine="ninfer", run_id=f"16gb-ninfer-iq3xxs-sk4v4-{ctx//1024}k",
                              tier="16gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq3xxs", dflash="df7", kv="sk4v4", max_ctx=ctx,
                              ladder="2048,65536,131072,262144,524288", skip_prefix_cache=True),
            ))
            safe_step("16gb-strata-iq3xxs-maxctx", lambda: (
                (ctx := probe_ctx(lambda c: E.start_strata(work, log_dir, cur, pack="GSQ-RCO-IQ3_XXS", ctx=c, dflash="on", kv="q8_0", tag=f"s16-iq3-{c//1024}k"),
                                  "strata", [524288, 262144, 131072, 65536], cur, "strata-16g-iq3"))
                and run_speed(work, res_dir, engine="strata", run_id=f"16gb-strata-iq3xxs-df-{ctx//1024}k",
                              tier="16gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq3xxs", dflash="on", kv="q8_0", max_ctx=ctx,
                              ladder="2048,32768,65536,131072,262144"),
            ))
            # 1-row llama.cpp sanity baseline
            safe_step("16gb-llama-baseline", lambda: (
                E.start_llama(work, log_dir, cur, ggufs["IQ3_XXS"], ctx=65536, kv="q8_0", draft_path=ggufs["dflash"], tag="l16-iq3-64k"),
                run_speed(work, res_dir, engine="llama", run_id="16gb-llama-iq3xxs-df-64k",
                          tier="16gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq3xxs", dflash="df15", kv="q8_0", max_ctx=65536,
                          ladder="2048,32768", skip_prefix_cache=True, skip_needle=True),
            ))

            # 12 GiB Blackwell VramBallast cap (for RTX 5070 12G reference!)
            ballast.start(12.0)
            safe_step("12gb-cap-basalt-stq300-solo", lambda: (
                (ctx := probe_ctx(lambda c: E.start_basalt(work, log_dir, cur, stq300, ctx=c, spec=0, kv="int8", kv_resident="auto", tag=f"b12-stq300-s0-{c//1024}k"),
                                  "basalt", [524288, 262144, 131072, 65536], cur, "basalt-12g-stq300-s0"))
                and run_speed(work, res_dir, engine="basalt", run_id=f"12gb-cap-basalt-stq300-spec0-{ctx//1024}k",
                              tier="12gb_cap_bw", gpu=f"{gpu_name} (12G cap)", vram_gb=12.0, pack="stq-3.00", dflash="off", kv="int8(auto)", max_ctx=ctx,
                              ladder="2048,32768,65536,131072,262144"),
            ))
            safe_step("12gb-cap-ninfer-iq2xs-df", lambda: (
                (ctx := probe_ctx(lambda c: E.start_ninfer(work, log_dir, cur, ninfer_iq2, ctx=c, kv_dtype="int8", spec="dflash2", draft_tokens=7, tag=f"n12-iq2-df-{c//1024}k"),
                                  "ninfer", [262144, 131072, 65536, 32768], cur, "ninfer-12g-iq2"))
                and run_speed(work, res_dir, engine="ninfer", run_id=f"12gb-cap-ninfer-iq2xs-df7-{ctx//1024}k",
                              tier="12gb_cap_bw", gpu=f"{gpu_name} (12G cap)", vram_gb=12.0, pack="gsq-iq2xs", dflash="df7", kv="int8", max_ctx=ctx,
                              ladder="2048,32768,65536,131072"),
            ))
            safe_step("12gb-cap-strata-iq2xs-df", lambda: (
                (ctx := probe_ctx(lambda c: E.start_strata(work, log_dir, cur, pack="GSQ-RCO-IQ2_XS", ctx=c, dflash="on", kv="q8_0", tag=f"s12-iq2-df-{c//1024}k"),
                                  "strata", [262144, 131072, 65536, 32768], cur, "strata-12g-iq2"))
                and run_speed(work, res_dir, engine="strata", run_id=f"12gb-cap-strata-iq2xs-df-{ctx//1024}k",
                              tier="12gb_cap_bw", gpu=f"{gpu_name} (12G cap)", vram_gb=12.0, pack="gsq-iq2xs", dflash="on", kv="q8_0", max_ctx=ctx,
                              ladder="2048,32768,65536,131072"),
            ))
            ballast.stop()

            if args.include_stq200:
                stq200 = E.ensure_basalt_stq(models_dir, "2.00bpw-Attn2.50")
                ballast.start(8.0)
                safe_step("8gb-cap-basalt-stq200", lambda: (
                    (ctx := probe_ctx(lambda c: E.start_basalt(work, log_dir, cur, stq200, ctx=c, spec=0, kv="int8", kv_resident="auto", tag=f"b8-stq200-{c//1024}k"),
                                      "basalt", [131072, 65536, 32768, 16384], cur, "basalt-8g-stq200"))
                    and run_speed(work, res_dir, engine="basalt", run_id=f"8gb-cap-basalt-stq200-spec0-{ctx//1024}k",
                                  tier="8gb_cap_bw", gpu=f"{gpu_name} (8G cap)", vram_gb=8.0, pack="stq-2.00", dflash="off", kv="int8(auto)", max_ctx=ctx,
                                  ladder="2048,16384,32768,65536"),
                ))
                ballast.stop()

        # =====================================================================
        # 3. REAL 12 GB GPU (RTX 3080 Ti / RTX 4070 Ti)
        # =====================================================================
        elif args.tier == "real_12gb":
            ggufs = E.ensure_gsq_rco_gguf(models_dir, quants=("IQ3_XXS", "IQ2_XS"), with_dflash=True)

            # Upstream Strata: IQ2_XS + DFlash & IQ3_XXS solo
            safe_step("real12-strata-iq2xs-df", lambda: (
                (ctx := probe_ctx(lambda c: E.start_strata(work, log_dir, cur, pack="GSQ-RCO-IQ2_XS", ctx=c, dflash="on", kv="q8_0", tag=f"r12-s-iq2-{c//1024}k"),
                                  "strata", [262144, 131072, 65536, 32768], cur, "real12-strata-iq2"))
                and run_speed(work, res_dir, engine="strata", run_id=f"real12gb-strata-iq2xs-df-{ctx//1024}k",
                              tier="real_12gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq2xs", dflash="on", kv="q8_0", max_ctx=ctx,
                              ladder="2048,32768,65536,131072,262144"),
            ))
            safe_step("real12-strata-iq3xxs-solo", lambda: (
                (ctx := probe_ctx(lambda c: E.start_strata(work, log_dir, cur, pack="GSQ-RCO-IQ3_XXS", ctx=c, dflash="off", kv="q4_1", tag=f"r12-s-iq3-q4-{c//1024}k"),
                                  "strata", [262144, 131072, 65536, 32768], cur, "real12-strata-iq3-solo"))
                and run_speed(work, res_dir, engine="strata", run_id=f"real12gb-strata-iq3xxs-solo-q4-{ctx//1024}k",
                              tier="real_12gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq3xxs", dflash="off", kv="q4_1", max_ctx=ctx,
                              ladder="2048,32768,65536,131072,262144"),
            ))
            # NInfer-all: download & run one .ninfer at a time to fit cleanly inside 60 GB container disk!
            ninfer_iq2 = E.ensure_ninfer_gsq(models_dir, "IQ2_XS")
            safe_step("real12-ninfer-iq2xs-df", lambda: (
                (ctx := probe_ctx(lambda c: E.start_ninfer(work, log_dir, cur, ninfer_iq2, ctx=c, kv_dtype="int8", spec="dflash2", tag=f"r12-n-iq2-{c//1024}k"),
                                  "ninfer", [262144, 131072, 65536, 32768], cur, "real12-ninfer-iq2"))
                and run_speed(work, res_dir, engine="ninfer", run_id=f"real12gb-ninfer-iq2xs-df-{ctx//1024}k",
                              tier="real_12gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq2xs", dflash="df-auto", kv="int8", max_ctx=ctx,
                              ladder="2048,32768,65536,131072"),
            ))
            safe_step("real12-ninfer-iq2xs-sk4v4", lambda: (
                (ctx := probe_ctx(lambda c: E.start_ninfer(work, log_dir, cur, ninfer_iq2, ctx=c, kv_dtype="sk4v4", spec="dflash2", tag=f"r12-n-iq2-q4-{c//1024}k"),
                                  "ninfer", [262144, 131072, 65536], cur, "real12-ninfer-iq2-q4"))
                and run_speed(work, res_dir, engine="ninfer", run_id=f"real12gb-ninfer-iq2xs-sk4v4-df-{ctx//1024}k",
                              tier="real_12gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq2xs", dflash="df-auto", kv="sk4v4", max_ctx=ctx,
                              ladder="2048,65536,131072,262144", skip_prefix_cache=True),
            ))
            try:
                ninfer_iq2.unlink(missing_ok=True)
            except Exception:
                pass
            ninfer_iq3 = E.ensure_ninfer_gsq(models_dir, "IQ3_XXS")
            safe_step("real12-ninfer-iq3xxs-solo", lambda: (
                (ctx := probe_ctx(lambda c: E.start_ninfer(work, log_dir, cur, ninfer_iq3, ctx=c, kv_dtype="sk4v4", spec="none", tag=f"r12-n-iq3-s0-{c//1024}k"),
                                  "ninfer", [262144, 131072, 65536, 32768], cur, "real12-ninfer-iq3-s0"))
                and run_speed(work, res_dir, engine="ninfer", run_id=f"real12gb-ninfer-iq3xxs-solo-sk4v4-{ctx//1024}k",
                              tier="real_12gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq3xxs", dflash="off", kv="sk4v4", max_ctx=ctx,
                              ladder="2048,32768,65536,131072,262144", skip_prefix_cache=True),
            ))
            try:
                ninfer_iq3.unlink(missing_ok=True)
            except Exception:
                pass
            # alesha-pro/Strata on sm_86 (RTX 3080 Ti 12G!)
            if sm == 86 and (work / "strata_sm86/engine/src/glimmer15/build/glimmer_runner").exists():
                ameta = E.ensure_alesha_tokenizer_dir(models_dir)
                safe_step("real12-alesha-iq2xs-df", lambda: (
                    (ctx := probe_ctx(lambda c: E.start_strata_sm86(work, log_dir, cur, model_dir=ameta, gguf_path=ggufs["IQ2_XS"], draft_gguf=ggufs["dflash"], ctx=c, kv_type="q4", vram_budget="12G", tag=f"r12-al-iq2-{c//1024}k"),
                                      "strata_sm86", [262144, 131072, 65536], cur, "real12-alesha-iq2"))
                    and run_speed(work, res_dir, engine="strata_sm86", run_id=f"real12gb-alesha-iq2xs-df-q4-{ctx//1024}k",
                                  tier="real_12gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq2xs", dflash="df15", kv="q4", max_ctx=ctx,
                                  ladder="2048,32768,65536,131072"),
                ))
                safe_step("real12-alesha-iq3xxs-solo", lambda: (
                    (ctx := probe_ctx(lambda c: E.start_strata_sm86(work, log_dir, cur, model_dir=ameta, gguf_path=ggufs["IQ3_XXS"], draft_gguf=None, ctx=c, kv_type="q4", vram_budget="12G", tag=f"r12-al-iq3-{c//1024}k"),
                                      "strata_sm86", [262144, 131072, 65536], cur, "real12-alesha-iq3-solo"))
                    and run_speed(work, res_dir, engine="strata_sm86", run_id=f"real12gb-alesha-iq3xxs-solo-q4-{ctx//1024}k",
                                  tier="real_12gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq3xxs", dflash="off", kv="q4", max_ctx=ctx,
                                  ladder="2048,32768,65536,131072,262144", skip_prefix_cache=True),
                ))
            # 1-row llama.cpp baseline
            safe_step("real12-llama-baseline", lambda: (
                E.start_llama(work, log_dir, cur, ggufs["IQ2_XS"], ctx=65536, kv="q4_1", draft_path=ggufs["dflash"], tag="r12-llama-iq2-64k"),
                run_speed(work, res_dir, engine="llama", run_id="real12gb-llama-iq2xs-df-64k",
                          tier="real_12gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq2xs", dflash="df15", kv="q4_1", max_ctx=65536,
                          ladder="2048,32768", skip_prefix_cache=True, skip_needle=True),
            ))

        # =====================================================================
        # 4. REAL 10 GB AMPERE (RTX 3080 10G)
        # =====================================================================
        elif args.tier == "real_10gb":
            ggufs = E.ensure_gsq_rco_gguf(models_dir, quants=("IQ2_XS",), with_dflash=True)
            ninfer_iq2 = E.ensure_ninfer_gsq(models_dir, "IQ2_XS")
            safe_step("real10-strata-iq2xs", lambda: (
                (ctx := probe_ctx(lambda c: E.start_strata(work, log_dir, cur, pack="GSQ-RCO-IQ2_XS", ctx=c, dflash="off", kv="q8_0", tag=f"r10-s-iq2-{c//1024}k"),
                                  "strata", [262144, 131072, 65536, 32768], cur, "real10-strata-iq2"))
                and run_speed(work, res_dir, engine="strata", run_id=f"real10gb-strata-iq2xs-solo-{ctx//1024}k",
                              tier="real_10gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq2xs", dflash="off", kv="q8_0", max_ctx=ctx,
                              ladder="2048,32768,65536,131072"),
            ))
            safe_step("real10-ninfer-iq2xs-int8", lambda: (
                (ctx := probe_ctx(lambda c: E.start_ninfer(work, log_dir, cur, ninfer_iq2, ctx=c, kv_dtype="int8", spec="none", tag=f"r10-n-iq2-i8-{c//1024}k"),
                                  "ninfer", [262144, 131072, 65536, 32768], cur, "real10-ninfer-iq2-int8"))
                and run_speed(work, res_dir, engine="ninfer", run_id=f"real10gb-ninfer-iq2xs-solo-int8-{ctx//1024}k",
                              tier="real_10gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq2xs", dflash="off", kv="int8", max_ctx=ctx,
                              ladder="2048,32768,65536,131072"),
            ))
            safe_step("real10-ninfer-iq2xs-solo", lambda: (
                (ctx := probe_ctx(lambda c: E.start_ninfer(work, log_dir, cur, ninfer_iq2, ctx=c, kv_dtype="sk4v4", spec="none", tag=f"r10-n-iq2-{c//1024}k"),
                                  "ninfer", [524288, 262144, 131072, 65536, 32768], cur, "real10-ninfer-iq2"))
                and run_speed(work, res_dir, engine="ninfer", run_id=f"real10gb-ninfer-iq2xs-solo-sk4v4-{ctx//1024}k",
                              tier="real_10gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq2xs", dflash="off", kv="sk4v4", max_ctx=ctx,
                              ladder="2048,32768,65536,131072,262144"),
            ))
            safe_step("real10-llama-iq2xs-auto", lambda: (
                E.start_llama(work, log_dir, cur, ggufs["IQ2_XS"], ctx=65536, kv="q4_1", draft_path=None, tag="r10-l-iq2-64k"),
                run_speed(work, res_dir, engine="llama", run_id="real10gb-llama-iq2xs-solo-64k",
                          tier="real_10gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq2xs", dflash="off", kv="q4_1", max_ctx=65536,
                          ladder="2048,32768", skip_prefix_cache=True, skip_needle=True),
            ))

        # =====================================================================
        # 5. REAL 8 GB AMPERE (RTX 3070 8G): True Minimum Hardware Floor!
        # =====================================================================
        elif args.tier == "real_8gb":
            ggufs = E.ensure_gsq_rco_gguf(models_dir, quants=("IQ2_XS",), with_dflash=True)
            safe_step("real8-strata-iq2xs-hybrid", lambda: (
                (ctx := probe_ctx(lambda c: E.start_strata(work, log_dir, cur, pack="GSQ-RCO-IQ2_XS", ctx=c, dflash="off", kv="q8_0", tag=f"r8-s-iq2-{c//1024}k"),
                                  "strata", [131072, 65536, 32768, 16384], cur, "real8-strata-iq2"))
                and run_speed(work, res_dir, engine="strata", run_id=f"real8gb-strata-iq2xs-hybrid-{ctx//1024}k",
                              tier="real_8gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq2xs", dflash="off", kv="q8_0", max_ctx=ctx,
                              ladder="2048,16384,32768,65536", prefill_limit=240.0),
            ))
            safe_step("real8-llama-iq2xs-offload-solo", lambda: (
                E.start_llama(work, log_dir, cur, ggufs["IQ2_XS"], ctx=32768, kv="q8_0", draft_path=None, tag="r8-l-iq2-s0"),
                run_speed(work, res_dir, engine="llama", run_id="real8gb-llama-iq2xs-fit-solo-32k",
                          tier="real_8gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq2xs", dflash="off", kv="q8_0", max_ctx=32768,
                          ladder="2048,16384", skip_prefix_cache=True, skip_needle=True, prefill_limit=240.0),
            ))
            safe_step("real8-llama-iq2xs-offload-df", lambda: (
                E.start_llama(work, log_dir, cur, ggufs["IQ2_XS"], ctx=32768, kv="q8_0", draft_path=ggufs["dflash"], tag="r8-l-iq2-df"),
                run_speed(work, res_dir, engine="llama", run_id="real8gb-llama-iq2xs-fit-df-32k",
                          tier="real_8gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq2xs", dflash="df15", kv="q8_0", max_ctx=32768,
                          ladder="2048,16384", skip_prefix_cache=True, skip_needle=True, prefill_limit=240.0),
            ))

        # =====================================================================
        # 6. AMPERE 20-24 GB (RTX 3090 / A4500 / A5000): Pre-Blackwell Shootout
        # =====================================================================
        elif args.tier == "ampere_24gb":
            ggufs = E.ensure_gsq_rco_gguf(models_dir, quants=("IQ3_XXS", "IQ2_XS"), with_dflash=True)
            ninfer_iq3 = E.ensure_ninfer_gsq(models_dir, "IQ3_XXS")

            if sm == 86 and (work / "strata_sm86/engine/src/glimmer15/build/glimmer_runner").exists():
                ameta = E.ensure_alesha_tokenizer_dir(models_dir)
                safe_step("amp24-alesha-iq3xxs-df", lambda: (
                    (ctx := probe_ctx(lambda c: E.start_strata_sm86(work, log_dir, cur, model_dir=ameta, gguf_path=ggufs["IQ3_XXS"], draft_gguf=ggufs["dflash"], ctx=c, kv_type="int8", tag=f"a24-al-iq3-{c//1024}k"),
                                      "strata_sm86", [524288, 262144, 131072], cur, "amp24-alesha-iq3"))
                    and run_speed(work, res_dir, engine="strata_sm86", run_id=f"amp24gb-alesha-iq3xxs-df-{ctx//1024}k",
                                  tier="ampere_24gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq3xxs", dflash="df15", kv="int8", max_ctx=ctx,
                                  ladder="2048,32768,131072,262144"),
                ))
            safe_step("amp24-ninfer-iq3xxs-df", lambda: (
                (ctx := probe_ctx(lambda c: E.start_ninfer(work, log_dir, cur, ninfer_iq3, ctx=c, kv_dtype="int8", spec="dflash2", tag=f"a24-n-iq3-{c//1024}k"),
                                  "ninfer", [1048576, 524288, 262144, 131072], cur, "amp24-ninfer-iq3"))
                and run_speed(work, res_dir, engine="ninfer", run_id=f"amp24gb-ninfer-iq3xxs-df-{ctx//1024}k",
                              tier="ampere_24gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq3xxs", dflash="df-auto", kv="int8", max_ctx=ctx,
                              ladder="2048,32768,131072,262144,524288", prefill_limit=450.0),
            ))
            safe_step("amp24-strata-iq3xxs-df", lambda: (
                (ctx := probe_ctx(lambda c: E.start_strata(work, log_dir, cur, pack="GSQ-RCO-IQ3_XXS", ctx=c, dflash="on", kv="q8_0", tag=f"a24-s-iq3-{c//1024}k"),
                                  "strata", [524288, 262144, 131072], cur, "amp24-strata-iq3"))
                and run_speed(work, res_dir, engine="strata", run_id=f"amp24gb-strata-iq3xxs-df-{ctx//1024}k",
                              tier="ampere_24gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq3xxs", dflash="on", kv="q8_0", max_ctx=ctx,
                              ladder="2048,32768,131072,262144"),
            ))
            safe_step("amp24-llama-baseline", lambda: (
                E.start_llama(work, log_dir, cur, ggufs["IQ3_XXS"], ctx=65536, kv="q8_0", draft_path=ggufs["dflash"], tag="a24-l-iq3-64k"),
                run_speed(work, res_dir, engine="llama", run_id="amp24gb-llama-iq3xxs-df-64k",
                          tier="ampere_24gb", gpu=gpu_name, vram_gb=actual_vram, pack="gsq-iq3xxs", dflash="df15", kv="q8_0", max_ctx=65536,
                          ladder="2048,32768", skip_prefix_cache=True, skip_needle=True),
            ))
            # Compact 8 GiB Ampere VramBallast floor probe (covers 8 GB tier cleanly on sm_86!)
            ballast.start(8.0)
            safe_step("amp8cap-strata-iq2xs-hybrid", lambda: (
                (ctx := probe_ctx(lambda c: E.start_strata(work, log_dir, cur, pack="GSQ-RCO-IQ2_XS", ctx=c, dflash="off", kv="q8_0", tag=f"a8c-s-iq2-{c//1024}k"),
                                  "strata", [131072, 65536, 32768, 16384], cur, "amp8cap-strata-iq2"))
                and run_speed(work, res_dir, engine="strata", run_id=f"amp8gb-cap-strata-iq2xs-hybrid-{ctx//1024}k",
                              tier="8gb_cap_amp", gpu=f"{gpu_name} (8G cap)", vram_gb=8.0, pack="gsq-iq2xs", dflash="off", kv="q8_0", max_ctx=ctx,
                              ladder="2048,16384,32768,65536", skip_prefix_cache=True, prefill_limit=240.0),
            ))
            safe_step("amp8cap-llama-iq2xs-offload", lambda: (
                E.start_llama(work, log_dir, cur, ggufs["IQ2_XS"], ctx=32768, kv="q8_0", draft_path=None, tag="a8c-l-iq2-32k"),
                run_speed(work, res_dir, engine="llama", run_id="amp8gb-cap-llama-iq2xs-fit-solo-32k",
                          tier="8gb_cap_amp", gpu=f"{gpu_name} (8G cap)", vram_gb=8.0, pack="gsq-iq2xs", dflash="off", kv="q8_0", max_ctx=32768,
                          ladder="2048,16384", skip_prefix_cache=True, skip_needle=True, prefill_limit=240.0),
            ))
            ballast.stop()

    finally:
        E.stop_all_servers(cur)
        ballast.stop()

    print(f"\nTIER_DRIVER_DONE tier={args.tier} ({time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})", flush=True)


if __name__ == "__main__":
    main()
