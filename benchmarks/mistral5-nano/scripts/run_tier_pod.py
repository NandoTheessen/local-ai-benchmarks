#!/usr/bin/env python3
"""
Track B Remote Pod Driver: Home-Lab Speed, RAM/SSD Offload, Engine Shootout & Max-Context Ladder.

Supported --tier values:
  - 32gb            (RTX PRO 4500 Blackwell / RTX 5090: Basalt, Strata, NInfer, llama.cpp, lamq-32GB)
  - 24gb_blackwell  (RTX PRO 4000 Blackwell: Basalt, Strata, NInfer, lamq-24GB, llama.cpp)
  - 24gb_ampere     (RTX 3090 / A5000 / L4: Strata, NInfer, lamq-24GB, llama.cpp)
  - 16gb            (RTX A4000 / 5080 / 4080 / A4500-capped-16g: Strata, NInfer, llama.cpp, lamq)
  - 12gb            (Real 12 GB RTX 3080 Ti / 4070 Ti or capped 12 GiB: Strata, NInfer, lamq)
  - 8gb             (Real 8 GB RTX 3070 or capped 8 GiB: Strata 8GB workspace, NInfer lossless host/disk)
  - capped_16_12_8  (Single 16/20 GB pod running full 16 GB + VramBallast 12 GiB + 8 GiB tiers!)
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import engines as E
from telemetry import evict_model_page_cache, probe_host_hardware


def run_speed_case(work, out_dir, *, engine, run_id, tier, gpu, vram_gb, ram_cap_gb, pack, mtp, kv, max_ctx, warm="cold", notes="", ladder=None, skip_workloads=False, skip_prefix_cache=False, skip_needle=False, prefill_limit=210.0):
    cmd = [
        sys.executable, str(work / "scripts/speed_and_ctx_bench.py"),
        "--url", E.URL,
        "--engine", engine,
        "--data-dir", str(work / "datasets"),
        "--out-dir", str(out_dir),
        "--run-id", run_id,
        "--tier", tier,
        "--gpu", gpu,
        "--vram-gb", str(vram_gb),
        "--ram-cap-gb", str(ram_cap_gb),
        "--pack", pack,
        "--mtp", mtp,
        "--kv", kv,
        "--max-ctx", str(max_ctx),
        "--warm-profile", warm,
        "--notes", notes,
        "--prefill-wall-limit-s", str(prefill_limit),
        "--skip-host-probe",
    ]
    if ladder:
        cmd += ["--ladder", ladder]
    if skip_workloads:
        cmd.append("--skip-workloads")
    if skip_prefix_cache:
        cmd.append("--skip-prefix-cache")
    if skip_needle:
        cmd.append("--skip-needle")
    print(f"\n>>> RUN CASE: {run_id}", flush=True)
    rc = subprocess.run(cmd)
    if rc.returncode != 0:
        raise RuntimeError(f"speed_and_ctx_bench exited {rc.returncode} for {run_id}")


def detect_gpu_info():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    name, vram_mib, cc = [x.strip() for x in out.split(",")]
    sm = int(cc.replace(".", ""))
    return name, round(float(vram_mib) / 1024.0, 1), sm


def probe_max_ctx_strata(work, log_dir, cur, pack, candidates, mtp="off", ram_gib=None, vram_gib=None, tag_prefix="probe"):
    """Try context sizes from largest to smallest and return the largest that boots & answers."""
    from client import EngineClient

    for ctx in candidates:
        tag = f"{tag_prefix}-ctx{ctx // 1024}k"
        try:
            E.start_strata(work, log_dir, cur, pack=pack, ctx=ctx, mtp=mtp, ram_gib=ram_gib, vram_gib=vram_gib, tag=tag)
            r = EngineClient(E.URL, engine="strata").chat("Say OK.", max_tokens=16, reasoning_effort="low", temperature=0, cold_nonce=True)
            if r.get("written_n"):
                print(f"  [MaxCtx Strata {pack}] FIT @ {ctx:,} tokens!", flush=True)
                return ctx
        except Exception as e:
            print(f"  [MaxCtx Strata {pack}] FAIL @ {ctx:,}: {str(e)[:180]}", flush=True)
            E.stop_all_servers(cur)
    return None


def probe_max_ctx_ninfer(work, log_dir, cur, model_path, candidates, residency="host", host_mib=None, mtp="off", tag_prefix="probe"):
    from client import EngineClient

    for ctx in candidates:
        tag = f"{tag_prefix}-ctx{ctx // 1024}k"
        try:
            E.start_ninfer(work, log_dir, cur, model_path, ctx=ctx, residency=residency, host_mib=host_mib, mtp=mtp, tag=tag)
            r = EngineClient(E.URL, engine="ninfer").chat("Say OK.", max_tokens=16, reasoning_effort="low", temperature=0, cold_nonce=True)
            if r.get("written_n"):
                print(f"  [MaxCtx NInfer {residency}] FIT @ {ctx:,} tokens!", flush=True)
                return ctx
        except Exception as e:
            print(f"  [MaxCtx NInfer {residency}] FAIL @ {ctx:,}: {str(e)[:180]}", flush=True)
            E.stop_all_servers(cur)
    return None


def probe_max_ctx_basalt(work, log_dir, cur, model_path, candidates, spec=8, tag_prefix="probe"):
    from client import EngineClient

    for ctx in candidates:
        tag = f"{tag_prefix}-ctx{ctx // 1024}k"
        try:
            E.start_basalt(work, log_dir, cur, model_path, ctx=ctx, spec=spec, kv="fp8", tag=tag)
            r = EngineClient(E.URL, engine="basalt").chat("Say OK.", max_tokens=16, reasoning_effort="low", temperature=0, cold_nonce=True)
            if r.get("written_n"):
                print(f"  [MaxCtx Basalt] FIT @ {ctx:,} tokens!", flush=True)
                return ctx
        except Exception as e:
            print(f"  [MaxCtx Basalt] FAIL @ {ctx:,}: {str(e)[:180]}", flush=True)
            E.stop_all_servers(cur)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tier", required=True, choices=["32gb", "24gb_blackwell", "24gb_ampere", "16gb", "12gb", "8gb", "capped_16_12_8"])
    p.add_argument("--work", default="/root/m5bench")
    args = p.parse_args()

    work = pathlib.Path(args.work)
    res_dir = work / "results"
    log_dir = work / "logs"
    models_dir = work / "models"
    res_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    gpu_name, actual_vram, sm = detect_gpu_info()
    print(f"=== Track B Tier={args.tier} | GPU={gpu_name} ({actual_vram} GiB, sm_{sm}) ===", flush=True)
    probe_host_hardware(out_path=res_dir / "host_profile.json", disk_dir=str(work))

    errors_path = res_dir / "errors.jsonl"
    cur = {"p": None, "pid": None}
    ballast = E.VramBallast()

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

    # Pre-download required models cleanly per tier (and manage disk space!)
    print("\n=== Downloading Tier Model Packs ===", flush=True)
    E.ensure_strata_packs(models_dir, packs=("Compact", "Ultra"), with_dmtp5=True)
    ninfer_path = E.ensure_ninfer_pack(models_dir)
    basalt_path = None
    if args.tier in ("32gb", "24gb_blackwell") and sm in (89, 120, 121):
        basalt_path = E.ensure_basalt_pack(models_dir)

    try:
        # =====================================================================
        # TIER 32GB BLACKWELL (RTX PRO 4500 / 5090): Full 5-Engine Shootout + 1M Ctx + RAM/SSD Caps
        # =====================================================================
        if args.tier == "32gb":
            # 1. Basalt (Blackwell native MXFP4)
            if basalt_path:
                safe_step("basalt-spec0-256k", lambda: (
                    E.start_basalt(work, log_dir, cur, basalt_path, ctx=262144, spec=0, kv="fp8", tag="basalt-spec0-256k"),
                    run_speed_case(work, res_dir, engine="basalt", run_id="32gb-basalt-mxfp4-spec0-256k",
                                   tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                                   pack="basalt-mxfp4", mtp="off", kv="fp8", max_ctx=262144,
                                   ladder="2048,8192,32768,65536,131072,240000"),
                ))
                safe_step("basalt-spec8-maxctx", lambda: (
                    (ctx := probe_max_ctx_basalt(work, log_dir, cur, basalt_path, [1048576, 524288, 262144], spec=8, tag_prefix="basalt-spec8"))
                    and run_speed_case(work, res_dir, engine="basalt", run_id=f"32gb-basalt-mxfp4-spec8-{ctx//1024}k",
                                       tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                                       pack="basalt-mxfp4", mtp="spec8", kv="fp8", max_ctx=ctx,
                                       ladder="2048,8192,32768,65536,131072,262144,524288"),
                ))

            # 2. Strata Ultra & Compact (MTP OFF vs ON, Max Ctx up to 1M, plus 32G RAM & 16G/NVMe caps!)
            safe_step("strata-ultra-dmtp0-maxctx", lambda: (
                (ctx := probe_max_ctx_strata(work, log_dir, cur, "Ultra", [1048576, 524288, 262144], mtp="off", tag_prefix="strata-ultra-d0"))
                and run_speed_case(work, res_dir, engine="strata", run_id=f"32gb-strata-ultra-dmtp0-{ctx//1024}k",
                                   tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                                   pack="strata-ultra", mtp="off", kv="fp8", max_ctx=ctx,
                                   ladder="2048,8192,32768,65536,131072,262144,524288,960000"),
            ))
            safe_step("strata-ultra-dmtp5-256k", lambda: (
                E.start_strata(work, log_dir, cur, pack="Ultra", ctx=262144, mtp="on", tag="strata-ultra-d5-256k"),
                run_speed_case(work, res_dir, engine="strata", run_id="32gb-strata-ultra-dmtp5-256k",
                               tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                               pack="strata-ultra", mtp="dmtp5", kv="fp8", max_ctx=262144,
                               ladder="2048,8192,32768,131072,240000", skip_prefix_cache=True),
            ))
            safe_step("strata-compact-dmtp5-maxctx", lambda: (
                (ctx := probe_max_ctx_strata(work, log_dir, cur, "Compact", [1048576, 524288, 262144], mtp="on", tag_prefix="strata-compact-d5"))
                and run_speed_case(work, res_dir, engine="strata", run_id=f"32gb-strata-compact-dmtp5-{ctx//1024}k",
                                   tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                                   pack="strata-compact", mtp="dmtp5", kv="fp8", max_ctx=ctx,
                                   ladder="2048,8192,32768,131072,262144,524288,960000"),
            ))
            # Tight RAM / NVMe caps on 32 GB card
            safe_step("strata-ultra-ram26g", lambda: (
                evict_model_page_cache(models_dir / "strata"),
                E.start_strata(work, log_dir, cur, pack="Ultra", ctx=131072, mtp="off", ram_gib=26, tag="strata-ultra-ram26g"),
                run_speed_case(work, res_dir, engine="strata", run_id="32gb-strata-ultra-ram32g-cap-128k",
                               tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="32(cap26)",
                               pack="strata-ultra", mtp="off", kv="fp8", max_ctx=131072,
                               ladder="2048,8192,32768,120000", skip_prefix_cache=True),
            ))
            safe_step("strata-ultra-nvme-ram12g", lambda: (
                evict_model_page_cache(models_dir / "strata"),
                E.start_strata(work, log_dir, cur, pack="Ultra", ctx=131072, mtp="off", ram_gib=12, tag="strata-ultra-nvme12g"),
                run_speed_case(work, res_dir, engine="strata", run_id="32gb-strata-ultra-ram16g-nvme-128k",
                               tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="16+nvme(cap12)",
                               pack="strata-ultra", mtp="off", kv="fp8", max_ctx=131072,
                               ladder="2048,8192,32768,120000", skip_prefix_cache=True),
            ))

            # 3. NInfer-all (bit-exact lossless MXFP4: host RAM vs cold NVMe disk!)
            safe_step("ninfer-host-mtp0-maxctx", lambda: (
                (ctx := probe_max_ctx_ninfer(work, log_dir, cur, ninfer_path, [1048576, 524288, 262144], residency="host", mtp="off", tag_prefix="ninfer-host-m0"))
                and run_speed_case(work, res_dir, engine="ninfer", run_id=f"32gb-ninfer-host-mtp0-{ctx//1024}k",
                                   tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                                   pack="ninfer-mxfp4", mtp="off", kv="fp8", max_ctx=ctx,
                                   ladder="2048,8192,32768,131072,262144,524288,960000"),
            ))
            safe_step("ninfer-host-mtp2-256k", lambda: (
                E.start_ninfer(work, log_dir, cur, ninfer_path, ctx=262144, residency="host", mtp="on", tag="ninfer-host-m2-256k"),
                run_speed_case(work, res_dir, engine="ninfer", run_id="32gb-ninfer-host-mtp2-256k",
                               tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                               pack="ninfer-mxfp4", mtp="mtp2", kv="fp8", max_ctx=262144,
                               ladder="2048,8192,32768,131072,240000", skip_prefix_cache=True),
            ))
            safe_step("ninfer-disk-nvme-cold", lambda: (
                evict_model_page_cache(ninfer_path),
                E.start_ninfer(work, log_dir, cur, ninfer_path, ctx=131072, residency="disk", mtp="off", tag="ninfer-disk-m0"),
                run_speed_case(work, res_dir, engine="ninfer", run_id="32gb-ninfer-disk-nvme-mtp0-128k",
                               tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="nvme-disk",
                               pack="ninfer-mxfp4", mtp="off", kv="fp8", max_ctx=131072,
                               ladder="2048,8192,32768,120000", skip_prefix_cache=True),
            ))

            # 4. llama.cpp (Unsloth UD-Q4_K_XL) — engine comparison
            safe_step("llama-ud-q4-k-xl", lambda: (
                (pair := E.ensure_unsloth_gguf(models_dir, "UD-Q4_K_XL", with_mtp=True)),
                E.start_llama(work, log_dir, cur, pair[0], ctx=262144, kv="q8_0", mtp_path=pair[1], tag="llama-q4xl-mtp3"),
                run_speed_case(work, res_dir, engine="llama", run_id="32gb-llama-ud-q4kxl-mtp3-256k",
                               tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                               pack="unsloth-ud-q4kxl", mtp="mtp3", kv="q8_0", max_ctx=262144,
                               ladder="2048,8192,32768,131072,240000"),
            ))

            # 5. LookAtMyQuant-32GB (compressed all-VRAM)
            safe_step("lamq-32gb-allvram", lambda: (
                E.start_lamq(log_dir, cur, "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB", preset="all", drafter=False, tag="lamq-32gb"),
                run_speed_case(work, res_dir, engine="lamq", run_id="32gb-lamq-32gb-allvram",
                               tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="vram-only",
                               pack="lamq-32gb", mtp="off", kv="fp8", max_ctx=131072,
                               ladder="2048,8192,32768,120000", skip_prefix_cache=True),
            ))

        # =====================================================================
        # TIER 24GB (BLACKWELL PRO 4000 or AMPERE 3090/A5000): Hybrid Lossless vs. 100%-VRAM 24GB
        # =====================================================================
        elif args.tier in ("24gb_blackwell", "24gb_ampere"):
            tlabel = "24gb-bw" if args.tier == "24gb_blackwell" else "24gb"
            if basalt_path:
                safe_step("basalt-24gb-spec8-maxctx", lambda: (
                    (ctx := probe_max_ctx_basalt(work, log_dir, cur, basalt_path, [1048576, 524288, 262144, 131072], spec=8, tag_prefix="basalt24-s8"))
                    and run_speed_case(work, res_dir, engine="basalt", run_id=f"{tlabel}-basalt-mxfp4-spec8-{ctx//1024}k",
                                       tier=tlabel, gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                                       pack="basalt-mxfp4", mtp="spec8", kv="fp8", max_ctx=ctx,
                                       ladder="2048,8192,32768,131072,262144,524288"),
                ))
                safe_step("basalt-24gb-spec0-256k", lambda: (
                    E.start_basalt(work, log_dir, cur, basalt_path, ctx=262144, spec=0, kv="fp8", tag="basalt24-s0"),
                    run_speed_case(work, res_dir, engine="basalt", run_id=f"{tlabel}-basalt-mxfp4-spec0-256k",
                                   tier=tlabel, gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                                   pack="basalt-mxfp4", mtp="off", kv="fp8", max_ctx=262144,
                                   ladder="2048,8192,32768,131072", skip_prefix_cache=True, skip_needle=True),
                ))

            # Strata Ultra & Compact + max ctx + 32G RAM / 16G+NVMe caps
            safe_step("strata-24gb-ultra-dmtp0-maxctx", lambda: (
                (ctx := probe_max_ctx_strata(work, log_dir, cur, "Ultra", [1048576, 524288, 262144], mtp="off", tag_prefix="s24-u-d0"))
                and run_speed_case(work, res_dir, engine="strata", run_id=f"{tlabel}-strata-ultra-dmtp0-{ctx//1024}k",
                                   tier=tlabel, gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                                   pack="strata-ultra", mtp="off", kv="fp8", max_ctx=ctx,
                                   ladder="2048,8192,32768,131072,262144,524288,960000"),
            ))
            safe_step("strata-24gb-ultra-dmtp5-256k", lambda: (
                E.start_strata(work, log_dir, cur, pack="Ultra", ctx=262144, mtp="on", tag="s24-u-d5"),
                run_speed_case(work, res_dir, engine="strata", run_id=f"{tlabel}-strata-ultra-dmtp5-256k",
                               tier=tlabel, gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                               pack="strata-ultra", mtp="dmtp5", kv="fp8", max_ctx=262144,
                               ladder="2048,8192,32768,131072", skip_prefix_cache=True, skip_needle=True),
            ))
            safe_step("strata-24gb-compact-dmtp5-maxctx", lambda: (
                (ctx := probe_max_ctx_strata(work, log_dir, cur, "Compact", [1048576, 524288, 262144], mtp="on", tag_prefix="s24-c-d5"))
                and run_speed_case(work, res_dir, engine="strata", run_id=f"{tlabel}-strata-compact-dmtp5-{ctx//1024}k",
                                   tier=tlabel, gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                                   pack="strata-compact", mtp="dmtp5", kv="fp8", max_ctx=ctx,
                                   ladder="2048,8192,32768,131072,262144,524288,960000"),
            ))
            safe_step("strata-24gb-ultra-ram16g-nvme", lambda: (
                evict_model_page_cache(models_dir / "strata"),
                E.start_strata(work, log_dir, cur, pack="Ultra", ctx=131072, mtp="off", ram_gib=12, tag="s24-u-nvme12g"),
                run_speed_case(work, res_dir, engine="strata", run_id=f"{tlabel}-strata-ultra-ram16g-nvme-128k",
                               tier=tlabel, gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="16+nvme(cap12)",
                               pack="strata-ultra", mtp="off", kv="fp8", max_ctx=131072,
                               ladder="2048,8192,32768,120000", skip_prefix_cache=True),
            ))

            # NInfer-all MXFP4 (host vs cold NVMe disk)
            safe_step("ninfer-24gb-host-maxctx", lambda: (
                (ctx := probe_max_ctx_ninfer(work, log_dir, cur, ninfer_path, [1048576, 524288, 262144], residency="host", mtp="off", tag_prefix="n24-host"))
                and run_speed_case(work, res_dir, engine="ninfer", run_id=f"{tlabel}-ninfer-host-mtp0-{ctx//1024}k",
                                   tier=tlabel, gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                                   pack="ninfer-mxfp4", mtp="off", kv="fp8", max_ctx=ctx,
                                   ladder="2048,8192,32768,131072,262144,524288,960000"),
            ))
            safe_step("ninfer-24gb-disk-nvme", lambda: (
                evict_model_page_cache(ninfer_path),
                E.start_ninfer(work, log_dir, cur, ninfer_path, ctx=131072, residency="disk", mtp="off", tag="n24-disk"),
                run_speed_case(work, res_dir, engine="ninfer", run_id=f"{tlabel}-ninfer-disk-nvme-mtp0-128k",
                               tier=tlabel, gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="nvme-disk",
                               pack="ninfer-mxfp4", mtp="off", kv="fp8", max_ctx=131072,
                               ladder="2048,8192,32768,120000", skip_prefix_cache=True),
            ))

            # LookAtMyQuant-24GB (100% VRAM fit showdown!)
            safe_step("lamq-24gb-allvram", lambda: (
                E.start_lamq(log_dir, cur, "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB", preset="24gb", drafter=False, ctx=65536, tag="lamq-24gb"),
                run_speed_case(work, res_dir, engine="lamq", run_id=f"{tlabel}-lamq-24gb-allvram",
                               tier=tlabel, gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="vram-only",
                               pack="lamq-24gb", mtp="off", kv="fp8", max_ctx=65536,
                               ladder="2048,8192,32768,60000", skip_prefix_cache=True),
            ))

            # llama.cpp (UD-Q4_K_XL hybrid vs UD-IQ2_XXS compressed)
            safe_step("llama-24gb-ud-q4kxl", lambda: (
                (pair := E.ensure_unsloth_gguf(models_dir, "UD-Q4_K_XL", with_mtp=True)),
                E.start_llama(work, log_dir, cur, pair[0], ctx=131072, kv="q8_0", mtp_path=pair[1], tag="llama24-q4xl"),
                run_speed_case(work, res_dir, engine="llama", run_id=f"{tlabel}-llama-ud-q4kxl-mtp3-128k",
                               tier=tlabel, gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                               pack="unsloth-ud-q4kxl", mtp="mtp3", kv="q8_0", max_ctx=131072,
                               ladder="2048,8192,32768,120000"),
            ))
            safe_step("llama-24gb-ud-iq2xxs", lambda: (
                (pair := E.ensure_unsloth_gguf(models_dir, "UD-IQ2_XXS", with_mtp=False)),
                E.start_llama(work, log_dir, cur, pair[0], ctx=65536, kv="q8_0", tag="llama24-iq2xxs"),
                run_speed_case(work, res_dir, engine="llama", run_id=f"{tlabel}-llama-ud-iq2xxs-64k",
                               tier=tlabel, gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                               pack="unsloth-ud-iq2xxs", mtp="off", kv="q8_0", max_ctx=65536,
                               ladder="2048,8192,32768,60000", skip_prefix_cache=True),
            ))

        # =====================================================================
        # TIERS 16GB / 12GB / 8GB (Real or Transparently Capped via VramBallast)
        # =====================================================================
        else:
            if args.tier == "capped_16_12_8":
                sub_tiers = [
                    ("16gb", 16.0 if actual_vram > 16.5 else None, [1048576, 524288, 262144, 131072]),
                    ("12gb", 12.0, [524288, 262144, 131072, 65536]),
                    ("8gb", 8.0, [262144, 131072, 65536, 32768]),
                ]
            elif args.tier == "16gb":
                sub_tiers = [("16gb", 16.0 if actual_vram > 16.5 else None, [1048576, 524288, 262144, 131072])]
            elif args.tier == "12gb":
                sub_tiers = [("12gb", None if actual_vram <= 12.5 else 12.0, [524288, 262144, 131072, 65536])]
            else:  # 8gb
                sub_tiers = [("8gb", None if actual_vram <= 8.5 else 8.0, [262144, 131072, 65536, 32768])]

            for st_name, cap_gib, ctx_cands in sub_tiers:
                eff_vram = cap_gib if cap_gib is not None else actual_vram
                cap_note = f"ballast_cap={cap_gib}GiB on {gpu_name}" if cap_gib is not None else f"native_{gpu_name}"
                print(f"\n================ SUB-TIER {st_name} ({cap_note}) ================", flush=True)
                ballast.start(cap_gib)

                # 1. Strata Compact (MTP OFF -> max ctx squeeze, plus MTP ON comparison!)
                safe_step(f"{st_name}-strata-compact-d0-maxctx", lambda s=st_name, ev=eff_vram, cn=cap_note, cc=ctx_cands, cg=cap_gib: (
                    (ctx := probe_max_ctx_strata(work, log_dir, cur, "Compact", cc, mtp="off", vram_gib=cg, tag_prefix=f"{s}-sc-d0"))
                    and run_speed_case(work, res_dir, engine="strata", run_id=f"{s}-strata-compact-dmtp0-{ctx//1024}k",
                                       tier=s, gpu=gpu_name, vram_gb=ev, ram_cap_gb="full",
                                       pack="strata-compact", mtp="off", kv="fp8", max_ctx=ctx, notes=cn,
                                       ladder="2048,8192,32768,65536,131072,262144,524288,960000"),
                ))
                if st_name != "8gb":
                    safe_step(f"{st_name}-strata-compact-d5-128k", lambda s=st_name, ev=eff_vram, cn=cap_note, cg=cap_gib: (
                        E.start_strata(work, log_dir, cur, pack="Compact", ctx=131072, mtp="on", vram_gib=cg, tag=f"{s}-sc-d5"),
                        run_speed_case(work, res_dir, engine="strata", run_id=f"{s}-strata-compact-dmtp5-128k",
                                       tier=s, gpu=gpu_name, vram_gb=ev, ram_cap_gb="full",
                                       pack="strata-compact", mtp="dmtp5", kv="fp8", max_ctx=131072, notes=cn,
                                       ladder="2048,8192,32768,120000", skip_prefix_cache=True, skip_needle=True),
                    ))

                # 2. Strata Ultra (47.2 GiB) — Full 64G RAM vs 32G RAM cap vs 16G RAM + NVMe cold spill!
                safe_step(f"{st_name}-strata-ultra-64g", lambda s=st_name, ev=eff_vram, cn=cap_note, cc=ctx_cands, cg=cap_gib: (
                    (ctx := probe_max_ctx_strata(work, log_dir, cur, "Ultra", cc, mtp="off", vram_gib=cg, tag_prefix=f"{s}-su-64g"))
                    and run_speed_case(work, res_dir, engine="strata", run_id=f"{s}-strata-ultra-dmtp0-ram64g-{ctx//1024}k",
                                       tier=s, gpu=gpu_name, vram_gb=ev, ram_cap_gb="full",
                                       pack="strata-ultra", mtp="off", kv="fp8", max_ctx=ctx, notes=cn,
                                       ladder="2048,8192,32768,65536,131072,262144,524288,960000"),
                ))
                safe_step(f"{st_name}-strata-ultra-ram32g-nvme", lambda s=st_name, ev=eff_vram, cn=cap_note, cg=cap_gib: (
                    evict_model_page_cache(models_dir / "strata"),
                    E.start_strata(work, log_dir, cur, pack="Ultra", ctx=131072, mtp="off", ram_gib=26, vram_gib=cg, tag=f"{s}-su-ram32g"),
                    run_speed_case(work, res_dir, engine="strata", run_id=f"{s}-strata-ultra-ram32g-cap-128k",
                                   tier=s, gpu=gpu_name, vram_gb=ev, ram_cap_gb="32(cap26)",
                                   pack="strata-ultra", mtp="off", kv="fp8", max_ctx=131072, notes=cn,
                                   ladder="2048,8192,32768", skip_prefix_cache=True, skip_needle=True),
                ))
                safe_step(f"{st_name}-strata-compact-ram16g-nvme", lambda s=st_name, ev=eff_vram, cn=cap_note, cg=cap_gib: (
                    evict_model_page_cache(models_dir / "strata"),
                    E.start_strata(work, log_dir, cur, pack="Compact", ctx=65536, mtp="off", ram_gib=12, vram_gib=cg, tag=f"{s}-sc-nvme12g"),
                    run_speed_case(work, res_dir, engine="strata", run_id=f"{s}-strata-compact-ram16g-nvme-64k",
                                   tier=s, gpu=gpu_name, vram_gb=ev, ram_cap_gb="16+nvme(cap12)",
                                   pack="strata-compact", mtp="off", kv="fp8", max_ctx=65536, notes=cn,
                                   ladder="2048,8192,32768", skip_prefix_cache=True, skip_needle=True),
                ))

                # 3. NInfer-all BIT-EXACT LOSSLESS MXFP4: host RAM vs cold NVMe disk!
                safe_step(f"{st_name}-ninfer-lossless-host", lambda s=st_name, ev=eff_vram, cn=cap_note, cc=ctx_cands: (
                    (ctx := probe_max_ctx_ninfer(work, log_dir, cur, ninfer_path, cc, residency="host", mtp="off", tag_prefix=f"{s}-ni-host"))
                    and run_speed_case(work, res_dir, engine="ninfer", run_id=f"{s}-ninfer-lossless-host-{ctx//1024}k",
                                       tier=s, gpu=gpu_name, vram_gb=ev, ram_cap_gb="full",
                                       pack="ninfer-mxfp4", mtp="off", kv="fp8", max_ctx=ctx, notes=cn,
                                       ladder="2048,8192,32768,65536,131072,262144,524288,960000"),
                ))
                safe_step(f"{st_name}-ninfer-lossless-disk-nvme", lambda s=st_name, ev=eff_vram, cn=cap_note: (
                    evict_model_page_cache(ninfer_path),
                    E.start_ninfer(work, log_dir, cur, ninfer_path, ctx=65536, residency="disk", mtp="off", tag=f"{s}-ni-disk"),
                    run_speed_case(work, res_dir, engine="ninfer", run_id=f"{s}-ninfer-lossless-disk-nvme-64k",
                                   tier=s, gpu=gpu_name, vram_gb=ev, ram_cap_gb="nvme-disk",
                                   pack="ninfer-mxfp4", mtp="off", kv="fp8", max_ctx=65536, notes=cn,
                                   ladder="2048,8192,32768", skip_prefix_cache=True, skip_needle=True),
                ))

                # 4. llama.cpp baseline on 16GB/12GB (UD-Q2_K_XL)
                if st_name in ("16gb", "12gb"):
                    safe_step(f"{st_name}-llama-ud-q2kxl", lambda s=st_name, ev=eff_vram, cn=cap_note: (
                        (pair := E.ensure_unsloth_gguf(models_dir, "UD-Q2_K_XL", with_mtp=False)),
                        E.start_llama(work, log_dir, cur, pair[0], ctx=65536, kv="q8_0", tag=f"{s}-llama-q2kxl"),
                        run_speed_case(work, res_dir, engine="llama", run_id=f"{s}-llama-ud-q2kxl-64k",
                                       tier=s, gpu=gpu_name, vram_gb=ev, ram_cap_gb="full",
                                       pack="unsloth-ud-q2kxl", mtp="off", kv="q8_0", max_ctx=65536, notes=cn,
                                       ladder="2048,8192,32768", skip_prefix_cache=True, skip_needle=True),
                    ))

                # 5. Offload parity sanity check (10 HumanEval tasks on smallest sub-tier)
                if st_name in ("8gb", "12gb"):
                    safe_step(f"{st_name}-parity-humaneval10", lambda s=st_name, cg=cap_gib: (
                        E.start_strata(work, log_dir, cur, pack="Compact", ctx=32768, mtp="off", vram_gib=cg, tag=f"{s}-parity"),
                        subprocess.run([
                            sys.executable, str(work / "scripts/quality_eval.py"),
                            "--url", E.URL, "--engine", "strata",
                            "--label", f"parity-{s}-strata-compact",
                            "--data-dir", str(work / "datasets"),
                            "--out-dir", str(res_dir / "parity"),
                            "--phases", "humaneval", "--he-temp", "0", "--limit", "10",
                        ], check=True),
                    ))

                ballast.stop()

    finally:
        E.stop_all_servers(cur)
        ballast.stop()
        tar_p = work / "artifacts.tar.gz"
        subprocess.run(
            ["tar", "-czf", str(tar_p), "-C", str(work), "results", "logs", "scripts"],
            check=False,
        )
        print(f"\nTIER_POD_FINISHED tier={args.tier} archive={tar_p}", flush=True)


if __name__ == "__main__":
    main()
