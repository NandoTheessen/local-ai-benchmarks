#!/usr/bin/env python3
"""
Clean resume runner for RTX 5090 32 GB pod (acchwer9cp6ax4).
Skips already-completed clean 32gb-strata-ultra-dmtp0-1024k and runs all remaining
5 engines (Basalt, Strata DMTP5/Compact/RAM-caps, NInfer host/disk, llama.cpp, lamq-32GB)
with verified port-8080 cleanup and cost-efficient 240K follow-up needle cap.
"""
import json
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import engines as E
from run_tier_pod import detect_gpu_info, probe_max_ctx_basalt, probe_max_ctx_ninfer, probe_max_ctx_strata, run_speed_case
from telemetry import evict_model_page_cache


def main():
    work = pathlib.Path("/root/m5bench")
    res_dir = work / "results"
    log_dir = work / "logs"
    models_dir = work / "models"
    errors_path = res_dir / "errors_resume.jsonl"
    cur = {"p": None, "pid": None}

    gpu_name, actual_vram, sm = detect_gpu_info()
    print(f"=== RESUME 32GB | GPU={gpu_name} ({actual_vram} GiB, sm_{sm}) ===", flush=True)

    basalt_path = models_dir / "basalt/Mistral-5-Nano-Preview-MXFP4.basalt"
    ninfer_path = models_dir / "ninfer/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer"

    def safe_step(step_name, fn):
        try:
            fn()
        except Exception as e:
            msg = str(e)
            print(f"  [ERROR in {step_name}]: {msg[:600]}", flush=True)
            with open(errors_path, "a") as ef:
                ef.write(json.dumps({"step": step_name, "error": msg[:2500], "t": time.time()}) + "\n")
        finally:
            E.stop_all_servers(cur)

    try:
        # 1. Basalt (Blackwell native MXFP4: spec=0 vs spec=8 max-ctx + 12G RAM/NVMe cap)
        if basalt_path.exists():
            safe_step("basalt-spec0-256k", lambda: (
                E.start_basalt(work, log_dir, cur, basalt_path, ctx=262144, spec=0, kv="fp8", tag="basalt-spec0-256k"),
                run_speed_case(work, res_dir, engine="basalt", run_id="32gb-basalt-mxfp4-spec0-256k",
                               tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                               pack="basalt-mxfp4", mtp="off", kv="fp8", max_ctx=262144,
                               ladder="2048,8192,32768,131072,240000"),
            ))
            safe_step("basalt-spec8-maxctx", lambda: (
                (ctx := probe_max_ctx_basalt(work, log_dir, cur, basalt_path, [1048576, 524288, 262144], spec=8, tag_prefix="basalt-spec8"))
                and run_speed_case(work, res_dir, engine="basalt", run_id=f"32gb-basalt-mxfp4-spec8-{ctx//1024}k",
                                   tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                                   pack="basalt-mxfp4", mtp="spec8", kv="fp8", max_ctx=ctx,
                                   ladder="2048,8192,32768,131072,262144,524288"),
            ))
            safe_step("basalt-ram12g-nvme-128k", lambda: (
                evict_model_page_cache(basalt_path),
                E.start_basalt(work, log_dir, cur, basalt_path, ctx=131072, spec=0, kv="fp8", ram_gib=12, tag="basalt-ram12g-nvme"),
                run_speed_case(work, res_dir, engine="basalt", run_id="32gb-basalt-mxfp4-ram16g-nvme-128k",
                               tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="16+nvme(cap12)",
                               pack="basalt-mxfp4", mtp="off", kv="fp8", max_ctx=131072,
                               ladder="2048,8192,32768,120000", skip_prefix_cache=True, skip_needle=True),
            ))

        # 2. Strata Ultra DMTP5, Compact DMTP5 max-ctx, and RAM-32G / RAM-16G+NVMe caps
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
                               ladder="2048,8192,32768,131072,262144,524288"),
        ))
        safe_step("strata-ultra-ram26g", lambda: (
            evict_model_page_cache(models_dir / "strata"),
            E.start_strata(work, log_dir, cur, pack="Ultra", ctx=131072, mtp="off", ram_gib=26, tag="strata-ultra-ram26g"),
            run_speed_case(work, res_dir, engine="strata", run_id="32gb-strata-ultra-ram32g-cap-128k",
                           tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="32(cap26)",
                           pack="strata-ultra", mtp="off", kv="fp8", max_ctx=131072,
                           ladder="2048,8192,32768,120000", skip_prefix_cache=True, skip_needle=True),
        ))
        safe_step("strata-ultra-nvme-ram12g", lambda: (
            evict_model_page_cache(models_dir / "strata"),
            E.start_strata(work, log_dir, cur, pack="Ultra", ctx=131072, mtp="off", ram_gib=12, tag="strata-ultra-nvme12g"),
            run_speed_case(work, res_dir, engine="strata", run_id="32gb-strata-ultra-ram16g-nvme-128k",
                           tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="16+nvme(cap12)",
                           pack="strata-ultra", mtp="off", kv="fp8", max_ctx=131072,
                           ladder="2048,8192,32768,120000", skip_prefix_cache=True, skip_needle=True),
        ))

        # 3. NInfer-all bit-exact lossless MXFP4 (host MTP0 max-ctx, host MTP2 256K, cold NVMe disk 128K)
        safe_step("ninfer-host-mtp0-maxctx", lambda: (
            (ctx := probe_max_ctx_ninfer(work, log_dir, cur, ninfer_path, [1048576, 524288, 262144], residency="host", mtp="off", tag_prefix="ninfer-host-m0"))
            and run_speed_case(work, res_dir, engine="ninfer", run_id=f"32gb-ninfer-host-mtp0-{ctx//1024}k",
                               tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                               pack="ninfer-mxfp4", mtp="off", kv="fp8", max_ctx=ctx,
                               ladder="2048,8192,32768,131072,262144,524288"),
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
                           ladder="2048,8192,32768,120000", skip_prefix_cache=True, skip_needle=True),
        ))

        # 4. llama.cpp (Unsloth UD-Q4_K_XL + MTP3)
        safe_step("llama-ud-q4-k-xl", lambda: (
            (pair := E.ensure_unsloth_gguf(models_dir, "UD-Q4_K_XL", with_mtp=True)),
            E.start_llama(work, log_dir, cur, pair[0], ctx=262144, kv="q8_0", mtp_path=pair[1], tag="llama-q4xl-mtp3"),
            run_speed_case(work, res_dir, engine="llama", run_id="32gb-llama-ud-q4kxl-mtp3-256k",
                           tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                           pack="unsloth-ud-q4kxl", mtp="mtp3", kv="q8_0", max_ctx=262144,
                           ladder="2048,8192,32768,131072,240000"),
        ))

        # 5. LookAtMyQuant-32GB (100% VRAM fit!)
        safe_step("lamq-32gb-allvram", lambda: (
            E.start_lamq(log_dir, cur, "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB", preset="32gb_5090", drafter=False, ctx=131072, tag="lamq-32gb"),
            run_speed_case(work, res_dir, engine="lamq", run_id="32gb-lamq-32gb-allvram",
                           tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="vram-only",
                           pack="lamq-32gb", mtp="off", kv="fp8", max_ctx=131072,
                           ladder="2048,8192,32768,120000", skip_prefix_cache=True),
        ))
        safe_step("lamq-32gb-allvram-mtp", lambda: (
            E.start_lamq(log_dir, cur, "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB", preset="32gb_5090", drafter=True, ctx=131072, tag="lamq-32gb-mtp"),
            run_speed_case(work, res_dir, engine="lamq", run_id="32gb-lamq-32gb-allvram-mtp",
                           tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="vram-only",
                           pack="lamq-32gb", mtp="mtp", kv="fp8", max_ctx=131072,
                           ladder="2048,8192,32768", skip_prefix_cache=True, skip_needle=True),
        ))
    finally:
        E.stop_all_servers(cur)
        tar_p = work / "artifacts_32gb_clean.tar.gz"
        subprocess.run(
            ["tar", "-czf", str(tar_p), "-C", str(work), "results", "logs", "scripts"],
            check=False,
        )
        print(f"\nRESUME_32GB_FINISHED archive={tar_p}", flush=True)


if __name__ == "__main__":
    main()
