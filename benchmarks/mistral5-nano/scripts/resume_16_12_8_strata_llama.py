#!/usr/bin/env python3
"""
Clean 16/12/8 GiB Strata + llama.cpp + Exact Lossless VRAM Floor pod runner
for PCIe Gen 4 x16 RTX A4500 ($0.25/hr) / RTX A4000 / 4000 Ada.
Pairs with already-completed clean NInfer 16/12/8 GiB host+disk results.
"""
import json
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import engines as E
from client import EngineClient
from run_tier_pod import detect_gpu_info, probe_max_ctx_strata, run_speed_case
from telemetry import evict_model_page_cache, probe_host_hardware


def main():
    work = pathlib.Path("/root/m5bench")
    res_dir = work / "results"
    log_dir = work / "logs"
    models_dir = work / "models"
    res_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    errors_path = res_dir / "errors.jsonl"
    cur = {"p": None, "pid": None}
    ballast = E.VramBallast()

    gpu_name, actual_vram, sm = detect_gpu_info()
    print(f"=== CLEAN 16/12/8 STRATA + LLAMA + LOSSLESS FLOOR | GPU={gpu_name} ({actual_vram} GiB, sm_{sm}) ===", flush=True)
    probe_host_hardware(out_path=res_dir / "host_profile.json", disk_dir=str(work))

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

    print("\n=== Downloading Packs (Strata Compact/Ultra/DMTP5, NInfer, Unsloth UD-Q2_K_XL) ===", flush=True)
    E.ensure_strata_packs(models_dir, packs=("Compact", "Ultra"), with_dmtp5=True)
    ninfer_path = E.ensure_ninfer_pack(models_dir)
    gguf_q2, _ = E.ensure_unsloth_gguf(models_dir, "UD-Q2_K_XL", with_mtp=False)

    try:
        # =====================================================================
        # PHASE 0: Exact Minimum VRAM Floor for Bit-Exact Lossless MXFP4 (NInfer-all)
        # We already know 8.0 GiB fails by 213 MiB and 12.0 GiB fits 256K!
        # Probe 8.5 -> 9.0 -> 9.5 -> 10.0 GiB (RTX 3080 10GB check!) at 32K/64K/128K ctx!
        # =====================================================================
        floor_rows = []
        for cap_gib in (8.5, 9.0, 9.5, 10.0):
            ballast.start(cap_gib)
            for ctx in (32768, 65536, 131072):
                tag = f"floor-{cap_gib}g-ctx{ctx//1024}k"
                rec = {"cap_gib": cap_gib, "ctx": ctx, "engine": "ninfer", "pack": "ninfer-mxfp4", "fit": False}
                try:
                    E.start_ninfer(work, log_dir, cur, ninfer_path, ctx=ctx, residency="host", mtp="off", tag=tag)
                    r = EngineClient(E.URL, engine="ninfer").chat(
                        "Write a 1-sentence definition of Mixture-of-Experts.",
                        max_tokens=48, reasoning_effort="low", temperature=0, cold_nonce=True,
                    )
                    rec["fit"] = bool(r.get("written_n"))
                    rec["write_tps"] = r.get("write_tps")
                    rec["read_tps"] = r.get("read_tps")
                    print(f"  [LOSSLESS FLOOR] {cap_gib} GiB @ {ctx//1024}K: FIT! write={rec['write_tps']} tok/s", flush=True)
                except Exception as e:
                    rec["error"] = str(e)[-400:]
                    print(f"  [LOSSLESS FLOOR] {cap_gib} GiB @ {ctx//1024}K: FAIL ({str(e)[-180:]})", flush=True)
                finally:
                    E.stop_all_servers(cur)
                floor_rows.append(rec)
                if not rec["fit"] and ctx == 32768:
                    break
            ballast.stop()
            # Once 10.0 GiB succeeds or we found first fit and also tested 10.0 GiB (RTX 3080), keep going to 10.0
        with open(res_dir / "lossless_vram_floor.json", "w") as f:
            json.dump(floor_rows, f, indent=2)

        # Also benchmark 10.0 GiB (RTX 3080 10 GB) NInfer lossless host + disk if 10.0 GiB fit!
        if any(x["cap_gib"] == 10.0 and x["fit"] for x in floor_rows):
            best_10g_ctx = max(x["ctx"] for x in floor_rows if x["cap_gib"] == 10.0 and x["fit"])
            ballast.start(10.0)
            safe_step("10gb-ninfer-lossless-host", lambda c=best_10g_ctx: (
                E.start_ninfer(work, log_dir, cur, ninfer_path, ctx=c, residency="host", mtp="off", tag="10gb-ni-host"),
                run_speed_case(work, res_dir, engine="ninfer", run_id=f"10gb-ninfer-lossless-host-{c//1024}k",
                               tier="10gb", gpu=gpu_name, vram_gb=10.0, ram_cap_gb="full",
                               pack="ninfer-mxfp4", mtp="off", kv="fp8", max_ctx=c,
                               notes=f"ballast_cap=10.0GiB on {gpu_name}",
                               ladder="2048,8192,32768,120000", skip_prefix_cache=True),
            ))
            ballast.stop()

        # =====================================================================
        # PHASE 1: Clean Strata Compact/Ultra + llama.cpp across 16 / 12 / 8 GiB
        # =====================================================================
        sub_tiers = [
            ("16gb", 16.0 if actual_vram > 16.5 else None, [1048576, 524288, 262144, 131072]),
            ("12gb", 12.0, [524288, 262144, 131072, 65536]),
            ("8gb", 8.0, [262144, 131072, 65536, 32768]),
        ]

        for st_name, cap_gib, ctx_cands in sub_tiers:
            eff_vram = cap_gib if cap_gib is not None else actual_vram
            cap_note = f"ballast_cap={cap_gib}GiB on {gpu_name}" if cap_gib is not None else f"native_{gpu_name}"
            print(f"\n================ SUB-TIER {st_name} ({cap_note}) ================", flush=True)
            ballast.start(cap_gib)

            # 1. Strata Compact (MTP OFF max-ctx squeeze + DMTP5 on 16/12GB)
            safe_step(f"{st_name}-strata-compact-d0-maxctx", lambda s=st_name, ev=eff_vram, cn=cap_note, cc=ctx_cands, cg=cap_gib: (
                (ctx := probe_max_ctx_strata(work, log_dir, cur, "Compact", cc, mtp="off", vram_gib=cg, tag_prefix=f"{s}-sc-d0"))
                and run_speed_case(work, res_dir, engine="strata", run_id=f"{s}-strata-compact-dmtp0-{ctx//1024}k",
                                   tier=s, gpu=gpu_name, vram_gb=ev, ram_cap_gb="full",
                                   pack="strata-compact", mtp="off", kv="fp8", max_ctx=ctx, notes=cn,
                                   ladder="2048,8192,32768,131072,262144,524288"),
            ))
            if st_name != "8gb":
                safe_step(f"{st_name}-strata-compact-d5-128k", lambda s=st_name, ev=eff_vram, cn=cap_note, cg=cap_gib: (
                    E.start_strata(work, log_dir, cur, pack="Compact", ctx=131072, mtp="on", vram_gib=cg, tag=f"{s}-sc-d5"),
                    run_speed_case(work, res_dir, engine="strata", run_id=f"{s}-strata-compact-dmtp5-128k",
                                   tier=s, gpu=gpu_name, vram_gb=ev, ram_cap_gb="full",
                                   pack="strata-compact", mtp="dmtp5", kv="fp8", max_ctx=131072, notes=cn,
                                   ladder="2048,8192,32768,120000", skip_prefix_cache=True, skip_needle=True),
                ))

            # 2. Strata Ultra (47.2 GiB): full 64G RAM vs 32G RAM cap vs Compact 16G+NVMe cap
            safe_step(f"{st_name}-strata-ultra-64g", lambda s=st_name, ev=eff_vram, cn=cap_note, cc=ctx_cands, cg=cap_gib: (
                (ctx := probe_max_ctx_strata(work, log_dir, cur, "Ultra", cc, mtp="off", vram_gib=cg, tag_prefix=f"{s}-su-64g"))
                and run_speed_case(work, res_dir, engine="strata", run_id=f"{s}-strata-ultra-dmtp0-ram64g-{ctx//1024}k",
                                   tier=s, gpu=gpu_name, vram_gb=ev, ram_cap_gb="full",
                                   pack="strata-ultra", mtp="off", kv="fp8", max_ctx=ctx, notes=cn,
                                   ladder="2048,8192,32768,131072,262144"),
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

            # 3. llama.cpp (-fit on, NO -ngl 99!) on 16GB / 12GB / 8GB
            safe_step(f"{st_name}-llama-ud-q2kxl", lambda s=st_name, ev=eff_vram, cn=cap_note: (
                E.start_llama(work, log_dir, cur, gguf_q2, ctx=65536, kv="q8_0", tag=f"{s}-llama-q2kxl"),
                run_speed_case(work, res_dir, engine="llama", run_id=f"{s}-llama-ud-q2kxl-64k",
                               tier=s, gpu=gpu_name, vram_gb=ev, ram_cap_gb="full",
                               pack="unsloth-ud-q2kxl", mtp="off", kv="q8_0", max_ctx=65536, notes=cn,
                               ladder="2048,8192,32768", skip_prefix_cache=True, skip_needle=True),
            ))

            # 4. Offload parity sanity check (10 HumanEval tasks on 8GB & 12GB)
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
        print(f"\nRESUME_16_12_8_FINISHED archive={tar_p}", flush=True)


if __name__ == "__main__":
    main()
