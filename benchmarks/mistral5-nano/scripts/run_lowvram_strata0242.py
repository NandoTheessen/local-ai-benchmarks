#!/usr/bin/env python3
"""
Pod #1: Low-VRAM (8 GiB & 12 GiB) Strata 0.2.42 + ISTA-DASLab GSQ-RCO GGUF
+ Low-RAM (16 GB / 24 GB) & Cold NVMe SSD benchmark runner.

Runs on a cheap PCIe Gen 4 x16 16-24 GB pod (RTX A4500 / A4000 / 2000 Ada / 4000 Ada / A5000)
using real PyTorch VramBallast + Strata --vram-budget-gib & --ram-budget-gib.
"""
import json
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import engines as E
from run_tier_pod import detect_gpu_info, probe_max_ctx_strata, run_speed_case
from telemetry import evict_model_page_cache, probe_host_hardware


def strata_env():
    env = os.environ.copy()
    env["PATH"] = f"{pathlib.Path.home()}/.local/bin:{pathlib.Path.home()}/.strata/bin:/usr/local/cuda/bin:" + env.get("PATH", "")
    return env


def resolve_strata_model(candidates):
    """Test candidate --model names with `strata launch --plan` and return the first valid one."""
    env = strata_env()
    for name in candidates:
        cmd = [
            "strata", "launch", "--family", "nemochonk", "--model", name,
            "--context", "64k", "--vision", "off", "--mtp", "off",
            "--plan", "--yes", "--no-tui",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
        out = (r.stdout + "\n" + r.stderr).strip()
        if r.returncode == 0 and "unknown" not in out.lower() and "not found" not in out.lower():
            print(f"  [Strata Resolve] {candidates} -> '{name}' OK", flush=True)
            return name
        print(f"  [Strata Resolve] tried '{name}' rc={r.returncode}: {out[:160]}", flush=True)
    # Fallback: dump `strata launch --family nemochonk --plan` info and return first candidate
    return candidates[0]


def evict_all_strata_weights(work):
    for d in (
        work / "models/strata",
        pathlib.Path.home() / ".local/share/strata/Strata-data/models",
    ):
        if d.exists():
            evict_model_page_cache(d)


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
    sver = subprocess.run(["strata", "--version"], capture_output=True, text=True, env=strata_env()).stdout.strip()
    print(f"=== LOW-VRAM STRATA 0.2.42 + GSQ-RCO | GPU={gpu_name} ({actual_vram} GiB, sm_{sm}) | {sver} ===", flush=True)
    probe_host_hardware(out_path=res_dir / "host_profile.json", disk_dir=str(work))

    # Pre-download native Strata Compact + DMTP5 via fast HF Xet so symlinks are warm
    E.ensure_strata_packs(models_dir, packs=("Compact",), with_dmtp5=True)

    # Resolve exact Strata 0.2.42 model identifiers for GSQ-RCO GGUFs
    m_compact = resolve_strata_model(["Compact", "compact"])
    m_iq3s = resolve_strata_model(["IQ3_S", "iq3_s", "GSQ-RCO-IQ3_S", "gsq-rco-iq3_s"])
    m_iq2s = resolve_strata_model(["IQ2_S", "iq2_s", "GSQ-RCO-IQ2_S", "gsq-rco-iq2_s"])

    def safe_step(step_name, fn):
        t0 = time.time()
        try:
            fn()
            print(f"=== DONE: {step_name} in {(time.time()-t0)/60:.1f} min ===", flush=True)
        except Exception as e:
            msg = str(e)
            print(f"  [ERROR in {step_name}]: {msg[:600]}", flush=True)
            with open(errors_path, "a") as ef:
                ef.write(json.dumps({"step": step_name, "error": msg[:2500], "t": time.time()}) + "\n")
        finally:
            E.stop_all_servers(cur)

    try:
        # =====================================================================
        # SUB-TIER 8 GiB VRAM (Our primary missing home-lab cell!)
        # =====================================================================
        print(f"\n================ SUB-TIER 8 GiB (ballast_cap=8.0GiB on {gpu_name}) ================", flush=True)
        ballast.start(8.0)
        cap_note = f"ballast_cap=8.0GiB on {gpu_name} | {sver}"

        # 1. Native Strata Compact (MTP OFF -> max context squeeze)
        safe_step("8gb-strata0242-compact-d0-maxctx", lambda: (
            (ctx := probe_max_ctx_strata(work, log_dir, cur, m_compact, [262144, 131072, 65536, 32768], mtp="off", vram_gib=8.0, tag_prefix="8g-sc-d0"))
            and run_speed_case(work, res_dir, engine="strata", run_id=f"8gb-strata0242-compact-dmtp0-{ctx//1024}k",
                               tier="8gb", gpu=gpu_name, vram_gb=8.0, ram_cap_gb="full",
                               pack="strata-compact", mtp="off", kv="fp8", max_ctx=ctx, notes=cap_note,
                               ladder="2048,8192,32768,131072,240000"),
        ))

        # 2. GSQ-RCO IQ3_S (37.2 GiB, 99.9% quality) @ 64K (exact TeksEdge/Niko comparison) + maxctx up to 256K
        safe_step("8gb-strata0242-iq3s-dmtp5-64k", lambda: (
            E.start_strata(work, log_dir, cur, pack=m_iq3s, ctx=65536, mtp="on", vram_gib=8.0, tag="8g-iq3s-d5-64k"),
            run_speed_case(work, res_dir, engine="strata", run_id="8gb-strata0242-iq3s-dmtp5-64k",
                           tier="8gb", gpu=gpu_name, vram_gb=8.0, ram_cap_gb="full",
                           pack="gsq-rco-iq3s", mtp="dmtp5", kv="fp8", max_ctx=65536, notes=cap_note,
                           ladder="2048,8192,32768,60000"),
        ))
        safe_step("8gb-strata0242-iq3s-dmtp5-maxctx", lambda: (
            (ctx := probe_max_ctx_strata(work, log_dir, cur, m_iq3s, [262144, 131072], mtp="on", vram_gib=8.0, tag_prefix="8g-iq3s-max"))
            and run_speed_case(work, res_dir, engine="strata", run_id=f"8gb-strata0242-iq3s-dmtp5-{ctx//1024}k",
                               tier="8gb", gpu=gpu_name, vram_gb=8.0, ram_cap_gb="full",
                               pack="gsq-rco-iq3s", mtp="dmtp5", kv="fp8", max_ctx=ctx, notes=cap_note,
                               ladder="2048,8192,32768,120000,240000", skip_workloads=True, skip_prefix_cache=True),
        ))

        # 3. GSQ-RCO IQ2_S (31.7 GiB, 98.7% quality): full RAM + Niko's 24 GB RAM recommendation (--ram-budget-gib 20)
        safe_step("8gb-strata0242-iq2s-dmtp5-64k", lambda: (
            E.start_strata(work, log_dir, cur, pack=m_iq2s, ctx=65536, mtp="on", vram_gib=8.0, tag="8g-iq2s-d5-64k"),
            run_speed_case(work, res_dir, engine="strata", run_id="8gb-strata0242-iq2s-dmtp5-64k",
                           tier="8gb", gpu=gpu_name, vram_gb=8.0, ram_cap_gb="full",
                           pack="gsq-rco-iq2s", mtp="dmtp5", kv="fp8", max_ctx=65536, notes=cap_note,
                           ladder="2048,8192,32768,60000", skip_prefix_cache=True),
        ))
        safe_step("8gb-strata0242-iq2s-ram24g-64k", lambda: (
            evict_all_strata_weights(work),
            E.start_strata(work, log_dir, cur, pack=m_iq2s, ctx=65536, mtp="on", ram_gib=20, vram_gib=8.0, tag="8g-iq2s-ram24g"),
            run_speed_case(work, res_dir, engine="strata", run_id="8gb-strata0242-iq2s-ram24g-cap-64k",
                           tier="8gb", gpu=gpu_name, vram_gb=8.0, ram_cap_gb="24(cap20)",
                           pack="gsq-rco-iq2s", mtp="dmtp5", kv="fp8", max_ctx=65536, notes=cap_note,
                           ladder="2048,8192,32768", skip_prefix_cache=True, skip_needle=True),
        ))

        # 4. Tight 16 GB RAM + Cold NVMe SSD on 8 GiB VRAM
        safe_step("8gb-strata0242-compact-ram16g-nvme-64k", lambda: (
            evict_all_strata_weights(work),
            E.start_strata(work, log_dir, cur, pack=m_compact, ctx=65536, mtp="off", ram_gib=12, vram_gib=8.0, tag="8g-sc-nvme12g"),
            run_speed_case(work, res_dir, engine="strata", run_id="8gb-strata0242-compact-ram16g-nvme-64k",
                           tier="8gb", gpu=gpu_name, vram_gb=8.0, ram_cap_gb="16+nvme(cap12)",
                           pack="strata-compact", mtp="off", kv="fp8", max_ctx=65536, notes=cap_note,
                           ladder="2048,8192,32768", skip_prefix_cache=True, skip_needle=True),
        ))

        # 5. Offload parity sanity check (10 HumanEval tasks on 8 GiB)
        safe_step("8gb-parity-humaneval10", lambda: (
            E.start_strata(work, log_dir, cur, pack=m_iq3s, ctx=32768, mtp="on", vram_gib=8.0, tag="8g-parity"),
            subprocess.run([
                sys.executable, str(work / "scripts/quality_eval.py"),
                "--url", E.URL, "--engine", "strata",
                "--label", "parity-8gb-strata0242-iq3s",
                "--data-dir", str(work / "datasets"),
                "--out-dir", str(res_dir / "parity"),
                "--phases", "humaneval", "--he-temp", "0", "--limit", "10",
            ], check=True),
        ))

        ballast.stop()

        # =====================================================================
        # SUB-TIER 12 GiB VRAM (Strata 0.2.42 Compact + GSQ-RCO IQ3_S/IQ2_S + NVMe)
        # =====================================================================
        print(f"\n================ SUB-TIER 12 GiB (ballast_cap=12.0GiB on {gpu_name}) ================", flush=True)
        ballast.start(12.0)
        cap_note12 = f"ballast_cap=12.0GiB on {gpu_name} | {sver}"

        safe_step("12gb-strata0242-compact-dmtp5-maxctx", lambda: (
            (ctx := probe_max_ctx_strata(work, log_dir, cur, m_compact, [524288, 262144, 131072], mtp="on", vram_gib=12.0, tag_prefix="12g-sc-d5"))
            and run_speed_case(work, res_dir, engine="strata", run_id=f"12gb-strata0242-compact-dmtp5-{ctx//1024}k",
                               tier="12gb", gpu=gpu_name, vram_gb=12.0, ram_cap_gb="full",
                               pack="strata-compact", mtp="dmtp5", kv="fp8", max_ctx=ctx, notes=cap_note12,
                               ladder="2048,8192,32768,131072,240000"),
        ))
        safe_step("12gb-strata0242-iq3s-dmtp5-maxctx", lambda: (
            (ctx := probe_max_ctx_strata(work, log_dir, cur, m_iq3s, [262144, 131072, 65536], mtp="on", vram_gib=12.0, tag_prefix="12g-iq3s-d5"))
            and run_speed_case(work, res_dir, engine="strata", run_id=f"12gb-strata0242-iq3s-dmtp5-{ctx//1024}k",
                               tier="12gb", gpu=gpu_name, vram_gb=12.0, ram_cap_gb="full",
                               pack="gsq-rco-iq3s", mtp="dmtp5", kv="fp8", max_ctx=ctx, notes=cap_note12,
                               ladder="2048,8192,32768,131072,240000"),
        ))
        safe_step("12gb-strata0242-iq2s-dmtp5-64k", lambda: (
            E.start_strata(work, log_dir, cur, pack=m_iq2s, ctx=65536, mtp="on", vram_gib=12.0, tag="12g-iq2s-d5-64k"),
            run_speed_case(work, res_dir, engine="strata", run_id="12gb-strata0242-iq2s-dmtp5-64k",
                           tier="12gb", gpu=gpu_name, vram_gb=12.0, ram_cap_gb="full",
                           pack="gsq-rco-iq2s", mtp="dmtp5", kv="fp8", max_ctx=65536, notes=cap_note12,
                           ladder="2048,8192,32768,60000", skip_prefix_cache=True, skip_needle=True),
        ))
        safe_step("12gb-strata0242-iq3s-ram16g-nvme-64k", lambda: (
            evict_all_strata_weights(work),
            E.start_strata(work, log_dir, cur, pack=m_iq3s, ctx=65536, mtp="on", ram_gib=12, vram_gib=12.0, tag="12g-iq3s-nvme12g"),
            run_speed_case(work, res_dir, engine="strata", run_id="12gb-strata0242-iq3s-ram16g-nvme-64k",
                           tier="12gb", gpu=gpu_name, vram_gb=12.0, ram_cap_gb="16+nvme(cap12)",
                           pack="gsq-rco-iq3s", mtp="dmtp5", kv="fp8", max_ctx=65536, notes=cap_note12,
                           ladder="2048,8192,32768", skip_prefix_cache=True, skip_needle=True),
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
        print(f"\nLOWVRAM_STRATA0242_FINISHED archive={tar_p}", flush=True)


if __name__ == "__main__":
    main()
