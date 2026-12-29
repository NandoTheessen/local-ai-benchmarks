#!/usr/bin/env python3
"""
Pod #2: Track A Lower-Bit Accuracy Cliff + Strata 0.2.42 GSQ-RCO 32 GB Speed Check
on RTX 5090 / RTX PRO 4500 Blackwell (PCIe Gen 4+ gated).

Evaluates the exact quantization cliff below already-proven Strata Ultra (47.2 GiB,
98.17% HE / 98.89% AIME) using the identical official-sampling harness
(temp=1.0, top_p=1.0, min_p=0.005, max_tokens=32768 AIME avg@3, HumanEval 164,
64K/128K/256K Multi-Hop, Uncapped Breakout HTML/JS + node --check):
  1. strata-compact   (35.53 GiB, 2.92 bpw native .strata, DMTP5)
  2. gsq-rco-iq2_s    (31.71 GiB, 2.75 bpw GGUF on Strata 0.2.42, DMTP5) + quick 32GB speed pass
  3. gsq-rco-iq2_xxs  (26.21 GiB, 2.25 bpw GGUF on Strata 0.2.42, DMTP5) + quick 32GB speed pass
  + Bonus 3-min 32 GB speed check on gsq-rco-iq3_s (37.22 GiB, 64K & 256K) vs Basalt!
"""
import json
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import engines as E
from run_accuracy_pod import run_eval
from run_lowvram_strata0242 import resolve_strata_model, strata_env
from run_tier_pod import detect_gpu_info, run_speed_case
from telemetry import probe_host_hardware


def prune_strata_cache(keep_substrs=()):
    sroot = pathlib.Path.home() / ".local/share/strata/Strata-data/models"
    if not sroot.exists():
        return
    for p in sroot.rglob("*"):
        if p.is_file() and p.stat().st_size > 1_000_000_000:
            if any(k.lower() in p.name.lower() for k in keep_substrs):
                continue
            try:
                p.unlink()
                print(f"  [Prune] Removed {p.name}", flush=True)
            except Exception:
                pass


def main():
    work = pathlib.Path("/root/m5bench")
    res_dir = work / "results"
    q_dir = res_dir / "quality_cliff"
    log_dir = work / "logs"
    models_dir = work / "models"
    q_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    errors_path = res_dir / "errors.jsonl"
    cur = {"p": None, "pid": None}

    gpu_name, actual_vram, sm = detect_gpu_info()
    sver = subprocess.run(["strata", "--version"], capture_output=True, text=True, env=strata_env()).stdout.strip()
    print(f"=== TRACK A CLIFF + STRATA 0.2.42 32GB | GPU={gpu_name} ({actual_vram} GiB, sm_{sm}) | {sver} ===", flush=True)
    probe_host_hardware(out_path=res_dir / "host_profile.json", disk_dir=str(work))

    m_compact = resolve_strata_model(["Compact", "compact"])
    m_iq3s = resolve_strata_model(["GSQ-RCO-IQ3_S", "gsq-rco-iq3_s", "IQ3_S"])
    m_iq2s = resolve_strata_model(["GSQ-RCO-IQ2_S", "gsq-rco-iq2_s", "IQ2_S"])
    m_iq2xxs = resolve_strata_model(["GSQ-RCO-IQ2_XXS", "gsq-rco-iq2_xxs"])

    def safe_step(name, fn):
        t0 = time.time()
        try:
            fn()
            print(f"=== DONE: {name} in {(time.time()-t0)/60:.1f} min ===", flush=True)
        except Exception as e:
            msg = str(e)
            print(f"  [ERROR in {name}]: {msg[:600]}", flush=True)
            with open(errors_path, "a") as ef:
                ef.write(json.dumps({"step": name, "error": msg[:2500], "t": time.time()}) + "\n")
        finally:
            E.stop_all_servers(cur)

    try:
        # 1. Strata Compact (35.53 GiB, 2.92 bpw) — Full Track A Accuracy
        def _pack_compact():
            E.ensure_strata_packs(models_dir, packs=("Compact",), with_dmtp5=True)
            E.start_strata(work, log_dir, cur, pack=m_compact, ctx=270336, mtp="on", tag="acc-strata-compact")
            run_eval(work, q_dir, engine="strata", label="strata-compact", mh_depths="64000,128000,256000")
            (models_dir / "strata/NemoChonk-Nano-95B-A7B-Compact.strata").unlink(missing_ok=True)
        safe_step("trackA-strata-compact", _pack_compact)

        # 2. GSQ-RCO IQ2_S (31.71 GiB, 2.75 bpw) — 32GB speed pass + Full Track A Accuracy
        def _pack_iq2s():
            E.start_strata(work, log_dir, cur, pack=m_iq2s, ctx=270336, mtp="on", tag="acc-gsq-iq2s")
            run_speed_case(work, res_dir, engine="strata", run_id="32gb-strata0242-iq2s-dmtp5-264k",
                           tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                           pack="gsq-rco-iq2s", mtp="dmtp5", kv="fp8", max_ctx=270336, notes=sver,
                           ladder="2048,8192,32768,131072,240000", skip_prefix_cache=True, skip_needle=True)
            run_eval(work, q_dir, engine="strata", label="gsq-rco-iq2_s", mh_depths="64000,128000,256000")
            prune_strata_cache(keep_substrs=("dmtp",))
        safe_step("trackA-gsq-rco-iq2_s", _pack_iq2s)

        # 3. GSQ-RCO IQ2_XXS (26.21 GiB, 2.25 bpw) — 32GB speed pass + Full Track A Accuracy
        def _pack_iq2xxs():
            E.start_strata(work, log_dir, cur, pack=m_iq2xxs, ctx=270336, mtp="on", tag="acc-gsq-iq2xxs")
            run_speed_case(work, res_dir, engine="strata", run_id="32gb-strata0242-iq2xxs-dmtp5-264k",
                           tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                           pack="gsq-rco-iq2xxs", mtp="dmtp5", kv="fp8", max_ctx=270336, notes=sver,
                           ladder="2048,8192,32768,131072,240000", skip_prefix_cache=True, skip_needle=True)
            run_eval(work, q_dir, engine="strata", label="gsq-rco-iq2_xxs", mh_depths="64000,128000,256000")
            prune_strata_cache(keep_substrs=("dmtp",))
        safe_step("trackA-gsq-rco-iq2_xxs", _pack_iq2xxs)

        # 4. Bonus 3-minute 32 GB speed check on GSQ-RCO IQ3_S (37.22 GiB, 64K + 256K) vs Basalt 495 tok/s!
        def _speed_iq3s():
            E.start_strata(work, log_dir, cur, pack=m_iq3s, ctx=262144, mtp="on", tag="speed-gsq-iq3s")
            run_speed_case(work, res_dir, engine="strata", run_id="32gb-strata0242-iq3s-dmtp5-256k",
                           tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                           pack="gsq-rco-iq3s", mtp="dmtp5", kv="fp8", max_ctx=262144, notes=sver,
                           ladder="2048,8192,32768,131072,240000", skip_prefix_cache=True)
            prune_strata_cache(keep_substrs=("dmtp",))
        safe_step("speed-32gb-gsq-rco-iq3_s", _speed_iq3s)
    finally:
        E.stop_all_servers(cur)
        tar_p = work / "artifacts.tar.gz"
        subprocess.run(
            ["tar", "-czf", str(tar_p), "-C", str(work), "results", "logs", "scripts"],
            check=False,
        )
        print(f"\nTRACK_A_CLIFF_FINISHED archive={tar_p}", flush=True)


if __name__ == "__main__":
    main()
