#!/usr/bin/env python3
"""
Fast RTX 5090 follow-up on already-warmed pod acchwer9cp6ax4:
  1. Complete the one missing 32GB speed test: llama.cpp Unsloth UD-Q4_K_XL + MTP3
     (with fixed --spec-draft-n-max 3; weights already on disk!)
  2. Run Track A Quality Eval on RTX 5090 at 350-495 tok/s (~25 min/pack, 3x cheaper than L40S!):
     - basalt-mxfp4 (lossless upstream MXFP4 experts + MXFP8 dense, spec=8, 270K ctx)
     - strata-compact (35.53 GiB, 2.92 bpw experts, DMTP5, 270K ctx)
"""
import json
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import engines as E
from run_accuracy_pod import run_eval
from run_tier_pod import detect_gpu_info, run_speed_case


def main():
    work = pathlib.Path("/root/m5bench")
    res_dir = work / "results"
    q_dir = res_dir / "quality_5090"
    q_dir.mkdir(parents=True, exist_ok=True)
    log_dir = work / "logs"
    models_dir = work / "models"
    errors_path = res_dir / "errors_5090_part2.jsonl"
    cur = {"p": None, "pid": None}

    gpu_name, actual_vram, sm = detect_gpu_info()
    print(f"=== 5090 PART 2 (llama speed + Track A basalt-mxfp4 & strata-compact) | {gpu_name} ===", flush=True)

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
        # 1. Missing 32GB speed test: llama.cpp Unsloth UD-Q4_K_XL + MTP3
        gguf_q4 = models_dir / "unsloth/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
        mtp_q8 = models_dir / "unsloth/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
        if gguf_q4.exists():
            safe_step("32gb-llama-ud-q4kxl-mtp3-256k", lambda: (
                E.start_llama(work, log_dir, cur, gguf_q4, ctx=262144, kv="q8_0", mtp_path=mtp_q8 if mtp_q8.exists() else None, tag="llama-q4xl-mtp3-fixed"),
                run_speed_case(work, res_dir, engine="llama", run_id="32gb-llama-ud-q4kxl-mtp3-256k",
                               tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                               pack="unsloth-ud-q4kxl", mtp="mtp3", kv="q8_0", max_ctx=262144,
                               ladder="2048,8192,32768,131072,240000"),
            ))

        # 2. Track A Accuracy: basalt-mxfp4 (lossless MXFP4, spec=8, 270K ctx)
        basalt_p = models_dir / "basalt/Mistral-5-Nano-Preview-MXFP4.basalt"
        if basalt_p.exists():
            safe_step("trackA-basalt-mxfp4", lambda: (
                E.start_basalt(work, log_dir, cur, basalt_p, ctx=270336, spec=8, kv="fp8", tag="acc-basalt-mxfp4"),
                run_eval(work, q_dir, engine="basalt", label="basalt-mxfp4", mh_depths="64000,128000,256000"),
            ))

        # 3. Track A Accuracy: strata-compact (35.53 GiB, 2.92 bpw, DMTP5, 270K ctx)
        safe_step("trackA-strata-compact", lambda: (
            E.start_strata(work, log_dir, cur, pack="Compact", ctx=270336, mtp="on", tag="acc-strata-compact"),
            run_eval(work, q_dir, engine="strata", label="strata-compact", mh_depths="64000,128000,256000"),
        ))
    finally:
        E.stop_all_servers(cur)
        tar_p = work / "artifacts_5090_part2.tar.gz"
        subprocess.run(
            ["tar", "-czf", str(tar_p), "-C", str(work), "results", "logs", "scripts"],
            check=False,
        )
        print(f"\nFINISH_5090_PART2_DONE archive={tar_p}", flush=True)


if __name__ == "__main__":
    main()
