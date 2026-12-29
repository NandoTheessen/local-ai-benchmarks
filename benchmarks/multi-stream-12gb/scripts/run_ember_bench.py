#!/usr/bin/env python3
"""
Standalone Linux CUDA benchmark for Kryzern/Ember v2.2.0 (Muse-Glimmer-1.5-30B EXL3 + DFlash-2 Tree).

Builds src/glimmer/glimmer_worker.cu natively on Linux with nvcc, runs exact same
multi-stream (C=1, C=2, C=4) + multi-turn prefix-cache residency + long-context needle tests
as our NInfer / Basalt / Strata suite so Ember v2.2.0 is compared strictly apples-to-apples!
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import engines as E
from client import EngineClient
from multi_stream_bench import load_corpus, verify_concurrent_fit
from telemetry import HealthMonitor, probe_host_hardware


def sh_run(cmd, check=True, cwd=None, env=None):
    print(f"  $ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, cwd=cwd, env=env)


def build_ember_linux(work):
    repo_dir = work / "ember-engine"
    if not repo_dir.exists():
        sh_run(f"git clone --depth 1 https://github.com/Kryzern/ember-engine.git {repo_dir}")
    sm = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
    ).strip().splitlines()[0].replace(".", "")
    arch = f"sm_{sm}a" if int(sm) >= 120 else f"sm_{sm}"
    comp = f"compute_{sm}a" if int(sm) >= 120 else f"compute_{sm}"
    nvcc = shutil.which("nvcc") or "/usr/local/cuda-13.0/bin/nvcc"
    out_bin = repo_dir / "src/glimmer/glimmer_worker"
    src_cu = repo_dir / "src/glimmer/glimmer_worker.cu"
    if not out_bin.exists():
        t0 = time.time()
        sh_run(
            f"{nvcc} -std=c++20 -O3 --use_fast_math "
            f"-gencode arch={comp},code={arch} "
            f"{src_cu} -o {out_bin}"
        )
        print(f"  [Ember] Built Linux binary {out_bin} in {time.time()-t0:.1f}s", flush=True)
    return repo_dir, out_bin


def hf_snapshot(repo_id, local_dir, ignore_patterns=None):
    from huggingface_hub import snapshot_download

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    t0 = time.time()
    p = snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        ignore_patterns=ignore_patterns or ["*.png", "*.jpg", "*.gif"],
    )
    print(f"  [HF] Snapshot {repo_id} -> {p} in {time.time()-t0:.1f}s", flush=True)
    return pathlib.Path(p)


def start_ember(repo_dir, worker_bin, model_dir, draft_safetensors, ctx, log_path, cur, port=8080):
    E.stop_all_servers(cur)
    env = os.environ.copy()
    if draft_safetensors:
        env["EMBER_DFLASH2"] = str(draft_safetensors)
    else:
        env.pop("EMBER_DFLASH2", None)
    cmd = [
        sys.executable, str(repo_dir / "ember_glimmer_serve.py"),
        "--model", str(model_dir),
        "--worker", str(worker_bin),
        "--max-context", str(ctx),
        "--port", str(port),
        "--bind", "127.0.0.1",
        "--model-id", "ember-glimmer-1.5-30b",
    ]
    print(f"  [Ember] Starting: {' '.join(cmd)} (EMBER_DFLASH2={draft_safetensors})", flush=True)
    lf = open(log_path, "w")
    t0 = time.time()
    cur["p"] = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    client = EngineClient(f"http://127.0.0.1:{port}", engine="ninfer", family="glimmer15")
    client.wait_ready(timeout=240, proc=cur["p"], log_path=log_path)
    cur["pid"] = cur["p"].pid
    dt = round(time.time() - t0, 1)
    print(f"  [Ember] Ready (pid={cur['pid']}) in {dt}s", flush=True)
    return dt, client


def run_suite_for_pack(work, res_dir, log_dir, repo_dir, worker_bin, model_dir, draft_path, pack_name, gpu_label, eff_vram, vtag, ctx_list, cur):
    data_dir = work / "datasets"
    tok, corpus = load_corpus(data_dir, "glimmer15")
    for ctx in ctx_list:
        tag = f"mg-ember-{pack_name}-{vtag}-{ctx//1024}k"
        try:
            start_ember(repo_dir, worker_bin, model_dir, draft_path, ctx, log_dir / f"server-{tag}.log", cur)
        except Exception as e:
            print(f"  [Ember {tag}] Boot failed: {str(e)[:260]}", flush=True)
            E.stop_all_servers(cur)
            continue

        # Run C=1, C=2, and C=4 through our exact multi_stream_bench.py (using --engine ninfer OpenAI client)!
        # For C=1 we test full long-context needle recall; for C=2 and C=4 we test burst + multi-turn switching!
        for c in (1, 2, 4):
            run_id = f"mg-ember-{pack_name}-{vtag}-c{c}-{ctx//1024}k"
            cmd = [
                sys.executable, str(work / "scripts/multi_stream_bench.py"),
                "--url", "http://127.0.0.1:8080",
                "--engine", "ninfer",
                "--family", "glimmer15",
                "--out-dir", str(res_dir),
                "--data-dir", str(data_dir),
                "--run-id", run_id,
                "--gpu", gpu_label,
                "--vram-gb", str(eff_vram),
                "--pack", f"ember-{pack_name}",
                "--kv", "fp16-swa+q4-global",
                "--concurrency", str(c),
                "--per-stream-ctx", str(ctx),
                "--notes", f"ember_v2.2.0_linux_src,vmode={vtag},dflash2={'on' if draft_path else 'off'},req_lock=serialized",
            ]
            if c > 1:
                # Skip 4x100K serialized maxctx on C>1 (already tested at C=1); keep 4K burst + 32K multi-turn switching!
                cmd.append("--skip-maxctx")
            print(f"\n>>> EMBER CASE: {run_id}", flush=True)
            rc = subprocess.run(cmd)
            if rc.returncode != 0:
                print(f"  [WARN] {run_id} rc={rc.returncode}", flush=True)
        E.stop_all_servers(cur)
        # Only need highest fitting context per pack
        break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", default="/root/msbench")
    args = p.parse_args()
    work = pathlib.Path(args.work)
    res_dir, log_dir, models_dir = work / "results", work / "logs", work / "models"
    res_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    probe_host_hardware(out_path=res_dir / "host_profile.json", disk_dir=str(work))
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], text=True
    ).strip().splitlines()[0]
    gname, vmib = [x.strip() for x in gpu_name.split(",")]
    vgib = round(float(vmib) / 1024.0, 1)

    repo_dir, worker_bin = build_ember_linux(work)

    # Download DFlash-2 2.8bpw assistant (~1 GB)
    df_dir = hf_snapshot("Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-2.8bpw", models_dir / "ember_dflash2")
    df_file = df_dir / "model.safetensors"

    cur = {"p": None, "pid": None}
    vram_ballast = E.VramBallast()
    try:
        # 1. Main Ember-Glimmer-1.5-30B (4.06 bpw, 12.85 GiB) on native 16 GB VRAM
        m406 = hf_snapshot(
            "Kryzern/Ember-Glimmer-1.5-30B",
            models_dir / "ember_406",
            ignore_patterns=["model-vision-exl3.safetensors", "*.png", "*.jpg"],
        )
        run_suite_for_pack(
            work, res_dir, log_dir, repo_dir, worker_bin, m406, df_file,
            "exl3-4.06bpw", gname, vgib, f"{int(round(vgib))}g", [262144, 131072, 65536], cur,
        )
        E.purge_dir(m406)

        # 2. Turbo 3.35 bpw (10.79 GiB) on native 16 GB AND 12 GiB VRAM cap (testing if Ember fits 12 GB!)
        try:
            m335 = hf_snapshot(
                "spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw",
                models_dir / "ember_335",
                ignore_patterns=["*.png", "*.jpg"],
            )
            # Copy tokenizer.json if needed from datasets
            if not (m335 / "tokenizer.json").exists():
                shutil.copy2(work / "datasets/tokenizer_glimmer15.json", m335 / "tokenizer.json")
            run_suite_for_pack(
                work, res_dir, log_dir, repo_dir, worker_bin, m335, df_file,
                "exl3-3.35bpw", gname, vgib, f"{int(round(vgib))}g", [131072, 65536], cur,
            )
            # Also test 12 GiB cap!
            vram_ballast.start(12.0)
            run_suite_for_pack(
                work, res_dir, log_dir, repo_dir, worker_bin, m335, df_file,
                "exl3-3.35bpw", f"{gname} (12G cap)", 12.0, "12gcap", [131072, 65536, 32768], cur,
            )
            vram_ballast.stop()
            E.purge_dir(m335)
        except Exception as e:
            print(f"  [Ember 3.35bpw skipped/failed]: {e}", flush=True)

        print("\n=== EMBER v2.2.0 BENCHMARK COMPLETE ===", flush=True)
    finally:
        E.stop_all_servers(cur)
        vram_ballast.stop()


if __name__ == "__main__":
    main()
