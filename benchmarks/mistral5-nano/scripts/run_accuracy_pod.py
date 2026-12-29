#!/usr/bin/env python3
"""
Track A Remote Pod Driver: 6-Pack Lossless-to-24GB Accuracy Shootout on 32 GB Blackwell.

Packs evaluated on the EXACT fixed harness (official Mistral 5 Nano sampling
temp=1.0, top_p=1.0, min_p=0.005; AIME 2024 avg@3 @ max_tokens=32768; HumanEval 164;
64K/128K/256K Multi-Hop; Uncapped Breakout HTML/JS; strict content-only grading):
  1. basalt-mxfp4       (55.15 GiB, lossless upstream MXFP4 experts + MXFP8 dense, sm_120)
  2. strata-ultra       (47.22 GiB, 4.02 bpw experts)
  3. unsloth-ud-q4kxl   (49.71 GiB, native MXFP4 experts + dynamic K-quant dense on llama.cpp)
  4. strata-compact     (35.53 GiB, 2.92 bpw experts)
  5. lamq-32gb          (32.46 GB resident, Row-Trellis)
  6. lamq-24gb          (24.03 GB resident, 1.75-2.5 bpw Row-Trellis)

To stay well inside pod disk space (240 GB), downloads each pack just before testing
and optionally removes finished large weights once verified.
"""
import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import engines as E
from telemetry import probe_host_hardware


def run_eval(work, out_dir, *, engine, label, phases="humaneval,aime,multihop,breakout", mh_depths="64000,128000,256000"):
    cmd = [
        sys.executable, str(work / "scripts/quality_eval.py"),
        "--url", E.URL,
        "--engine", engine,
        "--label", label,
        "--data-dir", str(work / "datasets"),
        "--out-dir", str(out_dir),
        "--phases", phases,
        "--he-effort", "low",
        "--he-temp", "1.0",
        "--he-max-tokens", "8192",
        "--aime-effort", "high",
        "--aime-max-tokens", "32768",
        "--aime-seeds", "42,43,44",
        "--multihop-depths", mh_depths,
        "--multihop-trials", "3",
    ]
    print(f"\n>>> QUALITY EVAL: {label} ({engine}) depths={mh_depths}", flush=True)
    rc = subprocess.run(cmd)
    if rc.returncode != 0:
        raise RuntimeError(f"quality_eval exited {rc.returncode} for {label}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", default="/root/m5bench")
    p.add_argument(
        "--packs",
        default="basalt-mxfp4,strata-ultra,unsloth-ud-q4kxl,strata-compact,lamq-32gb,lamq-24gb",
    )
    p.add_argument("--prune-weights", action="store_true", help="Remove each pack after its eval finishes to keep disk <150GB")
    args = p.parse_args()

    work = pathlib.Path(args.work)
    res_dir = work / "results"
    log_dir = work / "logs"
    models_dir = work / "models"
    q_dir = res_dir / "quality"
    q_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    probe_host_hardware(out_path=res_dir / "host_profile.json", disk_dir=str(work))
    errors_path = res_dir / "errors.jsonl"
    cur = {"p": None, "pid": None}
    packs = [x.strip() for x in args.packs.split(",") if x.strip()]

    def safe_pack(name, fn):
        t0 = time.time()
        try:
            fn()
            print(f"=== PACK DONE: {name} in {(time.time()-t0)/60:.1f} min ===", flush=True)
        except Exception as e:
            msg = str(e)
            print(f"  [ERROR pack={name}]: {msg[:600]}", flush=True)
            with open(errors_path, "a") as ef:
                ef.write(json.dumps({"pack": name, "error": msg[:2000], "t": time.time()}) + "\n")
        finally:
            E.stop_all_servers(cur)

    try:
        sm_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
        sm = int(sm_out.replace(".", "").strip())
    except Exception:
        sm = 0

    try:
        for pk in packs:
            if pk == "basalt-mxfp4" and sm < 120:
                print(f"[INFO] GPU sm_{sm} < 120 (non-Blackwell): swapping lossless reference basalt-mxfp4 -> ninfer-mxfp4", flush=True)
                pk = "ninfer-mxfp4"
            if pk == "basalt-mxfp4":
                def _run():
                    bp = E.ensure_basalt_pack(models_dir)
                    E.start_basalt(work, log_dir, cur, bp, ctx=270000, spec=8, kv="fp8", tag="acc-basalt")
                    run_eval(work, q_dir, engine="basalt", label="basalt-mxfp4", mh_depths="64000,128000,256000")
                    if args.prune_weights:
                        shutil.rmtree(models_dir / "basalt", ignore_errors=True)
                safe_pack(pk, _run)

            elif pk == "ninfer-mxfp4":
                def _run():
                    np = E.ensure_ninfer_pack(models_dir)
                    E.start_ninfer(work, log_dir, cur, np, ctx=270000, residency="host", mtp="on", tag="acc-ninfer")
                    run_eval(work, q_dir, engine="ninfer", label="ninfer-mxfp4", mh_depths="64000,128000,256000")
                    if args.prune_weights:
                        shutil.rmtree(models_dir / "ninfer", ignore_errors=True)
                safe_pack(pk, _run)

            elif pk == "strata-ultra":
                def _run():
                    E.ensure_strata_packs(models_dir, packs=("Ultra",), with_dmtp5=True)
                    E.start_strata(work, log_dir, cur, pack="Ultra", ctx=270336, mtp="on", tag="acc-strata-ultra")
                    run_eval(work, q_dir, engine="strata", label="strata-ultra", mh_depths="64000,128000,256000")
                    if args.prune_weights:
                        (models_dir / "strata/NemoChonk-Nano-95B-A7B-Ultra.strata").unlink(missing_ok=True)
                safe_pack(pk, _run)

            elif pk == "strata-compact":
                def _run():
                    E.ensure_strata_packs(models_dir, packs=("Compact",), with_dmtp5=True)
                    E.start_strata(work, log_dir, cur, pack="Compact", ctx=270336, mtp="on", tag="acc-strata-compact")
                    run_eval(work, q_dir, engine="strata", label="strata-compact", mh_depths="64000,128000,256000")
                    if args.prune_weights:
                        (models_dir / "strata/NemoChonk-Nano-95B-A7B-Compact.strata").unlink(missing_ok=True)
                safe_pack(pk, _run)

            elif pk == "unsloth-ud-q4kxl":
                def _run():
                    mp, mtp = E.ensure_unsloth_gguf(models_dir, "UD-Q4_K_XL", with_mtp=True)
                    E.start_llama(work, log_dir, cur, mp, ctx=270336, kv="q8_0", mtp_path=mtp, tag="acc-llama-q4xl")
                    run_eval(work, q_dir, engine="llama", label="unsloth-ud-q4kxl", mh_depths="64000,128000,256000")
                    if args.prune_weights:
                        shutil.rmtree(models_dir / "unsloth", ignore_errors=True)
                safe_pack(pk, _run)

            elif pk == "lamq-32gb":
                def _run():
                    E.start_lamq(log_dir, cur, "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB", preset="all", drafter=False, ctx=135000, tag="acc-lamq32")
                    run_eval(work, q_dir, engine="lamq", label="lamq-32gb", mh_depths="64000,128000")
                    if args.prune_weights:
                        shutil.rmtree(pathlib.Path.home() / ".cache/huggingface/hub/models--shinmegamiboson--Mistral-5-Nano-LookAtMyQuant-32GB", ignore_errors=True)
                safe_pack(pk, _run)

            elif pk == "lamq-24gb":
                def _run():
                    E.start_lamq(log_dir, cur, "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB", preset="all", drafter=False, ctx=135000, tag="acc-lamq24")
                    run_eval(work, q_dir, engine="lamq", label="lamq-24gb", mh_depths="64000,128000")
                    if args.prune_weights:
                        shutil.rmtree(pathlib.Path.home() / ".cache/huggingface/hub/models--shinmegamiboson--Mistral-5-Nano-LookAtMyQuant-24GB", ignore_errors=True)
                safe_pack(pk, _run)

            else:
                print(f"[WARN] Unknown pack {pk}, skipping", flush=True)
    finally:
        E.stop_all_servers(cur)
        tar_p = work / "artifacts.tar.gz"
        subprocess.run(
            ["tar", "-czf", str(tar_p), "-C", str(work), "results", "logs", "scripts"],
            check=False,
        )
        print(f"\nACCURACY_POD_FINISHED archive={tar_p}", flush=True)


if __name__ == "__main__":
    main()
