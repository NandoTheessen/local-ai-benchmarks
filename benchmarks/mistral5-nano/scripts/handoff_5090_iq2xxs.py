#!/usr/bin/env python3
"""
Zombie-proof handoff on RTX 5090 pod:
1. SIGSTOP old run_track_a_cliff_5090.py so it won't launch generic 'IQ2_XXS'.
2. Wait cleanly until gsq-rco-iq2_s quality_eval exits (checking /proc/<pid>/stat != 'Z'!).
3. Run TRUE GSQ-RCO-IQ2_XXS (speed + full Track A) + GSQ-RCO-IQ3_S (32GB speed).
4. Package complete /root/m5bench/artifacts.tar.gz.
"""
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

sys.path.insert(0, "/root/m5bench/scripts")
import engines as E
from run_accuracy_pod import run_eval
from run_lowvram_strata0242 import strata_env
from run_tier_pod import detect_gpu_info, run_speed_case
from run_track_a_cliff_5090 import prune_strata_cache


def proc_alive_non_zombie(pid):
    p = pathlib.Path(f"/proc/{pid}/stat")
    if not p.exists():
        return False
    try:
        txt = p.read_text()
        state = txt.rsplit(")", 1)[1].strip().split()[0]
        return state != "Z"
    except Exception:
        return False


def find_pid(substr):
    out = subprocess.check_output(["ps", "-eo", "pid,stat,args"], text=True)
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 2)
        if len(parts) == 3 and substr in parts[2] and "handoff_5090_iq2xxs" not in parts[2]:
            return int(parts[0]), parts[1]
    return None, None


def main():
    work = pathlib.Path("/root/m5bench")
    res_dir = work / "results"
    q_dir = res_dir / "quality_cliff"
    log_dir = work / "logs"
    errors_path = res_dir / "errors_handoff.jsonl"
    cur = {"p": None, "pid": None}

    parent_pid, parent_st = find_pid("run_track_a_cliff_5090.py")
    qe_pid, qe_st = find_pid("quality_eval.py --url http://127.0.0.1:8080 --engine strata --label gsq-rco-iq2_s")
    print(f"[5090 Handoff] parent={parent_pid}({parent_st}) qe={qe_pid}({qe_st})", flush=True)
    if parent_pid:
        os.kill(parent_pid, signal.SIGSTOP)
        print(f"[5090 Handoff] SIGSTOPped parent pid={parent_pid}", flush=True)

    if qe_pid:
        while proc_alive_non_zombie(qe_pid):
            time.sleep(15)
        print(f"[5090 Handoff] gsq-rco-iq2_s quality_eval pid={qe_pid} finished cleanly!", flush=True)

    E.stop_all_servers(cur)
    prune_strata_cache(keep_substrs=("dmtp",))

    gpu_name, actual_vram, sm = detect_gpu_info()
    sver = subprocess.run(["strata", "--version"], capture_output=True, text=True, env=strata_env()).stdout.strip()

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
        # Step 3: TRUE GSQ-RCO-IQ2_XXS (26.21 GiB, 2.25 bpw) — speed + full Track A
        def _pack_iq2xxs():
            E.start_strata(work, log_dir, cur, pack="GSQ-RCO-IQ2_XXS", ctx=270336, mtp="on", tag="acc-gsq-iq2xxs")
            run_speed_case(work, res_dir, engine="strata", run_id="32gb-strata0242-iq2xxs-dmtp5-264k",
                           tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                           pack="gsq-rco-iq2xxs", mtp="dmtp5", kv="fp8", max_ctx=270336, notes=sver,
                           ladder="2048,8192,32768,131072,240000", skip_prefix_cache=True, skip_needle=True)
            run_eval(work, q_dir, engine="strata", label="gsq-rco-iq2_xxs", mh_depths="64000,128000,256000")
            prune_strata_cache(keep_substrs=("dmtp",))
        safe_step("trackA-gsq-rco-iq2_xxs", _pack_iq2xxs)

        # Step 4: Bonus 32 GB speed check on GSQ-RCO-IQ3_S (37.22 GiB, 256K)
        def _speed_iq3s():
            E.start_strata(work, log_dir, cur, pack="GSQ-RCO-IQ3_S", ctx=262144, mtp="on", tag="speed-gsq-iq3s")
            run_speed_case(work, res_dir, engine="strata", run_id="32gb-strata0242-iq3s-dmtp5-256k",
                           tier="32gb", gpu=gpu_name, vram_gb=actual_vram, ram_cap_gb="full",
                           pack="gsq-rco-iq3s", mtp="dmtp5", kv="fp8", max_ctx=262144, notes=sver,
                           ladder="2048,8192,32768,131072,240000", skip_prefix_cache=True)
            prune_strata_cache(keep_substrs=("dmtp",))
        safe_step("speed-32gb-gsq-rco-iq3_s", _speed_iq3s)
    finally:
        E.stop_all_servers(cur)
        tar_p = work / "artifacts_cliff_complete.tar.gz"
        subprocess.run(
            ["tar", "-czf", str(tar_p), "-C", str(work), "results", "logs", "scripts"],
            check=False,
        )
        print(f"\nHANDOFF_5090_COMPLETE archive={tar_p}", flush=True)


if __name__ == "__main__":
    main()
