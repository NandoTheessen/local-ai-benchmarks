#!/usr/bin/env python3
"""
Stages 1 & 2: llama-bench depth sweep (0..256K) + one-variable-at-a-time flag sweep.
Runs all-in-VRAM by default on RTX PRO 6000 (96 GB), PLUS adds a direct A/B (`s2-ple-cpu`)
comparing `-ot per_layer_token_embd=CPU` vs all-in-VRAM!
"""
import json
import os
import pathlib
import subprocess
import sys
import time

from telemetry import HealthMonitor

WORK = pathlib.Path(os.environ.get("BENCH_WORK", "/root/bench"))
B = WORK / "sweep"
B.mkdir(parents=True, exist_ok=True)
BIN = str(WORK / "llama.cpp/build/bin/llama-bench")
M = str(WORK / "models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")

BASE = [BIN, "-m", M, "-ngl", "99", "-t", "16", "-p", "2048,8192", "-n", "256", "-r", "3", "--progress", "-o", "jsonl"]
cur = {"p": None, "name": ""}
mon = HealthMonitor(B / "health.jsonl", cur, interval=2.0)


def run(name, depths, *extra):
    cur["name"] = name
    t0 = time.time()
    out_path = B / f"{name}.jsonl"
    err_path = B / f"{name}.err"
    with open(out_path, "w") as o, open(err_path, "w") as e:
        cur["p"] = subprocess.Popen(BASE + ["-d", depths, *extra], stdout=o, stderr=e)
        rc = cur["p"].wait()
    cur["p"] = None
    print(f"{name}: exit {rc}, {(time.time()-t0)/60:.2f} min", flush=True)
    if rc != 0:
        print(err_path.read_text()[-1500:], flush=True)
        sys.exit(rc)
    for l in open(out_path):
        d = json.loads(l)
        kind = "read " if d["n_prompt"] else "write"
        cnt = d["n_prompt"] or d["n_gen"]
        print(f"   {kind} {cnt:>5} at {d['n_depth']:>6}: {d['avg_ts']:.1f} +- {d['stddev_ts']:.1f}", flush=True)


def main():
    (B / "health.jsonl").unlink(missing_ok=True)
    mon.start()
    try:
        # Stage 1: Baseline all-in-VRAM across 0 -> 256K
        run("s1-baseline", "0,32768,65536,131072,262144")

        # Stage 2: One setting at a time at 0 & 32K (same set as Mac mini + ub2048 + PLE-on-CPU A/B)
        sweeps = [
            ("s2-fa-off", ["-fa", "off"]),
            ("s2-ub1024", ["-ub", "1024"]),
            ("s2-b4096", ["-b", "4096"]),
            ("s2-b4096-ub1024", ["-b", "4096", "-ub", "1024"]),
            ("s2-b4096-ub2048", ["-b", "4096", "-ub", "2048"]),
            ("s2-kv-q8", ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]),
            ("s2-ple-cpu", ["-lm", "mmap", "-lzm", "on", "-ot", "per_layer_token_embd=CPU"]),
        ]
        for name, extra in sweeps:
            run(name, "0,32768", *extra)
        print("STAGES 1-2 DONE", flush=True)
    finally:
        mon.stop()


if __name__ == "__main__":
    main()
