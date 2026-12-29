#!/usr/bin/env python3
"""
Fast, diagnostic 16 GB VRAM Offload Benchmark for Qwen4-35B-A3B:
  1. Logs exact CPU, cgroup quota, cpuset, RAM, GPU, PCIe link, and STREAM Triad GB/s
  2. Auto-probes minimum -ncmoe @ 32K (q8_0 KV, FA on) for UD-IQ4_XS and UD-IQ3_XXS
  3. Sweeps -t (2, 4, 6, 8, 12, 16, ...) on UD-IQ4_XS to isolate thread-thrashing vs real RAM limit
  4. Runs llama-bench (0 & 32K) at optimal -t for both UD-IQ4_XS and UD-IQ3_XXS
  5. Runs real llama-server prompts (Q&A, Breakout draft=0 & MTP 3, 8K summarize) on both quants
"""
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

from telemetry import HealthMonitor

TIER = sys.argv[1]
WORK = pathlib.Path(os.environ.get("BENCH_WORK", "/root/bench"))
BIN = WORK / "llama.cpp/build/bin"
SRC = WORK / "llama.cpp"
RES = WORK / "results"
RES.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:8080"

M_IQ4 = str(WORK / "models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
M_IQ3 = str(WORK / "models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf")

cur = {"p": None, "name": ""}
mon = HealthMonitor(RES / "health.jsonl", cur, interval=2.0)


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def stop():
    p = cur["p"]
    if p is not None and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    cur["p"] = None


def parse_cpu_quota():
    try:
        parts = pathlib.Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            return round(int(parts[0]) / int(parts[1]), 2)
    except Exception:
        pass
    return None


def probe_min_ncmoe(label, model, threads, candidates, ctx_depth=32768, extra=()):
    for n in candidates:
        cur["name"] = f"probe-{label}-ncmoe-{n}"
        cmd = [
            str(BIN / "llama-bench"),
            "-m", model, "-ngl", "99", "-t", str(threads),
            "-ncmoe", str(n),
            "-p", "512", "-n", "16", "-d", str(ctx_depth), "-r", "1",
            "-o", "jsonl", *extra,
        ]
        rc = subprocess.run(cmd, capture_output=True, text=True)
        if rc.returncode == 0 and rc.stdout.strip():
            rows = [json.loads(l) for l in rc.stdout.splitlines() if l.strip().startswith("{")]
            pp = next((r["avg_ts"] for r in rows if r.get("n_prompt")), 0)
            tg = next((r["avg_ts"] for r in rows if r.get("n_gen")), 0)
            print(f"  Probe {label} -ncmoe {n} @ depth={ctx_depth}: FIT! (pp512={pp:.1f}, tg16={tg:.1f})", flush=True)
            return n, {"pp512": round(pp, 2), "tg16": round(tg, 2)}
        print(f"  Probe {label} -ncmoe {n} @ depth={ctx_depth}: OOM/fail", flush=True)
    raise RuntimeError(f"No -ncmoe candidate fit for {label}: {candidates}")


def run_bench(name, model, threads, p_arg, n_arg, depths, extra=(), repeats=2):
    cur["name"] = f"lb-{name}"
    out = RES / f"lb-{name}.jsonl"
    err = RES / f"lb-{name}.err"
    cmd = [
        str(BIN / "llama-bench"),
        "-m", model, "-ngl", "99", "-t", str(threads),
        "-p", str(p_arg), "-n", str(n_arg),
        "-d", str(depths), "-r", str(repeats),
        "--progress", "-o", "jsonl", *extra,
    ]
    t0 = time.time()
    with open(out, "w") as o, open(err, "w") as e:
        cur["p"] = subprocess.Popen(cmd, stdout=o, stderr=e)
        rc = cur["p"].wait()
    cur["p"] = None
    dt = time.time() - t0
    if rc != 0:
        print(f"  [SKIP/OOM] lb-{name} exited {rc} in {dt:.1f}s: {err.read_text()[-220:].strip()}", flush=True)
        return None
    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip().startswith("{")]
    print(f"  lb-{name} (-t {threads}): OK in {dt:.1f}s", flush=True)
    for d in rows:
        k = "read " if d["n_prompt"] else "write"
        c = d["n_prompt"] or d["n_gen"]
        print(f"    {k} {c:>5} @ {d['n_depth']:>6}: {d['avg_ts']:.1f} +- {d['stddev_ts']:.1f}", flush=True)
    return rows


def wait_server(timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cur["p"] is not None and cur["p"].poll() is not None:
            raise RuntimeError(f"llama-server exited early ({cur['p'].returncode})")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=3) as r:
                if r.status == 200 and json.loads(r.read()).get("status") == "ok":
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("llama-server health timeout")


def start_server(tag, model, threads, ctx, extra=()):
    stop()
    log = RES / f"server-{tag}.log"
    cmd = [
        str(BIN / "llama-server"),
        "-m", model, "-ngl", "99", "-t", str(threads),
        "--ctx-size", str(ctx), "--parallel", "1",
        "--host", "127.0.0.1", "--port", "8080",
        "--metrics", "--offline", *extra,
    ]
    cur["name"] = f"srv-{tag}"
    f = open(log, "w")
    cur["p"] = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    boot_s = wait_server()
    print(f"  Server [{tag}] ready in {boot_s:.2f}s", flush=True)
    return boot_s


def chat(messages, max_tokens=512, enable_thinking=False):
    body = {
        "model": "qwen4",
        "messages": messages,
        "temperature": 0,
        "seed": 42,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read())
    wall = time.time() - t0
    t = data.get("timings", {})
    pt = t.get("prompt_n", 0)
    pm = t.get("prompt_ms", 0)
    gt = t.get("predicted_n", 0)
    gm = t.get("predicted_ms", 0)
    return {
        "prompt_tok": pt,
        "cache_tok": t.get("cache_n", 0),
        "ttft_s": round(pm / 1000.0, 3),
        "read_tps": round(t.get("prompt_per_second", 0.0), 2),
        "written": gt,
        "write_tps": round(t.get("predicted_per_second", 0.0), 2),
        "wall_s": round(wall, 3),
        "draft_n": t.get("draft_n", 0),
        "draft_acc": t.get("draft_n_accepted", 0),
        "accept_pct": round(100.0 * t["draft_n_accepted"] / t["draft_n"], 1) if t.get("draft_n") else None,
        "finish": data["choices"][0].get("finish_reason"),
    }


def make_8k_doc():
    texts = []
    for p in sorted(SRC.glob("*.md")) + sorted((SRC / "docs").rglob("*.md")):
        try:
            texts.append(f"\n# FILE: {p.name}\n" + p.read_text(errors="ignore"))
        except Exception:
            pass
        if sum(len(x) for x in texts) > 36000:
            break
    return "".join(texts)[:31000]


def main():
    mon.start()
    meta = {
        "tier": TIER,
        "gpu": sh("nvidia-smi --query-gpu=name,memory.total,power.limit,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader"),
        "cpu_model": sh("lscpu | grep 'Model name' | head -n1"),
        "os_cpu_count": os.cpu_count(),
        "cgroup_quota": parse_cpu_quota(),
        "cgroup_cpuset": sh("cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null"),
        "ram_total": sh("free -h | awk '/Mem:/ {print $2}'"),
        "stream_bw": (RES / "stream_bw.txt").read_text().splitlines() if (RES / "stream_bw.txt").exists() else [],
    }
    print(f"=== 16 GB Re-test Meta ({TIER}) ===", flush=True)
    print(json.dumps(meta, indent=2), flush=True)

    kv_flags = ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]
    summary = {"meta": meta, "probes": {}, "thread_sweep": [], "llama_bench": {}, "server": []}

    try:
        # 1. Probe minimum -ncmoe @ 32K for both quants (using safe 6 threads)
        probe_t = 6
        ncmoe_iq4, p_iq4 = probe_min_ncmoe("UD-IQ4_XS", M_IQ4, probe_t, [8, 10, 11, 12, 13, 14, 16], 32768, kv_flags)
        ncmoe_iq3, p_iq3 = probe_min_ncmoe("UD-IQ3_XXS", M_IQ3, probe_t, [0, 2, 4, 5, 6, 8, 10], 32768, kv_flags)
        summary["probes"]["UD-IQ4_XS"] = {"min_ncmoe_32k": ncmoe_iq4, **p_iq4}
        summary["probes"]["UD-IQ3_XXS"] = {"min_ncmoe_32k": ncmoe_iq3, **p_iq3}

        # 2. Thread-count sweep on UD-IQ4_XS @ min_ncmoe (isolates -t 16 thrashing vs true RAM limit!)
        print(f"\n=== Thread Sweep on UD-IQ4_XS (-ncmoe {ncmoe_iq4}) ===", flush=True)
        max_t = min(24, max(16, os.cpu_count() or 16))
        candidates_t = [t for t in [2, 4, 6, 8, 12, 16, 24] if t <= max_t]
        best_t, best_tg = 8, 0.0
        for t in candidates_t:
            rows = run_bench(f"tsweep-iq4-t{t}", M_IQ4, t, "512", "64", "0", ["-ncmoe", str(ncmoe_iq4), *kv_flags], repeats=2)
            if rows:
                pp = next((r["avg_ts"] for r in rows if r.get("n_prompt")), 0)
                tg = next((r["avg_ts"] for r in rows if r.get("n_gen")), 0)
                summary["thread_sweep"].append({"threads": t, "pp512": round(pp, 2), "tg64": round(tg, 2)})
                if tg > best_tg:
                    best_tg, best_t = tg, t
        summary["best_threads"] = best_t
        print(f"  => Best thread count: -t {best_t} ({best_tg:.1f} tok/s @ tg64)", flush=True)

        # 3. Context scaling (0 & 32K) at best_t for UD-IQ4_XS and UD-IQ3_XXS
        print(f"\n=== Context Scaling (0 & 32K) @ -t {best_t} ===", flush=True)
        for lbl, mpath, ncm in [("iq4xs", M_IQ4, ncmoe_iq4), ("iq3xxs", M_IQ3, ncmoe_iq3)]:
            rows = run_bench(f"{lbl}-ncmoe{ncm}-t{best_t}", mpath, best_t, "2048", "128", "0,32768", ["-ncmoe", str(ncm), *kv_flags, "-ub", "1024"], repeats=2)
            if rows:
                summary["llama_bench"][lbl] = [
                    {"type": "read" if r["n_prompt"] else "write", "n": r["n_prompt"] or r["n_gen"], "depth": r["n_depth"], "avg_ts": round(r["avg_ts"], 2), "std": round(r["stddev_ts"], 2)}
                    for r in rows
                ]

        # Also check 0K-only tighter offload if possible (e.g. ncmoe-2) on IQ3_XXS / IQ4_XS
        if ncmoe_iq3 > 0:
            rows0 = run_bench(f"iq3xxs-0k-ncmoe{max(0, ncmoe_iq3-2)}", M_IQ3, best_t, "512", "64", "0", ["-ncmoe", str(max(0, ncmoe_iq3 - 2)), *kv_flags], repeats=2)
            if rows0:
                summary["llama_bench"]["iq3xxs_0k_tight"] = [
                    {"type": "read" if r["n_prompt"] else "write", "n": r["n_prompt"] or r["n_gen"], "depth": r["n_depth"], "avg_ts": round(r["avg_ts"], 2)}
                    for r in rows0
                ]

        # 4. Real llama-server tests (Breakout draft=0 & MTP 3, plus 8K summarize) on BOTH quants
        doc_8k = make_8k_doc()
        p_breakout = "Write a complete, playable Breakout clone in a single HTML file with canvas, paddle, ball physics, multi-row bricks, score, lives, and restart button."
        p_qa = "In three concise sentences, explain why Mixture-of-Experts models are faster per token than dense models of the same total parameter count."

        for lbl, mpath, ncm in [("UD-IQ4_XS", M_IQ4, ncmoe_iq4), ("UD-IQ3_XXS", M_IQ3, ncmoe_iq3)]:
            base_srv = ["-ncmoe", str(ncm), "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "1024"]
            # No drafts
            boot0 = start_server(f"{lbl}-d0", mpath, best_t, 32768, base_srv)
            _ = chat([{"role": "user", "content": "Say OK."}], max_tokens=8)
            r_qa = chat([{"role": "user", "content": p_qa}], max_tokens=160)
            r_bo0 = chat([{"role": "user", "content": p_breakout}], max_tokens=512)
            r_sum = chat([{"role": "user", "content": f"Summarize the key architecture and flags from these docs in 5 bullet points:\n\n{doc_8k}"}], max_tokens=200)
            for tname, rec in [("qa", r_qa), ("breakout_d0", r_bo0), ("summarize_8k", r_sum)]:
                rec.update({"quant": lbl, "ncmoe": ncm, "drafts": 0, "task": tname, "boot_s": round(boot0, 2)})
                summary["server"].append(rec)
                print(f"  [SRV {lbl} d=0 {tname}] ttft={rec['ttft_s']}s read={rec['read_tps']} write={rec['write_tps']} tok/s", flush=True)

            # MTP 3
            boot3 = start_server(f"{lbl}-d3", mpath, best_t, 32768, [*base_srv, "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])
            _ = chat([{"role": "user", "content": "Say OK."}], max_tokens=8)
            r_bo3 = chat([{"role": "user", "content": p_breakout}], max_tokens=1000)
            r_bo3.update({"quant": lbl, "ncmoe": ncm, "drafts": 3, "task": "breakout_mtp3", "boot_s": round(boot3, 2)})
            summary["server"].append(r_bo3)
            print(f"  [SRV {lbl} d=3 breakout_mtp3] write={r_bo3['write_tps']} tok/s accept={r_bo3['accept_pct']}% ({r_bo3['written']} tok in {r_bo3['wall_s']}s)", flush=True)
            stop()

        (RES / "summary.json").write_text(json.dumps(summary, indent=2))
        print("\n=== BENCH_16GB_COMPLETE ===", flush=True)
    finally:
        stop()
        mon.stop()


if __name__ == "__main__":
    main()
