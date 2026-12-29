#!/usr/bin/env python3
"""
Targeted Secure RTX 2000 Ada re-run:
  Qwen4-35B-A3B UD-IQ4_XS (4-bit), -ncmoe 12, MTP 3 (plus matched d=0 baseline on same host).
"""
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

from telemetry import HealthMonitor

TIER = sys.argv[1] if len(sys.argv) > 1 else "ada2000-mtp3"
NCMOE = int(sys.argv[2]) if len(sys.argv) > 2 else 12
WORK = pathlib.Path(os.environ.get("BENCH_WORK", "/root/bench"))
BIN = WORK / "llama.cpp/build/bin"
SRC = WORK / "llama.cpp"
RES = WORK / "results"
RES.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:8080"
M_IQ4 = str(WORK / "models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")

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


def run_bench(name, threads, p_arg, n_arg, depths, extra=(), repeats=2):
    cur["name"] = f"lb-{name}"
    out = RES / f"lb-{name}.jsonl"
    err = RES / f"lb-{name}.err"
    cmd = [
        str(BIN / "llama-bench"),
        "-m", M_IQ4, "-ngl", "99", "-t", str(threads),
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


def start_server(tag, threads, ctx, extra=()):
    stop()
    log = RES / f"server-{tag}.log"
    cmd = [
        str(BIN / "llama-server"),
        "-m", M_IQ4, "-ngl", "99", "-t", str(threads),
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
    return {
        "prompt_tok": t.get("prompt_n", 0),
        "cache_tok": t.get("cache_n", 0),
        "ttft_s": round(t.get("prompt_ms", 0) / 1000.0, 3),
        "read_tps": round(t.get("prompt_per_second", 0.0), 2),
        "written": t.get("predicted_n", 0),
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
        "ncmoe": NCMOE,
        "quant": "UD-IQ4_XS",
        "gpu": sh("nvidia-smi --query-gpu=name,memory.total,power.limit,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader"),
        "cpu_model": sh("lscpu | grep 'Model name' | head -n1"),
        "os_cpu_count": os.cpu_count(),
        "cgroup_quota": parse_cpu_quota(),
        "cgroup_cpuset": sh("cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null"),
        "ram_total": sh("free -h | awk '/Mem:/ {print $2}'"),
        "stream_bw": (RES / "stream_bw.txt").read_text().splitlines() if (RES / "stream_bw.txt").exists() else [],
    }
    print(f"=== Targeted Ada 2000 4-bit MTP 3 (-ncmoe {NCMOE}) Meta ===", flush=True)
    print(json.dumps(meta, indent=2), flush=True)

    kv_flags = ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]
    summary = {"meta": meta, "thread_check": [], "server": []}

    try:
        # Quick thread sanity check at -ncmoe 12 (6, 8, 12) so we use optimal threads on this host
        best_t, best_tg = 8, 0.0
        for t in [6, 8, 12]:
            rows = run_bench(f"tcheck-t{t}", t, "512", "64", "0", ["-ncmoe", str(NCMOE), *kv_flags], repeats=1)
            if rows:
                pp = next((r["avg_ts"] for r in rows if r.get("n_prompt")), 0)
                tg = next((r["avg_ts"] for r in rows if r.get("n_gen")), 0)
                summary["thread_check"].append({"threads": t, "pp512": round(pp, 2), "tg64": round(tg, 2)})
                if tg > best_tg:
                    best_tg, best_t = tg, t
        summary["best_threads"] = best_t
        print(f"  => Best thread count @ -ncmoe {NCMOE}: -t {best_t} ({best_tg:.1f} tok/s @ tg64)", flush=True)

        p_breakout = "Write a complete, playable Breakout clone in a single HTML file with canvas, paddle, ball physics, multi-row bricks, score, lives, and restart button."
        p_qa = "In three concise sentences, explain why Mixture-of-Experts models are faster per token than dense models of the same total parameter count."
        doc_8k = make_8k_doc()
        base_srv = ["-ncmoe", str(NCMOE), "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "1024"]

        # 1. MTP 3 (the exact missing benchmark)
        boot3 = start_server(
            f"UD-IQ4_XS-ncmoe{NCMOE}-d3",
            best_t,
            32768,
            [*base_srv, "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
        )
        _ = chat([{"role": "user", "content": "Say OK."}], max_tokens=8)

        r_bo3_1k = chat([{"role": "user", "content": p_breakout}], max_tokens=1000)
        r_bo3_1k.update({"quant": "UD-IQ4_XS", "ncmoe": NCMOE, "threads": best_t, "drafts": 3, "task": "breakout_mtp3_1k", "boot_s": round(boot3, 2)})
        summary["server"].append(r_bo3_1k)
        print(f"  [SRV MTP3 breakout 1k] write={r_bo3_1k['write_tps']} tok/s accept={r_bo3_1k['accept_pct']}% ({r_bo3_1k['written']} tok in {r_bo3_1k['wall_s']}s)", flush=True)

        r_bo3_3k = chat([{"role": "user", "content": p_breakout}], max_tokens=3000)
        r_bo3_3k.update({"quant": "UD-IQ4_XS", "ncmoe": NCMOE, "threads": best_t, "drafts": 3, "task": "breakout_mtp3_3k", "boot_s": round(boot3, 2)})
        summary["server"].append(r_bo3_3k)
        print(f"  [SRV MTP3 breakout 3k] write={r_bo3_3k['write_tps']} tok/s accept={r_bo3_3k['accept_pct']}% ({r_bo3_3k['written']} tok in {r_bo3_3k['wall_s']}s)", flush=True)

        r_qa3 = chat([{"role": "user", "content": p_qa}], max_tokens=160)
        r_qa3.update({"quant": "UD-IQ4_XS", "ncmoe": NCMOE, "threads": best_t, "drafts": 3, "task": "qa_mtp3", "boot_s": round(boot3, 2)})
        summary["server"].append(r_qa3)
        print(f"  [SRV MTP3 qa] write={r_qa3['write_tps']} tok/s accept={r_qa3['accept_pct']}%", flush=True)

        r_sum3 = chat([{"role": "user", "content": f"Summarize the key architecture and flags from these docs in 5 bullet points:\n\n{doc_8k}"}], max_tokens=200)
        r_sum3.update({"quant": "UD-IQ4_XS", "ncmoe": NCMOE, "threads": best_t, "drafts": 3, "task": "summarize_8k_mtp3", "boot_s": round(boot3, 2)})
        summary["server"].append(r_sum3)
        print(f"  [SRV MTP3 summarize_8k] ttft={r_sum3['ttft_s']}s read={r_sum3['read_tps']} write={r_sum3['write_tps']} tok/s accept={r_sum3['accept_pct']}%", flush=True)
        stop()

        # 2. Matched d=0 baseline at exact same -ncmoe 12 & host for clean lift ratio
        boot0 = start_server(f"UD-IQ4_XS-ncmoe{NCMOE}-d0", best_t, 32768, base_srv)
        _ = chat([{"role": "user", "content": "Say OK."}], max_tokens=8)
        r_bo0 = chat([{"role": "user", "content": p_breakout}], max_tokens=512)
        r_bo0.update({"quant": "UD-IQ4_XS", "ncmoe": NCMOE, "threads": best_t, "drafts": 0, "task": "breakout_d0", "boot_s": round(boot0, 2)})
        summary["server"].append(r_bo0)
        print(f"  [SRV d=0 breakout] ttft={r_bo0['ttft_s']}s read={r_bo0['read_tps']} write={r_bo0['write_tps']} tok/s", flush=True)
        stop()

        (RES / "summary.json").write_text(json.dumps(summary, indent=2))
        print("\n=== BENCH_ADA2000_MTP3_COMPLETE ===", flush=True)
    finally:
        stop()
        mon.stop()


if __name__ == "__main__":
    main()
