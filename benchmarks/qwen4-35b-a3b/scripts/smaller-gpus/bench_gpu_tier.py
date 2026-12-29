#!/usr/bin/env python3
"""
Streamlined, apples-to-apples GPU Tier Benchmark for obtainable GPUs:
  - pro4500 (32 GB): UD-Q4_K_M, full 0->256K (f16 up to 128K, q8_0 at 256K), full server suite
  - rtx4090 (24 GB) & rtx3090 (24 GB): UD-IQ4_XS (100% VRAM up to 128K q8_0) + UD-Q4_K_M auto-ncmoe A/B
  - rtx5080 (16 GB): UD-IQ4_XS with auto-probed minimum -ncmoe + ncmoe sensitivity curve + full 32K server suite
Matches Mac mini & RTX PRO 6000 prompts, temp=0, seed=42, plus 2s nvidia-smi power/VRAM/temp telemetry.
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

M_Q4KM = str(WORK / "models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
M_IQ4XS = str(WORK / "models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")

cur = {"p": None, "name": ""}
mon = HealthMonitor(RES / "health.jsonl", cur, interval=2.0)


def detect_threads():
    try:
        parts = pathlib.Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            quota = int(parts[0]) / int(parts[1])
            return max(4, min(16, int(quota * 0.75)))
    except Exception:
        pass
    return min(16, os.cpu_count() or 8)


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


def run_bench(name, model, threads, depths, extra=(), repeats=3):
    cur["name"] = f"lb-{name}"
    out = RES / f"lb-{name}.jsonl"
    err = RES / f"lb-{name}.err"
    cmd = [
        str(BIN / "llama-bench"),
        "-m", model, "-ngl", "99", "-t", str(threads),
        "-p", "2048,8192", "-n", "256",
        "-d", depths, "-r", str(repeats),
        "--progress", "-o", "jsonl",
        *extra,
    ]
    t0 = time.time()
    with open(out, "w") as o, open(err, "w") as e:
        cur["p"] = subprocess.Popen(cmd, stdout=o, stderr=e)
        rc = cur["p"].wait()
    cur["p"] = None
    dt = time.time() - t0
    if rc != 0:
        print(f"  [SKIP/OOM] lb-{name} exited {rc} in {dt:.1f}s: {err.read_text()[-220:].strip()}", flush=True)
        return False
    print(f"  lb-{name}: OK in {dt:.1f}s", flush=True)
    for l in out.read_text().splitlines():
        d = json.loads(l)
        k = "read " if d["n_prompt"] else "write"
        c = d["n_prompt"] or d["n_gen"]
        print(f"    {k} {c:>5} @ {d['n_depth']:>6}: {d['avg_ts']:.1f} +- {d['stddev_ts']:.1f}", flush=True)
    return True


def probe_min_ncmoe(model, threads, candidates, ctx_depth=32768, extra=()):
    """Find smallest -ncmoe value that completes a tiny 32K-depth sanity run without CUDA OOM."""
    for n in candidates:
        cur["name"] = f"probe-ncmoe-{n}"
        cmd = [
            str(BIN / "llama-bench"),
            "-m", model, "-ngl", "99", "-t", str(threads),
            "-ncmoe", str(n),
            "-p", "512", "-n", "16", "-d", str(ctx_depth), "-r", "1",
            "-o", "jsonl", *extra,
        ]
        rc = subprocess.run(cmd, capture_output=True, text=True)
        if rc.returncode == 0 and rc.stdout.strip():
            rows = [json.loads(l) for l in rc.stdout.splitlines() if l.strip()]
            tg = next((r["avg_ts"] for r in rows if r["n_gen"]), 0)
            pp = next((r["avg_ts"] for r in rows if r["n_prompt"]), 0)
            print(f"  Probe -ncmoe {n} @ depth={ctx_depth}: FIT! (pp512={pp:.1f}, tg16={tg:.1f})", flush=True)
            return n
        print(f"  Probe -ncmoe {n} @ depth={ctx_depth}: OOM/fail", flush=True)
    raise RuntimeError(f"No -ncmoe candidate fit in VRAM: {candidates}")


def serve(model, threads, ctx, extra=(), tag="srv"):
    stop()
    t0 = time.time()
    logf = open(RES / f"server-{tag}.log", "w")
    cmd = [
        str(BIN / "llama-server"),
        "-m", model, "-ngl", "99", "-t", str(threads),
        "--ctx-size", str(ctx),
        "--parallel", "1",
        "--metrics", "--offline",
        "--host", "127.0.0.1", "--port", "8080",
        *extra,
    ]
    cur["p"] = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    while True:
        if cur["p"].poll() is not None:
            tail = (RES / f"server-{tag}.log").read_text(errors="replace")[-1200:]
            raise RuntimeError(f"server-{tag} exited ({cur['p'].returncode}):\n{tail}")
        try:
            if b"ok" in urllib.request.urlopen(URL + "/health", timeout=2).read():
                return time.time() - t0
        except Exception:
            time.sleep(0.25)


def post(path, body, timeout=1800):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


tok = lambda s: json.load(post("/tokenize", {"content": s}))["tokens"]
detok = lambda ts: json.load(post("/detokenize", {"tokens": ts}))["content"]


def chat(test, msgs, cap=400, think=False, cache=True, drafts=0):
    if isinstance(msgs, str):
        msgs = [{"role": "user", "content": msgs}]
    body = {
        "messages": msgs,
        "stream": True,
        "max_tokens": cap,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": cache,
        "chat_template_kwargs": {"enable_thinking": think},
    }
    if think:
        body["reasoning_effort"] = "low"
    t0 = time.time()
    first = None
    text = thought = ""
    tm = {}
    fin = None
    with post("/v1/chat/completions", body) as r:
        for line in r:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            d = json.loads(line[6:])
            tm = d.get("timings") or tm
            if "error" in d:
                raise RuntimeError(d["error"])
            for c in d.get("choices", []):
                dl = c.get("delta", {})
                fin = c.get("finish_reason") or fin
                if dl.get("content") or dl.get("reasoning_content"):
                    first = first or (time.time() - t0)
                text += dl.get("content") or ""
                thought += dl.get("reasoning_content") or ""
    rec = dict(
        tier=TIER,
        step=cur["name"],
        test=test,
        drafts=drafts,
        ttft=round(first or 0, 3),
        total=round(time.time() - t0, 2),
        read=tm.get("prompt_n"),
        reused=tm.get("cache_n"),
        read_tps=round(tm.get("prompt_per_second") or 0, 1),
        written=tm.get("predicted_n"),
        write_tps=round(tm.get("predicted_per_second") or 0, 1),
        accept=round(tm["draft_n_accepted"] / tm["draft_n"], 3) if tm.get("draft_n") else None,
        finish=fin,
    )
    with open(RES / "server-runs.jsonl", "a") as f:
        f.write(json.dumps({**rec, "text": text[:1000]}) + "\n")
    print("  ", json.dumps({k: v for k, v in rec.items() if k not in ("step", "tier")}), flush=True)
    return rec, text, thought


STORY = "Write a 500-word short story about a lighthouse keeper who finds a radio that only picks up tomorrow's weather."
BREAKOUT = (
    "Create a Breakout game in a single HTML file using canvas and plain JavaScript, "
    "with no external libraries. Include a paddle controlled by mouse and arrow keys, "
    "colorful bricks in rows, a score, 3 lives, particle effects when bricks break, "
    "and a speed increase each level. Add start and game-over screens with restart. "
    "Return only the code."
)
FACTS = [
    "The maintenance password for the Larkspur greenhouse is copper-violet-88.",
    "Captain Ondine Marsh keeps exactly 417 brass buttons in a blue tin.",
    "The Tuesday ferry to Port Wexley leaves at 6:42 in the morning.",
]


def make_needle(corpus, n):
    t = corpus[:n]
    cut = [int(n * 0.05), int(n * 0.5), int(n * 0.95)]
    parts = [detok(t[a:b]) for a, b in zip([0] + cut, cut + [n])]
    return (
        parts[0]
        + "".join("\n\n" + f + "\n\n" + x for f, x in zip(FACTS, parts[1:]))
        + "\n\n---\nThree sentences above have nothing to do with the rest of the text: one about a greenhouse, one about a captain, one about a ferry. What are the three facts?"
    )


def main():
    (RES / "server-runs.jsonl").unlink(missing_ok=True)
    threads = detect_threads()
    meta = {"tier": TIER, "threads": threads}
    print(f"=== Running Tier={TIER} with -t {threads} ===", flush=True)

    mon.start()
    try:
        # Select primary model, KV flags, and ncmoe based on tier
        if TIER == "pro4500":
            primary = M_Q4KM
            primary_name = "UD-Q4_K_M"
            base_extra = []
            server_kv = ["-fa", "on"]  # f16 fits up to 131K easily on 32 GB
            server_ctx = 131072
            # llama-bench sweeps
            run_bench("baseline-f16", primary, threads, "0,32768,65536,131072")
            run_bench("fa-off", primary, threads, "0,32768", ["-fa", "off"])
            run_bench("ub1024", primary, threads, "0,32768", ["-ub", "1024"])
            run_bench("b4096-ub2048", primary, threads, "0,32768,65536,131072", ["-b", "4096", "-ub", "2048"])
            run_bench("kv-q8-to-256k", primary, threads, "0,32768,131072,262144", ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "4096", "-ub", "2048"])
            win_batch = ["-b", "4096", "-ub", "2048"]

        elif TIER in ("rtx4090", "rtx3090"):
            primary = M_IQ4XS
            primary_name = "UD-IQ4_XS"
            base_extra = []
            server_kv = ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]
            server_ctx = 65536
            # Primary 24 GB fit: UD-IQ4_XS 100% in VRAM
            run_bench("iq4xs-baseline-f16", primary, threads, "0,32768")
            run_bench("iq4xs-fa-off", primary, threads, "0,32768", ["-fa", "off"])
            run_bench("iq4xs-ub1024", primary, threads, "0,32768", ["-ub", "1024"])
            run_bench("iq4xs-b4096-ub2048", primary, threads, "0,32768", ["-b", "4096", "-ub", "2048"])
            run_bench("iq4xs-kv-q8-deep", primary, threads, "0,32768,65536", ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "1024"])
            # Try 128K with q8_0 KV (auto-skips cleanly if VRAM tight)
            run_bench("iq4xs-kv-q8-128k", primary, threads, "131072", ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "1024"])

            # Bonus 24 GB comparison: UD-Q4_K_M with minimum -ncmoe needed to fit 32K
            ncmoe_q4 = probe_min_ncmoe(M_Q4KM, threads, [0, 2, 4, 6, 8, 10], ctx_depth=32768, extra=["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"])
            meta["q4km_min_ncmoe_32k"] = ncmoe_q4
            run_bench(f"q4km-ncmoe{ncmoe_q4}", M_Q4KM, threads, "0,32768", ["-ncmoe", str(ncmoe_q4), "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "1024"])
            win_batch = ["-ub", "1024"]

        elif TIER == "rtx5080":
            primary = M_IQ4XS
            primary_name = "UD-IQ4_XS"
            server_kv = ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]
            server_ctx = 32768
            # Auto-probe minimum MoE expert layers to offload to CPU for 16 GB VRAM @ 32K
            ncmoe = probe_min_ncmoe(primary, threads, [10, 12, 14, 16, 18, 20, 22, 24, 28], ctx_depth=32768, extra=server_kv)
            meta["iq4xs_min_ncmoe_32k"] = ncmoe
            base_extra = ["-ncmoe", str(ncmoe)]
            run_bench(f"iq4xs-ncmoe{ncmoe}", primary, threads, "0,32768", [*base_extra, *server_kv])
            run_bench(f"iq4xs-ncmoe{ncmoe}-ub1024", primary, threads, "0,32768", [*base_extra, *server_kv, "-ub", "1024"])
            # Offload sensitivity curve (+4 and +8 more layers to CPU)
            for extra_n in (ncmoe + 4, min(40, ncmoe + 8)):
                run_bench(f"iq4xs-ncmoe{extra_n}", primary, threads, "0,32768", ["-ncmoe", str(extra_n), *server_kv, "-ub", "1024"], repeats=2)
            # Check 64K with +4 headroom layers
            run_bench(f"iq4xs-ncmoe{ncmoe+4}-64k", primary, threads, "65536", ["-ncmoe", str(ncmoe + 4), *server_kv, "-ub", "1024"], repeats=2)
            win_batch = ["-ub", "1024"]
        else:
            raise SystemExit(f"Unknown tier {TIER}")

        meta["primary_model"] = primary_name
        meta["base_extra"] = base_extra
        meta["win_batch"] = win_batch
        (RES / "tier_meta.json").write_text(json.dumps(meta, indent=2))

        # === Server Real-Workload Suite ===
        raw_corpus = "".join(
            p.read_text(errors="replace") + "\n"
            for p in sorted((SRC / "docs").rglob("*.md")) + sorted((SRC / "src").glob("*.cpp"))
        )
        doc8k_src = (SRC / "tools/server/README.md").read_text()

        # Drafts 0, 2, 3 on Story & Breakout 3K (+ baseline Question & 8K Summary & 29K Needle on Drafts 0)
        best = (0.0, [], 0)
        corpus_toks = None
        for n in (0, 2, 3):
            cur["name"] = "Drafts: none" if n == 0 else f"Drafts: up to {n}"
            print("\n##", cur["name"], flush=True)
            dflags = ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n)] if n else []
            boot_s = serve(primary, threads, server_ctx, [*base_extra, *server_kv, *win_batch, "--cache-ram", "0", *dflags], tag=f"draft{n}")
            print(f"  Server boot (draft{n}): {boot_s:.2f}s", flush=True)
            chat("warm-up", "Say hello.", 20, drafts=n)
            if n == 0:
                corpus_toks = tok(raw_corpus)
                doc8k = detok(tok(doc8k_src)[:8000]) + "\n\n---\nSummarize this in 5 bullets for someone new to it."
                chat("question", "Explain how a heat pump works to a 12-year-old in one paragraph.", 400, cache=False, drafts=0)
                chat("summarize 8K", doc8k, 400, cache=False, drafts=0)
                _, a29, _ = chat("hidden facts 29K", make_needle(corpus_toks, 29200), 300, cache=False, drafts=0)
                print("  29K facts found:", [k in a29 for k in ("copper-violet-88", "417", "6:42")], flush=True)
            chat("story", STORY, 1500, cache=False, drafts=n)
            r, _, _ = chat("breakout, first 3000 tokens", BREAKOUT, 3000, cache=False, drafts=n)
            best = max(best, (r["write_tps"], dflags, n))
        spec, best_n = best[1], best[2]

        # On 24 GB cards (4090/3090), also run Breakout 3K + Story on UD-Q4_K_M with min_ncmoe for direct Mac comparison!
        if TIER in ("rtx4090", "rtx3090"):
            nc = meta["q4km_min_ncmoe_32k"]
            cur["name"] = f"Bonus: UD-Q4_K_M (-ncmoe {nc}) with MTP {best_n}"
            print("\n##", cur["name"], flush=True)
            serve(M_Q4KM, threads, 32768, ["-ncmoe", str(nc), *server_kv, *win_batch, "--cache-ram", "0", *spec], tag="q4km-bonus")
            chat("warm-up", "Say hello.", 20, drafts=best_n)
            chat("story (UD-Q4_K_M)", STORY, 1500, cache=False, drafts=best_n)
            chat("breakout 3000 (UD-Q4_K_M)", BREAKOUT, 3000, cache=False, drafts=best_n)

        # On PRO 4500 (32 GB): run 100K cache-ram 0 vs 4096 + 128K (f16) & 256K (q8_0) Hidden Facts!
        if TIER == "pro4500":
            big = detok(corpus_toks[:100000])
            for c in (0, 4096):
                cur["name"] = f"100K chat, cache-ram {c}"
                print("\n##", cur["name"], flush=True)
                serve(primary, threads, 131072, [*server_kv, *win_batch, "--cache-ram", str(c), *spec], tag=f"cacheram{c}")
                m = [{"role": "user", "content": big + "\n\n---\nSummarize this in 5 bullets."}]
                _, a, _ = chat("A1: first message, 100K", m, drafts=best_n)
                m += [{"role": "assistant", "content": a}, {"role": "user", "content": "Which bullet matters most to a beginner? One sentence."}]
                _, a, _ = chat("A2: follow-up in same chat", m, drafts=best_n)
                m += [{"role": "assistant", "content": a}, {"role": "user", "content": "Now say that in five words."}]
                chat("B1: different short chat", "Explain how a heat pump works to a 12-year-old in one paragraph.", drafts=best_n)
                chat("A3: back to 100K chat", m, drafts=best_n)

            # 128K f16 KV + 256K q8_0 KV needle test on 32 GB PRO 4500!
            cur["name"] = "Hidden facts 128K, f16 KV"
            print("\n##", cur["name"], flush=True)
            serve(primary, threads, 131072, ["-fa", "on", *win_batch, "--cache-ram", "0", *spec], tag="needle-128k-f16")
            _, a128, _ = chat("hidden facts, 125000 tokens, f16", make_needle(corpus_toks, 125000), 300, cache=False, drafts=best_n)
            print("  128K f16 found:", [k in a128 for k in ("copper-violet-88", "417", "6:42")], flush=True)

            cur["name"] = "Hidden facts 256K, q8_0 KV"
            print("\n##", cur["name"], flush=True)
            try:
                serve(primary, threads, 262144, ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", *win_batch, "--cache-ram", "0", *spec], tag="needle-256k-q8")
                _, a256, _ = chat("hidden facts, 250000 tokens, q8_0", make_needle(corpus_toks, 250000), 300, cache=False, drafts=best_n)
                print("  256K q8_0 found:", [k in a256 for k in ("copper-violet-88", "417", "6:42")], flush=True)
            except Exception as e:
                print(f"  256K q8_0 on 32 GB did not fit: {e}", flush=True)

        # On 4090 / 3090 (24 GB): try 100K needle with q8_0 KV (auto-skips if VRAM tight)
        if TIER in ("rtx4090", "rtx3090"):
            cur["name"] = "Hidden facts 100K, q8_0 KV"
            print("\n##", cur["name"], flush=True)
            try:
                serve(primary, threads, 105000, [*server_kv, *win_batch, "--cache-ram", "0", *spec], tag="needle-100k-q8")
                _, a100, _ = chat("hidden facts, 100000 tokens, q8_0", make_needle(corpus_toks, 100000), 300, cache=False, drafts=best_n)
                print("  100K q8_0 found:", [k in a100 for k in ("copper-violet-88", "417", "6:42")], flush=True)
            except Exception as e:
                print(f"  100K q8_0 on 24 GB did not fit: {e}", flush=True)

        print(f"TIER_BENCH_DONE {TIER}", flush=True)
    finally:
        stop()
        mon.stop()


if __name__ == "__main__":
    main()
