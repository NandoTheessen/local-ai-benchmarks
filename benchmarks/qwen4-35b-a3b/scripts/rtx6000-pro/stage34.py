#!/usr/bin/env python3
"""
Stages 3 & 4: Winner at 64K/128K/256K + full llama-server suite matching Mac mini stage34.py:
  - Stage 3: best batch/ubatch setting from Stage 2 at 64K, 128K, 256K
  - Cold start vs. warm start (evicted via Linux posix_fadvise + mincore verification)
  - MTP Speculative Decoding: drafts 0, 2, 3 (Story + Breakout 3K) + bonus PLE-on-CPU check
  - 100K chat with follow-ups & chat-switching: --cache-ram 0, 4096, 8192
  - Follow-up after thinking (20K): reasoning_content kept vs dropped
  - Hidden facts (Needle-in-a-Haystack) at 128K & 256K: f16 vs q8_0 KV
"""
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

from telemetry import HealthMonitor, evict_model_page_cache

WORK = pathlib.Path(os.environ.get("BENCH_WORK", "/root/bench"))
B = WORK / "sweep"
B.mkdir(parents=True, exist_ok=True)
BIN = str(WORK / "llama.cpp/build/bin") + "/"
MD = str(WORK / "models/UD-Q4_K_M") + "/"
M = MD + "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
SRC = WORK / "llama.cpp"
URL = "http://127.0.0.1:8080"

cur = {"p": None, "name": ""}
mon = HealthMonitor(B / "health.jsonl", cur, interval=2.0)


def pick_stage2_winner():
    """Pick best f16 batch/ubatch config from Stage 2 by 32K read-8192 speed (matching Mac methodology)."""
    candidates = {
        "s2-ub1024": ["-ub", "1024"],
        "s2-b4096": ["-b", "4096"],
        "s2-b4096-ub1024": ["-b", "4096", "-ub", "1024"],
        "s2-b4096-ub2048": ["-b", "4096", "-ub", "2048"],
    }
    best_name, best_flags, best_ts = "s2-ub1024", ["-ub", "1024"], -1.0
    for name, flags in candidates.items():
        p = B / f"{name}.jsonl"
        if not p.exists():
            continue
        for l in p.read_text().splitlines():
            d = json.loads(l)
            if d.get("n_depth") == 32768 and d.get("n_prompt") == 8192:
                if d["avg_ts"] > best_ts:
                    best_name, best_flags, best_ts = name, flags, d["avg_ts"]
    print(f"Selected Stage 2 winner: {best_name} ({best_flags}) at {best_ts:.1f} tok/s (read 8192 @ 32K)", flush=True)
    return best_name, best_flags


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


def serve(load_flags, *extra, ctx=131072, tag="x"):
    stop()
    t0 = time.time()
    logf = open(B / f"server-{tag}.log", "w")
    cmd = [
        BIN + "llama-server",
        *load_flags,
        "--ctx-size", str(ctx),
        "--parallel", "1",
        "--metrics",
        "--offline",
        "--cors-origins", "localhost",
        "--host", "127.0.0.1",
        "--port", "8080",
        *extra,
    ]
    cur["p"] = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    while True:
        if cur["p"].poll() is not None:
            raise RuntimeError(f"server exited ({cur['p'].returncode}), see server-{tag}.log")
        try:
            if b"ok" in urllib.request.urlopen(URL + "/health", timeout=2).read():
                return time.time() - t0
        except Exception:
            time.sleep(0.2)


def post(path, body):
    req = urllib.request.Request(
        URL + path,
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=3600)


tok = lambda s: json.load(post("/tokenize", {"content": s}))["tokens"]
detok = lambda t: json.load(post("/detokenize", {"tokens": t}))["content"]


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
    r = dict(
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
    with open(B / "stage4.jsonl", "a") as f:
        f.write(json.dumps({**r, "text": text[:1500]}) + "\n")
    print("  ", json.dumps({k: v for k, v in r.items() if k != "step"}), flush=True)
    return r, text, thought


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


def main():
    (B / "stage4.jsonl").unlink(missing_ok=True)
    win_name, win_flags = pick_stage2_winner()
    LOAD = ["-m", M, "-ngl", "99", "-t", "16", *win_flags]
    (B / "winner.json").write_text(json.dumps({"winner": win_name, "flags": win_flags}, indent=2))

    mon.start()
    try:
        # Stage 3: best settings at 64K, 128K, 256K
        cur["name"] = f"Stage 3: best settings ({win_name}) at 64K, 128K, 256K"
        print("\n##", cur["name"], flush=True)
        out = B / "s3-winner.jsonl"
        with open(out, "w") as o, open(B / "s3-winner.err", "w") as e:
            cur["p"] = subprocess.Popen(
                [BIN + "llama-bench", *LOAD, "-p", "2048,8192", "-n", "256", "-d", "65536,131072,262144", "-r", "3", "--progress", "-o", "jsonl"],
                stdout=o,
                stderr=e,
            )
            rc = cur["p"].wait()
            print("   exit", rc, flush=True)
            if rc != 0:
                raise RuntimeError(f"s3-winner failed ({rc})")
        cur["p"] = None
        for l in open(out):
            d = json.loads(l)
            kind = "read " if d["n_prompt"] else "write"
            cnt = d["n_prompt"] or d["n_gen"]
            print(f"   {kind} {cnt:>5} at {d['n_depth']:>6}: {d['avg_ts']:.1f} +- {d['stddev_ts']:.1f}", flush=True)

        # Cold start vs warm start
        cur["name"] = "Cold start vs. warm start"
        print("\n##", cur["name"], flush=True)
        stop()
        evict_model_page_cache(MD)
        cold_s = serve(LOAD, "--cache-ram", "0", tag="cold")
        print(f"   cold server start {cold_s:.2f}s", flush=True)
        corpus = tok(
            "".join(
                p.read_text(errors="replace") + "\n"
                for p in sorted((SRC / "docs").rglob("*.md")) + sorted((SRC / "src").glob("*.cpp"))
            )
        )
        print("   corpus tokens", len(corpus), flush=True)
        doc = detok(corpus[:8000]) + "\n\n---\nSummarize this in 5 bullets for someone new to it."
        chat("8K summary, first run", doc, cache=False)
        chat("8K summary, second run", doc, cache=False)
        chat("8K summary, third run", doc, cache=False)
        warm_s = serve(LOAD, "--cache-ram", "0", tag="warm")
        print(f"   warm server start {warm_s:.2f}s", flush=True)
        (B / "boot-times.json").write_text(json.dumps({"cold_start_s": round(cold_s, 3), "warm_start_s": round(warm_s, 3)}, indent=2))

        # Drafts 0, 2, 3 (all-in-VRAM)
        best = (0.0, [], 0)
        for n in (0, 2, 3):
            cur["name"] = "Drafts: none" if n == 0 else f"Drafts: up to {n}"
            print("\n##", cur["name"], flush=True)
            flags = ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n)] if n else []
            serve(LOAD, "--cache-ram", "0", *flags, tag=f"draft{n}")
            chat("warm-up", "Say hello.", 20, drafts=n)
            chat("story", STORY, 1500, cache=False, drafts=n)
            r, _, _ = chat("breakout, first 3000 tokens", BREAKOUT, 3000, cache=False, drafts=n)
            best = max(best, (r["write_tps"], flags, n))
        spec, best_n = best[1], best[2]
        print("   using for the rest:", spec or "no drafts", flush=True)

        # Bonus: PLE-on-CPU with winning drafts (direct Mac-flag parity on RTX PRO 6000)
        cur["name"] = "Bonus: PLE on CPU (Mac flags) with best drafts"
        print("\n##", cur["name"], flush=True)
        ple_load = [*LOAD, "--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU"]
        serve(ple_load, "--cache-ram", "0", *spec, tag="ple-cpu")
        chat("warm-up", "Say hello.", 20, drafts=best_n)
        chat("story (PLE CPU)", STORY, 1500, cache=False, drafts=best_n)
        chat("breakout 3000 (PLE CPU)", BREAKOUT, 3000, cache=False, drafts=best_n)

        # 100K chat with follow-ups & chat switching: cache-ram 0, 4096, 8192
        big = detok(corpus[:100000])
        for c in (0, 4096, 8192):
            cur["name"] = f"100K chat with follow-ups, cache-ram {c}"
            print("\n##", cur["name"], flush=True)
            serve(LOAD, "--cache-ram", str(c), *spec, tag=f"cacheram{c}")
            m = [{"role": "user", "content": big + "\n\n---\nSummarize this in 5 bullets."}]
            _, a, _ = chat("A1: first message, 100K", m, drafts=best_n)
            m += [{"role": "assistant", "content": a}, {"role": "user", "content": "Which bullet matters most to a beginner? One sentence."}]
            _, a, _ = chat("A2: follow-up in the same chat", m, drafts=best_n)
            m += [{"role": "assistant", "content": a}, {"role": "user", "content": "Now say that in five words."}]
            chat("B1: a different short chat", "Explain how a heat pump works to a 12-year-old in one paragraph.", drafts=best_n)
            chat("A3: back to the 100K chat", m, drafts=best_n)

        # Follow-up after thinking (20K)
        cur["name"] = "Follow-up after thinking"
        print("\n##", cur["name"], flush=True)
        serve(LOAD, "--cache-ram", "0", *spec, tag="thinking")
        q = detok(corpus[:20000]) + "\n\n---\nWhat are the three most important ideas here?"
        for keep in (True, False):
            _, a, th = chat("T1: 20K with thinking", q, 3000, think=True, cache=False, drafts=best_n)
            am = {"role": "assistant", "content": a}
            if keep:
                am["reasoning_content"] = th
            chat(
                "T2: follow-up, thoughts " + ("sent back" if keep else "left out"),
                [{"role": "user", "content": q}, am, {"role": "user", "content": "Explain the first one in two sentences."}],
                1500,
                think=True,
                drafts=best_n,
            )

        # Hidden facts at 128K & 256K: f16 vs q8_0 KV
        for kv in ("f16", "q8_0"):
            fresh = True
            for n in (125000, 250000):
                k = "128K" if n == 125000 else "256K"
                cur["name"] = f"Hidden facts at {k}, {kv} KV"
                print("\n##", cur["name"], flush=True)
                if fresh:
                    serve(LOAD, "--cache-ram", "0", "-fa", "on", "-ctk", kv, "-ctv", kv, *spec, ctx=262144, tag="kv-" + kv)
                    fresh = False
                t = corpus[:n]
                cut = [int(n * 0.05), int(n * 0.5), int(n * 0.95)]
                parts = [detok(t[a:b]) for a, b in zip([0] + cut, cut + [n])]
                p = (
                    parts[0]
                    + "".join("\n\n" + f + "\n\n" + x for f, x in zip(FACTS, parts[1:]))
                    + "\n\n---\nThree sentences above have nothing to do with the rest of the text: one about a greenhouse, one about a captain, one about a ferry. What are the three facts?"
                )
                _, a, _ = chat(f"hidden facts, {n} tokens, {kv}", p, 300, cache=False, drafts=best_n)
                print("   found:", [key in a for key in ("copper-violet-88", "417", "6:42")], flush=True)

        print("STATE finished", flush=True)
    finally:
        stop()
        mon.stop()


if __name__ == "__main__":
    main()
