#!/usr/bin/env python3
"""
Stage 0: Real prompts baseline (32K ctx, no drafts, temperature=0, seed=42).
Direct Linux/CUDA port of the Mac mini bench.py — identical prompts & token limits.
"""
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import urllib.request

from telemetry import host_mem_snapshot, nvidia_snapshot

WORK = pathlib.Path(os.environ.get("BENCH_WORK", "/root/bench"))
SRC = WORK / "llama.cpp"
BIN = SRC / "build/bin/llama-server"
MODEL = WORK / "models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else (WORK / "baseline")
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:8080"


def post(path, body, timeout=1800):
    req = urllib.request.Request(
        URL + path,
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


tok = lambda s: json.load(post("/tokenize", {"content": s}))["tokens"]
detok = lambda t: json.load(post("/detokenize", {"tokens": t}))["content"]


def start_server():
    logf = open(OUT / "server-baseline.log", "w")
    cmd = [
        str(BIN),
        "-m", str(MODEL),
        "-ngl", "99",
        "-t", "16",
        "--ctx-size", "32768",
        "--parallel", "1",
        "--cache-ram", "0",
        "--metrics",
        "--offline",
        "--host", "127.0.0.1",
        "--port", "8080",
    ]
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        if p.poll() is not None:
            raise RuntimeError(f"llama-server exited early ({p.returncode}); check {OUT/'server-baseline.log'}")
        try:
            if b"ok" in urllib.request.urlopen(URL + "/health", timeout=2).read():
                print(f"Baseline server ready in {time.time()-t0:.2f}s (pid={p.pid})", flush=True)
                return p
        except Exception:
            time.sleep(0.2)


def run(pid, name, prompt, think=False, tag="", max_tokens=None):
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": think},
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if think:
        body["reasoning_effort"] = "high"

    peak = {"rss_gib": 0.0, "vram_used_mib": 0.0, "gpu_power_w": 0.0, "gpu_temp_c": 0.0}
    stop = threading.Event()

    def watch():
        while not stop.wait(0.5):
            hm = host_mem_snapshot(pid)
            nv = nvidia_snapshot()
            if hm.get("rss_gib"):
                peak["rss_gib"] = max(peak["rss_gib"], hm["rss_gib"])
            for k in ("vram_used_mib", "gpu_power_w", "gpu_temp_c"):
                if nv.get(k) is not None:
                    peak[k] = max(peak[k], nv[k])

    w = threading.Thread(target=watch, daemon=True)
    w.start()
    t0 = time.time()
    first = ans = None
    text = think_text = ""
    tm = {}
    fin = None
    with post("/v1/chat/completions", body) as r:
        for line in r:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            d = json.loads(line[6:])
            if "error" in d:
                raise SystemExit(d)
            tm = d.get("timings") or tm
            for c in d.get("choices", []):
                dl = c.get("delta", {})
                fin = c.get("finish_reason") or fin
                if dl.get("content") or dl.get("reasoning_content"):
                    first = first or (time.time() - t0)
                if dl.get("content"):
                    ans = ans or (time.time() - t0)
                    text += dl["content"]
                think_text += dl.get("reasoning_content") or ""
    total = time.time() - t0
    stop.set()
    w.join()

    hm = host_mem_snapshot(pid)
    rec = dict(
        test=name,
        tag=tag,
        think=think,
        prompt_tokens=tm.get("prompt_n"),
        cached=tm.get("cache_n"),
        read_tps=tm.get("prompt_per_second"),
        reply_tokens=tm.get("predicted_n"),
        write_tps=tm.get("predicted_per_second"),
        draft_n=tm.get("draft_n"),
        ttft=first,
        answer_at=ans,
        total=total,
        peak_rss_gib=round(peak["rss_gib"], 3),
        peak_vram_mib=round(peak["vram_used_mib"], 1),
        peak_power_w=round(peak["gpu_power_w"], 1),
        peak_temp_c=round(peak["gpu_temp_c"], 1),
        swap_gb=hm.get("swap_gb"),
        finish=fin,
        think_chars=len(think_text),
    )
    (OUT / f"{name}-{tag}.txt").write_text(text)
    if think_text:
        (OUT / f"{name}-{tag}.thinking.txt").write_text(think_text)
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    return rec


def main():
    (OUT / "results.jsonl").unlink(missing_ok=True)
    srv = start_server()
    try:
        BREAKOUT = (
            "Create a Breakout game in a single HTML file using canvas and plain JavaScript, "
            "with no external libraries. Include a paddle controlled by mouse and arrow keys, "
            "colorful bricks in rows, a score, 3 lives, particle effects when bricks break, "
            "and a speed increase each level. Add start and game-over screens with restart. "
            "Return only the code."
        )
        doc = detok(tok((SRC / "tools/server/README.md").read_text())[:8000])
        P = [
            ("question", "Explain how a heat pump works to a 12-year-old in one paragraph.", None),
            ("story", "Write a 500-word short story about a lighthouse keeper who finds a radio that only picks up tomorrow's weather.", None),
            ("breakout", BREAKOUT, 6000),  # Match Mac mini 6,000-token cap exactly
            ("summarize", doc + "\n\n---\nSummarize this in 5 bullets for someone new to it.", None),
        ]
        facts = [
            "The maintenance password for the Larkspur greenhouse is copper-violet-88.",
            "Captain Ondine Marsh keeps exactly 417 brass buttons in a blue tin.",
            "The Tuesday ferry to Port Wexley leaves at 6:42 in the morning.",
        ]
        raw = "".join(p.read_text(errors="replace") + "\n" for p in sorted((SRC / "docs").rglob("*.md")))
        t = tok(raw)[:29200]
        n = len(t)
        cut = [int(n * 0.05), int(n * 0.5), int(n * 0.95)]
        parts = [detok(t[a:b]) for a, b in zip([0] + cut, cut + [n])]
        long_prompt = parts[0] + "".join("\n\n" + f + "\n\n" + p for f, p in zip(facts, parts[1:]))
        long_prompt += "\n\n---\nThree sentences above have nothing to do with the rest of the text: one about a greenhouse, one about a captain, one about a ferry. What are the three facts?"

        run(srv.pid, "warmup", "Say hello.", tag="0")
        for name, p, cap in P:
            for i in (1, 2, 3):
                run(srv.pid, name, p, tag=str(i), max_tokens=cap)
        run(srv.pid, "longctx", long_prompt, tag="1")
        a = (OUT / "longctx-1.txt").read_text()
        print("FACTS found:", [k in a for k in ("copper-violet-88", "417", "6:42")], flush=True)
        run(srv.pid, "thinkcheck", P[0][1], think=True, tag="high")
        print("STAGE0_DONE", flush=True)
    finally:
        srv.terminate()
        srv.wait(timeout=15)


if __name__ == "__main__":
    main()
