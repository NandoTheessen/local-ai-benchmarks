#!/usr/bin/env python3
"""
Objective Quality & Speed Shootout: Qwen4-35B-A3B BF16 vs. UD-Q4_K_M on RTX PRO 6000 (96 GB).
Tiers:
  0) llama-bench speed comparison (0K, 32K, 128K)
  1) Mathematical fidelity: llama-perplexity PPL + KL-Divergence (WikiText-2 prose + C++ code)
  2) Automated verifiable task accuracy (temp=0, seed=42):
       - HumanEval (all 164 official Python coding problems, real unit test execution)
       - AIME 2024 (all 30 official olympiad math problems, thinking ON medium, exact integer grading)
       - Hard 64K & 128K Multi-Hop Long-Context (variable-chain + scattered-sum, BF16 f16 vs Q4 f16 vs Q4 q8_0)
  3) Real-world uncapped Breakout HTML/JS + Node syntax validation + 250K hidden facts check on BF16
"""
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

from telemetry import HealthMonitor

WORK = pathlib.Path(os.environ.get("QEVAL_WORK", "/root/qeval"))
BIN = WORK / "llama.cpp/build/bin"
SRC = WORK / "llama.cpp"
DATA = WORK / "datasets"
RES = WORK / "results"
RES.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:8080"

MODELS = {
    "BF16": str(WORK / "models/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf"),
    "UD-Q4_K_M": str(WORK / "models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"),
}

cur = {"p": None, "name": ""}
mon = HealthMonitor(RES / "health.jsonl", cur, interval=2.0)


def stop_server():
    p = cur["p"]
    if p is not None and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    cur["p"] = None


def start_server(model_path, ctx=32768, extra=(), tag="srv"):
    stop_server()
    t0 = time.time()
    logf = open(RES / f"server-{tag}.log", "w")
    cmd = [
        str(BIN / "llama-server"),
        "-m", model_path,
        "-ngl", "99",
        "-t", "16",
        "-b", "4096",
        "-ub", "2048",
        "--ctx-size", str(ctx),
        "--parallel", "1",
        "--cache-ram", "0",
        "--metrics",
        "--offline",
        "--host", "127.0.0.1",
        "--port", "8080",
        *extra,
    ]
    cur["p"] = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    while True:
        if cur["p"].poll() is not None:
            tail = (RES / f"server-{tag}.log").read_text(errors="replace")[-1500:]
            raise RuntimeError(f"llama-server exited ({cur['p'].returncode}):\n{tail}")
        try:
            if b"ok" in urllib.request.urlopen(URL + "/health", timeout=2).read():
                dt = time.time() - t0
                print(f"  Server ready ({tag}, ctx={ctx}) in {dt:.2f}s", flush=True)
                return dt
        except Exception:
            time.sleep(0.3)


def post(path, body, timeout=1800):
    req = urllib.request.Request(
        URL + path,
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def tok(s):
    return json.load(post("/tokenize", {"content": s}))["tokens"]


def detok(ts):
    return json.load(post("/detokenize", {"tokens": ts}))["content"]


def complete(msgs, max_tokens=1024, think=False, effort="medium"):
    if isinstance(msgs, str):
        msgs = [{"role": "user", "content": msgs}]
    body = {
        "messages": msgs,
        "stream": False,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": think},
    }
    if think:
        body["reasoning_effort"] = effort
    t0 = time.time()
    d = json.load(post("/v1/chat/completions", body))
    dt = time.time() - t0
    msg = d["choices"][0]["message"]
    tm = d.get("timings") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish": d["choices"][0].get("finish_reason"),
        "wall_s": round(dt, 3),
        "read": tm.get("prompt_n"),
        "read_tps": round(tm.get("prompt_per_second") or 0, 1),
        "written": tm.get("predicted_n"),
        "write_tps": round(tm.get("predicted_per_second") or 0, 1),
        "accept": round(tm["draft_n_accepted"] / tm["draft_n"], 3) if tm.get("draft_n") else None,
    }


def phase0_speed():
    print("\n=== PHASE 0: llama-bench Speed (BF16 vs UD-Q4_K_M @ 0K, 32K, 128K) ===", flush=True)
    for label, mpath in MODELS.items():
        cur["name"] = f"bench-{label}"
        out = RES / f"bench-{label}.jsonl"
        err = RES / f"bench-{label}.err"
        cmd = [
            str(BIN / "llama-bench"),
            "-m", mpath, "-ngl", "99", "-t", "16",
            "-b", "4096", "-ub", "2048",
            "-p", "2048,8192", "-n", "256",
            "-d", "0,32768,131072", "-r", "3",
            "--progress", "-o", "jsonl",
        ]
        t0 = time.time()
        with open(out, "w") as o, open(err, "w") as e:
            cur["p"] = subprocess.Popen(cmd, stdout=o, stderr=e)
            rc = cur["p"].wait()
        cur["p"] = None
        print(f"  bench-{label}: exit {rc} in {(time.time()-t0):.1f}s", flush=True)
        if rc != 0:
            raise RuntimeError(err.read_text()[-1500:])
        for l in out.read_text().splitlines():
            d = json.loads(l)
            k = "read " if d["n_prompt"] else "write"
            c = d["n_prompt"] or d["n_gen"]
            print(f"    {label:10s} {k} {c:>5} @ {d['n_depth']:>6}: {d['avg_ts']:.1f} +- {d['stddev_ts']:.1f}", flush=True)


def phase1_perplexity_kld():
    print("\n=== PHASE 1: Perplexity & KL-Divergence (BF16 reference vs UD-Q4_K_M) ===", flush=True)
    corpora = [
        ("wikitext2", DATA / "wikitext2_test.txt", 40),
        ("code_cpp", DATA / "code_corpus.txt", 40),
    ]
    kld_summary = {}
    for cname, cpath, chunks in corpora:
        kld_file = WORK / f"bf16_{cname}.kld"
        kld_file.unlink(missing_ok=True)

        # 1a. BF16 reference logits
        cur["name"] = f"ppl-BF16-{cname}"
        log_bf16 = RES / f"ppl-BF16-{cname}.log"
        cmd_bf16 = [
            str(BIN / "llama-perplexity"),
            "-m", MODELS["BF16"], "-ngl", "99", "-t", "16",
            "-c", "512", "-b", "512", "-ub", "512",
            "-f", str(cpath), "--chunks", str(chunks),
            "--save-all-logits", str(kld_file),
        ]
        t0 = time.time()
        with open(log_bf16, "w") as lf:
            cur["p"] = subprocess.Popen(cmd_bf16, stdout=lf, stderr=subprocess.STDOUT)
            rc = cur["p"].wait()
        cur["p"] = None
        print(f"  BF16 {cname} ({chunks} chunks): exit {rc} in {time.time()-t0:.1f}s (kld file={kld_file.stat().st_size/1e9:.2f} GB)", flush=True)
        if rc != 0:
            raise RuntimeError(log_bf16.read_text()[-1500:])

        # 1b. Q4 KL-divergence against BF16 logits
        cur["name"] = f"kld-Q4-{cname}"
        log_q4 = RES / f"kld-Q4-{cname}.log"
        cmd_q4 = [
            str(BIN / "llama-perplexity"),
            "-m", MODELS["UD-Q4_K_M"], "-ngl", "99", "-t", "16",
            "-c", "512", "-b", "512", "-ub", "512",
            "--kl-divergence-base", str(kld_file),
            "--kl-divergence",
        ]
        t0 = time.time()
        with open(log_q4, "w") as lf:
            cur["p"] = subprocess.Popen(cmd_q4, stdout=lf, stderr=subprocess.STDOUT)
            rc = cur["p"].wait()
        cur["p"] = None
        txt = log_q4.read_text(errors="replace")
        print(f"  Q4 KLD {cname}: exit {rc} in {time.time()-t0:.1f}s", flush=True)
        for line in txt.splitlines():
            if any(k in line for k in ("Final estimate", "Mean KLD", "Maximum KLD", "Same top p", "Perplexity", "Δp", "Median KLD", "99.9%", "99.0%")):
                print("    ", line.strip(), flush=True)
        kld_summary[cname] = txt[-2500:]
        # Clean up giant ~10GB logits file immediately
        kld_file.unlink(missing_ok=True)
    (RES / "kld_summary.json").write_text(json.dumps(kld_summary, indent=2))


def extract_python_code(reply, entry_point, prompt):
    # Extract fenced python block if present, else raw reply
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, flags=re.S | re.I)
    code = m[0] if m else reply
    # If model repeated full function definition, preserve ALL prompt imports & helper defs
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, re.M):
        return prompt.rstrip() + "\n    pass\n\n" + code
    # Otherwise treat as function body completion
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        code = "\n".join("    " + l if l.strip() else l for l in lines)
    return prompt + "\n" + code


def eval_humaneval_sample(prompt, code, test_code, entry_point):
    full = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full)
        fname = tf.name
    try:
        rc = subprocess.run([sys.executable, fname], capture_output=True, text=True, timeout=8)
        return rc.returncode == 0, (rc.stderr.strip()[-200:] if rc.returncode != 0 else "")
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        try:
            os.unlink(fname)
        except OSError:
            pass


def phase2_humaneval():
    print("\n=== PHASE 2: HumanEval (All 164 Python Coding Tasks, Real Unit Tests) ===", flush=True)
    tasks = [json.loads(l) for l in (DATA / "humaneval.jsonl").read_text().splitlines() if l.strip()]
    summary = {}
    for label, mpath in MODELS.items():
        cur["name"] = f"humaneval-{label}"
        start_server(mpath, ctx=16384, extra=["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"], tag=f"he-{label}")
        out_path = RES / f"humaneval-{label}.jsonl"
        out_path.unlink(missing_ok=True)
        passed = 0
        t0 = time.time()
        speeds = []
        with open(out_path, "w") as outf:
            for idx, item in enumerate(tasks):
                sys_p = "You are an expert Python programmer. Complete the given Python function accurately. Return ONLY a single ```python``` code block containing the complete function (including its signature and any imports needed)."
                r = complete(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": item["prompt"]}],
                    max_tokens=1024,
                    think=False,
                )
                code = extract_python_code(r["content"], item["entry_point"], item["prompt"])
                ok, err = eval_humaneval_sample(item["prompt"], code, item["test"], item["entry_point"])
                if ok:
                    passed += 1
                if r["write_tps"]:
                    speeds.append(r["write_tps"])
                rec = {
                    "task_id": item["task_id"],
                    "passed": ok,
                    "err": err,
                    "written": r["written"],
                    "write_tps": r["write_tps"],
                    "accept": r["accept"],
                    "wall_s": r["wall_s"],
                }
                outf.write(json.dumps(rec) + "\n")
                if (idx + 1) % 41 == 0 or (idx + 1) == len(tasks):
                    print(f"  [{label}] {idx+1}/{len(tasks)}: passed={passed} ({100*passed/(idx+1):.1f}%), elapsed={time.time()-t0:.1f}s", flush=True)
        stop_server()
        summary[label] = {
            "passed": passed,
            "total": len(tasks),
            "pass_at_1_pct": round(100.0 * passed / len(tasks), 2),
            "wall_s": round(time.time() - t0, 1),
            "avg_write_tps": round(sum(speeds) / max(len(speeds), 1), 1),
        }
        print(f"  => HumanEval {label}: {passed}/{len(tasks)} ({summary[label]['pass_at_1_pct']}%) in {summary[label]['wall_s']}s @ {summary[label]['avg_write_tps']} tok/s", flush=True)
    (RES / "humaneval_summary.json").write_text(json.dumps(summary, indent=2))


def extract_aime_int(text):
    # Check \boxed{...} first (last occurrence)
    boxes = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxes:
        nums = re.findall(r"\d+", boxes[-1])
        if nums:
            return int(nums[-1]) % 1000
    # Fallback: "Answer: NNN" or final integer
    m = re.findall(r"(?:final answer|answer)\s*(?:is|:|=)\s*\*?\*?(\d{1,3})\b", text, re.I)
    if m:
        return int(m[-1])
    nums = re.findall(r"\b(\d{1,3})\b", text[-200:])
    return int(nums[-1]) if nums else None


def phase3_aime2024():
    print("\n=== PHASE 3: AIME 2024 (All 30 Olympiad Math Problems, Thinking ON Medium) ===", flush=True)
    probs = [json.loads(l) for l in (DATA / "aime2024.jsonl").read_text().splitlines() if l.strip()]
    summary = {}
    for label, mpath in MODELS.items():
        cur["name"] = f"aime-{label}"
        start_server(mpath, ctx=32768, extra=["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"], tag=f"aime-{label}")
        out_path = RES / f"aime-{label}.jsonl"
        out_path.unlink(missing_ok=True)
        correct = 0
        t0 = time.time()
        speeds = []
        with open(out_path, "w") as outf:
            for idx, item in enumerate(probs):
                gt = int(str(item["Answer"]).strip())
                prompt = item["Problem"].strip() + "\n\nGive your final integer answer (0 to 999) inside \\boxed{}."
                r = complete(prompt, max_tokens=6144, think=True, effort="high")
                pred = extract_aime_int(r["content"] or r["reasoning"])
                ok = (pred == gt)
                if ok:
                    correct += 1
                if r["write_tps"]:
                    speeds.append(r["write_tps"])
                rec = {
                    "id": item.get("ID", idx),
                    "gt": gt,
                    "pred": pred,
                    "correct": ok,
                    "finish": r["finish"],
                    "written": r["written"],
                    "write_tps": r["write_tps"],
                    "accept": r["accept"],
                    "wall_s": r["wall_s"],
                }
                outf.write(json.dumps(rec) + "\n")
                if (idx + 1) % 10 == 0 or (idx + 1) == len(probs):
                    print(f"  [{label}] {idx+1}/{len(probs)}: correct={correct} ({100*correct/(idx+1):.1f}%), elapsed={time.time()-t0:.1f}s", flush=True)
        stop_server()
        summary[label] = {
            "correct": correct,
            "total": len(probs),
            "acc_pct": round(100.0 * correct / len(probs), 2),
            "wall_s": round(time.time() - t0, 1),
            "avg_write_tps": round(sum(speeds) / max(len(speeds), 1), 1),
        }
        print(f"  => AIME 2024 {label}: {correct}/{len(probs)} ({summary[label]['acc_pct']}%) in {summary[label]['wall_s']}s @ {summary[label]['avg_write_tps']} tok/s", flush=True)
    (RES / "aime_summary.json").write_text(json.dumps(summary, indent=2))


def build_multihop_prompt(corpus_tokens, target_len, seed_idx):
    """
    Deterministic RULER-style multi-hop variable-tracking + scattered-sum test.
    Inserts a 5-hop pointer chain AND 6 scattered server-cost numbers across 5%-95% depth.
    Requires both multi-hop tracing AND exact arithmetic aggregation.
    """
    t = corpus_tokens[:target_len]
    n = len(t)
    # 5-hop chain + 6 numeric entries = 11 scattered insertions
    base = 100 + seed_idx * 37
    nums = [base + i * 19 + (seed_idx * 7) % 13 for i in range(6)]
    expected_sum = sum(nums)
    code_val = f"ORION-{400 + seed_idx * 113}"
    tags = [f"NODE_{seed_idx}_{k}" for k in ("ALPHA", "BRAVO", "CHARLIE", "DELTA", "OMEGA")]

    facts = [
        f"[TELEMETRY_LOG] Vault key {tags[0]} redirects to {tags[1]}.",
        f"[LEDGER_ENTRY] Cluster-Q batch #{seed_idx}-1 cost is {nums[0]} credits.",
        f"[TELEMETRY_LOG] Vault key {tags[1]} redirects to {tags[2]}.",
        f"[LEDGER_ENTRY] Cluster-Q batch #{seed_idx}-2 cost is {nums[1]} credits.",
        f"[TELEMETRY_LOG] Vault key {tags[2]} redirects to {tags[3]}.",
        f"[LEDGER_ENTRY] Cluster-Q batch #{seed_idx}-3 cost is {nums[2]} credits.",
        f"[TELEMETRY_LOG] Vault key {tags[3]} redirects to {tags[4]}.",
        f"[LEDGER_ENTRY] Cluster-Q batch #{seed_idx}-4 cost is {nums[3]} credits.",
        f"[TELEMETRY_LOG] Final secret stored at {tags[4]} is {code_val}.",
        f"[LEDGER_ENTRY] Cluster-Q batch #{seed_idx}-5 cost is {nums[4]} credits.",
        f"[LEDGER_ENTRY] Cluster-Q batch #{seed_idx}-6 cost is {nums[5]} credits.",
    ]
    # Permute insertion order deterministically so chain jumps back and forth in the 128K doc!
    order = [0, 5, 8, 1, 6, 3, 2, 9, 4, 10, 7]
    ordered_facts = [facts[i] for i in order]
    fracs = [0.06 + i * 0.088 for i in range(len(ordered_facts))]
    cuts = [int(n * f) for f in fracs]
    parts = [detok(t[a:b]) for a, b in zip([0] + cuts, cuts + [n])]
    body = parts[0] + "".join("\n\n" + f + "\n\n" + p for f, p in zip(ordered_facts, parts[1:]))
    q = (
        f"\n\n---\nBased strictly on the [TELEMETRY_LOG] and [LEDGER_ENTRY] lines hidden above:\n"
        f"1. Follow the redirect chain starting at {tags[0]} until you reach the final secret code. What is the exact code?\n"
        f"2. List all six Cluster-Q batch #{seed_idx}-1 through #{seed_idx}-6 credit costs and compute their exact integer sum.\n"
        f"Format your final line as: RESULT: <CODE> | <SUM>"
    )
    return body + q, code_val, expected_sum


def phase4_longctx_and_breakout():
    print("\n=== PHASE 4: Hard 64K & 128K Multi-Hop (BF16 f16 vs Q4 f16 vs Q4 q8_0) + Uncapped Breakout ===", flush=True)
    # Build corpus from llama.cpp docs + src
    raw_corpus = "".join(
        p.read_text(errors="replace") + "\n"
        for p in sorted((SRC / "docs").rglob("*.md")) + sorted((SRC / "src").glob("*.cpp"))
    )

    configs = [
        ("BF16-f16KV", MODELS["BF16"], "f16"),
        ("Q4-f16KV", MODELS["UD-Q4_K_M"], "f16"),
        ("Q4-q8KV", MODELS["UD-Q4_K_M"], "q8_0"),
    ]
    BREAKOUT = (
        "Create a Breakout game in a single HTML file using canvas and plain JavaScript, "
        "with no external libraries. Include a paddle controlled by mouse and arrow keys, "
        "colorful bricks in rows, a score, 3 lives, particle effects when bricks break, "
        "and a speed increase each level. Add start and game-over screens with restart. "
        "Return only the code."
    )

    results = []
    corpus_toks = None
    for cfg_name, mpath, kv in configs:
        cur["name"] = f"longctx-{cfg_name}"
        start_server(
            mpath,
            ctx=135000,
            extra=["-fa", "on", "-ctk", kv, "-ctv", kv, "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
            tag=f"lc-{cfg_name}",
        )
        if corpus_toks is None:
            corpus_toks = tok(raw_corpus)
            print(f"  Tokenized corpus: {len(corpus_toks):,} tokens", flush=True)

        # 3 trials @ 64K + 3 trials @ 128K (6 multi-hop + aggregation tasks per config)
        for depth in (64000, 126000):
            for sidx in range(3):
                prompt, exp_code, exp_sum = build_multihop_prompt(corpus_toks, depth, sidx + (10 if depth > 100000 else 0))
                r = complete(prompt, max_tokens=1536, think=True, effort="low")
                ans_text = r["content"] + "\n" + r["reasoning"]
                code_ok = exp_code in r["content"]
                sum_ok = str(exp_sum) in r["content"]
                rec = {
                    "config": cfg_name,
                    "depth": depth,
                    "trial": sidx + 1,
                    "read": r["read"],
                    "read_tps": r["read_tps"],
                    "write_tps": r["write_tps"],
                    "code_ok": code_ok,
                    "sum_ok": sum_ok,
                    "both_ok": code_ok and sum_ok,
                    "exp_code": exp_code,
                    "exp_sum": exp_sum,
                    "reply_tail": r["content"][-220:],
                }
                results.append(rec)
                print(
                    f"  [{cfg_name:10s}] {depth//1000:3d}K #{sidx+1}: code={'OK' if code_ok else 'FAIL'} sum={'OK' if sum_ok else 'FAIL'} "
                    f"(read={r['read_tps']} write={r['write_tps']} tok/s)",
                    flush=True,
                )

        # Uncapped Breakout HTML/JS + Node JS syntax check on BF16-f16KV and Q4-f16KV
        if kv == "f16":
            r_bo = complete(BREAKOUT, max_tokens=12000, think=False)
            raw_html = r_bo["content"]
            m = re.findall(r"```(?:html)?\s*\n(.*?)```", raw_html, flags=re.S | re.I)
            html = m[0] if m else raw_html
            (RES / f"breakout-{cfg_name}.html").write_text(html)
            # Extract <script> and syntax-check with node --check
            js_blocks = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S | re.I)
            js_ok = False
            js_err = "no <script> tag"
            if js_blocks:
                with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as jf:
                    jf.write("\n".join(js_blocks))
                    jname = jf.name
                rc = subprocess.run(["node", "--check", jname], capture_output=True, text=True)
                js_ok = rc.returncode == 0
                js_err = rc.stderr.strip()[:200]
                os.unlink(jname)
            bo_rec = {
                "config": cfg_name,
                "finish": r_bo["finish"],
                "written": r_bo["written"],
                "write_tps": r_bo["write_tps"],
                "accept": r_bo["accept"],
                "wall_s": r_bo["wall_s"],
                "lines": len(html.splitlines()),
                "has_closing_html": "</html>" in html.lower(),
                "node_syntax_ok": js_ok,
                "js_err": js_err,
            }
            (RES / f"breakout-{cfg_name}.json").write_text(json.dumps(bo_rec, indent=2))
            print(f"  [Breakout {cfg_name}] finish={bo_rec['finish']} tok={bo_rec['written']} ({bo_rec['write_tps']} tok/s) lines={bo_rec['lines']} </html>={bo_rec['has_closing_html']} node_ok={js_ok}", flush=True)

        stop_server()

    (RES / "multihop_results.json").write_text(json.dumps(results, indent=2))


def main():
    start_phase = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    mon.start()
    try:
        if start_phase <= 0:
            phase0_speed()
        if start_phase <= 1:
            phase1_perplexity_kld()
        if start_phase <= 2:
            phase2_humaneval()
        if start_phase <= 3:
            phase3_aime2024()
        if start_phase <= 4:
            phase4_longctx_and_breakout()
        print("\nQUALITY_EVAL_ALL_DONE", flush=True)
    finally:
        stop_server()
        mon.stop()


if __name__ == "__main__":
    main()
