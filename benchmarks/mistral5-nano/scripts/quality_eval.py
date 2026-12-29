#!/usr/bin/env python3
"""
Track A: Objective Quality Shootout for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).

Fixes EVERY flaw identified in our Dec 17 Qwen 4 harness:
  1. Uses Mistral 5 Nano's official sampling contract (temp=1.0, top_p=1.0,
     min_p=0.005, zero repetition penalty) for thinking evaluations.
  2. Uses real reasoning budgets (AIME max_tokens=32768; HumanEval max_tokens=8192;
     Multi-Hop max_tokens=4096; Breakout max_tokens=16384) — never truncates at 6K.
  3. Runs AIME 2024 as avg@3 across 3 fixed seeds (42, 43, 44) to bound sampling noise.
  4. Grades strictly from final `message.content` (NEVER regex-scrapes stray digits
     out of an unfinished `reasoning_content` trace).
  5. Always separates outcomes explicitly:
       correct / wrong_finished / truncated_max_tokens / parse_missing / error
     and writes full raw outputs for every non-passing trial.

Works identically against any running OpenAI-compatible server:
  Strata (`ncx serve`), NInfer (`ninfer-serve`), Basalt (`basalt serve`),
  llama.cpp (`llama-server`), LookAtMyQuant (`lamq serve`), vLLM, or MLX.
"""
import argparse
import array
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from client import EngineClient
from telemetry import HealthMonitor


def load_corpus_tokens(data_dir):
    arr = array.array("I")
    p = pathlib.Path(data_dir) / "longctx_tokens.u32"
    with open(p, "rb") as f:
        arr.frombytes(f.read())
    return arr


def load_tokenizer(data_dir):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(pathlib.Path(data_dir) / "tokenizer.json"))
    return tok.compile() if hasattr(tok, "compile") else tok


def extract_python_code(reply, entry_point, prompt):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, flags=re.S | re.I)
    code = m[-1] if m else reply
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, re.M):
        return prompt.rstrip() + "\n    pass\n\n" + code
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
        rc = subprocess.run([sys.executable, fname], capture_output=True, text=True, timeout=10)
        return rc.returncode == 0, (rc.stderr.strip()[-250:] if rc.returncode != 0 else "")
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        try:
            os.unlink(fname)
        except OSError:
            pass


def extract_aime_final_int(content):
    """
    Strictly grade the FINAL answer from `content` only (never unfinished reasoning).
    Accepts \\boxed{NNN} (last occurrence) or explicit 'Final Answer: NNN'.
    Returns (int_or_None, source_tag).
    """
    if not content or not content.strip():
        return None, "empty_content"

    # Handle nested braces inside \boxed{...} cleanly by matching balanced braces
    boxes = []
    idx = 0
    while True:
        pos = content.find(r"\boxed{", idx)
        if pos == -1:
            break
        depth = 0
        start = pos + len(r"\boxed{")
        i = start
        while i < len(content):
            if content[i] == "{":
                depth += 1
            elif content[i] == "}":
                if depth == 0:
                    boxes.append(content[start:i])
                    break
                depth -= 1
            i += 1
        idx = i + 1

    if boxes:
        raw = boxes[-1].replace(",", "").strip()
        nums = re.findall(r"-?\d+", raw)
        if nums:
            return int(nums[-1]), "boxed"

    m = re.findall(
        r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|:|=)\s*\*?\*?\$?(-?\d{1,4})\$?\*?\*?",
        content,
        re.I,
    )
    if m:
        return int(m[-1]), "explicit_answer"

    # If the entire content is just a single clean integer (e.g., "042" or "42.")
    clean = content.strip().strip("$.*`")
    if re.fullmatch(r"\d{1,3}", clean):
        return int(clean), "bare_int"

    return None, "parse_missing"


def run_humaneval(client, data_dir, out_dir, label, effort="low", max_tokens=8192, temp=1.0, seed=42, limit=None):
    print(f"\n=== HumanEval (164 tasks, effort={effort}, temp={temp}, max_tokens={max_tokens}) [{label}] ===", flush=True)
    tasks = [json.loads(l) for l in (data_dir / "humaneval.jsonl").read_text().splitlines() if l.strip()]
    if limit:
        tasks = tasks[:limit]

    out_path = out_dir / f"humaneval-{label}.jsonl"
    fail_path = out_dir / f"humaneval-{label}-failures.jsonl"
    out_path.unlink(missing_ok=True)
    fail_path.unlink(missing_ok=True)

    counts = {"passed": 0, "wrong_finished": 0, "truncated_max_tokens": 0, "timeout": 0, "error": 0}
    speeds = []
    t0 = time.time()
    sys_p = (
        "You are an expert Python programmer. Complete the given Python function accurately. "
        "Return ONLY a single ```python``` code block containing the complete function "
        "(including its signature and any imports needed)."
    )

    with open(out_path, "w") as outf, open(fail_path, "w") as failf:
        for idx, item in enumerate(tasks):
            try:
                r = client.chat(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": item["prompt"]}],
                    max_tokens=max_tokens,
                    reasoning_effort=effort,
                    temperature=temp,
                    top_p=1.0,
                    min_p=0.005,
                    seed=seed,
                    stream=True,
                    cold_nonce=False,
                    cache_prompt=False,
                )
                truncated = r["finish"] == "length"
                code = extract_python_code(r["content"], item["entry_point"], item["prompt"])
                ok, err = eval_humaneval_sample(item["prompt"], code, item["test"], item["entry_point"])

                if ok:
                    status = "passed"
                elif truncated:
                    status = "truncated_max_tokens"
                elif err == "TIMEOUT":
                    status = "timeout"
                else:
                    status = "wrong_finished"
                counts[status] += 1
                if r["write_tps"]:
                    speeds.append(r["write_tps"])

                rec = {
                    "task_id": item["task_id"],
                    "status": status,
                    "passed": ok,
                    "finish": r["finish"],
                    "err": err,
                    "written_n": r["written_n"],
                    "write_tps": r["write_tps"],
                    "accept_rate": r["accept_rate"],
                    "wall_s": r["wall_s"],
                }
                outf.write(json.dumps(rec) + "\n")
                outf.flush()
                if not ok:
                    failf.write(json.dumps({**rec, "content": r["content"], "reasoning": r["reasoning"]}) + "\n")
                    failf.flush()
            except Exception as e:
                counts["error"] += 1
                rec = {"task_id": item["task_id"], "status": "error", "passed": False, "err": str(e)}
                outf.write(json.dumps(rec) + "\n")
                failf.write(json.dumps(rec) + "\n")

            if (idx + 1) % 20 == 0 or (idx + 1) == len(tasks):
                print(
                    f"  [{label}] {idx+1}/{len(tasks)}: pass={counts['passed']} "
                    f"({100*counts['passed']/(idx+1):.1f}%) wrong={counts['wrong_finished']} "
                    f"trunc={counts['truncated_max_tokens']} err={counts['error']} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

    summary = {
        "label": label,
        "total": len(tasks),
        "effort": effort,
        "temperature": temp,
        "max_tokens": max_tokens,
        "seed": seed,
        **counts,
        "pass_at_1_pct": round(100.0 * counts["passed"] / len(tasks), 2),
        "avg_write_tps": round(sum(speeds) / max(len(speeds), 1), 1),
        "wall_s": round(time.time() - t0, 1),
    }
    (out_dir / f"humaneval-{label}-summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  => HumanEval [{label}]: {json.dumps(summary)}", flush=True)
    return summary


def run_aime2024(client, data_dir, out_dir, label, effort="high", max_tokens=32768, seeds=(42, 43, 44), limit=None):
    print(
        f"\n=== AIME 2024 (30 probs x {len(seeds)} seeds avg@{len(seeds)}, effort={effort}, "
        f"temp=1.0, top_p=1.0, min_p=0.005, max_tokens={max_tokens}) [{label}] ===",
        flush=True,
    )
    probs = [json.loads(l) for l in (data_dir / "aime2024.jsonl").read_text().splitlines() if l.strip()]
    if limit:
        probs = probs[:limit]

    out_path = out_dir / f"aime2024-{label}.jsonl"
    fail_path = out_dir / f"aime2024-{label}-failures.jsonl"
    out_path.unlink(missing_ok=True)
    fail_path.unlink(missing_ok=True)

    per_seed = {}
    all_counts = {"correct": 0, "wrong_finished": 0, "truncated_max_tokens": 0, "parse_missing": 0, "error": 0}
    speeds = []
    tokens_used = []
    t0 = time.time()

    with open(out_path, "w") as outf, open(fail_path, "w") as failf:
        for seed in seeds:
            sc = {"correct": 0, "wrong_finished": 0, "truncated_max_tokens": 0, "parse_missing": 0, "error": 0}
            for idx, item in enumerate(probs):
                gt = int(str(item["Answer"]).strip())
                prompt = item["Problem"].strip() + "\n\nGive your final integer answer (0 to 999) inside \\boxed{}."
                try:
                    r = client.chat(
                        prompt,
                        max_tokens=max_tokens,
                        reasoning_effort=effort,
                        temperature=1.0,
                        top_p=1.0,
                        min_p=0.005,
                        seed=seed,
                        stream=True,
                        cold_nonce=False,
                        cache_prompt=False,
                    )
                    truncated = r["finish"] == "length"
                    pred, parse_src = extract_aime_final_int(r["content"])
                    if truncated:
                        # Never credit or disguise a truncated run as finished
                        status = "truncated_max_tokens"
                        ok = False
                    elif pred is None:
                        status = "parse_missing"
                        ok = False
                    elif pred == gt:
                        status = "correct"
                        ok = True
                    else:
                        status = "wrong_finished"
                        ok = False

                    sc[status] += 1
                    all_counts[status] += 1
                    if r["write_tps"]:
                        speeds.append(r["write_tps"])
                    if r["written_n"]:
                        tokens_used.append(r["written_n"])

                    rec = {
                        "seed": seed,
                        "id": item.get("ID", idx),
                        "gt": gt,
                        "pred": pred,
                        "parse_src": parse_src,
                        "status": status,
                        "correct": ok,
                        "finish": r["finish"],
                        "written_n": r["written_n"],
                        "write_tps": r["write_tps"],
                        "accept_rate": r["accept_rate"],
                        "wall_s": r["wall_s"],
                    }
                    outf.write(json.dumps(rec) + "\n")
                    outf.flush()
                    if not ok:
                        failf.write(json.dumps({**rec, "content": r["content"], "reasoning": r["reasoning"]}) + "\n")
                        failf.flush()
                except Exception as e:
                    sc["error"] += 1
                    all_counts["error"] += 1
                    rec = {"seed": seed, "id": item.get("ID", idx), "gt": gt, "status": "error", "correct": False, "err": str(e)}
                    outf.write(json.dumps(rec) + "\n")
                    failf.write(json.dumps(rec) + "\n")

                if (idx + 1) % 10 == 0 or (idx + 1) == len(probs):
                    print(
                        f"  [{label} seed={seed}] {idx+1}/{len(probs)}: correct={sc['correct']} "
                        f"wrong={sc['wrong_finished']} trunc={sc['truncated_max_tokens']} "
                        f"missing={sc['parse_missing']} ({time.time()-t0:.0f}s)",
                        flush=True,
                    )
            per_seed[str(seed)] = {**sc, "acc_pct": round(100.0 * sc["correct"] / len(probs), 2)}

    total_trials = len(probs) * len(seeds)
    summary = {
        "label": label,
        "problems": len(probs),
        "seeds": list(seeds),
        "total_trials": total_trials,
        "effort": effort,
        "max_tokens": max_tokens,
        "sampling": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
        **all_counts,
        "avg_at_k_pct": round(100.0 * all_counts["correct"] / total_trials, 2),
        "per_seed": per_seed,
        "avg_tokens": round(sum(tokens_used) / max(len(tokens_used), 1), 1),
        "max_tokens_seen": max(tokens_used) if tokens_used else 0,
        "avg_write_tps": round(sum(speeds) / max(len(speeds), 1), 1),
        "wall_s": round(time.time() - t0, 1),
    }
    (out_dir / f"aime2024-{label}-summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  => AIME 2024 [{label}]: avg@{len(seeds)} = {summary['avg_at_k_pct']}% | {all_counts}", flush=True)
    return summary


def build_multihop_prompt(tok, corpus_tokens, target_len, seed_idx):
    """5-hop redirect chain + 6 scattered ledger numbers across 6%-94% of the prompt."""
    if len(corpus_tokens) < target_len:
        raise ValueError(f"Corpus has {len(corpus_tokens)} tokens, need {target_len}")
    t = corpus_tokens[:target_len]
    n = len(t)
    base = 100 + seed_idx * 37
    nums = [base + i * 19 + (seed_idx * 7) % 13 for i in range(6)]
    expected_sum = sum(nums)
    code_val = f"ORION-{400 + seed_idx * 113}"
    tags = [f"NODE_{seed_idx}_{k}" for k in ("ALPHA", "BRAVO", "CHARLIE", "DELTA", "OMEGA")]

    facts = [
        f"[TELEMETRY_LOG] Vault key {tags[0]} redirects to {tags[1]}.",
        f"[LEDGER_ENTRY] Cluster-M batch #{seed_idx}-1 cost is {nums[0]} credits.",
        f"[TELEMETRY_LOG] Vault key {tags[1]} redirects to {tags[2]}.",
        f"[LEDGER_ENTRY] Cluster-M batch #{seed_idx}-2 cost is {nums[1]} credits.",
        f"[TELEMETRY_LOG] Vault key {tags[2]} redirects to {tags[3]}.",
        f"[LEDGER_ENTRY] Cluster-M batch #{seed_idx}-3 cost is {nums[2]} credits.",
        f"[TELEMETRY_LOG] Vault key {tags[3]} redirects to {tags[4]}.",
        f"[LEDGER_ENTRY] Cluster-M batch #{seed_idx}-4 cost is {nums[3]} credits.",
        f"[TELEMETRY_LOG] Final secret stored at {tags[4]} is {code_val}.",
        f"[LEDGER_ENTRY] Cluster-M batch #{seed_idx}-5 cost is {nums[4]} credits.",
        f"[LEDGER_ENTRY] Cluster-M batch #{seed_idx}-6 cost is {nums[5]} credits.",
    ]
    order = [0, 5, 8, 1, 6, 3, 2, 9, 4, 10, 7]
    ordered_facts = [facts[i] for i in order]
    fracs = [0.06 + i * 0.088 for i in range(len(ordered_facts))]
    cuts = [int(n * f) for f in fracs]
    parts = [tok.decode(t[a:b].tolist()) for a, b in zip([0] + cuts, cuts + [n])]
    body = parts[0] + "".join("\n\n" + f + "\n\n" + p for f, p in zip(ordered_facts, parts[1:]))
    q = (
        f"\n\n---\nBased strictly on the [TELEMETRY_LOG] and [LEDGER_ENTRY] lines hidden above:\n"
        f"1. Follow the redirect chain starting at {tags[0]} until you reach the final secret code. What is the exact code?\n"
        f"2. List all six Cluster-M batch #{seed_idx}-1 through #{seed_idx}-6 credit costs and compute their exact integer sum.\n"
        f"Format your final line as: RESULT: <CODE> | <SUM>"
    )
    return body + q, code_val, expected_sum


def run_multihop(client, data_dir, out_dir, label, depths=(64000, 128000, 256000), trials=3, effort="low", max_tokens=4096):
    print(f"\n=== Long-Context Multi-Hop ({depths}, {trials} trials/depth, effort={effort}) [{label}] ===", flush=True)
    tok = load_tokenizer(data_dir)
    corpus = load_corpus_tokens(data_dir)
    out_path = out_dir / f"multihop-{label}.jsonl"
    out_path.unlink(missing_ok=True)
    records = []

    with open(out_path, "w") as outf:
        for d_i, depth in enumerate(depths):
            for sidx in range(trials):
                seed_idx = d_i * 10 + sidx
                prompt, exp_code, exp_sum = build_multihop_prompt(tok, corpus, depth, seed_idx)
                try:
                    r = client.chat(
                        prompt,
                        max_tokens=max_tokens,
                        reasoning_effort=effort,
                        temperature=1.0,
                        top_p=1.0,
                        min_p=0.005,
                        seed=42 + sidx,
                        stream=True,
                        cold_nonce=True,
                        cache_prompt=False,
                    )
                    truncated = r["finish"] == "length"
                    code_ok = (not truncated) and (exp_code in r["content"])
                    sum_ok = (not truncated) and (str(exp_sum) in r["content"])
                    rec = {
                        "label": label,
                        "depth": depth,
                        "trial": sidx + 1,
                        "prompt_n": r["prompt_n"],
                        "read_tps": r["read_tps"],
                        "write_tps": r["write_tps"],
                        "ttft_s": r["ttft_s"],
                        "finish": r["finish"],
                        "truncated": truncated,
                        "code_ok": code_ok,
                        "sum_ok": sum_ok,
                        "both_ok": code_ok and sum_ok,
                        "exp_code": exp_code,
                        "exp_sum": exp_sum,
                        "reply_tail": r["content"][-300:],
                    }
                except Exception as e:
                    rec = {
                        "label": label,
                        "depth": depth,
                        "trial": sidx + 1,
                        "both_ok": False,
                        "error": str(e),
                    }
                records.append(rec)
                outf.write(json.dumps(rec) + "\n")
                outf.flush()
                print(
                    f"  [{label}] {depth//1000:>4d}K #{sidx+1}: both={rec.get('both_ok')} "
                    f"trunc={rec.get('truncated')} read={rec.get('read_tps')} write={rec.get('write_tps')} "
                    f"ttft={rec.get('ttft_s')}s",
                    flush=True,
                )

    summary = {
        "label": label,
        "passed": sum(1 for r in records if r.get("both_ok")),
        "total": len(records),
        "truncated": sum(1 for r in records if r.get("truncated")),
        "by_depth": {
            str(d): {
                "passed": sum(1 for r in records if r["depth"] == d and r.get("both_ok")),
                "total": sum(1 for r in records if r["depth"] == d),
            }
            for d in depths
        },
    }
    (out_dir / f"multihop-{label}-summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  => Multi-Hop [{label}]: {json.dumps(summary)}", flush=True)
    return summary


def run_breakout(client, out_dir, label, effort="low", max_tokens=16384):
    print(f"\n=== Uncapped Breakout HTML/JS (effort={effort}, max_tokens={max_tokens}) [{label}] ===", flush=True)
    BREAKOUT = (
        "Create a Breakout game in a single HTML file using canvas and plain JavaScript, "
        "with no external libraries. Include a paddle controlled by mouse and arrow keys, "
        "colorful bricks in rows, a score, 3 lives, particle effects when bricks break, "
        "and a speed increase each level. Add start and game-over screens with restart. "
        "Return only the code."
    )
    r = client.chat(
        BREAKOUT,
        max_tokens=max_tokens,
        reasoning_effort=effort,
        temperature=1.0,
        top_p=1.0,
        min_p=0.005,
        seed=42,
        stream=True,
        cold_nonce=True,
        cache_prompt=False,
    )
    raw = r["content"]
    m = re.findall(r"```(?:html)?\s*\n(.*?)```", raw, flags=re.S | re.I)
    html = m[-1] if m else raw
    (out_dir / f"breakout-{label}.html").write_text(html)

    js_blocks = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S | re.I)
    js_ok = False
    js_err = "no <script> tag"
    if js_blocks:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as jf:
            jf.write("\n".join(js_blocks))
            jname = jf.name
        try:
            rc = subprocess.run(["node", "--check", jname], capture_output=True, text=True)
            js_ok = rc.returncode == 0
            js_err = rc.stderr.strip()[:250]
        except FileNotFoundError:
            js_err = "node not installed"
        finally:
            os.unlink(jname)

    rec = {
        "label": label,
        "finish": r["finish"],
        "truncated": r["finish"] == "length",
        "written_n": r["written_n"],
        "write_tps": r["write_tps"],
        "accept_rate": r["accept_rate"],
        "wall_s": r["wall_s"],
        "lines": len(html.splitlines()),
        "has_closing_html": "</html>" in html.lower(),
        "node_syntax_ok": js_ok,
        "js_err": js_err,
    }
    (out_dir / f"breakout-{label}-summary.json").write_text(json.dumps(rec, indent=2))
    print(f"  => Breakout [{label}]: {json.dumps(rec)}", flush=True)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--engine", default="strata", choices=["strata", "ninfer", "basalt", "llama", "lamq", "vllm", "mlx"])
    p.add_argument("--model", default="default")
    p.add_argument("--label", required=True)
    p.add_argument("--data-dir", default="datasets")
    p.add_argument("--out-dir", default="results/quality")
    p.add_argument("--phases", default="humaneval,aime,multihop,breakout")
    p.add_argument("--he-effort", default="low")
    p.add_argument("--he-temp", type=float, default=1.0)
    p.add_argument("--he-max-tokens", type=int, default=8192)
    p.add_argument("--aime-effort", default="high")
    p.add_argument("--aime-max-tokens", type=int, default=32768)
    p.add_argument("--aime-seeds", default="42,43,44")
    p.add_argument("--multihop-depths", default="64000,128000,256000")
    p.add_argument("--multihop-trials", type=int, default=3)
    p.add_argument("--limit", type=int, default=None, help="Optional problem limit for quick smoke tests")
    p.add_argument("--no-telemetry", action="store_true")
    args = p.parse_args()

    data_dir = pathlib.Path(args.data_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = EngineClient(base_url=args.url, engine=args.engine, model=args.model)
    client.wait_ready(timeout=60)

    cur = {"p": None, "name": f"quality-{args.label}"}
    mon = None
    if not args.no_telemetry:
        mon = HealthMonitor(out_dir / f"telemetry-{args.label}.jsonl", cur, interval=2.0)
        mon.start()

    phases = [x.strip() for x in args.phases.split(",") if x.strip()]
    seeds = tuple(int(s) for s in args.aime_seeds.split(",") if s.strip())
    depths = tuple(int(d) for d in args.multihop_depths.split(",") if d.strip())
    all_summary = {"label": args.label, "engine": args.engine, "results": {}}

    try:
        if "humaneval" in phases:
            cur["name"] = f"humaneval-{args.label}"
            all_summary["results"]["humaneval"] = run_humaneval(
                client, data_dir, out_dir, args.label,
                effort=args.he_effort, max_tokens=args.he_max_tokens, temp=args.he_temp, limit=args.limit,
            )
        if "aime" in phases:
            cur["name"] = f"aime-{args.label}"
            all_summary["results"]["aime2024"] = run_aime2024(
                client, data_dir, out_dir, args.label,
                effort=args.aime_effort, max_tokens=args.aime_max_tokens, seeds=seeds, limit=args.limit,
            )
        if "multihop" in phases:
            cur["name"] = f"multihop-{args.label}"
            all_summary["results"]["multihop"] = run_multihop(
                client, data_dir, out_dir, args.label,
                depths=depths, trials=args.multihop_trials,
            )
        if "breakout" in phases:
            cur["name"] = f"breakout-{args.label}"
            all_summary["results"]["breakout"] = run_breakout(client, out_dir, args.label)
    finally:
        if mon:
            mon.stop()

    (out_dir / f"quality-{args.label}-summary.json").write_text(json.dumps(all_summary, indent=2))
    print(f"\nQUALITY_EVAL_DONE [{args.label}]", flush=True)


if __name__ == "__main__":
    main()
