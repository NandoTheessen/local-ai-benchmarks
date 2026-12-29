#!/usr/bin/env python3
"""
Track 1: Objective Accuracy Shootout on 32 GB / 48 GB GPU pod.
Compares:
  1) Strata Compact v3 (15.26 GB, QAT v3, PLE-Q4, int8 KV, MTP on)
  2) Strata Compact v2 (11.49 GB, QAT v2, PLE-Q4, int8 KV, MTP on)
  3) Strata Balanced v3 (24.87 GB, QAT v3, PLE-Q4, int8 KV, MTP on)
  4) llama.cpp UD-Q4_K_M (dd3417bdc, 23.66 GB + 11.52 GB PLE, f16 KV, MTP 3) — clean fixed-harness baseline!

Evaluations (ALL forensic audit bugs fixed):
  - HumanEval (all 164 Python tasks, real unit tests, temp=0, max_tokens=4096, saves finish_reason & raw content)
  - AIME 2024 (all 30 math problems, avg@3 seeds [42,43,44], official Qwen4 thinking settings:
      temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0, effort=high, max_tokens=32768,
      STRICT content-only \\boxed{} grading, separates correct / wrong(stop) / truncated(length))
  - Hard 64K & 126K Multi-Hop (random non-patterned 6 integers + 5-hop pointer chain, 6 trials/model,
      official thinking settings effort=low, max_tokens=4096, strict RESULT parser + all 6 numbers checked)
  - Uncapped Breakout HTML/JS (exact 93-tok prompt, temp=0, max_tokens=16384, node --check + </html>)
"""
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import tempfile
import time

from strata_harness import (
    BREAKOUT_PROMPT,
    chat_stream,
    detect_threads,
    detokenize_tokens,
    start_llama_server,
    start_strata_server,
    stop_all_servers,
    tokenize_text,
    warmup_server,
)
from telemetry import HealthMonitor, collect_host_fingerprint

WORK = pathlib.Path(os.environ.get("BENCH_WORK", "/root/strata_bench"))
DATA = WORK / "datasets"
RES = WORK / "results"
RES.mkdir(parents=True, exist_ok=True)
LLAMA_SRC = WORK / "llama.cpp"
M_Q4KM = str(WORK / "models/unsloth/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")

cur = {"p": None, "pid": None, "name": ""}
mon = HealthMonitor(RES / "health.jsonl", cur, interval=2.0)

# Official Qwen4 / Strata thinking sampling parameters
THINK_SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0)
AIME_SEEDS = [42, 43, 44]

MODELS = [
    ("strata_compact_v3", "strata", "compact_v3"),
    ("strata_compact_v2", "strata", "compact_v2"),
    ("strata_balanced_v3", "strata", "balanced_v3"),
    ("llama_ud_q4_k_m", "llama", M_Q4KM),
]


def start_model(label, engine, spec, ctx, threads, tag):
    if engine == "strata":
        start_strata_server(WORK, RES, cur, spec, ctx=ctx, mtp="on", kv="int8", tag=f"{label}-{tag}")
    else:
        start_llama_server(
            WORK, RES, cur, spec, threads=threads, ctx=ctx,
            extra=["-b", "4096", "-ub", "2048", "-fa", "on", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
            tag=f"{label}-{tag}",
        )
    warmup_server()


def extract_python_code(reply, entry_point, prompt):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, flags=re.S | re.I)
    code = m[0] if m else reply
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
        rc = subprocess.run([sys.executable, fname], capture_output=True, text=True, timeout=8)
        return rc.returncode == 0, (rc.stderr.strip()[-250:] if rc.returncode != 0 else "")
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        try:
            os.unlink(fname)
        except OSError:
            pass


def extract_aime_strict(content: str):
    """
    STRICT content-only AIME integer extractor (0..999).
    NEVER falls back to unfinished reasoning_content!
    """
    if not content or not content.strip():
        return None
    boxes = re.findall(r"\\boxed\{([^{}]+)\}", content)
    if boxes:
        cleaned = boxes[-1].replace(",", "").strip()
        nums = re.findall(r"\d+", cleaned)
        if nums:
            val = int(nums[-1])
            return val if 0 <= val <= 999 else None
    m = re.findall(r"(?:final answer|answer)\s*(?:is|:|=)\s*\*?\*?\$?(\d{1,3})\$?\*?\*?\b", content, re.I)
    if m:
        return int(m[-1])
    return None


def build_multihop_prompt(corpus_tokens, target_len, seed_idx):
    """
    Non-patterned random 6-integer scattered-sum + 5-hop pointer chain (fixes Audit M3).
    """
    t = corpus_tokens[:target_len]
    n = len(t)
    rng = random.Random(10000 + seed_idx * 97 + target_len)
    nums = rng.sample(range(113, 987), 6)
    expected_sum = sum(nums)
    code_val = f"ORION-{rng.randint(1000, 9999)}"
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
    order = [0, 5, 8, 1, 6, 3, 2, 9, 4, 10, 7]
    ordered_facts = [facts[i] for i in order]
    fracs = [0.06 + i * 0.088 for i in range(len(ordered_facts))]
    cuts = [int(n * f) for f in fracs]
    parts = [detokenize_tokens(t[a:b]) for a, b in zip([0] + cuts, cuts + [n])]
    body = parts[0] + "".join("\n\n" + f + "\n\n" + p for f, p in zip(ordered_facts, parts[1:]))
    q = (
        f"\n\n---\nBased strictly on the [TELEMETRY_LOG] and [LEDGER_ENTRY] lines hidden above:\n"
        f"1. Follow the redirect chain starting at {tags[0]} until you reach the final secret code. What is the exact code?\n"
        f"2. List all six Cluster-Q batch #{seed_idx}-1 through #{seed_idx}-6 credit costs and compute their exact integer sum.\n"
        f"Format your final line strictly as: RESULT: <CODE> | <SUM>"
    )
    return body + q, code_val, expected_sum, nums


def run_humaneval_for(label, engine, spec, threads):
    print(f"\n=== HumanEval (164 tasks, temp=0, max_tokens=4096): {label} ===", flush=True)
    tasks = [json.loads(l) for l in (DATA / "humaneval.jsonl").read_text().splitlines() if l.strip()]
    cur["name"] = f"humaneval-{label}"
    start_model(label, engine, spec, ctx=16384, threads=threads, tag="he")
    out_path = RES / f"humaneval-{label}.jsonl"
    out_path.unlink(missing_ok=True)
    passed = 0
    truncated = 0
    tot_written = 0
    tot_pred_ms = 0.0
    speeds = []
    t0 = time.time()
    sys_p = (
        "You are an expert Python programmer. Complete the given Python function accurately. "
        "Return ONLY a single ```python``` code block containing the complete function "
        "(including its signature and any imports needed)."
    )
    with open(out_path, "w") as outf:
        for idx, item in enumerate(tasks):
            r = chat_stream(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": item["prompt"]}],
                max_tokens=4096, think=False, temperature=0.0, seed=42, cache_bust=True,
            )
            code = extract_python_code(r["content"], item["entry_point"], item["prompt"])
            ok, err = eval_humaneval_sample(item["prompt"], code, item["test"], item["entry_point"])
            if ok:
                passed += 1
            if r["finish"] == "length":
                truncated += 1
            tot_written += r["written"] or 0
            tot_pred_ms += r["predicted_ms"] or (r["wall_s"] * 1000.0)
            if r["write_tps"]:
                speeds.append(r["write_tps"])
            rec = {
                "task_id": item["task_id"],
                "passed": ok,
                "finish": r["finish"],
                "err": err,
                "written": r["written"],
                "write_tps": r["write_tps"],
                "accept_pct": r["accept_pct"],
                "wall_s": r["wall_s"],
                "cache_n": r["cache_n"],
                "content": r["content"][:4000],
            }
            outf.write(json.dumps(rec) + "\n")
            if (idx + 1) % 41 == 0 or (idx + 1) == len(tasks):
                print(f"  [{label}] {idx+1}/{len(tasks)}: passed={passed} ({100*passed/(idx+1):.1f}%), trunc={truncated}, elapsed={time.time()-t0:.1f}s", flush=True)
    stop_all_servers(cur)
    weighted_tps = round(tot_written / (tot_pred_ms / 1000.0), 1) if tot_pred_ms > 0 else 0.0
    res = {
        "passed": passed,
        "total": len(tasks),
        "pass_at_1_pct": round(100.0 * passed / len(tasks), 2),
        "truncated": truncated,
        "wall_s": round(time.time() - t0, 1),
        "avg_write_tps": round(sum(speeds) / max(len(speeds), 1), 1),
        "weighted_write_tps": weighted_tps,
    }
    print(f"  => HumanEval {label}: {passed}/{len(tasks)} ({res['pass_at_1_pct']}%, trunc={truncated}) @ {weighted_tps} weighted tok/s", flush=True)
    return res


def run_aime_for(label, engine, spec, threads):
    print(f"\n=== AIME 2024 (30 tasks x 3 seeds, temp=1.0, max_tokens=32768, effort=high): {label} ===", flush=True)
    probs = [json.loads(l) for l in (DATA / "aime2024.jsonl").read_text().splitlines() if l.strip()]
    cur["name"] = f"aime-{label}"
    start_model(label, engine, spec, ctx=40960, threads=threads, tag="aime")
    out_path = RES / f"aime-{label}.jsonl"
    out_path.unlink(missing_ok=True)

    per_seed = {}
    tot_written = 0
    tot_pred_ms = 0.0
    all_stop_toks = []
    t0 = time.time()

    with open(out_path, "w") as outf:
        for seed in AIME_SEEDS:
            s_correct = 0
            s_wrong_stop = 0
            s_trunc = 0
            t_seed = time.time()
            for idx, item in enumerate(probs):
                gt = int(str(item["Answer"]).strip())
                prompt = item["Problem"].strip() + "\n\nGive your final integer answer (0 to 999) inside \\boxed{}."
                r = chat_stream(
                    prompt,
                    max_tokens=32768,
                    think=True,
                    effort="high",
                    seed=seed,
                    cache_bust=True,
                    timeout=900,
                    **THINK_SAMPLING,
                )
                pred = extract_aime_strict(r["content"])
                is_trunc = (r["finish"] == "length")
                # Strict rule: truncated run with no closed final answer is ALWAYS truncated, never rescued from reasoning
                ok = (not is_trunc) and (pred == gt)
                if ok:
                    s_correct += 1
                elif is_trunc:
                    s_trunc += 1
                else:
                    s_wrong_stop += 1
                if not is_trunc and r["written"]:
                    all_stop_toks.append(r["written"])
                tot_written += r["written"] or 0
                tot_pred_ms += r["predicted_ms"] or (r["wall_s"] * 1000.0)
                rec = {
                    "seed": seed,
                    "id": item.get("ID", idx),
                    "gt": gt,
                    "pred": pred,
                    "correct": ok,
                    "truncated": is_trunc,
                    "finish": r["finish"],
                    "written": r["written"],
                    "reasoning_chars": len(r["reasoning"]),
                    "content_chars": len(r["content"]),
                    "write_tps": r["write_tps"],
                    "accept_pct": r["accept_pct"],
                    "wall_s": r["wall_s"],
                    "content": r["content"][:2000],
                }
                outf.write(json.dumps(rec) + "\n")
                outf.flush()
                if (idx + 1) % 10 == 0 or (idx + 1) == len(probs):
                    print(
                        f"  [{label} seed={seed}] {idx+1}/{len(probs)}: ok={s_correct} wrong={s_wrong_stop} trunc={s_trunc} ({time.time()-t_seed:.1f}s)",
                        flush=True,
                    )
            per_seed[str(seed)] = {
                "correct": s_correct,
                "wrong_finished": s_wrong_stop,
                "truncated": s_trunc,
                "total": len(probs),
                "acc_pct": round(100.0 * s_correct / len(probs), 2),
                "wall_s": round(time.time() - t_seed, 1),
            }
            print(f"  => [{label} seed={seed}] {s_correct}/{len(probs)} ({per_seed[str(seed)]['acc_pct']}%) | wrong={s_wrong_stop} | trunc={s_trunc}", flush=True)

    stop_all_servers(cur)
    avg_correct = sum(v["correct"] for v in per_seed.values()) / len(AIME_SEEDS)
    tot_trunc = sum(v["truncated"] for v in per_seed.values())
    tot_wrong = sum(v["wrong_finished"] for v in per_seed.values())
    weighted_tps = round(tot_written / (tot_pred_ms / 1000.0), 1) if tot_pred_ms > 0 else 0.0
    res = {
        "avg_at_3_correct": round(avg_correct, 2),
        "avg_at_3_pct": round(100.0 * avg_correct / len(probs), 2),
        "total_runs": len(probs) * len(AIME_SEEDS),
        "total_wrong_finished": tot_wrong,
        "total_truncated": tot_trunc,
        "avg_finished_tokens": round(sum(all_stop_toks) / max(len(all_stop_toks), 1), 1),
        "weighted_write_tps": weighted_tps,
        "wall_s": round(time.time() - t0, 1),
        "per_seed": per_seed,
    }
    print(f"  => AIME 2024 {label} avg@3: {res['avg_at_3_correct']}/30 ({res['avg_at_3_pct']}%) | wrong={tot_wrong}/90 | trunc={tot_trunc}/90 | avg_tok={res['avg_finished_tokens']} @ {weighted_tps} tok/s", flush=True)
    return res


def run_longctx_and_breakout_for(label, engine, spec, threads, raw_corpus):
    print(f"\n=== 64K & 126K Multi-Hop + Uncapped Breakout: {label} ===", flush=True)
    cur["name"] = f"longctx-{label}"
    start_model(label, engine, spec, ctx=135168, threads=threads, tag="lc")
    corpus_toks = tokenize_text(raw_corpus)
    print(f"  Tokenized corpus: {len(corpus_toks):,} tokens", flush=True)

    mh_results = []
    for depth in (64000, 126000):
        for sidx in range(3):
            prompt, exp_code, exp_sum, exp_nums = build_multihop_prompt(corpus_toks, depth, sidx + (10 if depth > 100000 else 0))
            r = chat_stream(
                prompt,
                max_tokens=4096,
                think=True,
                effort="low",
                seed=42 + sidx,
                cache_bust=True,
                timeout=900,
                **THINK_SAMPLING,
            )
            # Strict RESULT: <CODE> | <SUM> parser
            m = re.findall(r"RESULT:\s*([A-Z]+-\d+)\s*\|\s*(\d+)", r["content"])
            parsed_code, parsed_sum = (m[-1][0], int(m[-1][1])) if m else (None, None)
            code_ok = (parsed_code == exp_code)
            sum_ok = (parsed_sum == exp_sum)
            all_nums_seen = all(str(x) in r["content"] for x in exp_nums)
            both_ok = (r["finish"] == "stop") and code_ok and sum_ok
            rec = {
                "model": label,
                "depth": depth,
                "trial": sidx + 1,
                "finish": r["finish"],
                "prompt_n": r["prompt_n"],
                "cache_n": r["cache_n"],
                "read_tps": r["read_tps"],
                "written": r["written"],
                "write_tps": r["write_tps"],
                "ttft_s": r["ttft_s"],
                "exp_code": exp_code,
                "parsed_code": parsed_code,
                "exp_sum": exp_sum,
                "parsed_sum": parsed_sum,
                "all_6_nums_listed": all_nums_seen,
                "code_ok": code_ok,
                "sum_ok": sum_ok,
                "both_ok": both_ok,
                "reply_tail": r["content"][-350:],
            }
            mh_results.append(rec)
            print(
                f"  [{label}] {depth//1000:3d}K #{sidx+1}: {'PASS' if both_ok else 'FAIL'} "
                f"(fin={r['finish']} code={code_ok} sum={sum_ok} 6nums={all_nums_seen} read={r['read_tps']} write={r['write_tps']} cache={r['cache_n']})",
                flush=True,
            )

    # Uncapped Breakout HTML/JS
    r_bo = chat_stream(BREAKOUT_PROMPT, max_tokens=16384, think=False, temperature=0.0, seed=42, cache_bust=True)
    raw_html = r_bo["content"]
    m = re.findall(r"```(?:html)?\s*\n(.*?)```", raw_html, flags=re.S | re.I)
    html = m[0] if m else raw_html
    (RES / f"breakout-{label}.html").write_text(html)
    js_blocks = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S | re.I)
    js_ok, js_err = False, "no <script> tag"
    if js_blocks:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as jf:
            jf.write("\n".join(js_blocks))
            jname = jf.name
        rc = subprocess.run(["node", "--check", jname], capture_output=True, text=True)
        js_ok = (rc.returncode == 0)
        js_err = rc.stderr.strip()[:250]
        os.unlink(jname)
    bo_rec = {
        "model": label,
        "finish": r_bo["finish"],
        "written": r_bo["written"],
        "write_tps": r_bo["write_tps"],
        "accept_pct": r_bo["accept_pct"],
        "wall_s": r_bo["wall_s"],
        "lines": len(html.splitlines()),
        "has_closing_html": "</html>" in html.lower(),
        "node_syntax_ok": js_ok,
        "js_err": js_err,
    }
    print(f"  [Breakout {label}] finish={bo_rec['finish']} tok={bo_rec['written']} ({bo_rec['write_tps']} tok/s, acc={bo_rec['accept_pct']}%) lines={bo_rec['lines']} </html>={bo_rec['has_closing_html']} node_ok={js_ok}", flush=True)
    stop_all_servers(cur)
    return mh_results, bo_rec


def main():
    threads = detect_threads(16)
    meta = collect_host_fingerprint(RES / "stream_bw.txt")
    meta["threads"] = threads
    meta["mode"] = "accuracy"
    print("=== Accuracy Shootout Host Meta ===", flush=True)
    print(json.dumps(meta, indent=2), flush=True)

    raw_corpus = "".join(
        p.read_text(errors="replace") + "\n"
        for p in sorted((LLAMA_SRC / "docs").rglob("*.md")) + sorted((LLAMA_SRC / "src").glob("*.cpp"))
    )

    summary = {"meta": meta, "humaneval": {}, "aime2024": {}, "multihop": {}, "breakout": {}}
    mon.start()
    try:
        for label, engine, spec in MODELS:
            print(f"\n================ MODEL: {label} ================", flush=True)
            try:
                summary["humaneval"][label] = run_humaneval_for(label, engine, spec, threads)
            except Exception as e:
                print(f"  ERROR HumanEval {label}: {e}", flush=True)
                summary["humaneval"][label] = {"error": str(e)}

            try:
                summary["aime2024"][label] = run_aime_for(label, engine, spec, threads)
            except Exception as e:
                print(f"  ERROR AIME {label}: {e}", flush=True)
                summary["aime2024"][label] = {"error": str(e)}

            try:
                mh, bo = run_longctx_and_breakout_for(label, engine, spec, threads, raw_corpus)
                summary["multihop"][label] = mh
                summary["breakout"][label] = bo
            except Exception as e:
                print(f"  ERROR LongCtx/Breakout {label}: {e}", flush=True)
                summary["multihop"][label] = {"error": str(e)}
                summary["breakout"][label] = {"error": str(e)}

            # Save incremental summary after every model
            (RES / "accuracy_summary.json").write_text(json.dumps(summary, indent=2))

        print("\nSTRATA_ACCURACY_ALL_DONE", flush=True)
    finally:
        stop_all_servers(cur)
        mon.stop()


if __name__ == "__main__":
    main()
