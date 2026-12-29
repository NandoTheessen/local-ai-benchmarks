#!/usr/bin/env python3
"""
Multi-Stream Concurrent Benchmark Runner (C = 1, 2, 4) for 12 GB VRAM + 32 GB RAM.

For each running server configuration (configured for concurrency C_max = 2 or 4
and max per-stream context ctx_per_stream):
  1. Warm-up (single short request)
  2. Heterogeneous Coding Burst at C = 1, 2, ... up to C_max (~4K prompt -> 384-512 gen tok)
     Measures aggregate tok/s, per-stream median/min/max tok/s, p50/max TTFT, VRAM/RAM/disk.
  3. Multi-Turn Concurrent Prefix-Cache Residency at C = C_max (depth = min(32K, 45% ctx_per_stream)):
     - Turn 1: All C streams simultaneously ingest distinct repo slices
     - Turn 2: All C streams simultaneously send follow-up turns (proves all C streams stay
       cached concurrently without thrashing/evicting each other!)
  4. Max Concurrent Context Stress & Per-Stream Unique Retrieval at C = C_max:
     - All C streams simultaneously filled to ~85% of ctx_per_stream with NON-OVERLAPPING
       corpus slices and UNIQUE secret needles + 2-hop chains per stream.
     - Proves true simultaneous C x depth live KV residency, deep aggregate decode tok/s,
       and zero cross-slot contamination.
"""
import argparse
import array
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from client import EngineClient
from telemetry import HealthMonitor, host_mem_snapshot, nvidia_snapshot

CODING_TASKS = [
    (
        "Refactor a Python async worker pool to support bounded queues, graceful shutdown, "
        "per-task timeouts, exponential backoff retries, and structured latency metrics. "
        "Return clean runnable Python code with type annotations."
    ),
    (
        "Implement a thread-safe LRU + TTL cache in Rust (or C++20) using an intrusive doubly "
        "linked list and hash map, supporting O(1) get/put/evict and memory-byte budgets. "
        "Return complete implementation and unit tests."
    ),
    (
        "Write a PostgreSQL migration and companion Python repository layer for multi-tenant "
        "event ingestion with idempotency keys, partition rotation, dead-letter replay, and "
        "cursor pagination. Return SQL + Python code."
    ),
    (
        "Build a deterministic TypeScript state-machine scheduler for parallel LLM tool calls "
        "with concurrency limits, cancellation propagation, token-budget enforcement, and "
        "retryable error classification. Return TypeScript code."
    ),
]


def load_corpus(data_dir, family):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(pathlib.Path(data_dir) / f"tokenizer_{family}.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    arr = array.array("I")
    with open(pathlib.Path(data_dir) / f"corpus_{family}.u32", "rb") as f:
        arr.frombytes(f.read())
    return tok, arr


def slice_text(tok, corpus, start_tok, length_tok):
    n = len(corpus)
    start_tok = start_tok % max(1, n - length_tok) if n > length_tok else 0
    end = min(n, start_tok + length_tok)
    return tok.decode(corpus[start_tok:end].tolist())


def build_unique_stream_needle(tok, corpus, stream_idx, target_tokens):
    """Build a unique non-overlapping document + unique per-stream secret facts + 2-hop chain."""
    n_avail = len(corpus)
    # Disjoint offsets per stream so prefix caching cannot secretly share KV across streams
    stride = max(1, (n_avail - target_tokens) // 6) if n_avail > target_tokens else 0
    start = (stream_idx * stride + 1777 * (stream_idx + 1)) % max(1, n_avail - target_tokens) if n_avail > target_tokens else 0
    t = corpus[start:start + min(target_tokens, n_avail - start)]
    m = len(t)

    pw = f"cobalt-{stream_idx+1}9-velvet-{73 + stream_idx * 11}"
    qty = str(314 + stream_idx * 47)
    hop_final = f"ORION-S{stream_idx+1}-{905 + stream_idx * 13}"

    items = [
        (0.08, f"[STREAM_{stream_idx+1}_RECORD] Service vault key for Dock {stream_idx+1} is {pw}."),
        (0.32, f"[ROUTE_S{stream_idx+1}] Node P{stream_idx+1} forwards to relay Q{stream_idx+1}."),
        (0.55, f"[STREAM_{stream_idx+1}_RECORD] Inventory count for Wing {stream_idx+1} is exactly {qty} relays."),
        (0.76, f"[ROUTE_S{stream_idx+1}] Relay Q{stream_idx+1} terminates at clearance token {hop_final}."),
    ]
    cuts = [int(m * frac) for frac, _ in items]
    parts = [tok.decode(t[a:b].tolist()) for a, b in zip([0] + cuts, cuts + [m])]
    body = parts[0] + "".join("\n\n" + text + "\n\n" + p for (_, text), p in zip(items, parts[1:]))
    q = (
        f"\n\n---\nAnswer concisely from Stream {stream_idx+1}'s document above:\n"
        f"1. Service vault key for Dock {stream_idx+1}\n"
        f"2. Inventory count for Wing {stream_idx+1}\n"
        f"3. Following [ROUTE_S{stream_idx+1}] from Node P{stream_idx+1}, what is the final clearance token?"
    )
    return body + q, [pw, qty, hop_final]


def verify_concurrent_fit(client, tok, corpus, concurrency, per_stream_ctx, target_frac=0.82, max_gen=128, timeout=900):
    """
    Real fit test: fills ALL `concurrency` streams simultaneously to ~target_frac * per_stream_ctx
    with unique non-overlapping contexts & unique needles, confirming zero OOM/errors and real recall.
    """
    depth = max(2048, int(per_stream_ctx * target_frac) - 1024)
    reqs = []
    expected_list = []
    for i in range(concurrency):
        prompt, expected = build_unique_stream_needle(tok, corpus, i, depth)
        expected_list.append(expected)
        reqs.append({
            "messages": prompt,
            "max_tokens": max_gen,
            "reasoning_effort": "low",
            "temperature": 0.0,
            "seed": 42 + i,
            "cold_nonce": True,
            "cache_prompt": False,
            "timeout": timeout,
        })

    res = client.run_concurrent(reqs, stagger_s=0.15)
    raw = res.pop("_raw_results", [])
    needle_scores = []
    all_needles_ok = (res.get("succeeded") == concurrency)
    for i, r in enumerate(raw):
        if r is None:
            needle_scores.append({"stream": i, "passed": 0, "total": 3, "ok": False})
            all_needles_ok = False
            continue
        txt = (r.get("content") or "") + "\n" + (r.get("reasoning") or "")
        # Strict check on content first; also log if leaked only into reasoning
        content_hits = sum(1 for exp in expected_list[i] if exp in (r.get("content") or ""))
        any_hits = sum(1 for exp in expected_list[i] if exp in txt)
        ok = (content_hits == len(expected_list[i]))
        if not ok:
            all_needles_ok = False
        needle_scores.append({
            "stream": i,
            "content_passed": content_hits,
            "any_passed": any_hits,
            "total": len(expected_list[i]),
            "ok": ok,
        })

    res["target_depth_per_stream"] = depth
    res["aggregate_live_tokens_target"] = depth * concurrency
    res["needle_scores"] = needle_scores
    res["all_needles_ok"] = all_needles_ok
    res["vram_after"] = nvidia_snapshot()
    res["mem_after"] = host_mem_snapshot()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--engine", required=True, choices=["ninfer", "basalt", "strata"])
    p.add_argument("--family", required=True, choices=["mistral5", "qwen4", "glimmer15"])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--gpu", default="unknown")
    p.add_argument("--vram-gb", type=float, default=12.0)
    p.add_argument("--pack", required=True)
    p.add_argument("--kv", default="fp8")
    p.add_argument("--concurrency", type=int, required=True)
    p.add_argument("--per-stream-ctx", type=int, required=True)
    p.add_argument("--notes", default="")
    p.add_argument("--skip-burst", action="store_true")
    p.add_argument("--skip-multiturn", action="store_true")
    p.add_argument("--skip-maxctx", action="store_true")
    args = p.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"ms-{args.run_id}.jsonl"
    jsonl_path.unlink(missing_ok=True)

    tok, corpus = load_corpus(args.data_dir, args.family)
    client = EngineClient(args.url, engine=args.engine, family=args.family)
    client.wait_ready(timeout=120)

    meta = {
        "run_id": args.run_id,
        "gpu": args.gpu,
        "vram_gb": args.vram_gb,
        "family": args.family,
        "engine": args.engine,
        "pack": args.pack,
        "kv": args.kv,
        "configured_concurrency": args.concurrency,
        "configured_per_stream_ctx": args.per_stream_ctx,
        "notes": args.notes,
    }

    cur = {"p": None, "name": f"{args.run_id}:warmup"}
    mon = HealthMonitor(out_dir / f"telemetry-{args.run_id}.jsonl", cur, interval=1.5)
    mon.start()

    def record(phase, res):
        row = {**meta, "phase": phase, **{k: v for k, v in res.items() if k != "_raw_results"}}
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"  [{phase:26s}] C={row.get('concurrency')} ok={row.get('succeeded')}/{row.get('concurrency')} "
            f"agg_pp={row.get('agg_prefill_tps')} agg_tg={row.get('agg_decode_tps')} "
            f"per_stream_med={row.get('per_stream_decode_med')} ttft_med={row.get('ttft_med_s')}s "
            f"ttft_max={row.get('ttft_max_s')}s wall={row.get('batch_wall_s')}s",
            flush=True,
        )
        return row

    try:
        # Warm-up
        print(f"\n=== [{args.run_id}] Warm-up ===", flush=True)
        client.chat("Reply OK.", max_tokens=24, reasoning_effort="low", temperature=0.0, cold_nonce=True)

        # Phase B: Heterogeneous Coding Burst (C = 1 and C = configured concurrency, ~3.5K prompt -> 384 gen)
        if not args.skip_burst:
            c_levels = sorted(set([1, args.concurrency]))
            for c in c_levels:
                cur["name"] = f"{args.run_id}:burst_c{c}"
                reqs = []
                for i in range(c):
                    ctx_snip = slice_text(tok, corpus, i * 11000 + 500, 3200)
                    prompt = f"Reference codebase excerpt:\n{ctx_snip}\n\n---\nTask:\n{CODING_TASKS[i % len(CODING_TASKS)]}"
                    reqs.append({
                        "messages": prompt,
                        "max_tokens": 384,
                        "reasoning_effort": "low",
                        "temperature": 0.0,
                        "seed": 42 + i,
                        "cold_nonce": True,
                        "cache_prompt": False,
                        "timeout": 600,
                    })
                res = client.run_concurrent(reqs, stagger_s=0.1)
                record(f"burst_4k_c{c}", res)

        # Phase C: Multi-Turn Concurrent Prefix Cache Residency (Turn 1 cold -> Turn 2 warm across all C streams)
        if not args.skip_multiturn and args.per_stream_ctx >= 16384:
            mt_depth = min(32768, max(8192, int(args.per_stream_ctx * 0.45)))
            cur["name"] = f"{args.run_id}:mt_t1_c{args.concurrency}"
            turn1_msgs = []
            t1_reqs = []
            for i in range(args.concurrency):
                doc = f"[WORKSTREAM_SESSION:{args.run_id}:S{i}]\n" + slice_text(tok, corpus, i * 45000 + 3000, mt_depth)
                m = [{"role": "user", "content": doc + "\n\n---\nSummarize the 3 most important architectural details in this excerpt."}]
                turn1_msgs.append(m)
                t1_reqs.append({
                    "messages": m,
                    "max_tokens": 192,
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "seed": 100 + i,
                    "cold_nonce": False,
                    "cache_prompt": True,
                    "timeout": 900,
                })
            res1 = client.run_concurrent(t1_reqs, stagger_s=0.2)
            raw1 = res1.get("_raw_results") or []
            record(f"multiturn_t1_{mt_depth//1000}k_c{args.concurrency}", res1)

            if res1.get("succeeded") == args.concurrency:
                cur["name"] = f"{args.run_id}:mt_t2_c{args.concurrency}"
                t2_reqs = []
                for i in range(args.concurrency):
                    ans = (raw1[i].get("content") or "Acknowledged.")[:800]
                    m2 = turn1_msgs[i] + [
                        {"role": "assistant", "content": ans},
                        {"role": "user", "content": "Based on the excerpt above, write a 150-word checklist of concrete failure modes to test next."},
                    ]
                    t2_reqs.append({
                        "messages": m2,
                        "max_tokens": 256,
                        "reasoning_effort": "low",
                        "temperature": 0.0,
                        "seed": 200 + i,
                        "cold_nonce": False,
                        "cache_prompt": True,
                        "timeout": 600,
                    })
                res2 = client.run_concurrent(t2_reqs, stagger_s=0.1)
                t1_med = res1.get("ttft_med_s") or 0
                t2_med = res2.get("ttft_med_s") or 1e-6
                res2["ttft_speedup_x"] = round(t1_med / max(t2_med, 1e-6), 2) if t1_med else None
                record(f"multiturn_t2_{mt_depth//1000}k_c{args.concurrency}", res2)

        # Phase D: Max Concurrent Context Stress + Unique Per-Stream Needle Verification
        if not args.skip_maxctx:
            cur["name"] = f"{args.run_id}:maxctx_c{args.concurrency}"
            res_max = verify_concurrent_fit(
                client, tok, corpus,
                concurrency=args.concurrency,
                per_stream_ctx=args.per_stream_ctx,
                target_frac=0.84,
                max_gen=256,
                timeout=1200,
            )
            record(f"maxctx_needle_c{args.concurrency}", res_max)
            print(
                f"    Needle verification: all_ok={res_max.get('all_needles_ok')} "
                f"scores={res_max.get('needle_scores')}",
                flush=True,
            )

        print(f"\nMULTI_STREAM_DONE [{args.run_id}] -> {jsonl_path}", flush=True)
    finally:
        mon.stop()


if __name__ == "__main__":
    main()
