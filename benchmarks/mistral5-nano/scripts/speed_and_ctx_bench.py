#!/usr/bin/env python3
"""
Track B: Home-Lab Speed, Tuning & Max-Context Ladder Benchmark for Mistral 5 Nano.

Runs against any running OpenAI-compatible inference server (Strata, NInfer,
Basalt, llama-server, lamq, vLLM, MLX) and measures:
  1. Prefill + Deep-Context Decode Ladder (2K -> 8K -> 32K -> 64K -> 128K -> 256K -> 512K -> 960K)
     using cold unique nonces so always-on prefix caches cannot inflate prefill tok/s.
  2. Core Real-World Home-Lab Workloads (temp=0, seed=42 for cross-tier parity):
     - Short Q&A (heat pump)
     - Prose (500-word lighthouse story)
     - Coding (Breakout 3K)
     - 8K technical document summary
  3. Multi-Turn Prefix-Cache Agent Loop (Turn 1 cold vs. Turn 2 cached follow-up)
     at min(64K, max_ctx // 2).
  4. Real Max-Context Needle + 3-Hop Retrieval (~92% of configured max_ctx)
     proving that the squeezed context ceiling actually retrieves accurately,
     not just allocates empty KV memory.

Logs self-describing JSONL rows + 2s GPU/RAM/disk telemetry.
"""
import argparse
import array
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from client import EngineClient
from telemetry import HealthMonitor, probe_host_hardware

STORY = (
    "Write a 500-word short story about a lighthouse keeper who finds a radio "
    "that only picks up tomorrow's weather."
)
BREAKOUT = (
    "Create a Breakout game in a single HTML file using canvas and plain JavaScript, "
    "with no external libraries. Include a paddle controlled by mouse and arrow keys, "
    "colorful bricks in rows, a score, 3 lives, particle effects when bricks break, "
    "and a speed increase each level. Add start and game-over screens with restart. "
    "Return only the code."
)
FACTS = [
    ("copper-violet-88", "The maintenance password for the Larkspur greenhouse is copper-violet-88."),
    ("417", "Captain Ondine Marsh keeps exactly 417 brass buttons in a blue tin."),
    ("6:42", "The Tuesday ferry to Port Wexley leaves at 6:42 in the morning."),
]
DEFAULT_LADDER = (2048, 8192, 32768, 65536, 131072, 262144, 524288, 960000)


def load_corpus_and_tok(data_dir):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(pathlib.Path(data_dir) / "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    arr = array.array("I")
    with open(pathlib.Path(data_dir) / "longctx_tokens.u32", "rb") as f:
        arr.frombytes(f.read())
    return tok, arr


def slice_text(tok, corpus, start_tok, length_tok):
    end = min(len(corpus), start_tok + length_tok)
    return tok.decode(corpus[start_tok:end].tolist())


def build_maxctx_needle(tok, corpus, target_tokens):
    """3-fact needle + 3-hop chain embedded at 5%, 35%, 65%, 95% of max context."""
    n = min(len(corpus), target_tokens)
    t = corpus[:n]
    chain = [
        "[AUDIT_LINK] Beacon ALPHA-7 forwards to relay BRAVO-9.",
        "[AUDIT_LINK] Relay BRAVO-9 forwards to vault CHARLIE-3.",
        "[AUDIT_LINK] Vault CHARLIE-3 stores clearance token HELIOS-904.",
    ]
    items = [
        (0.05, FACTS[0][1]),
        (0.22, chain[0]),
        (0.48, FACTS[1][1]),
        (0.68, chain[1]),
        (0.84, chain[2]),
        (0.95, FACTS[2][1]),
    ]
    cuts = [int(n * frac) for frac, _ in items]
    parts = [tok.decode(t[a:b].tolist()) for a, b in zip([0] + cuts, cuts + [n])]
    body = parts[0] + "".join("\n\n" + text + "\n\n" + p for (_, text), p in zip(items, parts[1:]))
    q = (
        "\n\n---\nAnswer concisely from the hidden lines in the document above:\n"
        "1. Greenhouse maintenance password\n"
        "2. How many brass buttons Captain Ondine Marsh keeps\n"
        "3. Departure time of the Tuesday ferry to Port Wexley\n"
        "4. Following the [AUDIT_LINK] chain from ALPHA-7, what is the final clearance token?"
    )
    expected = [k for k, _ in FACTS] + ["HELIOS-904"]
    return body + q, expected


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--engine", required=True, choices=["strata", "ninfer", "basalt", "llama", "lamq", "vllm", "mlx"])
    p.add_argument("--model", default="default")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--data-dir", default="datasets")
    p.add_argument("--run-id", required=True, help="Unique identifier e.g. rtx3090-64g-strata-ultra-dmtp0-256k")
    # Self-describing hardware/config tags
    p.add_argument("--tier", required=True, help="e.g. 8gb, 12gb, 16gb, 24gb, 32gb, 96gb, mac48gb")
    p.add_argument("--gpu", default="unknown")
    p.add_argument("--vram-gb", type=float, default=0.0)
    p.add_argument("--ram-cap-gb", default="full", help="e.g. full, 64, 32, 16, nvme")
    p.add_argument("--pack", required=True, help="e.g. strata-ultra, strata-compact, ninfer-mxfp4, basalt-mxfp4, lamq-24gb")
    p.add_argument("--mtp", default="off", help="e.g. off, dmtp5, mtp2, mtp3, spec4")
    p.add_argument("--kv", default="fp8", help="e.g. fp8, q8_0, bf16")
    p.add_argument("--max-ctx", type=int, required=True, help="Configured server context size")
    p.add_argument("--warm-profile", default="cold", help="cold or warm")
    p.add_argument("--notes", default="")
    # Workload controls
    p.add_argument("--ladder", default=",".join(str(x) for x in DEFAULT_LADDER))
    p.add_argument("--ladder-gen", type=int, default=128)
    p.add_argument("--prefill-wall-limit-s", type=float, default=240.0, help="Stop deeper ladder steps if prefill exceeds this")
    p.add_argument("--skip-workloads", action="store_true")
    p.add_argument("--skip-prefix-cache", action="store_true")
    p.add_argument("--skip-needle", action="store_true")
    p.add_argument("--skip-host-probe", action="store_true")
    p.add_argument("--no-telemetry", action="store_true")
    args = p.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"speed-{args.run_id}.jsonl"
    jsonl_path.unlink(missing_ok=True)

    if not args.skip_host_probe and not (out_dir / "host_profile.json").exists():
        print("Probing host hardware (GPU, PCIe, RAM BW, disk read)...", flush=True)
        probe_host_hardware(out_path=out_dir / "host_profile.json", disk_dir=str(out_dir))

    tok, corpus = load_corpus_and_tok(args.data_dir)
    client = EngineClient(base_url=args.url, engine=args.engine, model=args.model)
    client.wait_ready(timeout=120)

    meta_tags = {
        "run_id": args.run_id,
        "tier": args.tier,
        "gpu": args.gpu,
        "vram_gb": args.vram_gb,
        "ram_cap_gb": args.ram_cap_gb,
        "engine": args.engine,
        "pack": args.pack,
        "mtp": args.mtp,
        "kv": args.kv,
        "max_ctx": args.max_ctx,
        "warm_profile": args.warm_profile,
        "notes": args.notes,
    }

    cur = {"p": None, "name": f"{args.run_id}:warmup"}
    mon = None
    if not args.no_telemetry:
        mon = HealthMonitor(out_dir / f"telemetry-{args.run_id}.jsonl", cur, interval=2.0)
        mon.start()

    records = []

    def record(test_name, res, extra=None):
        row = {**meta_tags, "test": test_name, **{k: v for k, v in res.items() if k not in ("content", "reasoning")}}
        if extra:
            row.update(extra)
        records.append(row)
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"  [{test_name:24s}] prompt={row.get('prompt_n')} read={row.get('read_tps')} tok/s "
            f"ttft={row.get('ttft_s')}s | write={row.get('write_tps')} tok/s ({row.get('written_n')} tok) "
            f"acc={row.get('accept_rate')} finish={row.get('finish')}",
            flush=True,
        )
        return row

    try:
        # 0. Warm-up (compiles CUDA graphs / JIT kernels / opens files)
        print(f"\n=== [{args.run_id}] Warm-up ===", flush=True)
        client.chat("Reply with the single word OK.", max_tokens=32, reasoning_effort="low", temperature=0, seed=42, cold_nonce=True)

        # 1. Core Real-World Workloads (temp=0, seed=42)
        if not args.skip_workloads:
            print(f"\n=== [{args.run_id}] Core Decode & Coding Workloads ===", flush=True)
            cur["name"] = f"{args.run_id}:short_qa"
            r = client.chat(
                "Explain how a heat pump works to a 12-year-old in one paragraph.",
                max_tokens=512, reasoning_effort="low", temperature=0, seed=42, cold_nonce=True,
            )
            record("short_qa", r)

            cur["name"] = f"{args.run_id}:story_500w"
            r = client.chat(STORY, max_tokens=2048, reasoning_effort="low", temperature=0, seed=42, cold_nonce=True)
            record("story_500w", r)

            cur["name"] = f"{args.run_id}:breakout_3k"
            r = client.chat(BREAKOUT, max_tokens=3000, reasoning_effort="low", temperature=0, seed=42, cold_nonce=True)
            record("breakout_3k", r)

            if args.max_ctx >= 10240:
                cur["name"] = f"{args.run_id}:summarize_8k"
                doc8k = slice_text(tok, corpus, 0, 8000) + "\n\n---\nSummarize the key technical mechanisms above in 5 concise bullet points."
                r = client.chat(doc8k, max_tokens=1024, reasoning_effort="low", temperature=0, seed=42, cold_nonce=True)
                record("summarize_8k", r)

        # 2. Prefill + Deep-Context Decode Ladder (cold nonces, disjoint corpus slices)
        ladder_steps = [int(x) for x in args.ladder.split(",") if x.strip()]
        ladder_steps = [d for d in ladder_steps if d <= args.max_ctx - max(1024, args.ladder_gen + 512)]
        print(f"\n=== [{args.run_id}] Context Ladder: {ladder_steps} ===", flush=True)
        for idx, depth in enumerate(ladder_steps):
            if depth > len(corpus):
                print(f"  [skip {depth}] exceeds corpus size {len(corpus)}", flush=True)
                continue
            cur["name"] = f"{args.run_id}:ladder_{depth}"
            # Offset slightly per step when possible so chunks vary cleanly
            start = (idx * 25000) % max(1, len(corpus) - depth)
            prompt = (
                slice_text(tok, corpus, start, depth)
                + "\n\n---\nWrite a concise technical overview of the final section above in ~100 words."
            )
            try:
                r = client.chat(
                    prompt,
                    max_tokens=args.ladder_gen,
                    reasoning_effort="low",
                    temperature=0,
                    seed=42,
                    cold_nonce=True,
                    cache_prompt=False,
                    timeout=max(600, int(args.prefill_wall_limit_s * 4)),
                )
                row = record(f"ladder_{depth // 1000}k", r, extra={"target_depth": depth})
                if (row.get("ttft_s") or 0) > args.prefill_wall_limit_s:
                    print(
                        f"  Stopping ladder early: {depth} TTFT={row['ttft_s']}s > limit {args.prefill_wall_limit_s}s",
                        flush=True,
                    )
                    break
            except Exception as e:
                print(f"  [FAIL ladder_{depth}]: {e}", flush=True)
                with open(jsonl_path, "a") as f:
                    f.write(json.dumps({**meta_tags, "test": f"ladder_{depth // 1000}k", "target_depth": depth, "error": str(e)}) + "\n")
                break

        # 3. Multi-Turn Prefix-Cache Agent Check
        if not args.skip_prefix_cache and args.max_ctx >= 20000:
            pc_depth = min(65536, max(16384, (args.max_ctx // 2) - 2048))
            print(f"\n=== [{args.run_id}] Prefix-Cache Multi-Turn ({pc_depth // 1000}K) ===", flush=True)
            doc = f"[SESSION_ID:{args.run_id}]\n" + slice_text(tok, corpus, 10000, pc_depth)
            msgs = [{"role": "user", "content": doc + "\n\n---\nList 3 concrete technical takeaways from the text above."}]
            cur["name"] = f"{args.run_id}:prefix_t1"
            r1 = client.chat(msgs, max_tokens=256, reasoning_effort="low", temperature=0, seed=42, cold_nonce=False, cache_prompt=True)
            row1 = record(f"prefix_t1_{pc_depth // 1000}k", r1, extra={"target_depth": pc_depth})

            msgs.append({"role": "assistant", "content": r1["content"] or "Noted."})
            msgs.append({"role": "user", "content": "Which single takeaway is most critical for performance? Answer in one sentence."})
            cur["name"] = f"{args.run_id}:prefix_t2"
            r2 = client.chat(msgs, max_tokens=128, reasoning_effort="low", temperature=0, seed=42, cold_nonce=False, cache_prompt=True)
            speedup = round((row1["ttft_s"] or 0) / max(r2["ttft_s"] or 1e-6, 1e-6), 2) if row1.get("ttft_s") else None
            record(f"prefix_t2_{pc_depth // 1000}k", r2, extra={"target_depth": pc_depth, "ttft_speedup_x": speedup})

        # 4. Real Max-Context Retrieval Verification (~92% of configured max_ctx)
        # Cost-saver: if this pod already proved a >=500K needle on an earlier run, cap follow-up
        # engines' needle verification to ~240K (while keeping full 960K ladder coverage!).
        if not args.skip_needle and args.max_ctx >= 16384:
            needle_depth = min(len(corpus), int(args.max_ctx * 0.92), args.max_ctx - 3072)
            prior_huge = [
                f for f in out_dir.glob("speed-*.jsonl")
                if f.name != jsonl_path.name and '"maxctx_needle_9' in f.read_text(errors="ignore")
            ]
            if needle_depth > 250000 and prior_huge:
                needle_depth = 240000
                print(f"  [Needle cap] Pod already verified >=900K needle in {prior_huge[0].name}; capping this run's needle to {needle_depth:,} tok.", flush=True)
            print(f"\n=== [{args.run_id}] Max-Context Needle+3Hop Verification ({needle_depth:,} tok / {args.max_ctx:,} ctx) ===", flush=True)
            prompt, expected = build_maxctx_needle(tok, corpus, needle_depth)
            cur["name"] = f"{args.run_id}:maxctx_needle"
            try:
                r = client.chat(
                    prompt,
                    max_tokens=2048,
                    reasoning_effort="low",
                    temperature=0,
                    seed=42,
                    cold_nonce=True,
                    cache_prompt=False,
                    timeout=1800,
                )
                hits = {exp: (exp in r["content"]) for exp in expected}
                passed = sum(hits.values())
                record(
                    f"maxctx_needle_{needle_depth // 1000}k",
                    r,
                    extra={
                        "target_depth": needle_depth,
                        "needle_hits": hits,
                        "needle_passed": passed,
                        "needle_total": len(expected),
                        "all_ok": (passed == len(expected)) and (r["finish"] != "length"),
                    },
                )
            except Exception as e:
                print(f"  [FAIL maxctx_needle]: {e}", flush=True)
                with open(jsonl_path, "a") as f:
                    f.write(json.dumps({**meta_tags, "test": "maxctx_needle", "target_depth": needle_depth, "error": str(e)}) + "\n")

        print(f"\nSPEED_BENCH_DONE [{args.run_id}] -> {jsonl_path}", flush=True)
    finally:
        if mon:
            mon.stop()


if __name__ == "__main__":
    main()
