#!/usr/bin/env python3
"""
Builds deterministic, non-repetitive >600K-token source corpora + tokenizers for
all 3 target model families (Mistral 5 Nano, Qwen 4 35B A3B, Muse Glimmer 1.5 30B)
so every multi-stream context depth (4K..256K+ per stream, C=2..4 unique slices)
is token-exact with zero cross-stream overlap.
"""
import argparse
import array
import hashlib
import os
import pathlib
import random
import subprocess
import sys

TOKENIZER_REPOS = {
    "mistral5": [
        ("strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata", "tokenizer/tokenizer.json"),
        ("mistralai/NemoChonk-Nano-95B-A7B-Preview", "tokenizer.json"),
    ],
    "qwen4": [
        ("Qwen/Qwen4-35B-A3B", "tokenizer-compat/tokenizer.json"),
        ("strata-engine/Qwen4-35B-A3B-Strata", "tokenizer/tokenizer.json"),
    ],
    "glimmer15": [
        ("meta-models/Muse-Glimmer-1.5-30B", "tokenizer.json"),
    ],
}


def build_base_prose_corpus(min_chars=4_000_000):
    """Assemble diverse technical text from Python stdlib + system docs + synthetic technical prose."""
    chunks = []
    # Gather diverse real Python stdlib & doc text so tokenizer/compression behaves realistically
    for root_dir in (pathlib.Path(sys.prefix) / "lib", pathlib.Path("/usr/share/doc")):
        if not root_dir.exists():
            continue
        for p in sorted(root_dir.rglob("*")):
            if len("".join(chunks)) >= min_chars:
                break
            if not p.is_file() or p.suffix not in (".py", ".txt", ".md", ".rst"):
                continue
            try:
                sz = p.stat().st_size
                if 1500 <= sz <= 200_000:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                    if txt.count("\n") > 20:
                        chunks.append(f"\n### SOURCE: {p.name}\n{txt}\n")
            except Exception:
                continue
        if len("".join(chunks)) >= min_chars:
            break

    # Deterministic technical prose padding if needed (unique per paragraph, non-repetitive)
    rng = random.Random(20261228)
    topics = [
        "distributed KV cache paging", "PCIe Gen4 DMA scheduling", "CUDA graph capture",
        "sparse attention indexer quantization", "DeltaProduct recurrent state checkpointing",
        "NVMe direct I/O queue depth", "NUMA-aware thread pinning", "continuous batch admission",
        "speculative draft tree verification", "prefix cache eviction policies",
        "mixed-precision trellis dequantization", "expert load-balancing telemetry",
    ]
    subsystems = [
        "scheduler", "allocator", "router", "verifier", "prefill_worker", "kv_pool",
        "dma_engine", "stream_mux", "cache_index", "tensor_loader", "sampler", "monitor",
    ]
    total_len = sum(len(c) for c in chunks)
    idx = 0
    while total_len < min_chars:
        t1, t2 = rng.sample(topics, 2)
        s1, s2 = rng.sample(subsystems, 2)
        lat = round(rng.uniform(0.4, 48.5), 2)
        bw = round(rng.uniform(12.0, 920.0), 1)
        blk = rng.randint(16, 4096)
        tag = hashlib.sha1(f"{idx}-{t1}-{s1}".encode()).hexdigest()[:10]
        para = (
            f"\n[REPORT-{idx:05d}-{tag}] Subsystem `{s1}` coordinated with `{s2}` during "
            f"{t1} under {t2}. Observed median step latency {lat} ms at {bw} GB/s effective "
            f"bandwidth across {blk}-token granules. Eviction counters remained bounded while "
            f"preserving deterministic logits across concurrent slots.\n"
        )
        chunks.append(para)
        total_len += len(para)
        idx += 1

    return "".join(chunks)


def fetch_tokenizer(family, out_dir):
    from huggingface_hub import hf_hub_download

    dest = pathlib.Path(out_dir) / f"tokenizer_{family}.json"
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    for repo, fn in TOKENIZER_REPOS[family]:
        try:
            p = hf_hub_download(repo_id=repo, filename=fn, local_dir=str(pathlib.Path(out_dir) / f"tok_{family}"))
            dest.write_bytes(pathlib.Path(p).read_bytes())
            print(f"  [{family}] Downloaded tokenizer from {repo}/{fn} ({dest.stat().st_size/1e6:.2f} MB)", flush=True)
            return dest
        except Exception as e:
            print(f"  [{family}] Tokenizer fetch failed from {repo}/{fn}: {e}", flush=True)
    raise RuntimeError(f"Could not fetch tokenizer for {family}")


def build_token_array(tok_path, raw_text, out_u32, target_tokens):
    from tokenizers import Tokenizer

    out_u32 = pathlib.Path(out_u32)
    if out_u32.exists() and out_u32.stat().st_size >= target_tokens * 4:
        print(f"  Reusing {out_u32.name} ({out_u32.stat().st_size // 4:,} tokens)", flush=True)
        return

    tok = Tokenizer.from_file(str(tok_path))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    ids = []
    step = 200_000
    pos = 0
    rep = 0
    while len(ids) < target_tokens:
        piece = raw_text[pos:pos + step]
        if not piece:
            pos = 0
            rep += 1
            piece = f"\n=== CORPUS EPOCH {rep} ===\n" + raw_text[:step]
        else:
            pos += step
        enc = tok.encode(piece, add_special_tokens=False)
        ids.extend(enc.ids)
    ids = ids[:target_tokens]
    arr = array.array("I", ids)
    with open(out_u32, "wb") as f:
        arr.tofile(f)
    print(f"  Built {out_u32.name}: {len(arr):,} tokens ({out_u32.stat().st_size/1e6:.1f} MB)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="datasets")
    p.add_argument("--target-tokens", type=int, default=600_000)
    p.add_argument("--families", default="mistral5,qwen4,glimmer15")
    args = p.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = build_base_prose_corpus(min_chars=max(4_000_000, args.target_tokens * 6))
    print(f"Base prose corpus ready: {len(raw):,} chars", flush=True)

    for fam in [f.strip() for f in args.families.split(",") if f.strip()]:
        tok_p = fetch_tokenizer(fam, out_dir)
        build_token_array(tok_p, raw, out_dir / f"corpus_{fam}.u32", args.target_tokens)


if __name__ == "__main__":
    main()
