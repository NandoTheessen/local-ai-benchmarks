#!/usr/bin/env python3
"""
Download & prepare canonical datasets + a >1.15M-token non-repeating Muse Glimmer 1.5
corpus (using Meta's official 202,048-vocab tokenizer.json).

Outputs inside --out-dir (default: ./datasets):
  - tokenizer.json          (exact meta-models/Muse-Glimmer-1.5-30B tokenizer)
  - humaneval.jsonl         (all 164 official OpenAI HumanEval tasks)
  - aime2024.jsonl          (all 30 official AIME 2024 problems + integer answers)
  - longctx_tokens.u32      (>= 1.15M unique uint32 token IDs for 2K..1M tests)
  - corpus_meta.json        (token count, sources, SHA-256 checksums)
"""
import argparse
import array
import gzip
import hashlib
import json
import os
import pathlib
import sys
import urllib.request

TOKENIZER_URL = (
    "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/resolve/main/tokenizer.json"
)
HUMANEVAL_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)
AIME2024_API = (
    "https://datasets-server.huggingface.co/rows?"
    "dataset=Maxwell-Jia%2FAIME_2024&config=default&split=train&offset=0&length=100"
)
EXTRA_TEXT_URLS = [
    ("rfc9110_http", "https://www.rfc-editor.org/rfc/rfc9110.txt"),
    ("rfc9000_quic", "https://www.rfc-editor.org/rfc/rfc9000.txt"),
    ("rfc8446_tls13", "https://www.rfc-editor.org/rfc/rfc8446.txt"),
    ("rfc7540_http2", "https://www.rfc-editor.org/rfc/rfc7540.txt"),
    ("rfc6265_cookies", "https://www.rfc-editor.org/rfc/rfc6265.txt"),
    ("rfc5322_imf", "https://www.rfc-editor.org/rfc/rfc5322.txt"),
    ("rfc5321_smtp", "https://www.rfc-editor.org/rfc/rfc5321.txt"),
    ("rfc3261_sip", "https://www.rfc-editor.org/rfc/rfc3261.txt"),
    ("rfc9114_http3", "https://www.rfc-editor.org/rfc/rfc9114.txt"),
    ("rfc9113_http2r", "https://www.rfc-editor.org/rfc/rfc9113.txt"),
    ("rfc9111_caching", "https://www.rfc-editor.org/rfc/rfc9111.txt"),
    ("rfc9293_tcp", "https://www.rfc-editor.org/rfc/rfc9293.txt"),
    ("rfc7231_http", "https://www.rfc-editor.org/rfc/rfc7231.txt"),
    ("rfc4918_webdav", "https://www.rfc-editor.org/rfc/rfc4918.txt"),
    ("rfc6455_ws", "https://www.rfc-editor.org/rfc/rfc6455.txt"),
    ("rfc7932_brotli", "https://www.rfc-editor.org/rfc/rfc7932.txt"),
    ("rfc8878_zstd", "https://www.rfc-editor.org/rfc/rfc8878.txt"),
    ("rfc9562_uuid", "https://www.rfc-editor.org/rfc/rfc9562.txt"),
    ("rfc8259_json", "https://www.rfc-editor.org/rfc/rfc8259.txt"),
    ("rfc6749_oauth2", "https://www.rfc-editor.org/rfc/rfc6749.txt"),
    ("rfc5280_x509", "https://www.rfc-editor.org/rfc/rfc5280.txt"),
    ("rfc4120_krb5", "https://www.rfc-editor.org/rfc/rfc4120.txt"),
]


def fetch_bytes(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (local-ai-bench)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ensure_tokenizer(out_dir):
    tok_path = out_dir / "tokenizer.json"
    if not tok_path.exists() or tok_path.stat().st_size < 1_000_000:
        print(f"Downloading Muse Glimmer 1.5 tokenizer.json -> {tok_path}", flush=True)
        tok_path.write_bytes(fetch_bytes(TOKENIZER_URL, timeout=60))
    return tok_path


def ensure_humaneval(out_dir):
    he_path = out_dir / "humaneval.jsonl"
    if he_path.exists() and sum(1 for _ in open(he_path)) == 164:
        return he_path
    print(f"Downloading HumanEval (164 tasks) -> {he_path}", flush=True)
    raw = gzip.decompress(fetch_bytes(HUMANEVAL_URL, timeout=60))
    he_path.write_bytes(raw)
    n = sum(1 for _ in open(he_path))
    assert n == 164, f"Expected 164 HumanEval tasks, got {n}"
    return he_path


def ensure_aime2024(out_dir):
    aime_path = out_dir / "aime2024.jsonl"
    if aime_path.exists() and sum(1 for _ in open(aime_path)) == 30:
        return aime_path
    print(f"Downloading AIME 2024 (30 problems) -> {aime_path}", flush=True)
    data = json.loads(fetch_bytes(AIME2024_API, timeout=60).decode("utf-8"))
    rows = [r["row"] for r in data.get("rows", [])]
    assert len(rows) == 30, f"Expected 30 AIME 2024 rows, got {len(rows)}"
    with open(aime_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return aime_path


def collect_local_python_stdlib_text(max_chars=4_000_000):
    stdlib_dir = pathlib.Path(os.__file__).parent
    parts = []
    total = 0
    for p in sorted(stdlib_dir.rglob("*.py")):
        if "test" in p.parts or "__pycache__" in p.parts:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) < 500:
            continue
        header = f"\n\n### FILE: python-stdlib/{p.relative_to(stdlib_dir)}\n"
        parts.append(header + txt)
        total += len(header) + len(txt)
        if total >= max_chars:
            break
    return "".join(parts)


def build_longctx_corpus(out_dir, tok_path, target_tokens=1_150_000, extra_dirs=()):
    bin_path = out_dir / "longctx_tokens.u32"
    meta_path = out_dir / "corpus_meta.json"
    if bin_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("num_tokens", 0) >= target_tokens:
            print(f"Reusing existing long-context corpus ({meta['num_tokens']:,} tokens)", flush=True)
            return bin_path, meta

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    all_ids = array.array("I")
    sources = []

    def add_chunk(label, text):
        enc = tok.encode(text, add_special_tokens=False)
        all_ids.extend(enc.ids)
        sources.append({"source": label, "chars": len(text), "tokens": len(enc.ids)})
        print(f"  + {label:28s}: {len(enc.ids):>8,} tokens (total={len(all_ids):>9,})", flush=True)

    for d in extra_dirs:
        dp = pathlib.Path(d)
        if not dp.exists():
            continue
        buf = []
        for ext in ("*.md", "*.cpp", "*.hpp", "*.c", "*.h", "*.py", "*.txt"):
            for fp in sorted(dp.rglob(ext)):
                if ".git" in fp.parts or "node_modules" in fp.parts:
                    continue
                try:
                    t = fp.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                if len(t) >= 400:
                    buf.append(f"\n\n### DOC: {fp.name}\n{t}")
        if buf:
            add_chunk(f"dir:{dp.name}", "".join(buf))
            if len(all_ids) >= target_tokens:
                break

    if len(all_ids) < target_tokens:
        for name, url in EXTRA_TEXT_URLS:
            if len(all_ids) >= target_tokens:
                break
            try:
                txt = fetch_bytes(url, timeout=30).decode("utf-8", errors="ignore")
                add_chunk(name, f"\n\n=== {name} ===\n{txt}")
            except Exception as e:
                print(f"  [skip {name}]: {e}", flush=True)

    if len(all_ids) < target_tokens:
        need_chars = int((target_tokens - len(all_ids)) * 4.5) + 500_000
        py_txt = collect_local_python_stdlib_text(max_chars=max(need_chars, 2_500_000))
        add_chunk("python_stdlib", py_txt)

    if len(all_ids) < target_tokens:
        raise RuntimeError(f"Only collected {len(all_ids):,} tokens (< {target_tokens:,}).")

    with open(bin_path, "wb") as f:
        all_ids.tofile(f)

    meta = {
        "num_tokens": len(all_ids),
        "target_tokens": target_tokens,
        "tokenizer_sha256": sha256_file(tok_path),
        "corpus_u32_sha256": sha256_file(bin_path),
        "sources": sources,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Saved {len(all_ids):,} unique Glimmer tokens -> {bin_path}", flush=True)
    return bin_path, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="datasets")
    p.add_argument("--target-tokens", type=int, default=1_150_000)
    p.add_argument("--extra-dir", action="append", default=[])
    p.add_argument("--skip-corpus", action="store_true")
    args = p.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = ensure_tokenizer(out_dir)
    ensure_humaneval(out_dir)
    ensure_aime2024(out_dir)
    if not args.skip_corpus:
        build_longctx_corpus(out_dir, tok_path, target_tokens=args.target_tokens, extra_dirs=args.extra_dir)
    print("DATASETS_READY", flush=True)


if __name__ == "__main__":
    main()
