#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/local/cuda/bin:$PATH"

WORK="/root/qeval"
LLAMA_DIR="$WORK/llama.cpp"
MODEL_DIR="$WORK/models"
DATA_DIR="$WORK/datasets"
COMMIT="dd3417bdc507"

mkdir -p "$WORK/logs" "$WORK/results" "$MODEL_DIR" "$DATA_DIR"
exec > >(tee -a "$WORK/logs/setup.log") 2>&1

echo "=== [1/5] System & GPU inventory ==="
date -u
nvidia-smi --query-gpu=name,driver_version,memory.total,power.max_limit,clocks.max.gr,clocks.max.mem,pcie.link.gen.max,pcie.link.width.max --format=csv
free -h
df -h / "$WORK"
cat /sys/fs/cgroup/cpu.max 2>/dev/null || true

echo "=== [2/5] Dependencies ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq cmake ninja-build git curl ccache nodejs >/dev/null
python3 -m pip install --break-system-packages -q --upgrade huggingface_hub hf_transfer pyarrow

echo "=== [3/5] Clone & build llama.cpp @ $COMMIT (llama-bench, llama-server, llama-perplexity) ==="
if [ ! -d "$LLAMA_DIR/.git" ]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi
cd "$LLAMA_DIR"
git fetch --depth 1 origin "$COMMIT" 2>/dev/null || git fetch origin
git checkout --force "$COMMIT"
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ')
echo "Building for sm_${ARCH} at $(git rev-parse --short HEAD)"

cmake -B build -G Ninja \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCH}" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF
BUILD_JOBS=$(nproc); [ "$BUILD_JOBS" -gt 32 ] && BUILD_JOBS=32
cmake --build build --target llama-bench llama-server llama-perplexity -j "$BUILD_JOBS"
"$LLAMA_DIR/build/bin/llama-perplexity" --version || true

echo "=== [4/5] Download Eval Datasets (WikiText-2, HumanEval, AIME 2024) ==="
python3 - <<'PY'
import urllib.request, pathlib, pyarrow.parquet as pq, json

DATA = pathlib.Path("/root/qeval/datasets")
downloads = [
    ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet", "wikitext2_test.parquet"),
    ("https://huggingface.co/datasets/openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet", "humaneval.parquet"),
    ("https://huggingface.co/datasets/Maxwell-Jia/AIME_2024/resolve/main/aime_2024_problems.parquet", "aime2024.parquet"),
]
for url, fname in downloads:
    p = DATA / fname
    if not p.exists():
        urllib.request.urlretrieve(url, p)
    print(f"Downloaded {fname}: {p.stat().st_size:,} bytes", flush=True)

# Materialize WikiText-2 raw text for llama-perplexity
wt = pq.read_table(DATA / "wikitext2_test.parquet").to_pydict()["text"]
(DATA / "wikitext2_test.txt").write_text("\n".join(wt))

# Materialize deterministic C++ code corpus from llama.cpp/src for code KLD/PPL
src = pathlib.Path("/root/qeval/llama.cpp/src")
code_txt = "\n".join(p.read_text(errors="replace") for p in sorted(src.glob("*.cpp"))[:15])
(DATA / "code_corpus.txt").write_text(code_txt[:350000])

# Convert HumanEval & AIME2024 to JSONL
he = pq.read_table(DATA / "humaneval.parquet").to_pylist()
(DATA / "humaneval.jsonl").write_text("\n".join(json.dumps(r) for r in he) + "\n")
aime = pq.read_table(DATA / "aime2024.parquet").to_pylist()
(DATA / "aime2024.jsonl").write_text("\n".join(json.dumps(r) for r in aime) + "\n")
print(f"Prepared WikiText-2 ({(DATA/'wikitext2_test.txt').stat().st_size:,}B), Code ({(DATA/'code_corpus.txt').stat().st_size:,}B), HumanEval ({len(he)}), AIME2024 ({len(aime)})", flush=True)
PY

echo "=== [5/5] Download BF16 (112.8 GB) + UD-Q4_K_M (35.2 GB) ==="
export HF_XET_HIGH_PERFORMANCE=1
python3 - <<'PY'
from huggingface_hub import hf_hub_download
import time, os
repo = "unsloth/Qwen4-35B-A3B-GGUF"
files = [
    "BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
    "BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
    "BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf",
    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
]
for f in files:
    t0 = time.time()
    p = hf_hub_download(repo_id=repo, filename=f, local_dir="/root/qeval/models")
    sz = os.path.getsize(p) / 1e9
    dt = time.time() - t0
    print(f"Downloaded {f}: {sz:.2f} GB in {dt:.1f}s ({sz*1000/max(dt,0.1):.0f} MB/s)", flush=True)
PY
df -h / "$WORK"
echo "QUALITY_SETUP_OK $(date -u +%Y-%m-%dT%H:%M:%SZ)"
