#!/usr/bin/env bash
set -euo pipefail

WORK="/root/bench"
LLAMA_DIR="$WORK/llama.cpp"
MODEL_DIR="$WORK/models/UD-Q4_K_M"
COMMIT="dd3417bdc507"

mkdir -p "$WORK/logs" "$WORK/baseline" "$WORK/sweep" "$MODEL_DIR"
exec > >(tee -a "$WORK/logs/setup.log") 2>&1

export PATH="/usr/local/cuda/bin:$PATH"
echo "=== [1/5] System & GPU inventory ==="
date -u
uname -a
nvidia-smi
nvidia-smi --query-gpu=name,driver_version,memory.total,power.max_limit,clocks.max.gr,clocks.max.mem,pcie.link.gen.max,pcie.link.width.max --format=csv
lscpu | grep -E 'Model name|CPU\(s\):|Thread|Core' || true
free -h
df -h / "$WORK"

echo "=== [2/5] Dependencies ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq cmake ninja-build git curl ccache >/dev/null
python3 -m pip install --break-system-packages -q --upgrade huggingface_hub hf_transfer

echo "=== [3/5] Clone & build llama.cpp @ $COMMIT (CUDA) ==="
if [ ! -d "$LLAMA_DIR/.git" ]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi
cd "$LLAMA_DIR"
git fetch --depth 1 origin "$COMMIT" 2>/dev/null || git fetch origin
git checkout --force "$COMMIT"
echo "Checked out: $(git rev-parse HEAD) — $(git log -1 --oneline)"

# Detect GPU compute capability (e.g. 12.0 -> 120 for RTX PRO 6000 Blackwell)
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ')
echo "Detected CUDA compute capability: sm_${ARCH}"

cmake -B build -G Ninja \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCH}" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF
BUILD_JOBS=$(nproc)
[ "$BUILD_JOBS" -gt 32 ] && BUILD_JOBS=32
cmake --build build --target llama-bench llama-server -j "$BUILD_JOBS"
"$LLAMA_DIR/build/bin/llama-bench" --version || true
"$LLAMA_DIR/build/bin/llama-server" --version || true

echo "=== [4/5] Download unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M ==="
export HF_HUB_ENABLE_HF_TRANSFER=1
python3 - <<'PY'
from huggingface_hub import hf_hub_download
import time, os
repo = "unsloth/Qwen4-35B-A3B-GGUF"
files = [
    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
]
for f in files:
    t0 = time.time()
    p = hf_hub_download(repo_id=repo, filename=f, local_dir="/root/bench/models")
    sz = os.path.getsize(p) / 1e9
    dt = time.time() - t0
    print(f"Downloaded {f}: {sz:.2f} GB in {dt:.1f}s ({sz*1000/max(dt,0.1):.0f} MB/s)", flush=True)
PY
ls -lh "$MODEL_DIR"

echo "=== [5/5] Quick 1-second CUDA sanity check ==="
"$LLAMA_DIR/build/bin/llama-bench" \
  -m "$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" \
  -ngl 99 -p 128 -n 16 -r 1 -o jsonl

echo "SETUP_OK $(date -u +%Y-%m-%dT%H:%M:%SZ)"
