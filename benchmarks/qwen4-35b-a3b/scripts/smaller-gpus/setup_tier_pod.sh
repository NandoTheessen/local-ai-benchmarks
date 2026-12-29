#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/local/cuda/bin:$PATH"

TIER="${1:?Usage: setup_tier_pod.sh <pro4500|rtx4090|rtx3090|rtx5080>}"
WORK="/root/bench"
LLAMA_DIR="$WORK/llama.cpp"
MODEL_DIR="$WORK/models"
COMMIT="dd3417bdc507"

mkdir -p "$WORK/logs" "$WORK/results" "$MODEL_DIR"
exec > >(tee -a "$WORK/logs/setup.log") 2>&1

echo "=== [1/4] Tier=$TIER System & GPU Inventory ==="
date -u
nvidia-smi --query-gpu=name,driver_version,memory.total,power.max_limit,clocks.max.gr,clocks.max.mem,pcie.link.gen.max,pcie.link.width.max --format=csv
lscpu | grep -E 'Model name|CPU\(s\):' || true
free -h
df -h / "$WORK"
cat /sys/fs/cgroup/cpu.max 2>/dev/null || true

echo "=== [2/4] Dependencies ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq cmake ninja-build git curl ccache >/dev/null
python3 -m pip install --break-system-packages -q --upgrade huggingface_hub hf_transfer

echo "=== [3/4] Clone & build llama.cpp @ $COMMIT (CUDA) ==="
if [ ! -d "$LLAMA_DIR/.git" ]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi
cd "$LLAMA_DIR"
git fetch --depth 1 origin "$COMMIT" 2>/dev/null || git fetch origin
git checkout --force "$COMMIT"
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ')
echo "Detected CUDA compute capability: sm_${ARCH}"

cmake -B build -G Ninja \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCH}" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF
BUILD_JOBS=$(nproc); [ "$BUILD_JOBS" -gt 32 ] && BUILD_JOBS=32
cmake --build build --target llama-bench llama-server -j "$BUILD_JOBS"
# Fail fast if CUDA fails to initialize on a broken host node
"$LLAMA_DIR/build/bin/llama-bench" --list-devices | grep -qi "CUDA" || { echo "FATAL: CUDA device not visible to llama.cpp"; exit 99; }

echo "=== [4/4] Download Model(s) for Tier=$TIER ==="
export HF_XET_HIGH_PERFORMANCE=1
python3 - "$TIER" <<'PY'
from huggingface_hub import hf_hub_download
import sys, time, os

tier = sys.argv[1]
repo = "unsloth/Qwen4-35B-A3B-GGUF"
q4km = [
    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
]
iq4xs = [
    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
]

if tier == "pro4500":
    files = q4km
elif tier in ("rtx4090", "rtx3090"):
    files = iq4xs + q4km  # Primary 100%-VRAM UD-IQ4_XS + apples-to-apples UD-Q4_K_M check
elif tier == "rtx5080":
    files = iq4xs
else:
    raise SystemExit(f"Unknown tier: {tier}")

for f in files:
    t0 = time.time()
    p = hf_hub_download(repo_id=repo, filename=f, local_dir="/root/bench/models")
    sz = os.path.getsize(p) / 1e9
    dt = time.time() - t0
    print(f"Downloaded {f}: {sz:.2f} GB in {dt:.1f}s ({sz*1000/max(dt,0.1):.0f} MB/s)", flush=True)
PY
df -h / "$WORK"
echo "TIER_SETUP_OK $TIER $(date -u +%Y-%m-%dT%H:%M:%SZ)"
