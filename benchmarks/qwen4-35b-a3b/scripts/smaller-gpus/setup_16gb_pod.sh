#!/usr/bin/env bash
set -euo pipefail

TIER="${1:?Usage: setup_16gb_pod.sh <rtx5080-retest|secure16gb>}"
WORK="${BENCH_WORK:-/root/bench}"
mkdir -p "$WORK/logs" "$WORK/results" "$WORK/models" "$WORK/scripts"
exec > >(tee -a "$WORK/logs/setup.log") 2>&1

echo "=== [1/5] Hardware & Host Fingerprint ($TIER) ==="
date -u
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.current,compute_cap --format=csv
lscpu | grep -E 'Model name|CPU\(s\):|Thread|Core|Socket|NUMA|MHz' || true
echo "cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo none)"
echo "cgroup cpuset:  $(cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null || echo none)"
free -h
df -h /

echo "=== [2/5] Dependencies ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq cmake ninja-build git curl jq python3-pip gcc >/dev/null
pip install -q --break-system-packages huggingface_hub hf_transfer

echo "=== [3/5] Measure Host RAM Bandwidth (STREAM Triad, 768 MB) ==="
cat <<'CEOF' > "$WORK/stream_bw.c"
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
int main(int argc, char **argv) {
    int nthreads = argc > 1 ? atoi(argv[1]) : 4;
    omp_set_num_threads(nthreads);
    const size_t N = 32ULL * 1024 * 1024; // 32M doubles = 256 MB per array (768 MB total)
    double *a = NULL, *b = NULL, *c = NULL;
    if (posix_memalign((void**)&a, 64, N * sizeof(double)) ||
        posix_memalign((void**)&b, 64, N * sizeof(double)) ||
        posix_memalign((void**)&c, 64, N * sizeof(double))) return 1;
    #pragma omp parallel for
    for (size_t i = 0; i < N; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }
    double scalar = 3.0;
    double best = 1e9;
    for (int k = 0; k < 5; k++) {
        double t0 = omp_get_wtime();
        #pragma omp parallel for
        for (size_t i = 0; i < N; i++) a[i] = b[i] + scalar * c[i];
        double dt = omp_get_wtime() - t0;
        if (dt < best) best = dt;
    }
    double gbps = (3.0 * (double)N * sizeof(double)) / best / 1e9;
    printf("threads=%d triad_gbps=%.2f best_s=%.4f\n", nthreads, gbps, best);
    free(a); free(b); free(c);
    return 0;
}
CEOF
gcc -O3 -fopenmp -march=native "$WORK/stream_bw.c" -o "$WORK/stream_bw"
: > "$WORK/results/stream_bw.txt"
for nt in 1 2 4 6 8 12 16; do
    "$WORK/stream_bw" "$nt" | tee -a "$WORK/results/stream_bw.txt"
done

echo "=== [4/5] Build llama.cpp @ dd3417bdc (Single Target SM Arch) ==="
if [ ! -d "$WORK/llama.cpp/.git" ]; then
    git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git "$WORK/llama.cpp"
fi
cd "$WORK/llama.cpp"
git fetch --depth 1 origin dd3417bdc7f97686c08f891a2e25f8426707a219 2>/dev/null || git fetch origin
git checkout -f dd3417bdc

SM_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' .')
echo "Detected CUDA SM arch: $SM_ARCH"
NCPU=$(nproc)
BUILD_JOBS=$(( NCPU > 24 ? 24 : NCPU ))
cmake -B build -G Ninja \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$SM_ARCH" \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF >/dev/null
cmake --build build -j "$BUILD_JOBS" --target llama-bench llama-server

echo "=== Fail-Fast CUDA Check ==="
"$WORK/llama.cpp/build/bin/llama-bench" --list-devices | tee "$WORK/results/devices.txt"
if ! grep -qi "CUDA" "$WORK/results/devices.txt"; then
    echo "FATAL: CUDA device not visible to llama.cpp!" >&2
    exit 42
fi

echo "=== [5/5] Download UD-IQ4_XS (32.0 GB) + UD-IQ3_XXS (28.7 GB) ==="
HF_HUB_ENABLE_HF_TRANSFER=1 python3 - <<'PYEOF'
import os, time
from huggingface_hub import hf_hub_download

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
DEST = os.path.join(os.environ.get("BENCH_WORK", "/root/bench"), "models")
files = [
    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
    "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
    "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
]
for fn in files:
    t0 = time.time()
    p = hf_hub_download(repo_id=REPO, filename=fn, local_dir=DEST)
    sz = os.path.getsize(p)
    dt = max(time.time() - t0, 0.1)
    print(f"Downloaded {fn}: {sz/1e9:.2f} GB in {dt:.1f}s ({sz/1e6/dt:.0f} MB/s)", flush=True)
PYEOF

echo "SETUP_16GB_OK $TIER $(date -u +%Y-%m-%dT%H:%M:%SZ)"
