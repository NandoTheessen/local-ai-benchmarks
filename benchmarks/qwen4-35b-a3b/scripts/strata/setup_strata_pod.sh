#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"

MODE="${1:?Usage: setup_strata_pod.sh <accuracy|speed> [tier_name]}"
TIER="${2:-$MODE}"
WORK="${BENCH_WORK:-/root/strata_bench}"
MODELS="$WORK/models"
DATA="$WORK/datasets"
LLAMA_DIR="$WORK/llama.cpp"
LLAMA_COMMIT="dd3417bdc7f97686c08f891a2e25f8426707a219"

mkdir -p "$WORK/logs" "$WORK/results" "$MODELS/strata" "$MODELS/unsloth" "$DATA"
exec > >(tee -a "$WORK/logs/setup.log") 2>&1

echo "=== [1/6] Hardware & Host Fingerprint (mode=$MODE tier=$TIER) ==="
date -u
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,power.default_limit,power.max_limit,compute_cap,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current --format=csv
lscpu | grep -E 'Model name|CPU\(s\):|Thread|Core|Socket|NUMA|MHz' || true
echo "cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo none)"
echo "cgroup cpuset:  $(cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null || echo none)"
free -h
df -h / "$WORK"

echo "=== [2/6] Dependencies ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq cmake ninja-build git curl jq gcc nodejs numactl >/dev/null
python3 -m pip install --break-system-packages -q --upgrade huggingface_hub hf_transfer pyarrow

echo "=== [3/6] Measure Host RAM Bandwidth (STREAM Triad, 768 MB) ==="
cat <<'CEOF' > "$WORK/stream_bw.c"
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
int main(int argc, char **argv) {
    int nthreads = argc > 1 ? atoi(argv[1]) : 4;
    omp_set_num_threads(nthreads);
    const size_t N = 32ULL * 1024 * 1024;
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

echo "=== [4/6] Install Strata Terminal (official latest release) ==="
curl -fsSL --connect-timeout 15 --max-time 120 \
    https://github.com/Niko1221/Strata/releases/latest/download/install.sh \
    -o /tmp/strata_install.sh
sh /tmp/strata_install.sh
which strata
strata --version || true

echo "=== [5/6] Clone (and build if needed) llama.cpp @ dd3417bdc ==="
if [ ! -d "$LLAMA_DIR/.git" ]; then
    git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi
cd "$LLAMA_DIR"
git fetch --depth 1 origin "$LLAMA_COMMIT" 2>/dev/null || git fetch origin
git checkout -f dd3417bdc
if [ "$MODE" != "strata_only" ] && [ "$MODE" != "speed8gb" ]; then
    SM_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' .')
    NCPU=$(nproc)
    BUILD_JOBS=$(( NCPU > 24 ? 24 : NCPU ))
    echo "Building llama.cpp for sm_${SM_ARCH} with -j ${BUILD_JOBS}"
    cmake -B build -G Ninja \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="$SM_ARCH" \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF >/dev/null
    cmake --build build -j "$BUILD_JOBS" --target llama-server llama-bench
    "$LLAMA_DIR/build/bin/llama-bench" --list-devices | tee "$WORK/results/llama_devices.txt"
    if ! grep -qi "CUDA" "$WORK/results/llama_devices.txt"; then
        echo "FATAL: CUDA device not visible to llama.cpp!" >&2
        exit 42
    fi
else
    echo "Skipping llama.cpp compile (MODE=strata_only; repo kept for canonical corpus)"
fi

echo "=== [6/6] Download Datasets & Model Packs (HF fast transfer) ==="
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1

python3 - "$MODE" "$WORK" <<'PY'
import json, os, pathlib, sys, time, urllib.request
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

mode = sys.argv[1]
work = pathlib.Path(sys.argv[2])
data_dir = work / "datasets"
strata_dir = work / "models/strata"
unsloth_dir = work / "models/unsloth"

# 1. Eval datasets (needed for accuracy AND 10-task offload sanity check on speed pods)
for url, fname in [
    ("https://huggingface.co/datasets/openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet", "humaneval.parquet"),
    ("https://huggingface.co/datasets/Maxwell-Jia/AIME_2024/resolve/main/aime_2024_problems.parquet", "aime2024.parquet"),
]:
    p = data_dir / fname
    if not p.exists():
        urllib.request.urlretrieve(url, p)
he = pq.read_table(data_dir / "humaneval.parquet").to_pylist()
(data_dir / "humaneval.jsonl").write_text("\n".join(json.dumps(r) for r in he) + "\n")
aime = pq.read_table(data_dir / "aime2024.parquet").to_pylist()
(data_dir / "aime2024.jsonl").write_text("\n".join(json.dumps(r) for r in aime) + "\n")
print(f"Datasets ready: HumanEval={len(he)}, AIME2024={len(aime)}", flush=True)

# 2. Strata Qwen4-35B-A3B files
strata_repo = "strata-engine/Qwen4-35B-A3B-Strata"
strata_files = [
    "Qwen4-35B-A3B-Compact-v3.strata",
    "Qwen4-35B-A3B-Compact.strata",
    "Qwen4-35B-A3B-PLE-Q4.gguf",
    "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata",
    "tokenizer/SHA256SUMS.txt",
    "tokenizer/chat_template.jinja",
    "tokenizer/generation_config.json",
    "tokenizer/tiktoken.model",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
]
if mode != "speed8gb":
    strata_files.insert(2, "Qwen4-35B-A3B-Balanced-v3.strata")
for fn in strata_files:
    t0 = time.time()
    p = hf_hub_download(repo_id=strata_repo, filename=fn, local_dir=str(strata_dir))
    sz = os.path.getsize(p)
    dt = max(time.time() - t0, 0.1)
    print(f"Downloaded {fn}: {sz/1e9:.2f} GB in {dt:.1f}s ({sz/1e6/dt:.0f} MB/s)", flush=True)

# 3. Unsloth GGUF baseline (UD-Q4_K_M on accuracy pod; UD-IQ4_XS on >=12GB speed pods)
unsloth_repo = "unsloth/Qwen4-35B-A3B-GGUF"
if mode == "accuracy":
    ufiles = [
        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
    ]
elif mode in ("speed8gb", "strata_only"):
    ufiles = []
else:
    ufiles = [
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
    ]
for fn in ufiles:
    t0 = time.time()
    p = hf_hub_download(repo_id=unsloth_repo, filename=fn, local_dir=str(unsloth_dir))
    sz = os.path.getsize(p)
    dt = max(time.time() - t0, 0.1)
    print(f"Downloaded {fn}: {sz/1e9:.2f} GB in {dt:.1f}s ({sz/1e6/dt:.0f} MB/s)", flush=True)
PY

df -h / "$WORK"
echo "SETUP_STRATA_POD_OK mode=$MODE tier=$TIER $(date -u +%Y-%m-%dT%H:%M:%SZ)"
