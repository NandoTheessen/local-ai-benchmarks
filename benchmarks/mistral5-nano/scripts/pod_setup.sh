#!/usr/bin/env bash
# Modular RunPod bootstrap for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) benchmarks.
# Handles Ubuntu 24.04 PEP-668 (--break-system-packages), NInfer .tar.zst.001 split names,
# Basalt CUDA-13 cuBLAS runtime check, Strata v0.2.41+, llama.cpp native SM, and lamq >= 0.8.8.
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.strata/bin:/usr/local/cuda/bin:$PATH"

ENGINES="strata,ninfer,llama"
WORK="/root/m5bench"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --engines) ENGINES="$2"; shift 2 ;;
    --work)    WORK="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$WORK"/{bin,models,datasets,results,logs,scripts}
exec > >(tee -a "$WORK/logs/setup.log") 2>&1

export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1

echo "=== [1/5] Hardware & CUDA Fingerprint ==="
date -u
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,compute_cap,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max --format=csv
SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' .')
echo "Detected SM=$SM"
lscpu | grep -E 'Model name|CPU\(s\):|Core|Socket|NUMA' || true
echo "cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo none)"
free -h
df -h / "$WORK"
nvcc --version || true

echo "=== [2/5] System & Python Dependencies ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq \
  git build-essential cmake ninja-build curl wget jq gcc g++ libcurl4-openssl-dev nodejs zstd numactl unzip >/dev/null
python3 -m pip install --break-system-packages -q --upgrade \
  huggingface_hub hf_transfer tokenizers pypdf

has_engine() {
  [[ ",$ENGINES," == *",$1,"* ]]
}

if has_engine strata; then
  echo "=== [3a] Install Strata (latest release >= 0.2.41) ==="
  curl -fsSL --connect-timeout 15 --max-time 120 \
    https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o /tmp/strata_install.sh
  sh /tmp/strata_install.sh
  which strata || true
  strata --version || true
fi

if has_engine ninfer; then
  echo "=== [3b] Install NInfer-all (pinned 2026-12-24.5 direct URL, SM=${SM}) ==="
  if [[ "$SM" -ge 120 ]]; then
    NINF_URL="https://github.com/iamwavecut/ninfer-all/releases/download/2026-12-24.5/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-5ee8ce9e6f4b.tar.zst.001"
  else
    NINF_URL="https://github.com/iamwavecut/ninfer-all/releases/download/2026-12-24.5/ninfer-linux-x64-cuda12.9-sm60-61-70-75-80-86-89-5ee8ce9e6f4b.tar.zst.001"
  fi
  mkdir -p "$WORK/ninfer"
  echo "Downloading NInfer: $NINF_URL"
  curl -fsSL --retry 3 "$NINF_URL" -o "$WORK/ninfer/archive.tar.zst"
  zstd -dc "$WORK/ninfer/archive.tar.zst" | tar -x -C "$WORK/ninfer"
  rm -f "$WORK/ninfer/archive.tar.zst"
  find "$WORK/ninfer" -maxdepth 4 -type f \( -name "ninfer" -o -name "ninfer-serve" \) -perm -111 \
    -exec ln -sf {} "$WORK/bin/" \;
  ls -la "$WORK/bin/" || true
fi

if has_engine basalt; then
  echo "=== [3c] Install Basalt (pinned direct URL, SM=${SM}) ==="
  B_URL=""
  if [[ "$SM" -ge 120 ]]; then
    B_URL="https://github.com/jesdga95/basalt/releases/download/v0.11.0/basalt-v0.11.0-linux-x64.tar.gz"
    python3 -m pip install --break-system-packages -q nvidia-cublas-cu13 nvidia-cuda-runtime-cu13 2>/dev/null || true
  elif [[ "$SM" -eq 89 ]]; then
    B_URL="https://github.com/FahadAlAlawi/Basalt-RTX40/releases/download/Basalt-RTX40-v0.3.17/basalt-rtx40-v0.3.17-linux-x64.tar.gz"
  else
    echo "[SKIP] Basalt needs sm_89 (Ada) or sm_120 (Blackwell); detected sm_${SM}."
  fi
  if [[ -n "$B_URL" ]]; then
    echo "Downloading Basalt: $B_URL"
    mkdir -p "$WORK/basalt"
    curl -fsSL --retry 3 "$B_URL" -o "$WORK/basalt/pkg.tar.gz"
    tar -xzf "$WORK/basalt/pkg.tar.gz" -C "$WORK/basalt"
    rm -f "$WORK/basalt/pkg.tar.gz"
    find "$WORK/basalt" -maxdepth 4 -type f \( -name "basalt" -o -name "basalt-bench" \) -perm -111 \
      -exec ln -sf {} "$WORK/bin/" \;
    ls -la "$WORK/bin/" || true
  fi
fi

if has_engine llama; then
  echo "=== [3d] Build llama.cpp (latest main, native SM=${SM}) ==="
  if [[ ! -d "$WORK/llama.cpp/.git" ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$WORK/llama.cpp"
  fi
  NCPU=$(nproc)
  JOBS=$(( NCPU > 24 ? 24 : NCPU ))
  cmake -S "$WORK/llama.cpp" -B "$WORK/llama.cpp/build" -G Ninja \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${SM}" \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF >/dev/null
  cmake --build "$WORK/llama.cpp/build" --target llama-server llama-bench -j"$JOBS"
  ln -sf "$WORK/llama.cpp/build/bin/llama-server" "$WORK/bin/llama-server"
  ln -sf "$WORK/llama.cpp/build/bin/llama-bench" "$WORK/bin/llama-bench"
  "$WORK/bin/llama-bench" --list-devices | tee "$WORK/results/llama_devices.txt"
fi

if has_engine lamq; then
  echo "=== [3e] Install LookAtMyQuant (lamq >= 0.8.8, CUDA) ==="
  python3 -m pip install --break-system-packages -q "lookatmyquant[cuda]>=0.8.8"
  which lamq && lamq --version || true
fi

echo "=== [4/5] Prepare Datasets & >1.15M-token Tekken Corpus ==="
EXTRA_ARGS=()
[[ -d "$WORK/llama.cpp" ]] && EXTRA_ARGS+=(--extra-dir "$WORK/llama.cpp/docs" --extra-dir "$WORK/llama.cpp/src")
python3 "$WORK/scripts/prepare_datasets.py" --out-dir "$WORK/datasets" --target-tokens 1150000 "${EXTRA_ARGS[@]}"

echo "=== [5/5] Host Hardware Profile (GPU, PCIe, RAM BW, NVMe) ==="
python3 "$WORK/scripts/telemetry.py" "$WORK/results/host_profile.json" >/dev/null
cat "$WORK/results/host_profile.json"

echo "POD_SETUP_DONE engines=$ENGINES $(date -u +%Y-%m-%dT%H:%M:%SZ)"
