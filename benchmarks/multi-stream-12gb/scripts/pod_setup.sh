#!/usr/bin/env bash
# Modular RunPod bootstrap for 12 GB VRAM + 32 GB System RAM Multi-Stream Benchmarks
# Models: Mistral 5 Nano (95B-A7B), Qwen 4 35B A3B, Muse Glimmer 1.5 30B
# Engines:
#   ninfer   - iamwavecut/ninfer-all 2026-12-27.20 (OrbitQuant STQ + MXFP4 + GSQ-RCO + Cont. Batch)
#   strata   - Niko1221/Strata latest (>=0.2.44) (Qwen4 --parallel, Glimmer --parallel)
#   basalt   - jesdga95/basalt (Blackwell sm_120: v0.11.0 + main build if CUDA 13 nvcc)
#              OR FahadAlAlawi/Basalt-RTX40 v0.3.19 (Ada sm_89)
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.strata/bin:/usr/local/cuda-13.0/bin:/usr/local/cuda/bin:$PATH"

ENGINES="ninfer,strata"
WORK="/root/msbench"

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
echo "cgroup memory.max: $(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo none)"
free -h
df -h / "$WORK"
nvcc --version || true

echo "=== [2/5] System & Python Dependencies ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq \
  python3 python3-pip git build-essential cmake ninja-build curl wget jq gcc g++ libssl-dev libcurl4-openssl-dev zstd numactl unzip psmisc >/dev/null
python3 -m pip install --break-system-packages -q --upgrade \
  huggingface_hub hf_transfer tokenizers jinja2 2>/dev/null || \
python3 -m pip install -q --upgrade \
  huggingface_hub hf_transfer tokenizers jinja2

has_engine() {
  [[ ",$ENGINES," == *",$1,"* ]]
}

ensure_cuda13_nvcc() {
  if command -v nvcc >/dev/null 2>&1 && nvcc --version | grep -q 'release 13\.'; then
    echo "CUDA 13 nvcc already present: $(which nvcc)"
    return 0
  fi
  if [[ -x /usr/local/cuda-13.0/bin/nvcc ]] && ldconfig -p | grep -q 'libcublasLt\.so\.13'; then
    export PATH="/usr/local/cuda-13.0/bin:$PATH"
    return 0
  fi
  echo "Installing CUDA 13.0 toolkit for Basalt main build..."
  rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/cuda*.sources 2>/dev/null || true
  if [[ ! -f /tmp/cuda-keyring.deb ]]; then
    curl -fsSL --retry 2 https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -o /tmp/cuda-keyring.deb || return 1
  fi
  dpkg -i /tmp/cuda-keyring.deb >/dev/null || return 1
  apt-get update -qq || return 1
  apt-get install -y -qq cuda-nvcc-13-0 cuda-cudart-dev-13-0 libcublas-13-0 libcublas-dev-13-0 cuda-cccl-13-0 cuda-nvml-dev-13-0 >/dev/null 2>&1 || return 1
  echo "/usr/local/cuda-13.0/lib64" > /etc/ld.so.conf.d/cuda-13-0.conf
  ldconfig || true
  export PATH="/usr/local/cuda-13.0/bin:$PATH"
  nvcc --version || return 1
}

if has_engine ninfer; then
  echo "=== [3a] Install NInfer-all (2026-12-28.3, SM=${SM}) ==="
  if [[ ! -x "$WORK/bin/ninfer-serve" ]]; then
    if [[ "$SM" -ge 120 ]]; then
      NINF_URL="https://github.com/iamwavecut/ninfer-all/releases/download/2026-12-28.3/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-2ae49c7760df.tar.zst.001"
    else
      NINF_URL="https://github.com/iamwavecut/ninfer-all/releases/download/2026-12-28.3/ninfer-linux-x64-cuda12.9-sm60-61-70-75-80-86-89-2ae49c7760df.tar.zst.001"
    fi
    mkdir -p "$WORK/ninfer"
    echo "Downloading NInfer: $NINF_URL"
    curl -fsSL --retry 3 "$NINF_URL" -o "$WORK/ninfer/archive.tar.zst"
    zstd -dc "$WORK/ninfer/archive.tar.zst" | tar -x -C "$WORK/ninfer"
    rm -f "$WORK/ninfer/archive.tar.zst"
    find "$WORK/ninfer" -maxdepth 4 -type f \( -name "ninfer" -o -name "ninfer-serve" \) -perm -111 \
      -exec ln -sf {} "$WORK/bin/" \;
    ls -la "$WORK/bin/"
  fi
fi

if has_engine strata; then
  echo "=== [3b] Install Strata (latest >= v0.2.44) ==="
  if ! command -v strata >/dev/null 2>&1; then
    curl -fsSL --connect-timeout 15 --max-time 120 \
      https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o /tmp/strata_install.sh
    sh /tmp/strata_install.sh
  fi
  which strata || true
  strata --version || true
fi

if has_engine basalt; then
  echo "=== [3c] Install Basalt (SM=${SM}) ==="
  if [[ "$SM" -ge 120 ]]; then
    mkdir -p "$WORK/basalt_v011"
    if [[ ! -x "$WORK/bin/basalt" ]]; then
      curl -fsSL --retry 3 \
        "https://github.com/jesdga95/basalt/releases/download/v0.11.0/basalt-v0.11.0-linux-x64.tar.gz" \
        -o "$WORK/basalt_v011/pkg.tar.gz"
      tar -xzf "$WORK/basalt_v011/pkg.tar.gz" -C "$WORK/basalt_v011"
      rm -f "$WORK/basalt_v011/pkg.tar.gz"
      find "$WORK/basalt_v011" -maxdepth 4 -type f -name "basalt" -perm -111 -exec ln -sf {} "$WORK/bin/basalt" \;
      python3 -m pip install --break-system-packages -q nvidia-cublas-cu13 nvidia-cuda-runtime-cu13 2>/dev/null || true
    fi
    # Build latest Basalt main for mistral5 + qwen4exp + museglimmer (--kv-resident auto & host KV)
    if ensure_cuda13_nvcc; then
      echo "Building Basalt main (mistral5,qwen4exp,museglimmer)..."
      if (
        set -e
        rm -rf "$WORK/basalt_main"
        git clone --depth 1 https://github.com/jesdga95/basalt.git "$WORK/basalt_main"
        cd "$WORK/basalt_main"
        NCPU=$(nproc); JOBS=$(( NCPU > 24 ? 24 : NCPU ))
        cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_CUDA_COMPILER="$(which nvcc)" \
          -DCMAKE_CUDA_ARCHITECTURES="${SM}" \
          -DBASALT_MODELS="mistral5;qwen4exp;museglimmer" >/dev/null
        cmake --build build -j"$JOBS" >/dev/null
        if [[ -x "$WORK/basalt_main/bin/basalt" ]]; then
          ln -sf "$WORK/basalt_main/bin/basalt" "$WORK/bin/basalt"
          rm -rf "$WORK/basalt_main/build" "$WORK/basalt_main/.git" "$WORK/basalt_v011"
          apt-get clean >/dev/null 2>&1 || true
          rm -rf /var/lib/apt/lists/* /tmp/cuda-keyring.deb /root/.cache/pip 2>/dev/null || true
          echo "BASALT_MAIN_READY=1"
        fi
      ); then
        echo "Using freshly built Basalt main!"
      else
        echo "[WARN] Basalt main build failed; keeping prebuilt v0.11.0."
      fi
    fi
  elif [[ "$SM" -eq 89 ]]; then
    mkdir -p "$WORK/basalt_rtx40"
    curl -fsSL --retry 3 \
      "https://github.com/FahadAlAlawi/Basalt-RTX40/releases/download/Basalt-RTX40-v0.3.19/basalt-rtx40-v0.3.19-linux-x64.tar.gz" \
      -o "$WORK/basalt_rtx40/pkg.tar.gz"
    tar -xzf "$WORK/basalt_rtx40/pkg.tar.gz" -C "$WORK/basalt_rtx40"
    rm -f "$WORK/basalt_rtx40/pkg.tar.gz"
    find "$WORK/basalt_rtx40" -maxdepth 4 -type f -name "basalt" -perm -111 -exec ln -sf {} "$WORK/bin/basalt" \;
    python3 -m pip install --break-system-packages -q nvidia-cublas-cu13 nvidia-cuda-runtime-cu13 2>/dev/null || true
    ls -la "$WORK/bin/basalt"
  else
    echo "[SKIP] Basalt requires Ada (sm_89) or Blackwell (sm_120+); detected sm_${SM}."
  fi
fi

echo "=== [4/5] Prepare Tokenized Multi-Model Long-Context Corpora ==="
python3 "$WORK/scripts/prepare_corpora.py" --out-dir "$WORK/datasets" --target-tokens 600000

echo "=== [5/5] Host Hardware Profile (GPU, PCIe, RAM BW, NVMe) ==="
python3 "$WORK/scripts/telemetry.py" "$WORK/results/host_profile.json" >/dev/null
cat "$WORK/results/host_profile.json"

echo "POD_SETUP_DONE engines=$ENGINES $(date -u +%Y-%m-%dT%H:%M:%SZ)"
