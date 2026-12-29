#!/usr/bin/env bash
# Modular RunPod bootstrap for Meta Muse Glimmer 1.5 30B benchmarks.
# Engines supported:
#   strata       - Niko1221/Strata latest (strata-glimmer, hybrid CPU/GPU FFN on <11.5 GB)
#   ninfer       - iamwavecut/ninfer-all 2026-12-26.16 (GSQ-RCO + DFlash-2, CUDA 13.4 / 12.9)
#   basalt       - jesdga95/basalt (builds main w/ --kv-resident auto if CUDA 13 nvcc available,
#                  always installs prebuilt v0.11.0 w/ Dense STQ PAIR1 as fast guaranteed baseline)
#   strata_sm86  - alesha-pro/Strata muse-glimmer15-sm86 (Ampere sm_86 custom engine, needs CUDA 13)
#   llama        - llama.cpp main w/ q4_1-q4_1 FlashAttention & draft-dflash
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.strata/bin:/usr/local/cuda-13.0/bin:/usr/local/cuda/bin:$PATH"

ENGINES="strata,ninfer,llama"
WORK="/root/glimmerbench"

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
  git build-essential cmake ninja-build curl wget jq gcc g++ libssl-dev libcurl4-openssl-dev nodejs zstd numactl unzip >/dev/null
python3 -m pip install --break-system-packages -q --upgrade \
  huggingface_hub hf_transfer tokenizers jinja2 pypdf regex 2>/dev/null || \
python3 -m pip install -q --upgrade \
  huggingface_hub hf_transfer tokenizers jinja2 pypdf regex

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
  echo "Installing CUDA 13.0 toolkit + libcublas-13-0 (for Basalt / alesha-pro sm_86)..."
  # Remove conflicting legacy cuda repo files from RunPod base image (Signed-By clash)
  rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/cuda*.sources 2>/dev/null || true
  if [[ ! -f /tmp/cuda-keyring.deb ]]; then
    curl -fsSL --retry 2 https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -o /tmp/cuda-keyring.deb || return 1
  fi
  dpkg -i /tmp/cuda-keyring.deb >/dev/null || return 1
  apt-get update -qq || return 1
  apt-get install -y -qq cuda-nvcc-13-0 cuda-cudart-dev-13-0 libcublas-13-0 libcublas-dev-13-0 cuda-cccl-13-0 cuda-nvml-dev-13-0 >/dev/null 2>&1 || \
    apt-get install -y -qq cuda-toolkit-13-0 >/dev/null 2>&1 || return 1
  echo "/usr/local/cuda-13.0/lib64" > /etc/ld.so.conf.d/cuda-13-0.conf
  ldconfig || true
  export PATH="/usr/local/cuda-13.0/bin:$PATH"
  nvcc --version || return 1
}

if has_engine strata; then
  echo "=== [3a] Install Strata (latest release >= 0.2.44 with strata-glimmer) ==="
  if command -v strata >/dev/null 2>&1; then
    echo "Strata already installed: $(strata --version 2>&1 || true)"
  else
    curl -fsSL --connect-timeout 15 --max-time 120 \
      https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o /tmp/strata_install.sh
    sh /tmp/strata_install.sh
    which strata || true
    strata --version || true
  fi
fi

if has_engine ninfer; then
  echo "=== [3b] Install NInfer-all (pinned 2026-12-26.16, SM=${SM}) ==="
  if [[ -x "$WORK/bin/ninfer-serve" ]]; then
    echo "NInfer-all already installed: $WORK/bin/ninfer-serve"
  else
    if [[ "$SM" -ge 120 ]]; then
      NINF_URL="https://github.com/iamwavecut/ninfer-all/releases/download/2026-12-26.16/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f52abfe5bf7b.tar.zst.001"
    else
      NINF_URL="https://github.com/iamwavecut/ninfer-all/releases/download/2026-12-26.16/ninfer-linux-x64-cuda12.9-sm60-61-70-75-80-86-89-f52abfe5bf7b.tar.zst.001"
    fi
    mkdir -p "$WORK/ninfer"
    curl -fsSL --retry 3 "$NINF_URL" -o "$WORK/ninfer/archive.tar.zst"
    zstd -dc "$WORK/ninfer/archive.tar.zst" | tar -x -C "$WORK/ninfer"
    rm -f "$WORK/ninfer/archive.tar.zst"
    find "$WORK/ninfer" -maxdepth 4 -type f \( -name "ninfer" -o -name "ninfer-serve" \) -perm -111 \
      -exec ln -sf {} "$WORK/bin/" \;
    ls -la "$WORK/bin/" || true
  fi
fi

if has_engine basalt; then
  echo "=== [3c] Install Basalt (SM=${SM}) ==="
  if [[ "$SM" -ge 120 ]]; then
    if [[ ! -x "$WORK/basalt_v011/basalt-v0.11.0-linux-x64/bin/basalt" ]]; then
      mkdir -p "$WORK/basalt_v011"
      curl -fsSL --retry 3 \
        "https://github.com/jesdga95/basalt/releases/download/v0.11.0/basalt-v0.11.0-linux-x64.tar.gz" \
        -o "$WORK/basalt_v011/pkg.tar.gz"
      tar -xzf "$WORK/basalt_v011/pkg.tar.gz" -C "$WORK/basalt_v011"
      rm -f "$WORK/basalt_v011/pkg.tar.gz"
    fi
    find "$WORK/basalt_v011" -maxdepth 4 -type f -name "basalt" -perm -111 -exec ln -sf {} "$WORK/bin/basalt" \;

    # Try building latest Basalt main (museglimmer-only) to unlock Dec 24 --kv-resident auto & 722 MiB embd offload
    if ensure_cuda13_nvcc; then
      echo "Building Basalt main (museglimmer-only) for --kv-resident auto..."
      if (
        set -e
        curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1 || true
        export PATH="$HOME/.local/bin:/usr/local/cuda-13.0/bin:$PATH"
        rm -rf "$WORK/basalt_main"
        git clone --depth 1 https://github.com/jesdga95/basalt.git "$WORK/basalt_main"
        cd "$WORK/basalt_main"
        NCPU=$(nproc); JOBS=$(( NCPU > 24 ? 24 : NCPU ))
        cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_CUDA_COMPILER="$(which nvcc)" \
          -DCMAKE_CUDA_ARCHITECTURES="${SM}" \
          -DBASALT_MODELS=museglimmer >/dev/null
        cmake --build build -j"$JOBS" >/dev/null
        if [[ -x "$WORK/basalt_main/bin/basalt" ]]; then
          ln -sf "$WORK/basalt_main/bin/basalt" "$WORK/bin/basalt"
          echo "BASALT_MAIN_READY=1"
        fi
      ); then
        echo "Using freshly built Basalt main (supports --kv-resident auto)!"
      else
        echo "[WARN] Basalt main source build failed; falling back to prebuilt Basalt v0.11.0 (STQ supported)."
      fi
    else
      echo "[WARN] CUDA 13 nvcc unavailable; using prebuilt Basalt v0.11.0 (STQ supported, no --kv-resident auto)."
    fi
  else
    echo "[SKIP] Basalt STQ requires Blackwell sm_120+; detected sm_${SM}."
  fi
fi

if has_engine strata_sm86; then
  echo "=== [3d] Build alesha-pro/Strata (muse-glimmer15-sm86, SM=${SM}) ==="
  if [[ "$SM" -eq 86 ]]; then
    if ensure_cuda13_nvcc; then
      if (
        set -e
        rm -rf "$WORK/strata_sm86"
        git clone --depth 1 --single-branch --branch muse-glimmer15-sm86 \
          https://github.com/alesha-pro/Strata.git "$WORK/strata_sm86"
        cd "$WORK/strata_sm86/engine/src/glimmer15"
        NCPU=$(nproc); JOBS=$(( NCPU > 12 ? 12 : NCPU ))
        cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_CUDA_ARCHITECTURES=86 -DGLIMMER_GGUF=ON
        cmake --build build --target runner -j"$JOBS"
        echo "STRATA_SM86_READY=1"
      ); then
        echo "alesha-pro/Strata glimmer_runner built cleanly!"
      else
        echo "[WARN] alesha-pro/Strata build failed; continuing with upstream Strata + NInfer."
      fi
    else
      echo "[WARN] CUDA 13 nvcc unavailable for alesha-pro/Strata; skipping."
    fi
  else
    echo "[SKIP] alesha-pro/Strata targets sm_86 only; detected sm_${SM}."
  fi
fi

if has_engine llama; then
  echo "=== [3e] Build llama.cpp (latest main, SM=${SM}, q4_1 FA enabled) ==="
  if (
    set -e
    if [[ ! -d "$WORK/llama.cpp/.git" ]]; then
      git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$WORK/llama.cpp"
    fi
    NCPU=$(nproc)
    JOBS=$(( NCPU > 24 ? 24 : NCPU ))
    cmake -S "$WORK/llama.cpp" -B "$WORK/llama.cpp/build" -G Ninja \
      -DGGML_CUDA=ON \
      -DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1" \
      -DCMAKE_CUDA_ARCHITECTURES="${SM}" \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF >/dev/null
    cmake --build "$WORK/llama.cpp/build" --target llama-server -j"$JOBS"
    ln -sf "$WORK/llama.cpp/build/bin/llama-server" "$WORK/bin/llama-server"
  ); then
    echo "LLAMA_CPP_READY=1"
  else
    echo "[WARN] llama.cpp build failed; continuing with remaining engines."
  fi
fi

echo "=== [4/5] Prepare Datasets & >1.15M-token Muse Glimmer 1.5 Corpus ==="
if [[ -s "$WORK/datasets/longctx_tokens.u32" && -s "$WORK/datasets/humaneval.jsonl" && -s "$WORK/datasets/aime2024.jsonl" ]]; then
  echo "Datasets already prepared in $WORK/datasets"
else
  EXTRA_ARGS=()
  [[ -d "$WORK/llama.cpp" ]] && EXTRA_ARGS+=(--extra-dir "$WORK/llama.cpp/docs" --extra-dir "$WORK/llama.cpp/src")
  python3 "$WORK/scripts/prepare_datasets.py" --out-dir "$WORK/datasets" --target-tokens 1150000 "${EXTRA_ARGS[@]}"
fi

echo "=== [5/5] Host Hardware Profile (GPU, PCIe, RAM BW, NVMe) ==="
python3 "$WORK/scripts/telemetry.py" "$WORK/results/host_profile.json" >/dev/null
cat "$WORK/results/host_profile.json"

echo "POD_SETUP_DONE engines=$ENGINES $(date -u +%Y-%m-%dT%H:%M:%SZ)"
