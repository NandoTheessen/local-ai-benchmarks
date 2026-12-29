#!/usr/bin/env bash
# Turnkey benchmark runner for an already-running Mistral 5 Nano server
# (e.g. your live NVFP4 / MXFP4 instance on RTX PRO 6000 96 GB).
#
# Usage:
#   bash run_rtx6000_reference.sh [BASE_URL] [ENGINE] [MAX_CTX] [LABEL]
#
# Examples:
#   bash run_rtx6000_reference.sh http://127.0.0.1:8000 vllm 1048576 rtx6000-nvfp4
#   bash run_rtx6000_reference.sh http://127.0.0.1:8080 basalt 262144 rtx6000-basalt
#   bash run_rtx6000_reference.sh http://127.0.0.1:8080 strata 1048576 rtx6000-strata
#
# Engines supported: vllm | strata | ninfer | basalt | llama | lamq | mlx
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8000}"
ENGINE="${2:-vllm}"
MAX_CTX="${3:-262144}"
LABEL="${4:-rtx6000-nvfp4-ref}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS="$ROOT_DIR/scripts"
DATA_DIR="$ROOT_DIR/datasets"
OUT_DIR="$ROOT_DIR/results/${LABEL}"
mkdir -p "$OUT_DIR"

echo "=== Mistral 5 Nano Reference Run ==="
echo "  URL:      $BASE_URL"
echo "  Engine:   $ENGINE"
echo "  Max Ctx:  $MAX_CTX"
echo "  Label:    $LABEL"
echo "  Out Dir:  $OUT_DIR"

# 1. Ensure Python tokenizers package is available for exact Tekken v15 slicing
python3 -c "import tokenizers" 2>/dev/null || \
  python3 -m pip install --break-system-packages -q tokenizers 2>/dev/null || \
  python3 -m pip install -q tokenizers

# 2. Prepare canonical datasets + >1.15M-token unique Tekken corpus (cached once)
python3 "$SCRIPTS/prepare_datasets.py" --out-dir "$DATA_DIR" --target-tokens 1150000

# 3. Probe local host hardware (GPU, PCIe, CPU, RAM bandwidth, NVMe read speed)
python3 "$SCRIPTS/telemetry.py" "$OUT_DIR/host_profile.json" >/dev/null

# 4. Track B: Speed, Prefill/Decode Ladder (2K -> max_ctx), Prefix Cache & ~92% Max-Ctx Needle
python3 "$SCRIPTS/speed_and_ctx_bench.py" \
  --url "$BASE_URL" \
  --engine "$ENGINE" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR/speed" \
  --run-id "${LABEL}-ctx${MAX_CTX}" \
  --tier "96gb" \
  --gpu "RTX-PRO-6000-96GB" \
  --vram-gb 96 \
  --ram-cap-gb "full" \
  --pack "${LABEL}" \
  --mtp "native" \
  --kv "fp8" \
  --max-ctx "$MAX_CTX" \
  --warm-profile "warm" \
  --skip-host-probe

# 5. Track A: Reference Accuracy Shootout (HumanEval 164 + AIME 2024 avg@3 [32K] + Multi-Hop + Breakout)
MH_DEPTHS="64000,128000"
if [[ "$MAX_CTX" -ge 262144 ]]; then MH_DEPTHS="${MH_DEPTHS},256000"; fi
if [[ "$MAX_CTX" -ge 524288 ]]; then MH_DEPTHS="${MH_DEPTHS},512000"; fi

python3 "$SCRIPTS/quality_eval.py" \
  --url "$BASE_URL" \
  --engine "$ENGINE" \
  --label "$LABEL" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR/quality" \
  --phases "humaneval,aime,multihop,breakout" \
  --he-effort low \
  --he-max-tokens 8192 \
  --aime-effort high \
  --aime-max-tokens 32768 \
  --aime-seeds "42,43,44" \
  --multihop-depths "$MH_DEPTHS" \
  --multihop-trials 3

# 6. Bundle results for easy transfer/merging
TAR_OUT="$ROOT_DIR/results/${LABEL}.tar.gz"
tar -czf "$TAR_OUT" -C "$ROOT_DIR/results" "$LABEL"
echo ""
echo "=== DONE! Results saved to: $OUT_DIR ==="
echo "=== Archive: $TAR_OUT ==="
