#!/usr/bin/env bash
set -euo pipefail
TIER="${1:?Usage: run_tier.sh <pro4500|rtx4090|rtx3090|rtx5080>}"
WORK="/root/bench"
mkdir -p "$WORK/logs" "$WORK/results"

bash "$WORK/scripts/setup_tier_pod.sh" "$TIER"
python3 -u "$WORK/scripts/bench_gpu_tier.py" "$TIER" 2>&1 | tee "$WORK/results/${TIER}_bench.log"

tar -czf "$WORK/${TIER}-artifacts.tar.gz" -C "$WORK" results logs scripts
ls -lh "$WORK/${TIER}-artifacts.tar.gz"
echo "TIER_JOB_DONE $TIER $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "$WORK/DONE"
