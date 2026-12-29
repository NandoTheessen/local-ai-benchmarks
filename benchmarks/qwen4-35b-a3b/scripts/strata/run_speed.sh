#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
TIER="${1:?Usage: run_speed.sh <tier> [extra args...]}"
shift
WORK="${BENCH_WORK:-/root/strata_bench}"
SCRIPTS="$WORK/scripts"

MODE="${SETUP_MODE:-speed}"
bash "$SCRIPTS/setup_strata_pod.sh" "$MODE" "$TIER"
python3 -u "$SCRIPTS/bench_strata_speed.py" --tier "$TIER" "$@" 2>&1 | tee "$WORK/results/${TIER}_speed.log"

tar --exclude='models' --exclude='llama.cpp' --exclude='*.gguf' --exclude='*.strata' --exclude='*.tar.gz' \
    -czf "$WORK/${TIER}-artifacts.tar.gz" -C "$WORK" results logs scripts
ls -lh "$WORK/${TIER}-artifacts.tar.gz"
echo "RUN_SPEED_DONE $TIER"
