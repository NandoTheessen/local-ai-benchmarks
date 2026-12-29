#!/usr/bin/env bash
set -euo pipefail

TIER="${1:?Usage: run_16gb.sh <rtx5080-retest|secure16gb>}"
WORK="${BENCH_WORK:-/root/bench}"
SCRIPTS="$WORK/scripts"

bash "$SCRIPTS/setup_16gb_pod.sh" "$TIER"
python3 -u "$SCRIPTS/bench_16gb_retest.py" "$TIER" 2>&1 | tee "$WORK/results/${TIER}_bench.log"

tar --exclude='models' --exclude='llama.cpp' --exclude='*.gguf' --exclude='*.tar.gz' \
    -czf "$WORK/${TIER}-artifacts.tar.gz" -C "$WORK" results logs scripts
ls -lh "$WORK/${TIER}-artifacts.tar.gz"
echo "RUN_16GB_DONE $TIER"
