#!/usr/bin/env bash
set -euo pipefail

TIER="${1:-ada2000-mtp3}"
NCMOE="${2:-12}"
WORK="${BENCH_WORK:-/root/bench}"
SCRIPTS="$WORK/scripts"

bash "$SCRIPTS/setup_ada2000_mtp3.sh" "$TIER"
python3 -u "$SCRIPTS/bench_ada2000_mtp3.py" "$TIER" "$NCMOE" 2>&1 | tee "$WORK/results/${TIER}_bench.log"

tar --exclude='models' --exclude='llama.cpp' --exclude='*.gguf' --exclude='*.tar.gz' \
    -czf "$WORK/${TIER}-artifacts.tar.gz" -C "$WORK" results logs scripts
ls -lh "$WORK/${TIER}-artifacts.tar.gz"
echo "RUN_ADA2000_MTP3_DONE $TIER"
