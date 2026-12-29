#!/usr/bin/env bash
set -euo pipefail

WORK="/root/bench"
SCRIPTS="$WORK/scripts"
mkdir -p "$WORK/logs" "$WORK/baseline" "$WORK/sweep"

echo "=== Starting full RTX PRO 6000 benchmark suite at $(date -u) ==="

echo "--- [Phase 1/3] bench.py (Baseline 32K real prompts) ---"
python3 -u "$SCRIPTS/bench.py" "$WORK/baseline" 2>&1 | tee "$WORK/baseline/baseline.log"

echo "--- [Phase 2/3] stage12.py (llama-bench depth & flag sweep) ---"
python3 -u "$SCRIPTS/stage12.py" 2>&1 | tee "$WORK/sweep/stage12.log"

echo "--- [Phase 3/3] stage34.py (Stage 3 winner + Stage 4 server suite) ---"
python3 -u "$SCRIPTS/stage34.py" 2>&1 | tee "$WORK/sweep/stage34.log"

echo "--- Packing artifacts ---"
tar -czf "$WORK/rtx6000-artifacts.tar.gz" -C "$WORK" baseline sweep logs scripts
ls -lh "$WORK/rtx6000-artifacts.tar.gz"

echo "ALL_BENCHMARKS_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "$WORK/DONE"
