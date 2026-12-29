#!/usr/bin/env bash
set -euo pipefail
WORK="/root/qeval"
mkdir -p "$WORK/logs" "$WORK/results"

bash "$WORK/scripts/setup_quality_pod.sh"
python3 -u "$WORK/scripts/run_quality_eval.py" 2>&1 | tee "$WORK/results/quality_eval.log"

tar -czf "$WORK/qeval-artifacts.tar.gz" -C "$WORK" results logs scripts
ls -lh "$WORK/qeval-artifacts.tar.gz"
echo "QUALITY_JOB_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "$WORK/DONE"
