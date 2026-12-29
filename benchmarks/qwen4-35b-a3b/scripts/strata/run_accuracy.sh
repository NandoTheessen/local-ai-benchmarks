#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
WORK="${BENCH_WORK:-/root/strata_bench}"
SCRIPTS="$WORK/scripts"

bash "$SCRIPTS/setup_strata_pod.sh" accuracy accuracy-pod
python3 -u "$SCRIPTS/bench_strata_accuracy.py" 2>&1 | tee "$WORK/results/accuracy_bench.log"

tar --exclude='models' --exclude='llama.cpp' --exclude='*.gguf' --exclude='*.strata' --exclude='*.tar.gz' \
    -czf "$WORK/strata-accuracy-artifacts.tar.gz" -C "$WORK" results logs scripts
ls -lh "$WORK/strata-accuracy-artifacts.tar.gz"
echo "RUN_ACCURACY_DONE"
