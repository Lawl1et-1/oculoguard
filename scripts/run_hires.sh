#!/usr/bin/env bash
# Resolution study (issue #11). Restart-safe: a (config, seed) with eyepacs predictions is skipped.
# Run from any checkout; data and runs come from OCULOGUARD_DATA_DIR / OCULOGUARD_RUNS_DIR.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
for r in 384 512; do
  for s in 0 1 2; do
    d="$OCULOGUARD_RUNS_DIR/hires${r}_r50/seed$s"
    if [ -f "$d/preds/none/eyepacs_test.npz" ]; then echo "skip hires$r seed$s"; continue; fi
    echo "=== hires$r seed $s $(date +%T)"
    $PY scripts/run_train.py configs/hires${r}_r50.yaml --seeds "$s" > "$OCULOGUARD_RUNS_DIR/../logs/hires${r}_r50_seed$s.log" 2>&1
  done
done
echo "=== hires done $(date +%T)"
