#!/usr/bin/env bash
# Issue #20: 384 px + multi-domain pooled ERM, EyePACS and IDRiD held out, 3 seeds. Restart-safe.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
LOG=${OCULOGUARD_LOG_DIR:-logs}
for s in 0 1 2; do
  for h in E I; do
    echo "=== lodo384_${h}_erm seed $s $(date +%T)"
    $PY scripts/run_dg.py configs/dg/lodo384_${h}_erm.yaml --seeds "$s" > "$LOG/lodo384_${h}_erm_seed$s.log" 2>&1 || echo "FAILED lodo384_${h}_erm seed $s"
  done
done
echo "=== combo done $(date +%T)"
