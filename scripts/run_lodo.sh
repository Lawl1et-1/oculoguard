#!/usr/bin/env bash
# LODO suite (issue #15). Restart-safe. Seed-major order so every method has seed 0 before any has seed 1.
# 1) the phase-1 baseline predicts on the LODO evaluation sets (same images for every comparison);
# 2) 12 configs (3 held-out domains x 4 methods) x 3 seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
LOG=${OCULOGUARD_LOG_DIR:-logs}
for s in 0 1 2 3 4; do
  if [ ! -f "$OCULOGUARD_RUNS_DIR/baseline_r50/seed$s/preds/none/eyepacs_dg_trainval.npz" ]; then
    echo "=== baseline_r50 seed $s on LODO sets $(date +%T)"
    $PY scripts/run_train.py configs/baseline_r50.yaml --seeds "$s" --predict-only --tta none \
      --set "eval_sets=[eyepacs_dg/trainval, idrid_dg/trainval, aptos/trainval, idrid_dg/test, eyepacs_dg/test]" > "$LOG/baseline_r50_seed${s}_lodo_predict.log" 2>&1
  fi
done
for s in 0 1 2; do
  for held in E I A; do
    for m in erm groupdro mixstyle dann; do
      echo "=== lodo_${held}_${m} seed $s $(date +%T)"
      $PY scripts/run_dg.py configs/dg/lodo_${held}_${m}.yaml --seeds "$s" > "$LOG/lodo_${held}_${m}_seed$s.log" 2>&1 || echo "FAILED lodo_${held}_${m} seed $s"
    done
  done
done
echo "=== lodo done $(date +%T)"
