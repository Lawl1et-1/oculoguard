#!/usr/bin/env bash
# Phase-2 GPU work that runs after the LODO suite (exact commands, for reproducibility).
# Runs from this checkout; data and runs come from OCULOGUARD_DATA_DIR / OCULOGUARD_RUNS_DIR (defaults: ./data, ./runs).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
export OCULOGUARD_DATA_DIR=${OCULOGUARD_DATA_DIR:-$PWD/data} OCULOGUARD_RUNS_DIR=${OCULOGUARD_RUNS_DIR:-$PWD/runs}
LOG=${OCULOGUARD_LOG_DIR:-$PWD/logs}; mkdir -p "$LOG"

echo "=== recalibration: baseline $(date +%T)"
$PY scripts/recalibrate.py --exp baseline_r50 --seeds 0 1 2 3 4 --gpu-steps > $LOG/recal_baseline.log 2>&1

for T in E I; do
  # best LODO method for target T, chosen on mean training-domain validation selection score (no target labels)
  BEST=$($PY - "$T" <<'PYEOF'
import json, sys, glob, os
import numpy as np
t = sys.argv[1]
best, score = None, -1e9
for d in glob.glob(os.environ["OCULOGUARD_RUNS_DIR"] + f"/lodo_{t}_*"):
    v = [json.load(open(f))["best_val_selection"] for f in glob.glob(d + "/seed*/train_summary.json")]
    if v and np.mean(v) > score:
        best, score = os.path.basename(d), float(np.mean(v))
print(best)
PYEOF
)
  TGT=$([ $T = E ] && echo eyepacs_dg || echo idrid_dg)
  echo "=== recalibration: $BEST on $TGT $(date +%T)"
  $PY scripts/recalibrate.py --exp "$BEST" --seeds 0 1 2 --targets $TGT --gpu-steps > $LOG/recal_$BEST.log 2>&1
  echo "=== best model for $T (source validation): $BEST $(date +%T)"
  echo "$BEST" >> $LOG/phase2_best_models.txt
done

echo "=== foundation probes $(date +%T)"
$PY scripts/foundation_probe.py --backbones vit_l_mae_in1k vit_l_in21k r50_in1k retfound_cfp --batch 32 > $LOG/foundation_probe.log 2>&1

echo "=== grad-cam lesion check: baseline vs best LODO models $(date +%T)"
RUNS=$(for e in baseline_r50 $(cat $LOG/phase2_best_models.txt); do for s in 0 1 2; do printf "$OCULOGUARD_RUNS_DIR/%s/seed%s " $e $s; done; done)
$PY scripts/gradcam_lesions.py $RUNS --out gradcam_lesions_phase2 > $LOG/gradcam_lesions_phase2.log 2>&1
echo "=== post done $(date +%T)"
