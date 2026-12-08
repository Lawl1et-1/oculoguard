#!/usr/bin/env bash
# Re-run predictions on ONE evaluation set for every trained model (no retraining),
# with each config's own TTA modes. Used after the IDRiD id fix (issue #6).
#   bash scripts/repredict_set.sh idrid/test
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python; [ -x "$PY" ] || PY=.venv/bin/python
SET=$1
for cfg in baseline_r50 raw_r50 clahe_r50 camera_aug_r50 baseline_effb0 simclr_r50 simclr_camera_r50; do
  for d in runs/$cfg/seed*; do
    s=${d##*seed}
    echo "=== $cfg seed $s $(date +%T)"
    $PY scripts/run_train.py configs/$cfg.yaml --seeds "$s" --predict-only --set "eval_sets=[$SET]" 2>&1 | grep "^\[predict\]"
  done
done
echo "repredict done"
