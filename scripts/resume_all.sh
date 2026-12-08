#!/usr/bin/env bash
# Restart-safe version of run_all.sh: a (config, seed) is skipped when every TTA mode its
# config requests already has eyepacs_test predictions. Same order and seeds as run_all.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python; [ -x "$PY" ] || PY=.venv/bin/python
mkdir -p logs

done_run() {  # config seed -> 0 if all requested preds exist
  local cfg=$1 s=$2 name; name=$(basename "$cfg" .yaml)
  local modes; modes=$($PY -c "import sys;sys.path.insert(0,'src');from oculoguard.utils import load_config;print(' '.join(load_config('$cfg')['tta_modes']))")
  for m in $modes; do [ -f "runs/$name/seed$s/preds/$m/eyepacs_test.npz" ] || return 1; done
}

train() {
  local cfg=$1; shift
  local name; name=$(basename "$cfg" .yaml)
  for s in "$@"; do
    if done_run "$cfg" "$s"; then echo "skip $name seed$s"; continue; fi
    echo "=== $name seed $s  $(date +%T)"
    if [ -f "runs/$name/seed$s/train_summary.json" ]; then   # trained, predictions missing
      $PY scripts/run_train.py "$cfg" --seeds "$s" --predict-only > "logs/${name}_seed${s}_predict.log" 2>&1
    else
      $PY scripts/run_train.py "$cfg" --seeds "$s" > "logs/${name}_seed$s.log" 2>&1
    fi
  done
}

train configs/baseline_r50.yaml 0 1 2 3 4
train configs/raw_r50.yaml 0 1 2
train configs/clahe_r50.yaml 0 1 2
train configs/camera_aug_r50.yaml 0 1 2
train configs/baseline_effb0.yaml 0 1 2
if [ "$($PY -c "import json;print(len(json.load(open('runs/simclr_pretrain_r50/history.json'))))" 2>/dev/null || echo 0)" -lt 90 ] || [ ! -f runs/simclr_pretrain_r50/backbone.pt ]; then
  echo "=== simclr pretrain $(date +%T)"
  $PY scripts/run_ssl.py configs/simclr_pretrain_r50.yaml > logs/simclr_pretrain_r50.log 2>&1
fi
train configs/simclr_r50.yaml 0 1 2
train configs/simclr_camera_r50.yaml 0 1 2
echo "=== training done $(date +%T)"
