#!/usr/bin/env bash
# Full experiment suite. Usage: bash scripts/run_all.sh   (logs in logs/)
# Each step is skipped if its predictions already exist, so the script can be re-run after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python; [ -x "$PY" ] || PY=.venv/bin/python
mkdir -p logs

train() {  # config, seeds...
  local cfg=$1; shift
  local name; name=$(basename "$cfg" .yaml)
  for s in "$@"; do
    if [ -f "runs/$name/seed$s/preds/tent/eyepacs_test.npz" ]; then echo "skip $name seed$s"; continue; fi
    echo "=== $name seed $s  $(date +%T)"
    $PY scripts/run_train.py "$cfg" --seeds "$s" > "logs/${name}_seed$s.log" 2>&1
    grep -E "^\[predict\].*tta=none" "logs/${name}_seed$s.log" | tail -3
  done
}

train configs/baseline_r50.yaml 0 1 2 3 4
train configs/raw_r50.yaml 0 1 2
train configs/clahe_r50.yaml 0 1 2
train configs/camera_aug_r50.yaml 0 1 2
train configs/baseline_effb0.yaml 0 1 2
if [ ! -f runs/simclr_pretrain_r50/backbone.pt ] || [ "$(grep -c epoch runs/simclr_pretrain_r50/history.json 2>/dev/null || echo 0)" -lt 100 ]; then
  echo "=== simclr pretrain $(date +%T)"
  $PY scripts/run_ssl.py configs/simclr_pretrain_r50.yaml > logs/simclr_pretrain_r50.log 2>&1
fi
train configs/simclr_r50.yaml 0 1 2
train configs/simclr_camera_r50.yaml 0 1 2

echo "=== analysis $(date +%T)"
$PY scripts/analyze.py --uq-exp baseline_r50 > logs/analyze.log 2>&1
$PY scripts/gradcam_analysis.py runs/baseline_r50/seed0 > logs/gradcam_baseline.log 2>&1
$PY scripts/gradcam_analysis.py runs/camera_aug_r50/seed0 > logs/gradcam_camera.log 2>&1
echo "=== done $(date +%T)"
