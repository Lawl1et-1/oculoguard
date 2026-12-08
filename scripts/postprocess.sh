#!/usr/bin/env bash
# All analyses after training (CPU/GPU light). Usage: bash scripts/postprocess.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python; [ -x "$PY" ] || PY=.venv/bin/python
export PYTHONIOENCODING=utf-8
$PY scripts/analyze.py --n-boot 1000 --uq-exp baseline_r50 --ref-exp baseline_r50
for e in baseline_r50 camera_aug_r50 clahe_r50 simclr_r50; do
  [ -f "runs/$e/seed0/best.pt" ] && $PY scripts/gradcam_analysis.py "runs/$e/seed0"
done
$PY scripts/gradcam_lesions.py $(for e in baseline_r50 raw_r50 clahe_r50 camera_aug_r50 baseline_effb0 simclr_r50 simclr_camera_r50; do for s in 0 1 2; do [ -f "runs/$e/seed$s/best.pt" ] && printf 'runs/%s/seed%s ' "$e" "$s"; done; done)
$PY scripts/quality_analysis.py --exp baseline_r50
echo "postprocess done"
