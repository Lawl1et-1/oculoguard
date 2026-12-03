"""Train one config for one or more seeds, then predict on every eval set with each TTA mode.

    python scripts/run_train.py configs/baseline_r50.yaml --seeds 0 1 2 [--set epochs=2 limit=64]
    python scripts/run_train.py configs/baseline_r50.yaml --seeds 0 --predict-only
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oculoguard.predict import predict_run  # noqa: E402
from oculoguard.train import run_dir, train  # noqa: E402
from oculoguard.utils import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--set", nargs="*", default=[], help="key=value overrides")
ap.add_argument("--predict-only", action="store_true")
ap.add_argument("--tta", nargs="*", default=None, help="override tta_modes")
a = ap.parse_args()

for seed in a.seeds:
    cfg = load_config(a.config, a.set + [f"seed={seed}"])
    run = run_dir(cfg) if a.predict_only else train(cfg)
    for tta in (a.tta if a.tta is not None else cfg["tta_modes"]):
        predict_run(run, cfg, cfg["eval_sets"], tta=tta,
                    mc_samples=cfg["mc_samples"] if tta != "tent" else 0, limit=cfg.get("limit"))
