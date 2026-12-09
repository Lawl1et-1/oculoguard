"""Train one LODO config for some seeds, then predict (restart-safe).

    python scripts/run_dg.py configs/dg/lodo_E_erm.yaml --seeds 0 1 2 [--set steps=20 limit=64]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oculoguard.dg import run_dir, train_dg  # noqa: E402
from oculoguard.predict import predict_run  # noqa: E402
from oculoguard.utils import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--predict-only", action="store_true")
a = ap.parse_args()
for seed in a.seeds:
    cfg = load_config(a.config, a.set + [f"seed={seed}"])
    run = run_dir(cfg)
    held = cfg["held_out"]
    if (run / "preds" / "none" / f"{held}_trainval.npz").exists() and not a.predict_only:
        print(f"skip {cfg['name']} seed{seed}")
        continue
    if not a.predict_only:
        run = train_dg(cfg)
    for tta in cfg["tta_modes"]:
        predict_run(run, cfg, cfg["eval_sets"], tta=tta, mc_samples=cfg["mc_samples"] if tta != "tent" else 0,
                    limit=cfg.get("limit"))
