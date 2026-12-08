"""Print the README results tables from results/metrics_long.csv (no hand-copied numbers).
    PYTHONIOENCODING=utf-8 python scripts/readme_tables.py > results/readme_tables.md
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "results" / "metrics_long.csv")
SETS = [("aptos/test", "APTOS test (source)"), ("idrid/test", "IDRiD"), ("eyepacs/test", "EyePACS")]
ROWS = [("baseline_r50", "none", "Baseline ResNet50 (5 seeds)"),
        ("raw_r50", "none", "Crop only (no Ben Graham)"),
        ("clahe_r50", "none", "CLAHE"),
        ("baseline_effb0", "none", "EfficientNet-B0"),
        ("camera_aug_r50", "none", "Camera-shift augmentation"),
        ("simclr_r50", "none", "SimCLR init"),
        ("simclr_camera_r50", "none", "SimCLR + camera aug"),
        ("baseline_r50", "bn_adapt", "Baseline + BN-adapt"),
        ("baseline_r50", "tent", "Baseline + Tent"),
        ("camera_aug_r50", "bn_adapt", "Camera aug + BN-adapt"),
        ("baseline_r50", "temp_scaled", "Baseline + temperature scaling"),
        ("baseline_r50", "ensemble5", "Baseline deep ensemble (5)"),
        ("camera_aug_r50", "ensemble3", "Camera aug ensemble (3)")]


def cell(exp, tta, s, k, std=True):
    v = df[(df.exp == exp) & (df.tta == tta) & (df.set == s)][k]
    if v.empty:
        return "–"
    if len(v) > 1 and std:
        return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"
    return f"{v.mean():.3f}"


for k, title in (("qwk", "Quadratic weighted kappa (5 grades)"), ("auc_referable", "AUC, referable DR (grade ≥ 2)"),
                 ("ece", "Expected calibration error (top-1, 15 bins), lower is better")):
    print(f"**{title}**\n")
    print("| Method | " + " | ".join(n for _, n in SETS) + " |")
    print("|---|" + "---|" * len(SETS))
    for exp, tta, name in ROWS:
        print(f"| {name} | " + " | ".join(cell(exp, tta, s, k) for s, _ in SETS) + " |")
    print()
