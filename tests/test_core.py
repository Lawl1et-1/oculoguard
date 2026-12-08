"""Fast sanity tests (CPU).   python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oculoguard import gpu_ops, metrics as M  # noqa: E402
from oculoguard.data import stratified_split  # noqa: E402
from oculoguard.preprocess import ben_graham_np, circular_crop  # noqa: E402


def fake_fundus(h=300, w=400):
    img = np.zeros((h, w, 3), np.uint8)
    yy, xx = np.mgrid[:h, :w]
    img[(yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (h / 2 - 5) ** 2] = (180, 80, 40)
    return img


def test_circular_crop_square_and_masked():
    out = circular_crop(fake_fundus(), 128)
    assert out.shape == (128, 128, 3)
    assert out[0, 0].sum() == 0 and out[64, 64].sum() > 0


def test_ben_graham_gpu_matches_cpu_roughly():
    img = circular_crop(fake_fundus(), 128)
    cpu = ben_graham_np(img).astype(float) / 255
    gpu = gpu_ops.ben_graham(gpu_ops.to_float(torch.from_numpy(img)[None]))[0].permute(1, 2, 0).numpy()
    centre = slice(40, 88)
    assert np.abs(cpu[centre, centre] - gpu[centre, centre]).mean() < 0.03


def test_augment_deterministic_with_generator():
    x = torch.from_numpy(circular_crop(fake_fundus(), 64))[None].repeat(4, 1, 1, 1)
    a = gpu_ops.prepare_batch(x, aug="camera", norm="ben", out_size=48, g=torch.Generator().manual_seed(1))
    b = gpu_ops.prepare_batch(x, aug="camera", norm="ben", out_size=48, g=torch.Generator().manual_seed(1))
    assert a.shape == (4, 3, 48, 48) and torch.equal(a, b) and torch.isfinite(a).all()


def test_metrics_perfect_and_ece():
    y = np.array([0, 1, 2, 3, 4, 0, 2])
    p = np.eye(5)[y] * 0.96 + 0.01
    m = M.all_metrics(p, y)
    assert m["qwk"] == 1.0 and m["acc"] == 1.0 and m["auc_referable"] == 1.0
    assert abs(m["ece"] - 0.03) < 1e-6


def test_risk_coverage_oracle():
    err = np.array([0, 0, 0, 1, 1], float)
    cov, risk, aurc = M.risk_coverage(np.array([0.1, 0.2, 0.3, 0.9, 0.8]), err)
    assert risk[2] == 0 and risk[-1] == 0.4
    assert M.error_detection_auroc(np.array([0.1, 0.2, 0.3, 0.9, 0.8]), err) == 1.0


def test_stratified_split_fractions():
    y = np.repeat(np.arange(5), 100)
    s = stratified_split(y)
    assert (s == "train").sum() == 350 and (s == "val").sum() == 75 and (s == "test").sum() == 75


def test_processed_caches_have_unique_images():
    """Regression test for issue #6: every cached row must point to a distinct image file."""
    import pandas as pd
    from oculoguard.data import PROC_DIR
    for meta in PROC_DIR.glob("*/meta.csv"):
        if meta.parent.name.endswith("_issue6"):
            continue
        m = pd.read_csv(meta)
        assert m["path"].is_unique, f"{meta.parent.name}: duplicate image paths"
        assert m["id"].is_unique, f"{meta.parent.name}: duplicate ids"
