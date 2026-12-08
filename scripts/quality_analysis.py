"""Do errors concentrate in low-quality images? Simple image-quality proxies vs ensemble errors.

    python scripts/quality_analysis.py [--exp baseline_r50]

Proxies, computed on the 256 px cached crop inside the field of view:
  sharpness  = variance of the Laplacian of the green channel (blur -> low)
  brightness = mean green intensity (under-exposure -> low)
  fov_frac   = share of the square image covered by the field of view (truncated discs -> low)
These are crude proxies, not a validated quality grader.

For each eval set: error rate, referable-DR miss rate, and mean ensemble entropy per
sharpness quartile (quartiles computed within that set), plus Spearman correlations.
Writes results/quality.md and figures/quality_vs_error.png.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oculoguard import data  # noqa: E402
from oculoguard import metrics as M  # noqa: E402

PALETTE = ["#0072B2", "#E69F00", "#009E73"]


def quality(img):
    g = img[..., 1].astype(np.float32)
    fov = img.max(-1) > 10
    inner = cv2.erode(fov.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    return float(lap[inner].var()), float(g[fov].mean()), float(fov.mean())


def main(a):
    rows = []
    for spec in ("aptos/test", "idrid/test", "eyepacs/test"):
        ds, sp = spec.split("/")
        split = data.load_split(ds, sp, "crop", 256)
        runs = sorted((ROOT / "runs" / a.exp).glob("seed*/preds/none"))
        probs = [M.softmax(np.load(r / f"{ds}_{sp}.npz")["logits"]) for r in runs if (r / f"{ds}_{sp}.npz").exists()]
        p = np.mean(probs, 0)
        ids = np.load(runs[0] / f"{ds}_{sp}.npz", allow_pickle=True)["ids"]
        assert (ids.astype(str) == split.meta["id"].astype(str).values).all(), "prediction / cache order mismatch"
        y = split.labels
        q = np.array([quality(np.asarray(im)) for im in split.images])
        rows.append(pd.DataFrame({"set": spec, "sharpness": q[:, 0], "brightness": q[:, 1], "fov_frac": q[:, 2],
                                  "error": p.argmax(1) != y, "ref_true": y >= 2,
                                  "ref_miss": (y >= 2) & (p[:, 2:].sum(1) < 0.5),
                                  "entropy": M.entropy(p)}))
        print(f"[quality] {spec}: {len(y)} images, ensemble of {len(probs)}")
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(ROOT / "results" / "quality.csv", index=False)

    out = ["Image-quality proxies vs errors of the `%s` seed ensemble (no TTA). "
           "Quartiles of sharpness are computed within each set (Q1 = blurriest).\n" % a.exp]
    out.append("| set | median sharpness | median brightness | median FOV frac | ρ(sharpness, error) | ρ(sharpness, entropy) |")
    out.append("|---|---|---|---|---|---|")
    for s, d in df.groupby("set", sort=False):
        d = d.dropna(subset=["sharpness"])
        r1 = spearmanr(d["sharpness"], d["error"]).statistic
        r2 = spearmanr(d["sharpness"], d["entropy"]).statistic
        out.append(f"| {s} | {d.sharpness.median():.1f} | {d.brightness.median():.1f} | {d.fov_frac.median():.3f} | {r1:+.3f} | {r2:+.3f} |")
    out.append("\n| set | sharpness quartile | n | error rate | referable miss rate (among grade ≥ 2) | mean entropy |")
    out.append("|---|---|---|---|---|---|")
    f, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, (s, d) in enumerate(df.groupby("set", sort=False)):
        d = d.assign(qrt=pd.qcut(d["sharpness"], 4, labels=["Q1", "Q2", "Q3", "Q4"]))
        g = d.groupby("qrt", observed=True)
        err = g["error"].mean()
        miss = d[d.ref_true].groupby("qrt", observed=True)["ref_miss"].mean()
        for qq in err.index:
            out.append(f"| {s} | {qq} | {int(g.size()[qq])} | {err[qq]:.3f} | {miss.get(qq, np.nan):.3f} | {g['entropy'].mean()[qq]:.3f} |")
        axes[0].plot(range(4), err.values, "o-", color=PALETTE[i], lw=2, label=s)
        axes[1].plot(range(4), miss.reindex(err.index).values, "o-", color=PALETTE[i], lw=2, label=s)
    for ax, t in zip(axes, ("5-grade error rate", "referable DR missed (among grade ≥ 2)")):
        ax.set_xticks(range(4), ["Q1\nblurriest", "Q2", "Q3", "Q4\nsharpest"])
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_ylim(0, None)
    axes[0].legend(frameon=False, fontsize=8)
    f.suptitle(f"Errors by image sharpness quartile ({a.exp} ensemble)", fontsize=11)
    f.tight_layout()
    f.savefig(ROOT / "figures" / "quality_vs_error.png", dpi=150)
    (ROOT / "results" / "quality.md").write_text(encoding="utf-8", data="\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="baseline_r50")
    main(ap.parse_args())
