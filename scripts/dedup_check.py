"""Near-duplicate check within and across datasets (issue #9).

    python scripts/dedup_check.py [--sets aptos idrid_dg eyepacs_dg]

Stage 1: 256-bit hash of high-passed structure (16x16, median threshold) of the 256 px
         disc-masked cache; all-pairs Hamming distance via a matrix product.
Stage 2: candidates with Hamming <= --ham are confirmed if the Pearson correlation of
         their high-passed 64x64 central-disc thumbnails is >= --corr (vessel pattern match;
         robust to re-encoding, resizing, colour and exposure changes).

Writes:
  results/duplicates.csv            confirmed pairs (dataset, split, id, grade of both)
  results/duplicates.md             counts within/across datasets, label agreement,
                                    pairs that cross a training partition and a locked test
  data/processed/exclude_train.csv  training-partition images (train/val of any domain)
                                    that duplicate a locked-test image -> excluded from
                                    phase-2 training
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oculoguard.data import PROC_DIR  # noqa: E402


def _highpass(g, size):
    """Grayscale -> size x size, minus a Gaussian blur (removes illumination/colour and disc
    shape), restricted to the central disc (r < 0.6, inside truncated fields of view whose
    straight edges otherwise match across unrelated images), zero-mean / unit-variance."""
    t = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    t = t - cv2.GaussianBlur(t, (0, 0), size / 16)
    yy, xx = np.mgrid[:size, :size]
    c = (size - 1) / 2
    m = ((yy - c) ** 2 + (xx - c) ** 2) <= (0.6 * size / 2) ** 2  # r < 0.6: inside even truncated (flat-cut) fields of view
    v = t[m]
    return (v - v.mean()) / (v.std() + 1e-6), t


def thumbs(arr):
    """Per image: 256-bit hash of high-passed structure (+-1 vector) and a normalised
    64x64 high-pass vector of the central disc. Comparing raw thumbnails is useless for
    fundus images: they are all a bright disc on black and correlate > 0.97."""
    hashes, grays = [], []
    for im in arr:
        g = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
        _, t16 = _highpass(g, 32)
        t16 = cv2.resize(t16, (16, 16), interpolation=cv2.INTER_AREA)
        hashes.append(np.where(t16.flatten() > np.median(t16), 1.0, -1.0).astype(np.float32))
        v64, _ = _highpass(g, 64)
        grays.append(v64.astype(np.float32))
    return np.stack(hashes), np.stack(grays)


def main(a):
    metas, H, G = [], [], []
    for ds in a.sets:
        m = pd.read_csv(PROC_DIR / ds / "meta.csv")
        arr = np.load(PROC_DIR / ds / "crop_256.npy", mmap_mode="r")
        h, g = thumbs(arr)
        m = m.assign(dataset=ds, row=np.arange(len(m)))
        metas.append(m[["dataset", "row", "id", "grade", "split"]])
        H.append(h)
        G.append(g)
        print(f"[dedup] {ds}: {len(m)} images hashed", flush=True)
    meta = pd.concat(metas, ignore_index=True)
    H, G = np.concatenate(H), np.concatenate(G)
    n, nbits = H.shape
    pairs = []
    for s in range(0, n, 2000):
        dot = H[s:s + 2000] @ H.T                      # (b, n)
        ham = (nbits - dot) / 2
        ii, jj = np.nonzero(ham <= a.ham)
        ii = ii + s
        keep = jj > ii
        for i, j in zip(ii[keep], jj[keep]):
            c = float(G[i] @ G[j] / G.shape[1])
            if c >= a.corr:
                pairs.append((i, j, int(ham[i - s, j]), c))
    print(f"[dedup] {len(pairs)} confirmed near-duplicate pairs")
    rows = []
    for i, j, h, c in pairs:
        x, y = meta.iloc[i], meta.iloc[j]
        rows.append({"ds_a": x.dataset, "split_a": x.split, "id_a": x.id, "grade_a": x.grade,
                     "ds_b": y.dataset, "split_b": y.split, "id_b": y.id, "grade_b": y.grade,
                     "hamming": h, "corr": round(c, 4)})
    d = pd.DataFrame(rows, columns=["ds_a", "split_a", "id_a", "grade_a", "ds_b", "split_b", "id_b", "grade_b", "hamming", "corr"])
    (ROOT / "results").mkdir(exist_ok=True)
    d.to_csv(ROOT / "results" / "duplicates.csv", index=False)

    lab = (d.grade_a >= 0) & (d.grade_b >= 0)
    train_like = {"train", "val", "unlabeled"}
    cross_test = d[(d.split_a.isin(train_like) & (d.split_b == "test")) | (d.split_b.isin(train_like) & (d.split_a == "test"))]
    out = [f"Near-duplicate pairs (structure hash-256 Hamming <= {a.ham}, then high-pass 64x64 correlation >= {a.corr}).\n",
           "| pair type | pairs | both labelled | same grade | grade differs |", "|---|---|---|---|---|"]
    for (da, db), g in d.groupby(["ds_a", "ds_b"]):
        gl = g[lab.loc[g.index]]
        out.append(f"| {da} ↔ {db} | {len(g)} | {len(gl)} | {(gl.grade_a == gl.grade_b).sum()} | {(gl.grade_a != gl.grade_b).sum()} |")
    near = d["corr"] >= 0.98
    out.append("\nBy tier: **near-exact** (correlation >= 0.98: visually identical copies) vs **candidate** (0.90-0.98: "
               "a visual check found mostly false positives on low-contrast or similarly framed images, especially EyePACS).\n")
    out.append("| pair type | near-exact pairs | near-exact, grade differs | candidate pairs |")
    out.append("|---|---|---|---|")
    for (da, db), g in d.groupby(["ds_a", "ds_b"]):
        gn = g[near.loc[g.index]]
        gd = int(((gn.grade_a != gn.grade_b) & (gn.grade_a >= 0) & (gn.grade_b >= 0)).sum())
        out.append(f"| {da} ↔ {db} | {len(gn)} | {gd} | {len(g) - len(gn)} |")
    ct_near = cross_test[cross_test["corr"] >= 0.98]
    out.append(f"\nNear-exact pairs linking a training partition with a locked test image: **{len(ct_near)}** ("
               + ", ".join(f"{a} ↔ {b}: {n}" for (a, b), n in ct_near.groupby(["ds_a", "ds_b"]).size().items()) + ")")
    out.append(f"\nPairs linking a training partition (train/val/unlabeled) with a **locked test** image (all tiers): **{len(cross_test)}**")
    for (da, db), g in cross_test.groupby(["ds_a", "ds_b"]):
        out.append(f"- {da} ↔ {db}: {len(g)}")
    # training-partition images duplicating a locked-test image -> exclude from phase-2 training
    ex = []
    for _, r in cross_test.iterrows():
        if r.split_a in ("train", "val"):
            ex.append((r.ds_a, r.id_a))
        if r.split_b in ("train", "val"):
            ex.append((r.ds_b, r.id_b))
    ex = pd.DataFrame(sorted(set(ex)), columns=["dataset", "id"])
    ex.to_csv(PROC_DIR / "exclude_train.csv", index=False)
    out.append(f"\n{len(ex)} training-partition images matching a locked-test image at either tier are excluded from phase-2 "
               "training (`data/processed/exclude_train.csv`). This is conservative: excluding a false positive only costs training data.")
    (ROOT / "results" / "duplicates.md").write_text(encoding="utf-8", data="\n".join(out) + "\n")
    print("\n".join(out).encode("ascii", "replace").decode())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["aptos", "idrid_dg", "eyepacs_dg"])
    ap.add_argument("--ham", type=int, default=80)
    ap.add_argument("--corr", type=float, default=0.90)
    main(ap.parse_args())
