"""Label-free BN adaptation: paired effect on the locked target tests (issue #16).

    python scripts/analyze_bn_adapt.py [--n-boot 1000]

TARGET ADAPTATION, not pure DG: BatchNorm statistics are re-estimated on the target's
unlabelled training-partition images (no labels). The threshold stays the one frozen on the
model's own training-domain validation data, so no target label is used anywhere here.
Compares, on the same locked-test images and the same bootstrap resamples, predictions
without adaptation (preds/none) and with adaptation (preds/bnpool_<target>).

Writes results/phase2_bn_adapt.md / .csv.
"""
from __future__ import annotations

import argparse
import zlib

import numpy as np
import pandas as pd

from analyze_phase2 import (KEYS, NICE, ROOT, boot_indices, ci, fmt, frozen_threshold, get_preds,
                            groups_for, point)

PAIRS = [("baseline_r50", "eyepacs_dg"), ("baseline_r50", "idrid_dg"),
         ("lodo_E_dann", "eyepacs_dg"), ("lodo_I_groupdro", "idrid_dg"),
         ("hires384_r50", "eyepacs_dg"), ("hires384_r50", "idrid_dg"),          # issue #26: does 384 px stack with BN?
         ("lodo384_E_erm", "eyepacs_dg"), ("lodo384_I_erm", "idrid_dg")]
# both models BN-adapted, same images and resamples: does the training-side change still help after adaptation?
CROSS = [("hires384_r50", "baseline_r50", "eyepacs_dg"), ("hires384_r50", "baseline_r50", "idrid_dg"),
         ("lodo384_E_erm", "hires384_r50", "eyepacs_dg"), ("lodo384_I_erm", "hires384_r50", "idrid_dg")]
SEEDS = (0, 1, 2)


def avg(exp, ds, mode):
    ps = [get_preds(exp, s, ds, "test", mode) for s in SEEDS]
    if any(p is None for p in ps):
        return None
    return np.mean([p[0] for p in ps], 0), ps[0][1], ps[0][2]


def main(a):
    rows = []
    for exp, ds in PAIRS:
        base, bn = avg(exp, ds, "none"), avg(exp, ds, f"bnpool_{ds}")
        if base is None or bn is None:
            print(f"[bn] skip {exp} {ds}: missing predictions")
            continue
        assert (base[2] == bn[2]).all(), "image order differs"
        t = frozen_threshold(exp, SEEDS)
        y, g = base[1], groups_for(ds, base[2])
        p0, p1 = point(base[0], y, t), point(bn[0], y, t)
        idx = boot_indices(len(y), g, a.n_boot, zlib.crc32(f"bn|{exp}|{ds}".encode()))
        d = np.array([point(bn[0][i], y[i], t) - point(base[0][i], y[i], t) for i in idx])
        lo, hi = ci(d)
        for k, key in enumerate(KEYS):
            rows.append(dict(model=exp, target=NICE[ds], n=len(y), metric=key, no_adapt=p0[k], bn_adapted=p1[k],
                             delta=p1[k] - p0[k], lo=lo[k], hi=hi[k], sig=bool(lo[k] > 0 or hi[k] < 0)))
        print(f"[bn] {exp} {ds} done")
    df = pd.DataFrame(rows)
    out = ROOT / "results"
    df.to_csv(out / "phase2_bn_adapt.csv", index=False)
    md = ["# Label-free BN adaptation on the target (target adaptation, not pure DG)", "",
          "BatchNorm statistics re-estimated on the target's **unlabelled** training-partition images; "
          "evaluated on the target's **locked test**. Seed-averaged probabilities (seeds 0–2). "
          "Threshold frozen on the model's own training-domain validation set (no target labels). "
          f"Paired bootstrap ({a.n_boot} resamples; patient-level on EyePACS). `*` = 95% CI excludes 0.", "",
          "| model | target | n | metric | no adaptation | BN-adapted | Δ [95% CI] |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['model']} | {r['target']} | {r['n']} | {r['metric']} | {fmt(r['no_adapt'])} | {fmt(r['bn_adapted'])} | "
                  f"{fmt(r['delta'], r['lo'], r['hi'], sign=True)}{'*' if r['sig'] else ''} |")
    crows = []
    for ea, eb, ds in CROSS:
        A, B = avg(ea, ds, f"bnpool_{ds}"), avg(eb, ds, f"bnpool_{ds}")
        if A is None or B is None:
            print(f"[bn] skip cross {ea} vs {eb} {ds}: missing predictions")
            continue
        assert (A[2] == B[2]).all(), "image order differs"
        ta, tb = frozen_threshold(ea, SEEDS), frozen_threshold(eb, SEEDS)
        y, g = A[1], groups_for(ds, A[2])
        pa, pb = point(A[0], y, ta), point(B[0], y, tb)
        idx = boot_indices(len(y), g, a.n_boot, zlib.crc32(f"bncross|{ds}".encode()))
        d = np.array([point(A[0][i], y[i], ta) - point(B[0][i], y[i], tb) for i in idx])
        lo, hi = ci(d)
        for k, key in enumerate(KEYS):
            crows.append(dict(model=ea, vs=eb, target=NICE[ds], metric=key, model_bn=pa[k], vs_bn=pb[k],
                              delta=pa[k] - pb[k], lo=lo[k], hi=hi[k], sig=bool(lo[k] > 0 or hi[k] < 0)))
    if crows:
        pd.DataFrame(crows).to_csv(out / "phase2_bn_adapt_cross.csv", index=False)
        md += ["", "## Both models BN-adapted: paired difference (each with its own frozen threshold)", "",
               "| model | vs | target | metric | model | vs | Δ [95% CI] |", "|---|---|---|---|---|---|---|"]
        for r in crows:
            md.append(f"| {r['model']} | {r['vs']} | {r['target']} | {r['metric']} | {fmt(r['model_bn'])} | "
                      f"{fmt(r['vs_bn'])} | {fmt(r['delta'], r['lo'], r['hi'], sign=True)}{'*' if r['sig'] else ''} |")
    (out / "phase2_bn_adapt.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    main(ap.parse_args())
