"""Target-domain recalibration (issue #16). Uses target data: NOT pure domain generalisation.

    python scripts/recalibrate.py --exp baseline_r50 --seeds 0 1 2 3 4 [--gpu-steps] [--draws 20]

Calibration pool = the target's labelled TRAINING partition (`<target>/trainval`);
evaluation = the target's LOCKED test (`<target>/test`). Official test labels never touch calibration.

Step A (GPU, --gpu-steps): label-free BatchNorm adaptation. For each seed, BN statistics are
  re-estimated on the *unlabelled* calibration-pool images, then the adapted model predicts the
  pool and the locked test -> runs/<exp>/seed<k>/preds/bnpool_<target>/<target>_{trainval,test}.npz
Step B (CPU): threshold experiments on the seed-ensemble P(referable) = P(grade >= 2):
  - source   : threshold frozen on the source validation set(s) for 90% sensitivity (no target data)
  - fewshot N: N labelled pool images, threshold = 90% sensitivity on their referable cases
               (20 fixed draws per N; a draw with no referable case keeps the source threshold and
               is counted); applied to the locked test
  - oracle   : threshold for 90% sensitivity on the *whole* labelled pool (upper reference; still no test labels)
  each with and without BN adaptation (label-free BN + source threshold is the purely label-free row).
Outputs results/recalibration.csv / .md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oculoguard import metrics as M  # noqa: E402
from oculoguard.utils import RUNS_DIR  # noqa: E402

TARGETS = ("idrid_dg", "eyepacs_dg")
SENS = 0.90


def thr_for_sens(scores_pos: np.ndarray, sens: float = SENS) -> float:
    """Largest threshold t with mean(scores_pos >= t) >= sens."""
    s = np.sort(scores_pos)
    k = int(np.ceil(sens * len(s)))           # positives that must be at or above t
    return float(s[len(s) - k])


def gpu_step(exp: str, seeds, targets):
    import torch  # noqa: F401
    from oculoguard import data
    from oculoguard.predict import bn_adapt, load_model, plain
    from oculoguard.utils import device, set_seed
    dev = device()
    for seed in seeds:
        run = RUNS_DIR / exp / f"seed{seed}"
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        set_seed(seed)
        base = load_model(run, cfg, dev)
        for t in targets:
            out = run / "preds" / f"bnpool_{t}"
            if (out / f"{t}_test.npz").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            pool = data.load_split(t, "trainval", cfg["cache_variant"], cfg["cache_size"], in_memory=cfg.get("in_memory", True))
            test = data.load_split(t, "test", cfg["cache_variant"], cfg["cache_size"], in_memory=cfg.get("in_memory", True))
            adapted = bn_adapt(base, pool, cfg, dev)  # unlabelled pool images only
            for name, sp in (("trainval", pool), ("test", test)):
                logits, mc = plain(adapted, sp, cfg, dev, 0)
                np.savez_compressed(out / f"{t}_{name}.npz", logits=logits, labels=sp.labels,
                                    ids=sp.meta["id"].astype(str).values)
            print(f"[recal] {exp} seed{seed} BN-adapted on {t} pool ({len(pool)} unlabelled) -> test n={len(test)}", flush=True)


def ens_ref_score(exp, seeds, mode, fname):
    ps, labels, ids = [], None, None
    for s in seeds:
        f = RUNS_DIR / exp / f"seed{s}" / "preds" / mode / fname
        if not f.exists():
            return None, None, None
        z = np.load(f, allow_pickle=True)
        ps.append(M.softmax(z["logits"]))
        labels, ids = z["labels"], z["ids"]
    p = np.mean(ps, 0)
    return p[:, 2:].sum(1), labels, ids


def source_threshold(exp, seeds):
    cfg = json.loads((RUNS_DIR / exp / f"seed{seeds[0]}" / "config.json").read_text(encoding="utf-8"))
    doms = cfg.get("train_domains", [cfg.get("source", "aptos")])
    sc, ys = [], []
    for d in doms:
        s, y, _ = ens_ref_score(exp, seeds, "none", f"{d}_val.npz")
        if s is None:
            raise SystemExit(f"missing validation predictions for {exp} on {d}")
        sc.append(s)
        ys.append(y)
    sc, ys = np.concatenate(sc), np.concatenate(ys)
    return thr_for_sens(sc[ys >= 2]), doms


def sens_spec(score, y, t):
    pos = y >= 2
    return float((score[pos] >= t).mean()), float((score[~pos] < t).mean())


def cpu_step(exp, seeds, targets, draws, ns):
    t_src, doms = source_threshold(exp, seeds)
    rows = []
    for t in targets:
        if t in doms:  # a model's own training domain is not a "target"
            print(f"[recal] skip {t}: it is a training domain of {exp}")
            continue
        for adapt in (False, True):
            mode = f"bnpool_{t}" if adapt else "none"
            pool_s, pool_y, _ = ens_ref_score(exp, seeds, mode, f"{t}_trainval.npz")
            test_s, test_y, _ = ens_ref_score(exp, seeds, mode, f"{t}_test.npz")
            if pool_s is None or test_s is None:
                print(f"[recal] skip {t} adapt={adapt}: predictions missing")
                continue
            tag = "BN-adapted (label-free)" if adapt else "no adaptation"
            se, sp = sens_spec(test_s, test_y, t_src)
            rows.append({"target": t, "bn": tag, "threshold_rule": "source val (no target labels)", "N": 0,
                         "sens_mean": se, "sens_sd": 0.0, "sens_min": se, "spec_mean": sp, "spec_sd": 0.0,
                         "draws_without_referable": 0, "threshold_mean": t_src})
            for n in ns:
                sens, spec, thr, empty = [], [], [], 0
                for r in range(draws):
                    rng = np.random.default_rng(1000 * n + r)
                    idx = rng.choice(len(pool_y), n, replace=False)
                    pos = pool_s[idx][pool_y[idx] >= 2]
                    if len(pos) == 0:
                        th = t_src
                        empty += 1
                    else:
                        th = thr_for_sens(pos)
                    a, b = sens_spec(test_s, test_y, th)
                    sens.append(a)
                    spec.append(b)
                    thr.append(th)
                rows.append({"target": t, "bn": tag, "threshold_rule": f"few-shot ({draws} draws)", "N": n,
                             "sens_mean": np.mean(sens), "sens_sd": np.std(sens, ddof=1), "sens_min": np.min(sens),
                             "spec_mean": np.mean(spec), "spec_sd": np.std(spec, ddof=1),
                             "draws_without_referable": empty, "threshold_mean": np.mean(thr)})
            th = thr_for_sens(pool_s[pool_y >= 2])
            se, sp = sens_spec(test_s, test_y, th)
            rows.append({"target": t, "bn": tag, "threshold_rule": "whole labelled pool (reference)", "N": len(pool_y),
                         "sens_mean": se, "sens_sd": 0.0, "sens_min": se, "spec_mean": sp, "spec_sd": 0.0,
                         "draws_without_referable": 0, "threshold_mean": th})
            # threshold-free reference: referable AUC on the locked test
            rows[-1]["test_auc_referable"] = M.safe_auc(test_y >= 2, test_s)
    df = pd.DataFrame(rows)
    df.insert(0, "exp", exp)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    f = out / "recalibration.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    if len(old):
        old = old[old["exp"] != exp]
    pd.concat([old, df], ignore_index=True).to_csv(f, index=False)
    print(df.round(3).to_string(index=False))
    print(f"[recal] source threshold {t_src:.3f} (90% sensitivity on {', '.join(d + '/val' for d in doms)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="baseline_r50")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--targets", nargs="+", default=list(TARGETS))
    ap.add_argument("--gpu-steps", action="store_true", help="run label-free BN adaptation first (GPU)")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--ns", type=int, nargs="+", default=[10, 25, 50])
    a = ap.parse_args()
    if a.gpu_steps:
        gpu_step(a.exp, a.seeds, a.targets)
    cpu_step(a.exp, a.seeds, a.targets, a.draws, a.ns)
