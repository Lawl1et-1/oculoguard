"""Classification, calibration and selective-prediction metrics.

All functions take class probabilities `p` (N, 5) and integer ICDR grades `y` (N,).

Referable DR = grade >= 2 (moderate NPDR or worse), the usual screening threshold;
its score is P(grade >= 2) = p[:, 2:].sum(1).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score, roc_auc_score

EPS = 1e-12


# ---------------------------------------------------------------- basic metrics
def qwk(y, pred) -> float:
    return float(cohen_kappa_score(y, pred, weights="quadratic"))


def safe_auc(y_bin, score) -> float:
    y_bin = np.asarray(y_bin)
    if y_bin.min() == y_bin.max():
        return float("nan")
    return float(roc_auc_score(y_bin, score))


def macro_ovr_auc(y, p) -> float:
    aucs = [safe_auc(y == c, p[:, c]) for c in range(p.shape[1])]
    aucs = [a for a in aucs if not np.isnan(a)]
    return float(np.mean(aucs)) if aucs else float("nan")


def ece(conf, correct, n_bins: int = 15) -> float:
    """Expected calibration error with equal-width bins."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def binary_ece(prob_pos, y_bin, n_bins: int = 15) -> float:
    """ECE of a binary probability (reliability of P(referable))."""
    prob_pos, y_bin = np.asarray(prob_pos, float), np.asarray(y_bin, float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (prob_pos >= lo) & ((prob_pos < hi) if i < n_bins - 1 else (prob_pos <= hi))
        if m.any():
            total += m.mean() * abs(prob_pos[m].mean() - y_bin[m].mean())
    return float(total)


def nll(p, y) -> float:
    return float(-np.mean(np.log(p[np.arange(len(y)), y] + EPS)))


def all_metrics(p, y) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, int)
    pred = p.argmax(1)
    conf = p.max(1)
    ref_score = p[:, 2:].sum(1)
    return {
        "n": int(len(y)),
        "acc": float((pred == y).mean()),
        "qwk": qwk(y, pred),
        "auc_referable": safe_auc(y >= 2, ref_score),
        "auc_any_dr": safe_auc(y >= 1, p[:, 1:].sum(1)),
        "auc_macro": macro_ovr_auc(y, p),
        "ece": ece(conf, pred == y),
        "ece_referable": binary_ece(ref_score, y >= 2),
        "nll": nll(p, y),
    }


def bootstrap_ci(p, y, keys=("qwk", "auc_referable", "ece"), n_boot: int = 1000, seed: int = 0) -> dict:
    """Percentile 95% CIs by resampling images with replacement."""
    rng = np.random.default_rng(seed)
    p, y = np.asarray(p), np.asarray(y)
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        m = all_metrics(p[idx], y[idx])
        for k in keys:
            vals[k].append(m[k])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in vals.items()}


# ---------------------------------------------------------------- uncertainty
def entropy(p) -> np.ndarray:
    return -(p * np.log(p + EPS)).sum(-1)


def uncertainty_scores(p_mean, p_samples=None) -> dict:
    """Uncertainty scores (higher = less certain).

    p_mean: (N, C) predictive mean. p_samples: (T, N, C) MC/ensemble members or None.
    """
    out = {
        "entropy": entropy(p_mean),
        "one_minus_maxprob": 1 - p_mean.max(1),
        # uncertainty of the referable/non-referable decision specifically
        "referable_margin": 1 - 2 * np.abs(p_mean[:, 2:].sum(1) - 0.5),
    }
    if p_samples is not None:
        out["mutual_info"] = entropy(p_mean) - entropy(p_samples).mean(0)
        out["grade_std"] = (p_samples * np.arange(p_samples.shape[-1])).sum(-1).std(0)
    return out


def risk_coverage(uncert, errors):
    """Selective prediction: keep the most-certain fraction, report error on kept cases.

    Returns coverage (ascending), risk at each coverage, and AURC (area under the curve).
    """
    uncert, errors = np.asarray(uncert, float), np.asarray(errors, float)
    order = np.argsort(uncert, kind="stable")
    cum_err = np.cumsum(errors[order])
    n = np.arange(1, len(errors) + 1)
    coverage, risk = n / len(errors), cum_err / n
    return coverage, risk, float(np.trapezoid(risk, coverage))


def risk_at_coverage(uncert, errors, cov: float) -> float:
    coverage, risk, _ = risk_coverage(uncert, errors)
    i = max(0, int(np.ceil(cov * len(coverage))) - 1)
    return float(risk[i])


def error_detection_auroc(uncert, errors) -> float:
    """AUROC of the uncertainty score for flagging misclassified cases."""
    return safe_auc(np.asarray(errors).astype(int), uncert)


def shift_detection_auroc(uncert_source, uncert_target) -> float:
    """AUROC of the uncertainty score for telling external (shifted) images from source test images."""
    y = np.r_[np.zeros(len(uncert_source)), np.ones(len(uncert_target))]
    return safe_auc(y, np.r_[uncert_source, uncert_target])


def temperature_scale(logits_val, y_val, grid=np.linspace(0.5, 5.0, 91)) -> float:
    """Fit a single temperature on source validation logits by NLL grid search."""
    best_t, best = 1.0, np.inf
    for t in grid:
        z = logits_val / t
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        v = -lp[np.arange(len(y_val)), y_val].mean()
        if v < best:
            best, best_t = v, float(t)
    return best_t


def softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis, keepdims=True)
