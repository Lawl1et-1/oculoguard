"""Aggregate predictions into result tables and figures.

    python scripts/analyze.py [--source aptos] [--uq-exp baseline_r50] [--out results]

Reads runs/<exp>/seed<k>/preds/<tta>/<dataset>_<split>.npz and writes
  results/metrics_long.csv       one row per (exp, tta, seed, eval set)
  results/main_table.md          mean ± std over seeds (+ ensemble / temperature-scaled rows)
  results/gap_table.md           external minus source-test, per metric
  results/uncertainty.csv/.md    selective prediction, error and shift detection
  figures/*.png                  risk-coverage, reliability, uncertainty histograms
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oculoguard import metrics as M  # noqa: E402

KEY_METRICS = ["qwk", "auc_referable", "ece", "ece_referable", "acc", "auc_macro", "nll"]
# Colour-blind-safe categorical palette (Okabe-Ito)
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000"]


def load_preds(runs: Path):
    rows = []
    for f in sorted(runs.glob("*/seed*/preds/*/*.npz")):
        exp, seed, tta = f.parts[-5], int(f.parts[-4][4:]), f.parts[-2]
        z = np.load(f, allow_pickle=True)
        rows.append({"exp": exp, "seed": seed, "tta": tta, "set": "/".join(f.stem.rsplit("_", 1)),
                     "logits": z["logits"], "labels": z["labels"],
                     "mc": z["mc_logits"].astype(np.float32) if "mc_logits" in z.files else None})
    return rows


def fmt(mean, std, n):
    if np.isnan(mean):
        return "–"
    return f"{mean:.3f} ± {std:.3f}" if n > 1 else f"{mean:.3f}"


def main(a):
    runs, res, fig = ROOT / "runs", ROOT / a.out, ROOT / "figures"
    res.mkdir(exist_ok=True)
    fig.mkdir(exist_ok=True)
    preds = load_preds(runs)
    if not preds:
        sys.exit("no predictions found under runs/")
    src_test = f"{a.source}/test"
    sets = sorted({p["set"] for p in preds}, key=lambda s: (s != src_test, s.endswith("/val"), s))
    sets = [s for s in sets if not s.endswith("/val")]

    # ------------------------------------------------ per-run metrics (+ temperature scaling)
    long = []
    by_key = {(p["exp"], p["seed"], p["tta"], p["set"]): p for p in preds}
    for p in preds:
        m = M.all_metrics(M.softmax(p["logits"]), p["labels"])
        long.append({"exp": p["exp"], "tta": p["tta"], "seed": p["seed"], "set": p["set"], **m})
        val = by_key.get((p["exp"], p["seed"], "none", f"{a.source}/val"))
        if p["tta"] == "none" and val is not None and not p["set"].endswith("/val"):
            t = M.temperature_scale(val["logits"], val["labels"])
            mt = M.all_metrics(M.softmax(p["logits"] / t), p["labels"])
            long.append({"exp": p["exp"], "tta": "temp_scaled", "seed": p["seed"], "set": p["set"], "T": t, **mt})
    # deep ensemble across seeds (tta none) for every experiment with >= 2 seeds
    groups = {}
    for p in preds:
        if p["tta"] == "none":
            groups.setdefault((p["exp"], p["set"]), []).append(p)
    ens_probs = {}
    for (exp, s), ps in groups.items():
        if len(ps) >= 2:
            pm = np.mean([M.softmax(p["logits"]) for p in ps], 0)
            ens_probs[(exp, s)] = (pm, np.stack([M.softmax(p["logits"]) for p in ps]), ps[0]["labels"])
            long.append({"exp": exp, "tta": f"ensemble{len(ps)}", "seed": -1, "set": s, **M.all_metrics(pm, ps[0]["labels"])})
    df = pd.DataFrame(long)
    df.to_csv(res / "metrics_long.csv", index=False)

    # ------------------------------------------------ main table (mean ± std over seeds)
    agg = df[~df["set"].str.endswith("/val")].groupby(["exp", "tta", "set"])[KEY_METRICS].agg(["mean", "std", "count"])
    lines = ["| experiment | TTA / variant | " + " | ".join(f"{s} QWK | {s} AUC-ref | {s} ECE" for s in sets) + " |",
             "|---|---|" + "---|" * (3 * len(sets))]
    for (exp, tta) in sorted({(e, t) for e, t, _ in agg.index}):
        cells = []
        for s in sets:
            for k in ("qwk", "auc_referable", "ece"):
                if (exp, tta, s) in agg.index:
                    r = agg.loc[(exp, tta, s)]
                    cells.append(fmt(r[(k, "mean")], 0 if np.isnan(r[(k, "std")]) else r[(k, "std")], int(r[(k, "count")])))
                else:
                    cells.append("–")
        lines.append(f"| {exp} | {tta} | " + " | ".join(cells) + " |")
    (res / "main_table.md").write_text(encoding="utf-8", data="\n".join(lines) + "\n")

    # ------------------------------------------------ generalisation gap (external - source test)
    gap_rows = []
    for (exp, tta) in sorted({(e, t) for e, t, _ in agg.index}):
        if (exp, tta, src_test) not in agg.index:
            continue
        base = agg.loc[(exp, tta, src_test)]
        for s in sets:
            if s == src_test or (exp, tta, s) not in agg.index:
                continue
            r = agg.loc[(exp, tta, s)]
            gap_rows.append({"exp": exp, "tta": tta, "set": s,
                             **{f"d_{k}": r[(k, "mean")] - base[(k, "mean")] for k in ("qwk", "auc_referable", "ece")}})
    gap = pd.DataFrame(gap_rows)
    if len(gap):
        gap.to_csv(res / "gap_table.csv", index=False)
        (res / "gap_table.md").write_text(encoding="utf-8", data=gap.to_markdown(index=False, floatfmt="+.3f"))

    # bootstrap CIs for seed-0 single models and ensembles (tta none) on every set
    ci_rows = []
    for p in preds:
        if p["tta"] == "none" and p["seed"] == 0 and not p["set"].endswith("/val"):
            ci = M.bootstrap_ci(M.softmax(p["logits"]), p["labels"], n_boot=a.n_boot)
            ci_rows.append({"exp": p["exp"], "model": "seed0", "set": p["set"], **{f"{k}_ci": f"[{lo:.3f}, {hi:.3f}]" for k, (lo, hi) in ci.items()}})
    for (exp, s), (pm, _, y) in ens_probs.items():
        if not s.endswith("/val"):
            ci = M.bootstrap_ci(pm, y, n_boot=a.n_boot)
            ci_rows.append({"exp": exp, "model": "ensemble", "set": s, **{f"{k}_ci": f"[{lo:.3f}, {hi:.3f}]" for k, (lo, hi) in ci.items()}})
    if ci_rows:
        pd.DataFrame(ci_rows).to_csv(res / "bootstrap_ci.csv", index=False)

    # ------------------------------------------------ paired comparison vs the baseline
    # Each method's probabilities are averaged over seeds 0-2, the baseline's over the same
    # seeds, and the image-level bootstrap resamples the same indices for both, so the CI
    # is for the *difference* (method - baseline). A CI excluding 0 = a difference that is
    # robust to which test images were drawn (it does not cover all training randomness).
    ref_exp = a.ref_exp
    seeds3 = (0, 1, 2)

    def seed_avg(exp, tta, s):
        ps = [by_key.get((exp, k, tta, s)) for k in seeds3]
        if any(p is None for p in ps):
            return None, None
        return np.mean([M.softmax(p["logits"]) for p in ps], 0), ps[0]["labels"]

    def three(p, y):
        pred = p.argmax(1)
        return np.array([M.qwk(y, pred), M.safe_auc(y >= 2, p[:, 2:].sum(1)), M.ece(p.max(1), pred == y)])

    pair_rows, rng = [], np.random.default_rng(0)
    for s in sets:
        pb, y = seed_avg(ref_exp, "none", s)
        if pb is None:
            continue
        boot_idx = [rng.integers(0, len(y), len(y)) for _ in range(a.n_boot)]
        base_boot = np.array([three(pb[i], y[i]) for i in boot_idx])
        base_full = three(pb, y)
        for (exp, tta) in sorted({(p["exp"], p["tta"]) for p in preds}):
            if (exp, tta) == (ref_exp, "none") or exp.startswith("smoke"):
                continue
            pm, _ = seed_avg(exp, tta, s)
            if pm is None:
                continue
            d = np.array([three(pm[i], y[i]) for i in boot_idx]) - base_boot
            full = three(pm, y) - base_full
            lo, hi = np.nanpercentile(d, 2.5, 0), np.nanpercentile(d, 97.5, 0)
            row = {"exp": exp, "tta": tta, "set": s}
            for j, k in enumerate(("qwk", "auc_referable", "ece")):
                sig = "*" if (lo[j] > 0 or hi[j] < 0) else ""
                row[f"d_{k}"] = f"{full[j]:+.3f} [{lo[j]:+.3f}, {hi[j]:+.3f}]{sig}"
            pair_rows.append(row)
    if pair_rows:
        pr = pd.DataFrame(pair_rows)
        pr.to_csv(res / "paired_vs_baseline.csv", index=False)
        (res / "paired_vs_baseline.md").write_text(encoding="utf-8", data=(
            f"Difference vs `{ref_exp}` (no TTA), seed-averaged probabilities (seeds 0-2), "
            f"paired image-level bootstrap 95% CI ({a.n_boot} resamples). `*` = CI excludes 0. "
            "For ECE, negative = better calibrated.\n\n" + pr.to_markdown(index=False)))

    # ------------------------------------------------ operating-point transfer (referable DR)
    # Threshold on P(grade >= 2) chosen on SOURCE validation for 90% sensitivity, then frozen.
    op_rows = []
    for (exp, tta) in sorted({(p["exp"], p["tta"]) for p in preds}):
        if exp.startswith("smoke"):
            continue
        pv, yv = seed_avg(exp, "none", f"{a.source}/val")
        if pv is None:
            continue
        sv = np.sort(pv[yv >= 2, 2:].sum(1))
        t90 = float(sv[int(np.floor(0.10 * len(sv)))])  # 90% of val referable cases score >= t90
        for s in sets:
            pm, y = seed_avg(exp, tta, s)
            if pm is None:
                continue
            sc, pos = pm[:, 2:].sum(1), y >= 2
            for name, t in (("0.5", 0.5), ("val@90%sens", t90)):
                op_rows.append({"exp": exp, "tta": tta, "set": s, "threshold": name, "t": round(t, 3),
                                "sensitivity": (sc[pos] >= t).mean(), "specificity": (sc[~pos] < t).mean(),
                                "flagged_frac": (sc >= t).mean()})
    if op_rows:
        op = pd.DataFrame(op_rows)
        op.to_csv(res / "operating_point.csv", index=False)
        (res / "operating_point.md").write_text(encoding="utf-8", data=(
            "Referable DR (grade >= 2) decisions from seed-averaged probabilities (seeds 0-2). "
            "`val@90%sens`: threshold chosen on APTOS validation to give 90% sensitivity there, then frozen.\n\n"
            + op.to_markdown(index=False, floatfmt=".3f")))

    # method comparison figure: mean ± std over seeds per eval set (no TTA rows + TTA rows of the baseline)
    comp = df[(df["seed"] >= 0) & ~df["set"].str.endswith("/val") & ~df["exp"].str.startswith("smoke")]
    rows_fig = [(e, t) for e, t in sorted({(e, t) for e, t in zip(comp["exp"], comp["tta"])})
                if t == "none" or (e == ref_exp and t in ("bn_adapt", "tent", "temp_scaled"))]
    if rows_fig:
        f, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(rows_fig) + 1.8), sharey=True)
        ylab = [f"{e} [{t}]" if t != "none" else e for e, t in rows_fig]
        for ax, k, title in zip(axes, ("qwk", "auc_referable"), ("QWK (5-grade)", "AUC, referable DR (grade >= 2)")):
            for i, s in enumerate(sets):
                means, stds = [], []
                for e, t in rows_fig:
                    v = comp[(comp["exp"] == e) & (comp["tta"] == t) & (comp["set"] == s)][k]
                    means.append(v.mean() if len(v) else np.nan)
                    stds.append(v.std(ddof=1) if len(v) > 1 else 0)
                yy = np.arange(len(rows_fig)) + (i - (len(sets) - 1) / 2) * 0.22
                ax.errorbar(means, yy, xerr=stds, fmt="o", color=PALETTE[i], ms=5, capsize=2, label=s)
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.3, axis="x")
        axes[0].set_yticks(np.arange(len(rows_fig)), ylab, fontsize=8)
        axes[0].invert_yaxis()
        handles, labels = axes[1].get_legend_handles_labels()
        f.legend(handles, labels, frameon=False, fontsize=9, loc="lower center", ncol=len(sets))
        f.suptitle("Source (APTOS test) vs external sets, mean ± std over seeds", fontsize=11)
        f.tight_layout(rect=(0, 0.05, 1, 1))
        f.savefig(fig / "method_comparison.png", dpi=150)
        plt.close(f)

    # ------------------------------------------------ uncertainty analysis
    uq_exp = a.uq_exp
    seed0 = {p["set"]: p for p in preds if p["exp"] == uq_exp and p["tta"] == "none" and p["seed"] == 0}
    if src_test not in seed0:
        print(f"no seed-0 predictions for {uq_exp}; skipping uncertainty analysis")
        print((res / "main_table.md").read_text(encoding="utf-8"))
        return
    methods = {}
    for s in sets:
        if s not in seed0:
            continue
        p = seed0[s]
        y = p["labels"]
        sm = M.softmax(p["logits"])
        methods.setdefault("softmax", {})[s] = (sm, M.uncertainty_scores(sm), y)
        if p["mc"] is not None:
            mc = M.softmax(p["mc"])
            pm = mc.mean(0)
            methods.setdefault("mc_dropout", {})[s] = (pm, M.uncertainty_scores(pm, mc), y)
        if (uq_exp, s) in ens_probs:
            pm, members, y2 = ens_probs[(uq_exp, s)]
            methods.setdefault("ensemble", {})[s] = (pm, M.uncertainty_scores(pm, members), y2)

    score_for = {"softmax": "entropy", "mc_dropout": "mutual_info", "ensemble": "mutual_info"}
    uq_rows = []
    for meth, per_set in methods.items():
        for score in sorted({"entropy", score_for[meth], "referable_margin"}):
            for s, (pm, sc, y) in per_set.items():
                err = (pm.argmax(1) != y).astype(float)
                err_ref = ((pm[:, 2:].sum(1) >= 0.5) != (y >= 2)).astype(float)
                u = sc[score]
                _, _, aurc = M.risk_coverage(u, err)
                _, _, aurc_ref = M.risk_coverage(u, err_ref)
                row = {"method": meth, "score": score, "set": s, "n": len(y),
                       "error_rate": err.mean(), "aurc": aurc, "risk@80%": M.risk_at_coverage(u, err, 0.8),
                       "err_auroc": M.error_detection_auroc(u, err),
                       "ref_error_rate": err_ref.mean(), "ref_aurc": aurc_ref,
                       "ref_risk@80%": M.risk_at_coverage(u, err_ref, 0.8),
                       "mean_uncert": float(u.mean())}
                if s != src_test and src_test in per_set:
                    row["shift_auroc"] = M.shift_detection_auroc(per_set[src_test][1][score], u)
                uq_rows.append(row)
    uq = pd.DataFrame(uq_rows)
    uq.to_csv(res / "uncertainty.csv", index=False)
    (res / "uncertainty.md").write_text(encoding="utf-8", data=uq.to_markdown(index=False, floatfmt=".3f"))

    # ------------------------------------------------ figures
    # 1) risk-coverage curves (top-1 error), one panel per eval set
    fig_sets = [s for s in sets if s in methods.get("softmax", {})]
    f, axes = plt.subplots(1, len(fig_sets), figsize=(4.2 * len(fig_sets), 3.6), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], fig_sets):
        for i, (meth, per_set) in enumerate(methods.items()):
            if s not in per_set:
                continue
            pm, sc, y = per_set[s]
            cov, risk, aurc = M.risk_coverage(sc[score_for[meth]], (pm.argmax(1) != y).astype(float))
            ax.plot(cov, risk, color=PALETTE[i], lw=2, label=f"{meth} ({score_for[meth]}) AURC={aurc:.3f}")
        ax.set_title(s)
        ax.set_xlabel("coverage (fraction of images kept)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, frameon=False)
    axes[0][0].set_ylabel("error rate on kept images")
    f.suptitle(f"Risk-coverage: {uq_exp}", fontsize=11)
    f.tight_layout()
    f.savefig(fig / "risk_coverage.png", dpi=150)
    plt.close(f)

    # 2) reliability diagrams (top-1 confidence), seed 0 softmax
    f, axes = plt.subplots(1, len(fig_sets), figsize=(3.6 * len(fig_sets), 3.6), squeeze=False)
    edges = np.linspace(0, 1, 11)
    for ax, s in zip(axes[0], fig_sets):
        pm, _, y = methods["softmax"][s]
        conf, corr = pm.max(1), pm.argmax(1) == y
        mids, accs, cnt = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 5:
                mids.append(conf[m].mean())
                accs.append(corr[m].mean())
                cnt.append(m.sum())
        ax.plot([0, 1], [0, 1], color="#888", lw=1, ls="--")
        ax.plot(mids, accs, "o-", color=PALETTE[0], lw=2)
        ax.set_title(f"{s}\nECE={M.ece(conf, corr):.3f}", fontsize=10)
        ax.set_xlabel("confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("accuracy")
    f.tight_layout()
    f.savefig(fig / "reliability.png", dpi=150)
    plt.close(f)

    # 3) uncertainty distributions source vs external (best available method)
    meth = "ensemble" if "ensemble" in methods else ("mc_dropout" if "mc_dropout" in methods else "softmax")
    f, ax = plt.subplots(figsize=(6, 3.6))
    for i, s in enumerate(fig_sets):
        u = methods[meth][s][1]["entropy"]
        ax.hist(u, bins=40, density=True, histtype="step", lw=2, color=PALETTE[i], label=s)
    ax.set_xlabel(f"predictive entropy ({meth})")
    ax.set_ylabel("density")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    f.tight_layout()
    f.savefig(fig / "uncertainty_hist.png", dpi=150)
    plt.close(f)

    print((res / "main_table.md").read_text(encoding="utf-8"))
    print(uq[uq["score"].isin(["entropy", "mutual_info"])][["method", "score", "set", "error_rate", "aurc", "err_auroc", "shift_auroc"]].to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="aptos")
    ap.add_argument("--uq-exp", default="baseline_r50")
    ap.add_argument("--ref-exp", default="baseline_r50", help="baseline for paired comparisons")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-boot", type=int, default=1000)
    main(ap.parse_args())
