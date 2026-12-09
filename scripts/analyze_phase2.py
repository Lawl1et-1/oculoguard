"""Phase-2 analysis (issue #17): one comparison table with CIs, paired differences, uncertainty.

    python scripts/analyze_phase2.py [--n-boot 1000]

Models
  baseline_r50 (APTOS only, 224 px), hires384_r50 / hires512_r50 (APTOS only), linear probes
  probe_<backbone> (APTOS only, one seed; frozen features + logistic regression), and the LODO
  models lodo_<T>_<method> trained on the two domains other than T.
Evaluation sets per held-out target T
  T/trainval  : T's whole labelled training partition (the LODO held-out evaluation)
  T/test      : T's locked test set
Metrics (seed-averaged probabilities over seeds 0-2; mean ± sd over all seeds is also given)
  QWK, referable-DR AUC (grade >= 2), ECE (top-1), and sensitivity / specificity at a threshold
  frozen on the model's OWN training-domain validation data (90% sensitivity there).
  95% CIs by bootstrap: patient-level clusters on EyePACS (both eyes together), image-level elsewhere.
  Gap = metric on T minus the same metric on the model's own training domains' locked tests.
Paired differences (same images, same resamples) vs baseline_r50 and vs lodo_<T>_erm.
Uncertainty for the best new model per target, chosen on training-domain validation only.

Writes results/phase2_*.md / .csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oculoguard import metrics as M  # noqa: E402
from oculoguard.data import PROC_DIR  # noqa: E402
from oculoguard.utils import RUNS_DIR  # noqa: E402

SHORT = {"aptos": "A", "eyepacs_dg": "E", "idrid_dg": "I"}
LONG = {v: k for k, v in SHORT.items()}
NICE = {"aptos": "APTOS", "eyepacs_dg": "EyePACS", "idrid_dg": "IDRiD"}
SEEDS3 = (0, 1, 2)


# ----------------------------------------------------------------------------- loading
def _load(exp, seed, fname, mode="none"):
    f = RUNS_DIR / exp / f"seed{seed}" / "preds" / mode / fname
    return np.load(f, allow_pickle=True) if f.exists() else None


def get_preds(exp, seed, ds, split, mode="none"):
    """(probs, labels, ids) for a set, with fallbacks to the phase-1 caches holding the same images."""
    z = _load(exp, seed, f"{ds}_{split}.npz", mode)
    if z is None and split == "test" and ds == "idrid_dg":        # phase-1 'idrid/test' = all 516 incl. the 103 official test
        z0 = _load(exp, seed, "idrid_test.npz", mode)
        if z0 is not None:
            keep = np.char.endswith(z0["ids"].astype(str), "_test")
            z = {"logits": z0["logits"][keep], "labels": z0["labels"][keep], "ids": z0["ids"][keep]}
    if z is None and split == "test" and ds == "eyepacs_dg":      # same 5k images, same ids
        z = _load(exp, seed, "eyepacs_test.npz", mode)
    if z is None:
        return None
    return M.softmax(np.asarray(z["logits"], dtype=np.float64)), np.asarray(z["labels"]), np.asarray(z["ids"]).astype(str)


def seeds_of(exp):
    return sorted(int(p.name[4:]) for p in (RUNS_DIR / exp).glob("seed*") if (p / "best.pt").exists())


def train_domains(exp):
    cfg = json.loads((RUNS_DIR / exp / "seed0" / "config.json").read_text(encoding="utf-8"))
    return cfg.get("train_domains", [cfg.get("source", "aptos")])


def groups_for(ds, ids):
    if ds != "eyepacs_dg":
        return None
    return pd.Series(ids).str.split("_").str[0].values  # patient id


# ----------------------------------------------------------------------------- metrics
def frozen_threshold(exp, seeds):
    sc, ys = [], []
    for d in train_domains(exp):
        ps = [get_preds(exp, s, d, "val") for s in seeds]
        if any(p is None for p in ps):
            return None
        p = np.mean([q[0] for q in ps], 0)
        sc.append(p[:, 2:].sum(1))
        ys.append(ps[0][1])
    sc, ys = np.concatenate(sc), np.concatenate(ys)
    s = np.sort(sc[ys >= 2])
    return float(s[len(s) - int(np.ceil(0.9 * len(s)))])


def point(p, y, t):
    pred = p.argmax(1)
    ref = p[:, 2:].sum(1)
    pos = y >= 2
    return np.array([M.qwk(y, pred), M.safe_auc(pos, ref), M.ece(p.max(1), pred == y),
                     (ref[pos] >= t).mean() if pos.any() else np.nan, (ref[~pos] < t).mean() if (~pos).any() else np.nan])


KEYS = ["qwk", "auc_ref", "ece", "sens", "spec"]


def boot_indices(n, groups, n_boot, seed):
    rng = np.random.default_rng(seed)
    if groups is None:
        return [rng.integers(0, n, n) for _ in range(n_boot)]
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([members[g] for g in pick]))
    return out


def ci(vals):
    return np.nanpercentile(vals, 2.5, 0), np.nanpercentile(vals, 97.5, 0)


def fmt(v, lo=None, hi=None, d=3, sign=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    f = f"{{:{'+' if sign else ''}.{d}f}}"
    s = f.format(v)
    if lo is not None:
        s += f" [{f.format(lo)}, {f.format(hi)}]"
    return s


# ----------------------------------------------------------------------------- main
def main(a):
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    exps = [e for e in ("baseline_r50", "hires384_r50", "hires512_r50") if seeds_of(e)]
    exps += sorted(p.name for p in RUNS_DIR.glob("probe_*") if seeds_of(p.name))  # linear probes (seed 0 only)
    lodo = sorted(p.name for p in RUNS_DIR.glob("lodo*_*") if seeds_of(p.name))
    rows, cache = [], {}
    for target in ("eyepacs_dg", "idrid_dg", "aptos"):
        cands = [e for e in exps + lodo if target not in train_domains(e)]
        for split in ("trainval", "test"):
            # shared bootstrap resamples for this evaluation set (paired comparisons)
            ref = None
            for e in cands:
                r = get_preds(e, 0, target, split)
                if r is not None:
                    ref = r
                    break
            if ref is None:
                continue
            _, y_ref, ids_ref = ref
            idx = boot_indices(len(y_ref), groups_for(target, ids_ref), a.n_boot, seed=zlib.crc32(f"{target}/{split}".encode()))  # reproducible across runs
            for e in cands:
                sd = seeds_of(e)
                s3 = [s for s in SEEDS3 if s in sd]
                per = [get_preds(e, s, target, split) for s in sd]
                if any(p is None for p in per) or len(s3) < 1:
                    continue
                if not np.array_equal(per[0][2], ids_ref):
                    raise SystemExit(f"{e}: {target}/{split} ids differ from the reference order")
                t = frozen_threshold(e, s3)
                if t is None:
                    print(f"[phase2] {e}: no validation predictions, sensitivity at frozen threshold unavailable")
                    t = np.nan
                y = per[0][1]
                p_avg = np.mean([per[sd.index(s)][0] for s in s3], 0)
                pt = point(p_avg, y, t)
                boots = np.array([point(p_avg[i], y[i], t) for i in idx])
                lo, hi = ci(boots)
                seed_q = [M.qwk(y, q[0].argmax(1)) for q in per]
                seed_a = [M.safe_auc(y >= 2, q[0][:, 2:].sum(1)) for q in per]
                # source reference: APTOS test for every model trained on APTOS (one common reference);
                # models that never saw APTOS (APTOS held out) use their own training domains' locked tests
                src_pts = []
                ref_doms = ["aptos"] if "aptos" in train_domains(e) else train_domains(e)
                for d in ref_doms:
                    sp = [get_preds(e, s, d, "test") for s in s3]
                    if all(q is not None for q in sp):
                        src_pts.append(point(np.mean([q[0] for q in sp], 0), sp[0][1], t))
                src = np.mean(src_pts, 0) if src_pts else np.full(5, np.nan)
                cache[(e, target, split)] = (p_avg, y, boots)
                rows.append({"target": NICE[target], "eval": "held-out training partition" if split == "trainval" else "locked test",
                             "model": e, "trained_on": "+".join(NICE[d] for d in train_domains(e)), "n": len(y),
                             "seeds": len(sd), "threshold": t,
                             **{k: pt[j] for j, k in enumerate(KEYS)},
                             **{f"{k}_lo": lo[j] for j, k in enumerate(KEYS)}, **{f"{k}_hi": hi[j] for j, k in enumerate(KEYS)},
                             "qwk_seed_mean": np.mean(seed_q), "qwk_seed_sd": np.std(seed_q, ddof=1) if len(seed_q) > 1 else 0.0,
                             "auc_seed_mean": np.mean(seed_a), "auc_seed_sd": np.std(seed_a, ddof=1) if len(seed_a) > 1 else 0.0,
                             "src_qwk": src[0], "src_auc_ref": src[1], "src_sens": src[3],
                             "gap_qwk": pt[0] - src[0], "gap_auc_ref": pt[1] - src[1], "gap_sens": pt[3] - src[3]})
    df = pd.DataFrame(rows)
    df.to_csv(res / "phase2_table.csv", index=False)

    # paired table (recomputed cleanly from cache)
    prs = []
    for (e, target_ds, split), (_, _, b_e) in cache.items():
        refs = ("baseline_r50", f"lodo_{SHORT[target_ds]}_erm") + (("hires384_r50",) if e.startswith("lodo384") else ())
        if e == "probe_retfound_cfp":  # same frozen-probe protocol: fundus vs ImageNet pretraining (#10)
            refs += ("probe_r50_in1k", "probe_vit_l_mae_in1k")
        for refm in refs:  # 384 px pooled models are also compared with 384 px APTOS-only (is the gain additive?)
            if refm == e or (refm, target_ds, split) not in cache:
                continue
            b_r = cache[(refm, target_ds, split)][2]
            ev = "held-out training partition" if split == "trainval" else "locked test"
            re_ = df[(df.model == e) & (df.target == NICE[target_ds]) & (df["eval"] == ev)].iloc[0]
            rr = df[(df.model == refm) & (df.target == NICE[target_ds]) & (df["eval"] == ev)].iloc[0]
            dl, dh = ci(b_e - b_r)
            rec = {"target": NICE[target_ds], "eval": ev, "model": e, "vs": refm}
            for j, k in enumerate(KEYS[:4]):
                dv = re_[k] - rr[k]
                rec[f"Δ{k}"] = fmt(dv, dl[j], dh[j], sign=True) + ("*" if (dl[j] > 0 or dh[j] < 0) else "")
            prs.append(rec)
    pdf = pd.DataFrame(prs)
    pdf.to_csv(res / "phase2_paired.csv", index=False)

    # markdown: one table per target
    lines = ["# Phase 2: method × held-out domain",
             "",
             "Seed-averaged predictions (seeds 0–2). 95% CI from bootstrap: **patient-level on EyePACS**, image-level on APTOS/IDRiD.",
             "*Sens/spec* use a threshold frozen on each model's **own training-domain validation** set (90% sensitivity there).",
             "*Gap* = metric on the target minus the same model's metric on the APTOS locked test (for models trained without APTOS: on their own training domains' locked tests).",
             "QWK seed mean ± sd is over all seeds. No target data is used anywhere in this table (pure domain generalisation).", ""]
    for tgt in ("EyePACS", "IDRiD", "APTOS"):
        sub = df[df.target == tgt]
        if sub.empty:
            continue
        for ev in ("held-out training partition", "locked test"):
            s2 = sub[sub["eval"] == ev]
            if s2.empty:
                continue
            lines += [f"## Target {tgt}, {ev} (n = {int(s2.n.iloc[0])})", "",
                      "| model | trained on | QWK [95% CI] | QWK seeds | AUC ref [95% CI] | ECE [95% CI] | sens @ frozen thr [CI] | spec | gap QWK | gap AUC | gap sens |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
            for _, r in s2.iterrows():
                lines.append(f"| {r.model} | {r.trained_on} | {fmt(r.qwk, r.qwk_lo, r.qwk_hi)} | {r.qwk_seed_mean:.3f} ± {r.qwk_seed_sd:.3f} (n={r.seeds}) | "
                             f"{fmt(r.auc_ref, r.auc_ref_lo, r.auc_ref_hi)} | {fmt(r.ece, r.ece_lo, r.ece_hi)} | {fmt(r.sens, r.sens_lo, r.sens_hi)} | "
                             f"{fmt(r.spec)} | {fmt(r.gap_qwk, sign=True)} | {fmt(r.gap_auc_ref, sign=True)} | {fmt(r.gap_sens, sign=True)} |")
            lines.append("")
    if len(pdf):
        lines += ["## Paired differences (same images, same bootstrap resamples; `*` = 95% CI excludes 0)", "",
                  pdf.to_markdown(index=False), ""]
    (res / "phase2_table.md").write_text(encoding="utf-8", data="\n".join(lines))

    # ----------------------------------------------------------------- uncertainty for the best new model per target
    sel = []
    for tgt_ds in ("eyepacs_dg", "idrid_dg", "aptos"):
        cands = [e for e in lodo if e.split("_")[1] == SHORT[tgt_ds]]
        best, score = None, -np.inf
        for e in cands:
            vals = [json.loads((RUNS_DIR / e / f"seed{s}" / "train_summary.json").read_text(encoding="utf-8")).get("best_val_selection", np.nan)
                    for s in seeds_of(e)]
            if np.nanmean(vals) > score:
                best, score = e, float(np.nanmean(vals))
        if best is None:
            continue
        for e in ([best] + (["baseline_r50"] if tgt_ds != "aptos" else [])):
            s3 = [s for s in SEEDS3 if s in seeds_of(e)]
            tq = [get_preds(e, s, tgt_ds, "test") for s in s3]
            srcq = [[get_preds(e, s, d, "test") for s in s3] for d in train_domains(e)]
            if any(q is None for q in tq) or any(q is None for qs in srcq for q in qs):
                continue
            members_t = np.stack([q[0] for q in tq])
            pm_t, y_t = members_t.mean(0), tq[0][1]
            u_t = M.uncertainty_scores(pm_t, members_t)
            u_s = np.concatenate([M.uncertainty_scores(np.stack([q[0] for q in qs]).mean(0), np.stack([q[0] for q in qs]))["mutual_info"] for qs in srcq])
            ent_s = np.concatenate([M.uncertainty_scores(np.stack([q[0] for q in qs]).mean(0))["entropy"] for qs in srcq])
            err = (pm_t.argmax(1) != y_t).astype(float)
            sel.append({"target": NICE[tgt_ds], "model": e, "selected_by": "training-domain val" if e == best else "reference",
                        "val_selection": score if e == best else np.nan,
                        "error_rate": err.mean(), "err_auroc_entropy": M.error_detection_auroc(u_t["entropy"], err),
                        "err_auroc_mi": M.error_detection_auroc(u_t["mutual_info"], err),
                        "risk@80%_entropy": M.risk_at_coverage(u_t["entropy"], err, 0.8),
                        "shift_auroc_mi": M.shift_detection_auroc(u_s, u_t["mutual_info"]),
                        "shift_auroc_entropy": M.shift_detection_auroc(ent_s, u_t["entropy"])})
    if sel:
        u = pd.DataFrame(sel)
        u.to_csv(res / "phase2_uncertainty.csv", index=False)
        (res / "phase2_uncertainty.md").write_text(encoding="utf-8", data=(
            "Best new model per target (chosen on training-domain validation only) vs baseline; seed ensemble (seeds 0-2) "
            "on the target's locked test. shift AUROC: target test vs the model's own source test sets (0.5 = shift invisible).\n\n"
            + u.to_markdown(index=False, floatfmt=".3f")))
    print((res / "phase2_table.md").read_text(encoding="utf-8").encode("ascii", "replace").decode()[:6000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    main(ap.parse_args())
