# Morning summary: OculoGuard phase 2 (night of 8–9 Dec 2026)

> Research code, not a medical device. Nothing here supports clinical use (see README).

## What ran overnight (GTX 1660 Ti, fp32, GPU capped at 85%)

| block | runs | wall time | PR / issue |
|---|---|---|---|
| Resolution study (384 and 512 px, APTOS only) | 10 | 2.6 h | #21, closes #11 |
| Leave-one-domain-out: ERM, GroupDRO, MixStyle, DANN × 3 held-out domains × 3 seeds | 36 | 6.2 h | #22, closes #15 |
| Target recalibration: label-free BN adaptation + few-shot thresholds | 3 models | 0.5 h | #23, closes #16 |
| Foundation linear probes (MAE ViT-L, ViT-L, ResNet50) | 3 | 0.8 h | #28, part of #10 |
| 384 px + pooled ERM (EyePACS and IDRiD held out) | 6 | 3.0 h | #27, closes #20 |
| 384 px + BN adaptation | started, paused at shutdown | — | #26 (open) |
| Analysis: one table with patient-level bootstrap CIs, paired differences, uncertainty, Grad-CAM | — | — | #17 |
| CI: unit tests on every push and PR | — | — | #25, closes #24 |

Every run finished; none failed. One 512 px run was discarded and retrained, because the demo was running during training and slowed the disk (DECISIONS P2-8). One probe bug was fixed and the probes rerun (P2-19).

## Key results (locked tests; see README "Phase 2")

1. **The cross-hospital gap is not closed by any pure-DG method.**
   - Best EyePACS QWK: 0.43, against 0.90 on APTOS.
   - Best EyePACS sensitivity at a source-frozen 90% threshold: 0.31.
2. **384 px is the most consistent DG gain.**
   - EyePACS QWK +0.034*, AUC +0.030*, sensitivity +0.045*. IDRiD QWK +0.13*.
   - 512 px adds nothing over 384 px and costs about 2× the time.
3. **A second training hospital improves calibration, not ranking.**
   - ECE: −0.06* on EyePACS, −0.14* on IDRiD. AUC is unchanged.
   - **GroupDRO, MixStyle and DANN do not beat pooled ERM**: mixed metrics, most CIs include 0.
4. **The DG gains don't add up.** 384 px + pooling is worse than 384 px alone on EyePACS. It has the highest *source* validation score, so source validation does not predict target performance.
5. **Label-free BN adaptation on the unlabelled target pool is the largest effect.** It is target adaptation, not DG.
   - EyePACS: sensitivity 0.23 → 0.62*, specificity 0.98 → 0.82*.
   - IDRiD: specificity 0.74 → 0.95*.
   - AUC rises everywhere.
   - Whether it stacks with 384 px (#26) is still running: paused at shutdown, see "Resume".
6. **Few-shot thresholds (N ≤ 50 labelled target images) are unreliable.**
   - The spread between draws is huge (EyePACS sensitivity SD 0.23 at N = 10–25).
   - At N = 50, 90% sensitivity costs specificity of about 0.4.
7. **Generic ImageNet foundation features transfer *worse* than a fine-tuned ResNet50.** RETFound itself is still untested (gated weights).
8. **Uncertainty still doesn't see the EyePACS shift** (AUROC about 0.5), and Grad-CAM attention to lesions is unchanged across methods.

## Recommendation for next steps

1. **Get RETFound access** (Hugging Face account, access form, then `HF_TOKEN`; #10). Then run `python scripts/foundation_probe.py --backbones retfound_cfp`. It is the only untested lever with a real chance of improving *ranking* under shift, and the code is ready.
2. **Make BN adaptation the default evaluation protocol for a new site**, reported next to the pure-DG numbers and never mixed with them.
3. **Treat thresholds as site-specific.** Plan for at least 100–200 labelled target images; this night's runs show that 50 are not enough to set a stable operating point.
4. **Reduce label noise before more modelling.** Measure EyePACS grader disagreement, for example on a small re-graded subset or with the Kaggle "EyePACS-quality" subset. Part of the gap is probably label shift, which no image method will close.
5. **Don't spend more GPU time on DG losses or on 512 px.** Both are now well measured and flat.

## Where things are

- Results: `results/phase2_table.md`, `phase2_paired.csv`, `phase2_bn_adapt.md`, `recalibration.csv`, `phase2_uncertainty.md`, `gradcam_lesions_phase2_summary.md`.
- Decisions: `DECISIONS.md` P2-1 to P2-19.
- Runs and features stay on D: (`runs/`, `data/features/`), untracked. No data, weights or credentials are committed.
- Open issues:
  - #10 RETFound (blocked on access)
  - #26 384 px + BN (closed by its PR once merged)

## Resume (#26: 384 px + BN adaptation)

Branch `feat/recal-hires`, worktree `oculoguard-wt-recal`. The run is restart-safe: finished seeds are skipped.
```
export OCULOGUARD_DATA_DIR=D:/rayanportfolio/oculoguard/data OCULOGUARD_RUNS_DIR=D:/rayanportfolio/oculoguard/runs
python scripts/recalibrate.py --exp hires384_r50 --seeds 0 1 2 --gpu-steps
python scripts/recalibrate.py --exp lodo384_E_erm --seeds 0 1 2 --targets eyepacs_dg --gpu-steps
python scripts/recalibrate.py --exp lodo384_I_erm --seeds 0 1 2 --targets idrid_dg --gpu-steps
```
Then add those three models to `PAIRS` in `scripts/analyze_bn_adapt.py` and rerun it. Estimated time is about 1 h; 384 px EyePACS is slow because the cache is memory-mapped from the HDD.
