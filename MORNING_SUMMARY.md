# OculoGuard phase 2: final status (9 Dec 2026)

> Research code, not a medical device. Nothing here supports clinical use (see README).

## Status

**Phase 2 is complete.** Every planned experiment ran, including the RETFound linear probe (#10, run once access was granted). Everything is merged to `master` through issues and PRs, and CI passes. No issue remains open.

| block | runs | GPU time | PR / issue |
|---|---|---|---|
| Resolution study (384 and 512 px, APTOS only) | 6 (+1 discarded and retrained, P2-8) | 2.6 h | #21, closes #11 |
| Leave-one-domain-out: ERM, GroupDRO, MixStyle, DANN × 3 held-out domains × 3 seeds | 36 | 6.2 h | #22, closes #15 |
| Target recalibration: label-free BN adaptation + few-shot thresholds | 3 models | 0.5 h | #23, closes #16 |
| 384 px + pooled ERM (EyePACS and IDRiD held out) | 6 | 3.0 h | #27, closes #20 |
| Foundation linear probes (MAE ViT-L, ViT-L, ResNet50) | 3 | 0.8 h | #28, refs #10 |
| RETFound linear probe (fundus MAE ViT-L) | 1 | 0.6 h (incl. 3.95 GB download) | closes #10 |
| Analysis: one table with patient-level bootstrap CIs, paired differences, uncertainty, Grad-CAM | — | — | #29, closes #17 |
| 384 px + label-free BN adaptation | 3 models | 1.3 h | closes #26 |
| CI: unit tests on every push and PR | — | — | #25, closes #24 |
| README reproduce steps and layout, phase-2 logs, RETFound access notes | — | — | closes #30 |

48 training runs in total, none failed. One probe bug was fixed and the probes rerun (P2-19).

## Verified results (locked tests; seeds 0–2 averaged; paired bootstrap, 1,000 resamples, patient-level on EyePACS; `*` = 95% CI excludes 0)

**Pure domain generalisation (no target data):**
1. **No method closes the cross-hospital gap.** The best EyePACS QWK is 0.43, against 0.90 on APTOS. The best EyePACS sensitivity at a source-frozen 90% threshold is 0.31.
2. **384 px is the most consistent DG gain.**
   - EyePACS: QWK +0.034*, AUC +0.030*, sensitivity +0.045*.
   - IDRiD: QWK +0.13*.
   - 512 px adds nothing over 384 px and costs about 2× the time.
3. **A second training hospital improves calibration, not ranking.**
   - ECE −0.06* on EyePACS and −0.14* on IDRiD; AUC is unchanged.
   - **GroupDRO, MixStyle and DANN do not beat pooled ERM**: mixed metrics, most CIs include 0.
4. **Pooling and 384 px don't add up.** 384 px pooled is worse than 384 px alone on EyePACS, yet it has the highest *source* validation score. So source validation does not predict target performance.
5. **Foundation backbones (frozen linear probes).**
   - **Fundus pretraining beats ImageNet pretraining** under the same probe. RETFound vs the ImageNet ResNet50 probe: EyePACS AUC +0.026*; IDRiD QWK +0.227*, AUC +0.120*. RETFound vs the ImageNet MAE ViT-L (same architecture and method): EyePACS AUC +0.059*, IDRiD QWK +0.183*.
   - **A frozen RETFound probe is still worse than a fine-tuned ImageNet ResNet50 on EyePACS** (QWK −0.135*, AUC −0.077*). It is comparable on IDRiD (n.s.) with better calibration. It does not close the gap.
6. **Uncertainty still does not detect the EyePACS shift** (AUROC about 0.5). Grad-CAM attention to lesions does not change across methods.

**Target adaptation (uses unlabelled target images; reported separately):**

7. **Label-free BN adaptation is the largest single effect.**
   - Baseline on EyePACS: sensitivity 0.23 → 0.62*, specificity 0.98 → 0.82*, AUC +0.020*.
   - Baseline on IDRiD: specificity 0.74 → 0.95*, AUC +0.031*.
8. **#26: resolution and BN adaptation stack on EyePACS.**
   - With both models BN-adapted, 384 px beats 224 px: QWK 0.448 vs 0.398 (+0.050*), AUC 0.820 vs 0.804 (+0.016*), ECE −0.027*, specificity +0.029*, at the same sensitivity (0.61).
   - These are the **best EyePACS QWK and AUC in the project**.
   - Not significant on IDRiD (n = 103).
   - BN *on top of* 384 px mainly moves the operating point (sensitivity +0.34*); its AUC gain is small and not significant (+0.006).
   - Pooling still hurts on EyePACS after adaptation (QWK −0.091*, AUC −0.014* vs 384 px APTOS-only + BN). On IDRiD, BN-adapted 384 px pooled gives the best referable AUC measured (0.942).
9. **No label-free threshold recalibration is claimed.**
   - Few-shot thresholds with N ≤ 50 labelled target images are unreliable: EyePACS sensitivity SD is 0.21–0.28 at N = 10–25, and single draws reach near-zero sensitivity.
   - At N = 50, reaching 90% sensitivity costs specificity of about 0.4–0.5.

## Remaining limitations

- **EyePACS labels are single-read and noisy, and graders differ across datasets.** Part of the gap is label shift, which no image method can close.
- **Small scale.** 3 seeds per configuration, DG hyper-parameters not tuned (P2-12), and IDRiD's locked test has only 103 images, so its CIs are wide.
- **Even the best configuration misses the 90% sensitivity target on EyePACS.** 384 px + BN reaches 0.61 at the source-frozen threshold, and AUC 0.82 limits any threshold.
- **RETFound was only probed (frozen), with one seed.** Partial fine-tuning was not run (P2-22). The few-shot rows for unadapted `hires384_r50` are missing (P2-21); they do not affect any conclusion.
- **No demographic or outcome data**, so no subgroup analysis.

## Recommended next research direction

1. **Partial fine-tuning of RETFound** (last blocks + head, 384 px if memory allows, then label-free BN/LN adaptation). The probe shows fundus features rank better than ImageNet features at a fixed architecture. Only fine-tuning can tell whether that beats the fine-tuned ResNet50 (EyePACS AUC 0.82 with 384 px + BN). Budget: fp32 ViT-L on 6 GB needs small micro-batches, gradient accumulation and frozen early blocks; smoke-test memory first.
2. **Make "384 px + label-free BN adaptation" the reference pipeline for a new site.** Report it next to the pure-DG numbers, never mixed with them.
3. **Treat thresholds as site-specific.** Plan for at least 100–200 labelled target images; 50 is not enough for a stable operating point.
4. **Quantify label noise** before more modelling, for example by re-grading a small EyePACS subset.
5. **Don't spend more GPU time** on DG losses, 512 px or multi-domain pooling for EyePACS. All three are measured and flat or negative.

## Where things are

- Results: `results/phase2_table.md`, `phase2_paired.csv`, `phase2_bn_adapt.md` (+ `_cross.csv`), `recalibration.csv`, `phase2_uncertainty.md`, `gradcam_lesions_phase2_summary.md`.
- Decisions: `DECISIONS.md` P2-1 to P2-22. Reproduce: README "Reproduce". Data and licences: `DATA.md`.
- Runs, caches and features stay on D: (`runs/`, `data/`), untracked. No data, weights or credentials are committed. Per-run training logs are in `logs/`.
- Open issues: none. RETFound weights stay in the git-ignored `.cache/huggingface/` on D: and are never committed (CC BY-NC 4.0).
