# OculoGuard

[![tests](https://github.com/Lawl1et-1/oculoguard/actions/workflows/tests.yml/badge.svg)](https://github.com/Lawl1et-1/oculoguard/actions/workflows/tests.yml)

**Domain generalisation and uncertainty for diabetic-retinopathy grading on retinal fundus photographs.**

> ⚠️ **Experimental research tool, not a diagnostic device.** None of the models, numbers or
> the demo in this repository are validated for clinical use. They must not be used to
> diagnose, screen or triage patients. The aim is to *measure* how and why models fail
> when the camera, clinic or population changes.

## Question

Deep networks for DR grading reach very high scores on held-out images from the dataset they
were trained on. This project asks three things:

1. **How large is the generalisation gap** when a model trained on one public dataset
   (APTOS 2019, India) is applied, unchanged, to images from other clinics and cameras
   (IDRiD, India; EyePACS, USA)?
2. **Do common robustness methods close the gap?** The methods tested are camera-shift
   augmentation, self-supervised pretraining (SimCLR) and test-time adaptation (BN-adapt, Tent).
3. **Does the model know when it is wrong?** This covers calibration, MC-dropout and deep-ensemble
   uncertainty, risk–coverage, and whether uncertainty detects the domain shift. Grad-CAM is
   used to check whether the model looks at lesions or at artefacts.

## Results at a glance

Trained on APTOS 2019 only; evaluated unchanged on IDRiD and EyePACS. 26 training runs, 224 px, GTX 1660 Ti.

1. **There is a large, dataset-dependent generalisation gap.** Baseline QWK drops from **0.899** (APTOS test) to **0.712** (IDRiD) and **0.393** (EyePACS). Referable-DR AUC drops from 0.986 to 0.927 and 0.771.
2. **The decision threshold does not transfer.** A threshold set on APTOS *validation* for 90% sensitivity gives sensitivity 0.906 on APTOS test, 0.802 on IDRiD and **0.227 on EyePACS**: the model misses most referable DR there.
3. **No training-time method closed the gap.**
   - Camera-shift augmentation and CLAHE raise EyePACS QWK by about +0.05 (paired CIs exclude 0). Camera augmentation also improves calibration on both external sets.
   - Neither changes referable AUC on EyePACS, and neither improves IDRiD QWK.
   - SimCLR pretraining (source images only) and EfficientNet-B0 give **no significant improvement** in QWK or AUC.
   - Dropping Ben Graham is mixed: IDRiD AUC +0.013, EyePACS AUC −0.012.
4. **Test-time adaptation helps ranking, not grading.**
   - BN-adapt and Tent raise referable AUC on both external sets (IDRiD +0.023, EyePACS +0.020, CIs exclude 0).
   - BN-adapt lifts EyePACS sensitivity at the frozen threshold from 0.227 to 0.617, but specificity falls from 0.976 to 0.816.
   - They do not improve QWK.
5. **Uncertainty catches some errors but misses the hardest shift.**
   - On the source, ensemble entropy flags errors well (AUROC 0.851). Externally this falls to 0.69 (IDRiD) and 0.72 (EyePACS).
   - Uncertainty separates IDRiD from APTOS (AUROC 0.71–0.75), but **not EyePACS (0.47–0.52)**: on EyePACS the model is *confidently* wrong.
   - Last-layer MC-dropout adds nothing over softmax entropy.
6. **Grad-CAM looks at the retina, often at lesions.**
   - 78–93% of the CAM mass falls in the disc centre and 2–7% outside the disc, so there is no border or camera-marker shortcut.
   - On the 81 IDRiD images with lesion masks, CAM mass on lesions is 1.35–1.59× what a uniform map would give (median). The CAM peak hits a lesion in 30–41% of images, against 18% by chance.

### Main table

Mean ± std over seeds (3 seeds, 5 for the baseline). Rows without ± are single ensembles or are derived from seed-averaged predictions.

**Quadratic weighted kappa (5 grades)**

| Method | APTOS test (source) | IDRiD | EyePACS |
|---|---|---|---|
| Baseline ResNet50 (5 seeds) | 0.899 ± 0.002 | 0.712 ± 0.030 | 0.393 ± 0.007 |
| Crop only (no Ben Graham) | 0.904 ± 0.006 | 0.698 ± 0.060 | 0.389 ± 0.028 |
| CLAHE | 0.896 ± 0.011 | 0.728 ± 0.015 | 0.446 ± 0.017 |
| EfficientNet-B0 | 0.886 ± 0.016 | 0.694 ± 0.059 | 0.390 ± 0.016 |
| Camera-shift augmentation | 0.917 ± 0.015 | 0.689 ± 0.014 | 0.434 ± 0.004 |
| SimCLR init | 0.895 ± 0.003 | 0.709 ± 0.031 | 0.398 ± 0.007 |
| SimCLR + camera aug | 0.905 ± 0.008 | 0.691 ± 0.020 | 0.400 ± 0.005 |
| Baseline + BN-adapt | 0.897 ± 0.004 | 0.727 ± 0.007 | 0.372 ± 0.007 |
| Baseline + Tent | 0.890 ± 0.005 | 0.698 ± 0.023 | 0.369 ± 0.012 |
| Camera aug + BN-adapt | 0.910 ± 0.014 | 0.699 ± 0.023 | 0.386 ± 0.014 |
| Baseline + temperature scaling | 0.899 ± 0.002 | 0.712 ± 0.030 | 0.393 ± 0.007 |
| Baseline deep ensemble (5) | 0.902 | 0.723 | 0.403 |
| Camera aug ensemble (3) | 0.919 | 0.702 | 0.445 |

**AUC, referable DR (grade ≥ 2)**

| Method | APTOS test (source) | IDRiD | EyePACS |
|---|---|---|---|
| Baseline ResNet50 (5 seeds) | 0.986 ± 0.001 | 0.927 ± 0.007 | 0.771 ± 0.003 |
| Crop only (no Ben Graham) | 0.989 ± 0.002 | 0.930 ± 0.024 | 0.752 ± 0.028 |
| CLAHE | 0.987 ± 0.001 | 0.938 ± 0.005 | 0.780 ± 0.005 |
| EfficientNet-B0 | 0.983 ± 0.004 | 0.926 ± 0.019 | 0.773 ± 0.008 |
| Camera-shift augmentation | 0.987 ± 0.001 | 0.935 ± 0.006 | 0.780 ± 0.009 |
| SimCLR init | 0.984 ± 0.001 | 0.929 ± 0.005 | 0.764 ± 0.008 |
| SimCLR + camera aug | 0.985 ± 0.001 | 0.930 ± 0.011 | 0.767 ± 0.008 |
| Baseline + BN-adapt | 0.986 ± 0.002 | 0.952 ± 0.003 | 0.793 ± 0.006 |
| Baseline + Tent | 0.984 ± 0.002 | 0.946 ± 0.006 | 0.787 ± 0.008 |
| Camera aug + BN-adapt | 0.986 ± 0.000 | 0.948 ± 0.003 | 0.787 ± 0.005 |
| Baseline + temperature scaling | 0.986 ± 0.001 | 0.927 ± 0.007 | 0.771 ± 0.003 |
| Baseline deep ensemble (5) | 0.988 | 0.935 | 0.786 |
| Camera aug ensemble (3) | 0.988 | 0.940 | 0.791 |

**Expected calibration error (top-1, 15 bins), lower is better**

| Method | APTOS test (source) | IDRiD | EyePACS |
|---|---|---|---|
| Baseline ResNet50 (5 seeds) | 0.085 ± 0.010 | 0.276 ± 0.044 | 0.230 ± 0.007 |
| Crop only (no Ben Graham) | 0.071 ± 0.016 | 0.291 ± 0.129 | 0.204 ± 0.014 |
| CLAHE | 0.075 ± 0.032 | 0.280 ± 0.009 | 0.195 ± 0.034 |
| EfficientNet-B0 | 0.115 ± 0.008 | 0.293 ± 0.025 | 0.235 ± 0.012 |
| Camera-shift augmentation | 0.043 ± 0.008 | 0.195 ± 0.013 | 0.164 ± 0.006 |
| SimCLR init | 0.065 ± 0.014 | 0.211 ± 0.014 | 0.194 ± 0.016 |
| SimCLR + camera aug | 0.057 ± 0.015 | 0.190 ± 0.029 | 0.172 ± 0.028 |
| Baseline + BN-adapt | 0.085 ± 0.010 | 0.256 ± 0.010 | 0.245 ± 0.015 |
| Baseline + Tent | 0.086 ± 0.010 | 0.264 ± 0.018 | 0.243 ± 0.016 |
| Camera aug + BN-adapt | 0.050 ± 0.004 | 0.211 ± 0.012 | 0.166 ± 0.007 |
| Baseline + temperature scaling | 0.041 ± 0.010 | 0.184 ± 0.046 | 0.183 ± 0.004 |
| Baseline deep ensemble (5) | 0.052 | 0.193 | 0.192 |
| Camera aug ensemble (3) | 0.061 | 0.166 | 0.133 |


Paired image-level bootstrap CIs of every method against the baseline are in [results/paired_vs_baseline.md](results/paired_vs_baseline.md). The other result files are listed under [Result files](#result-files).

![Method comparison](figures/method_comparison.png)

### What helped, what did not

Differences vs the baseline use seed-averaged predictions (seeds 0–2) and a paired image-level bootstrap (1,000 resamples). **Bold** = 95% CI excludes 0. The temperature-scaling and ensemble rows are plain differences of means from the main table (no CI).

| Method | IDRiD ΔQWK | IDRiD ΔAUC | EyePACS ΔQWK | EyePACS ΔAUC | ΔECE (IDRiD / EyePACS) | Verdict |
|---|---|---|---|---|---|---|
| Camera-shift augmentation | −0.011 | +0.007 | **+0.047** | +0.007 | **−0.042** / **−0.058** | Partial: better EyePACS grading and calibration; no ranking gain |
| CLAHE | +0.022 | **+0.012** | **+0.046** | +0.003 | +0.018 / **−0.028** | Partial, similar to camera aug |
| Crop only (no Ben Graham) | +0.011 | **+0.013** | +0.005 | **−0.012** | −0.012 / **−0.034** | Mixed; Ben Graham gives no clear external benefit |
| EfficientNet-B0 | +0.019 | +0.005 | −0.011 | +0.002 | −0.002 / **−0.011** | No difference |
| SimCLR init | +0.014 | +0.003 | +0.013 | +0.002 | **−0.046** / **−0.037** | **Negative**: calibration only |
| SimCLR + camera aug | −0.014 | +0.004 | +0.013 | −0.007 | **−0.054** / **−0.057** | Negative: worse than camera aug alone on EyePACS QWK (0.400 vs 0.434) |
| BN-adapt (test time) | +0.011 | **+0.023** | −0.001 | **+0.020** | +0.003 / **−0.022** | Helps ranking (AUC), not grading |
| Tent (test time) | −0.004 | **+0.019** | +0.003 | **+0.015** | −0.002 / **−0.034** | Same as BN-adapt, slightly weaker |
| Temperature scaling (fit on APTOS val) | 0 | ≈0 | 0 | ≈0 | ECE 0.276 → 0.184 / 0.230 → 0.183 | Helps calibration; external ECE stays high |
| Deep ensemble (5) | +0.011 | +0.008 | +0.010 | +0.015 | 0.276 → 0.193 / 0.230 → 0.192 | Small consistent gains |

### Operating point

Threshold on P(grade ≥ 2) chosen on APTOS validation for 90% sensitivity, then frozen (seed-averaged predictions, [results/operating_point.md](results/operating_point.md)):

| Model | APTOS test sens / spec | IDRiD sens / spec | EyePACS sens / spec |
|---|---|---|---|
| Baseline | 0.906 / 0.966 | 0.802 / 0.907 | **0.227** / 0.976 |
| Baseline + BN-adapt | 0.915 / 0.948 | 0.768 / 0.979 | 0.617 / 0.816 |
| Camera aug | 0.906 / 0.966 | 0.833 / 0.917 | 0.320 / 0.957 |
| CLAHE | 0.893 / 0.969 | 0.718 / 0.990 | 0.318 / 0.958 |

On EyePACS, **484 of the 753 grade-2 eyes are called "no DR"** (baseline seed 0) and grade 1 is almost never detected. Simple image-quality proxies barely explain this (|ρ(sharpness, error)| < 0.08 in every set; [results/quality.md](results/quality.md)). The most likely causes are lesions too small to see at 224 px and differences in grading protocol between datasets.

### Uncertainty

![Risk-coverage](figures/risk_coverage.png)

| Baseline, uncertainty score | Set | Error rate (5-grade) | Error-detection AUROC | Error at 80% coverage | Shift-detection AUROC (vs APTOS test) |
|---|---|---|---|---|---|
| Softmax entropy (seed 0) | APTOS test | 0.179 | 0.823 | 0.118 | – |
| | IDRiD | 0.453 | 0.639 | 0.424 | 0.722 |
| | EyePACS | 0.323 | 0.720 | 0.254 | 0.476 |
| MC-dropout mutual information | APTOS test | 0.179 | 0.836 | 0.109 | – |
| | IDRiD | 0.453 | 0.638 | 0.424 | 0.709 |
| | EyePACS | 0.323 | 0.723 | 0.255 | 0.478 |
| Ensemble (5) entropy | APTOS test | 0.173 | 0.851 | 0.107 | – |
| | IDRiD | 0.436 | 0.690 | 0.380 | 0.722 |
| | EyePACS | 0.295 | 0.716 | 0.220 | 0.470 |
| Ensemble (5) mutual information | IDRiD | 0.436 | 0.624 | 0.426 | 0.745 |
| | EyePACS | 0.295 | 0.700 | 0.235 | 0.518 |

High-uncertainty cases *do* correlate with errors: dropping the 20% most uncertain images lowers the error rate in every set. But external error rates stay well above the source even after that selection, and on EyePACS the shift is invisible to every uncertainty score tested.

![Reliability](figures/reliability.png)

### Explainability (Grad-CAM)

| Model (IDRiD lesion masks, 81 images × 3 seeds) | Lesion enrichment (median) | CAM peak on lesion | Chance | Optic-disc enrichment (median) |
|---|---|---|---|---|
| Baseline ResNet50 | 1.497 | 0.412 | 0.176 | 0.561 |
| Camera aug | 1.592 | 0.370 | 0.176 | 0.392 |
| CLAHE | 1.412 | 0.300 | 0.176 | 0.864 |
| SimCLR | 1.492 | 0.337 | 0.176 | 0.762 |
| EfficientNet-B0 | 1.351 | 0.407 | 0.176 | 0.494 |

*Enrichment* = CAM share on (3 px-dilated) lesions ÷ lesion share of the field of view; 1 = no better than a uniform map. Wrong predictions put slightly more CAM mass on the rim than correct ones, in all three sets (see `results/gradcam_*_summary.md`). Examples of correct and wrong external predictions:

![Grad-CAM EyePACS](figures/gradcam_baseline_r50_eyepacs_test.png)
![Grad-CAM IDRiD](figures/gradcam_baseline_r50_idrid_test.png)

### Limitations

- **Single source dataset at 224 px.** Microaneurysms, which define grade 1, are 1–2 px at this size. Many failures are probably resolution-limited.
- **Label shift is mixed with image shift.** The datasets use different graders and protocols, so part of the gap may be disagreement between labellers rather than model failure.
- **Small external sets and dependent samples.** IDRiD has 516 images. EyePACS is a 5k sample with 360 patients contributing both eyes; the image-level bootstrap ignores that pairing, so its CIs are slightly too narrow.
- **Weak SimCLR setup.** Batch 48 at 160 px for 90 epochs (stopped early; DECISIONS C2) is a small-compute SimCLR. The negative result is about *this* setup, not about self-supervised pretraining in general.
- **Limited TTA and MC-dropout setup.** TTA was evaluated on two configurations only (DECISIONS C1). MC-dropout is last-layer only.
- **No demographic analysis is possible** (no age or sex metadata), and **no cardiovascular-risk prediction** (it needs linked outcomes such as UK Biobank; future work).
- **A data bug was found and fixed during the project** (issue #6). An IDRiD train/test id collision had corrupted 20% of the IDRiD evaluation and created a spurious "TTA hurts IDRiD calibration" result. Every number in this README is from after the fix.

### Result files

`results/main_table.md` · `paired_vs_baseline.md` · `gap_table.md` · `bootstrap_ci.csv` · `uncertainty.md` · `operating_point.md` · `gradcam_*_summary.md` · `gradcam_lesions_summary.md` · `quality.md` · `metrics_long.csv` (every run, set and metric).

## Phase 2: trying to close the gap

Phase 2 asks whether the gap shrinks with **more source domains, higher resolution, DG methods or a
foundation backbone**, and, separately, what **target adaptation** buys. Each domain now has a labelled
training partition and a **locked test** that no choice ever touches (DATA.md, phase 2). Near-duplicates
between training partitions and locked tests are excluded (82 images; 321 near-exact pairs inside APTOS, 60 of
them across its train/test split). All numbers below are on locked tests. Seeds 0–2 are averaged, and
95% CIs are paired bootstraps, at patient level on EyePACS. Full tables: `results/phase2_table.md`,
`phase2_paired.csv`, `phase2_bn_adapt.md`, `recalibration.csv`, `phase2_uncertainty.md`.

### A. Pure domain generalisation (no target data at all)

| model (trained on) | EyePACS QWK | EyePACS AUC | EyePACS ECE | EyePACS sens @ frozen thr | IDRiD QWK | IDRiD ECE | IDRiD sens / spec |
|---|---|---|---|---|---|---|---|
| baseline 224 px (APTOS) | 0.398 | 0.784 | 0.191 | 0.227 | 0.506 | 0.354 | 0.77 / 0.74 |
| 384 px (APTOS) | **0.432*** | **0.814*** | 0.191 | **0.272*** | **0.638*** | 0.295 | 0.77 / 0.82 |
| 512 px (APTOS) | 0.402 | 0.805* | 0.156* | 0.251* | 0.636* | 0.277 | 0.75 / 0.90 |
| pooled ERM (2 domains) | 0.420 | 0.784 | **0.127*** | 0.278* | 0.524 | 0.214* | 0.97 / 0.39 |
| GroupDRO (2 domains) | 0.397 | 0.777 | 0.154* | 0.207* (worse) | 0.585 | 0.197* | 0.88 / 0.41 |
| MixStyle (2 domains) | 0.403 | 0.762* (worse) | 0.137* | **0.309*** | 0.626* | **0.086*** | 0.95 / 0.36 |
| DANN (2 domains) | 0.427* | 0.791 | 0.161* | 0.231 | 0.597 | 0.137* | 0.94 / 0.36 |
| 384 px pooled ERM (2 domains) | 0.401 | 0.802* | 0.172* | 0.204* (worse) | 0.513 | 0.134* | 0.95 / 0.36 |

`*` = paired 95% CI vs the 224 px baseline excludes 0 (better unless marked "worse"). "2 domains" = the two datasets other than the target (leave-one-domain-out).
The threshold is frozen at 90% sensitivity on each model's own training-domain validation set.

1. **Nothing closes the gap.** The best EyePACS QWK is 0.43, against 0.90 on APTOS. The best EyePACS sensitivity at a source-frozen threshold is 0.31, against a 0.90 target.
2. **Resolution is the most consistent DG gain.** 384 px improves EyePACS QWK, AUC and sensitivity and IDRiD QWK, all significant. 512 px adds nothing over 384 px and costs about 2× the time.
3. **A second training hospital mainly improves calibration.** EyePACS ECE −0.06* and IDRiD ECE −0.14*. Ranking (AUC) does not change.
4. **GroupDRO, MixStyle and DANN do not beat pooled ERM.** Each wins one metric and loses another, and most paired CIs include 0. This is a negative result, consistent with DomainBed-style benchmarks.
5. **The 384 px and multi-domain gains do not add up.** On EyePACS, 384 px pooled is *worse* than 384 px APTOS-only: QWK −0.030*, AUC −0.011*, sensitivity −0.067*. On IDRiD it gives the best referable AUC in phase 2 (0.912, +0.043* vs 384 px APTOS-only) but a lower QWK. It also has the highest source-validation score, so **source validation does not predict target performance**.
6. **Pooled models over-call IDRiD.** Sensitivity is about 0.95, but specificity falls to about 0.36–0.41. A source-frozen threshold does not transfer, in either direction.

### B. Target adaptation (uses target images; not DG)

| | BN re-estimated on the target's **unlabelled** training partition, same frozen threshold |
|---|---|
| baseline → EyePACS | AUC 0.784 → **0.804***, sens 0.23 → **0.62***, spec 0.98 → 0.82* |
| DANN → EyePACS | AUC 0.791 → **0.807***, sens 0.23 → **0.71***, spec 0.98 → 0.76*, QWK 0.43 → 0.33* |
| baseline → IDRiD | AUC 0.851 → **0.882***, QWK 0.51 → **0.63***, spec 0.74 → **0.95*** |
| GroupDRO → IDRiD | AUC 0.861 → **0.910***, spec 0.41 → **0.97***, sens 0.88 → 0.78* |
| 384 px → EyePACS | AUC 0.814 → 0.820, QWK 0.432 → 0.448, ECE 0.191 → **0.141***, sens 0.27 → **0.61***, spec 0.98 → 0.84* |
| 384 px pooled → IDRiD | AUC 0.912 → **0.942***, spec 0.36 → **0.95***, sens 0.95 → 0.83* |

- **Label-free BN adaptation is the largest single effect in the project.** It moves the operating point back toward the intended trade-off in both directions: up on under-called EyePACS, down on over-called IDRiD. AUC also rises a little everywhere.
- It matches phase-1 test-batch BN-adapt (EyePACS sens 0.617) without touching the evaluation images. It still misses 90% sensitivity on EyePACS.
- **Resolution and BN adaptation stack on EyePACS (#26).** With both models BN-adapted, 384 px still beats 224 px: QWK 0.448 vs 0.398 (+0.050*), AUC 0.820 vs 0.804 (+0.016*), ECE −0.027*, specificity +0.029*, at equal sensitivity (0.61). These are the best EyePACS QWK and AUC in the project. On IDRiD the difference is not significant (n = 103). Adding BN *on top of* 384 px moves the operating point (sensitivity +0.34*) but barely changes ranking (AUC +0.006, n.s.).
- **Pooling still does not help on EyePACS after adaptation.** BN-adapted 384 px pooled ERM is worse than BN-adapted 384 px APTOS-only on QWK (−0.091*) and AUC (−0.014*). On IDRiD it gives the best referable AUC measured (0.942, +0.040* vs BN-adapted 384 px APTOS-only).
- **No label-free threshold recalibration is claimed.** Few-shot thresholds use N = 10/25/50 labelled target images, with 20 draws each. They are **unreliable at these N**: EyePACS sensitivity is 0.64 ± 0.23, 0.78 ± 0.24 and 0.91 ± 0.07, and single draws reach near-zero sensitivity at N ≤ 25. At N = 50, specificity falls to about 0.39. The limit is ranking (AUC about 0.80), not the threshold.

### C. Foundation backbones (linear probe, APTOS only)

Frozen features, logistic regression with C chosen on APTOS val, one seed, 224 px, same images and bootstrap for every row. RETFound = colour-fundus MAE ViT-L (Zhou et al., Nature 2023; CC BY-NC 4.0, used non-commercially; weights not redistributed).

| backbone | APTOS test QWK | EyePACS QWK / AUC | IDRiD QWK / AUC |
|---|---|---|---|
| fine-tuned ResNet50 (baseline, for reference) | 0.90 | **0.398 / 0.784** | **0.506 / 0.851** |
| ResNet50 IN-1k, probe | 0.82 | 0.263 / 0.680 | 0.350 / 0.755 |
| ViT-L IN-21k, probe | 0.90 | 0.290 / 0.720 | 0.445 / 0.849 |
| MAE ViT-L IN-1k (RETFound's starting point), probe | 0.87 | 0.241 / 0.648 | 0.394 / 0.853 |
| **RETFound (fundus MAE ViT-L), probe** | 0.89 | 0.263 / 0.707 | **0.577 / 0.875** |

- **Fundus pretraining beats ImageNet pretraining under the same frozen-probe protocol.**
  - RETFound vs the ImageNet ResNet50 probe: EyePACS AUC +0.026*, ECE −0.027*, QWK unchanged (−0.001), sensitivity at the frozen threshold −0.043*. IDRiD QWK +0.227*, AUC +0.120*, ECE −0.168*, sensitivity +0.141*.
  - RETFound vs the same architecture and method pretrained on ImageNet (MAE ViT-L): EyePACS AUC +0.059*; IDRiD QWK +0.183*.
- **A frozen RETFound probe still does not beat a fine-tuned ImageNet ResNet50 on EyePACS.** QWK is −0.135* and AUC −0.077*. On IDRiD the difference is not significant (QWK +0.071, AUC +0.024), with better calibration (ECE −0.143*).
- **The cross-hospital gap is not closed.** The EyePACS QWK gap for the probe is −0.62, against −0.50 for the baseline. Fundus pretraining improves *frozen* features; whether it helps after partial fine-tuning is the open question.

### D. Uncertainty and Grad-CAM for the best models (chosen on source validation)

- **Uncertainty:** the best model per target by training-domain validation is 384 px pooled ERM for both EyePACS and IDRiD.
  - Error detection by entropy barely changes: AUROC 0.725 vs 0.721 for the baseline on EyePACS, and 0.658 vs 0.645 on IDRiD.
  - On IDRiD, mutual information flags errors better: 0.72 vs 0.62.
  - Shift detection on EyePACS stays at chance (0.48–0.50): the models are still *confidently* wrong there.
- **Grad-CAM vs IDRiD lesion masks** (81 images; best 224 px LODO models, 3 seeds each):
  - Lesion enrichment is 1.50 for the baseline, 1.54 for DANN and 1.57 for GroupDRO, against 1.0 for a uniform map.
  - CAM-peak pointing hits a lesion in 41%, 40% and 33% of images, against 18% by chance.
  - Multi-domain training did not change *where* the network looks.
  - The DANN model was trained on IDRiD grading images, so its row is not fully independent of the masks.

### Phase-2 limitations

- **Label noise and grader shift.** EyePACS labels come from a single read and are known to be noisy. Some of the gap is labeller disagreement, which no image method can close.
- **Small scale.** 3 seeds per DG method; DG hyper-parameters are fixed defaults, not tuned (DECISIONS P2-12). IDRiD's locked test is only 103 images, so its CIs are wide.
- **RETFound was not evaluated.** The weights are gated (issue #10). The probe code path is ready and skips cleanly without a token.

## Data

| Role | Dataset | Images | Notes |
|---|---|---|---|
| Train / val / test (source) | APTOS 2019 | 2,563 / 550 / 549 (+1,928 unlabelled, SimCLR only) | Aravind Eye Hospital, India. Stratified split, seed 2019 |
| External test | IDRiD (B. Disease Grading) | 516 | Nanded, India. CC BY 4.0. Many images have a truncated field of view |
| External test | EyePACS 2015 (5k stratified subset) | 5,000 | US screening network, many camera types, variable quality |

All three use the 5-level ICDR scale. *Referable DR* = grade ≥ 2. Messidor-2 was planned but
skipped because a licence is needed. See [DATA.md](DATA.md) for sources, licences and
download steps.

**Protocol rule:** the external sets are never used for training, early stopping, model
selection, hyper-parameter choice or calibration. Every choice is listed in [DECISIONS.md](DECISIONS.md).

## Pipeline

```
raw image ─► circular crop + square pad + 256 px + mask outside the disc   (offline, data/processed)
          ─► [train] camera-shift augmentation + rotation/flip/scale        (GPU, seeded)
          ─► FOV-aware Ben Graham normalisation                             (GPU)
          ─► ResNet50 / EfficientNet-B0 (ImageNet init or SimCLR init), 5-class softmax
          ─► [test] none | BN-adapt | Tent
          ─► probabilities, MC-dropout samples, Grad-CAM
```

![Preprocessing examples](figures/preprocessing_examples.png)

*Circular crop, CLAHE and FOV-aware Ben Graham on each dataset. The standard Ben Graham
filter produced strong halos on truncated discs (IDRiD), a dataset-specific artefact. The
version used here works on the real field of view (normalised convolution).*

![Camera-shift augmentation](figures/augmentation_examples.png)

*Camera-shift augmentation: colour cast, exposure, contrast, gamma, uneven illumination, blur,
low resolution, noise and truncated field of view. Bottom row: after Ben Graham. Most of the
colour and exposure differences are already removed by the normalisation.*

| Experiment | Config | Seeds | TTA evaluated |
|---|---|---|---|
| Baseline ResNet50 (ImageNet), Ben Graham, standard aug | `baseline_r50` | 5 (= deep ensemble) | none, BN-adapt, Tent |
| Preprocessing ablation: circular crop only | `raw_r50` | 3 | none |
| Preprocessing ablation: CLAHE | `clahe_r50` | 3 | none |
| Camera-shift augmentation | `camera_aug_r50` | 3 | none, BN-adapt, Tent |
| EfficientNet-B0 | `baseline_effb0` | 3 | none |
| SimCLR (source images only) → fine-tune | `simclr_r50` | 3 | none |
| SimCLR + camera-shift augmentation | `simclr_camera_r50` | 3 | none |

Training: 15 epochs, AdamW, cosine schedule, batch 32, 224 px, dropout 0.3, model selection on
APTOS validation QWK. Deterministic cuDNN and fixed seeds; a repeated run reproduces the same
loss and QWK.

## Demo

`python app/demo.py --exp baseline_r50` serves the **Shift Lab** page locally on http://127.0.0.1:7861. It runs on the CPU, works fully offline (the two fonts are bundled, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)), and photos stay on this computer.
Pick a photo, then degrade the camera that took it (defocus, resolution, exposure, colour cast, noise, cropped field of view). The five APTOS models read it again live: referable-DR probability against the APTOS threshold, grade probabilities, disagreement compared with each hospital, and a Grad-CAM view.

Two switches sit in the top-right corner:

- **Light / dark theme.** It follows the system setting until you pick one, and remembers your choice. The photos and Grad-CAM maps are never recoloured.
- **Any screen size.** The layout is the same from 375 px phones up to 1536 px. Wider screens scale everything up by one factor (up to 1.25× at 1920 px), and from 2560 px the page is capped at 1760 px and centred on a backdrop.
- **EN | FR.** It opens in French if the browser is French, otherwise in English, remembers your choice and switches without reloading. Medical terms follow French usage (stade, orientation, RD).

**Static preview** (`docs/`, issue #37): the same page with no server.
- It uses readings computed in advance by the same five models for 5 IDRiD photos (CC BY 4.0, credited on the page and in [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md)). There are no APTOS or EyePACS images, whose terms forbid redistribution.
- The sliders step through 5 precomputed positions, one setting at a time, and there is no upload.
- One small line at the end of the page, in both languages, says it is a static preview and points to the live demo; a "More info" toggle explains the rest. The intro sentence says the readings were made in advance, and the research-prototype disclaimer stays at the top.
- Open `docs/index.html` with any static file server (for example `python -m http.server -d docs`). It is ready for GitHub Pages ("Deploy from branch: master /docs") but **not published**.
- Rebuild it with `python scripts/build_static_preview.py` (about 3 min on a CPU), or with `--page-only` after editing the page.

Every string is in one dictionary inside `app/static/index.html`. `tests/test_demo_i18n.py` checks that each key has both languages and is used by the page, that placeholders and proper nouns match, the exact disclaimer wording, and that there are no hard-coded colours and no external requests at all. Visual checks are in [app/CHECKLIST.md](app/CHECKLIST.md); design choices are UI-1 to UI-13 in DECISIONS.md.

## Reproduce

```bash
# 1. environment (torch first, with the CUDA wheel that matches your driver)
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -m pytest tests -q                              # 13 unit tests, CPU only, no data (also run by CI)

# 2. data (Kaggle API token in ~/.kaggle/, APTOS competition rules accepted)
python scripts/download_data.py aptos idrid eyepacs   # EyePACS: 5k test subset + 9,996-image phase-2 partition
python scripts/prepare_data.py aptos idrid eyepacs

# 3. phase 1 (~7 h on a GTX 1660 Ti; restart-safe)
bash scripts/resume_all.sh
bash scripts/postprocess.sh                            # tables, figures, Grad-CAM, lesion and quality checks

# 4. demo (local only, CPU by default; http://127.0.0.1:7861)
python app/demo.py --exp baseline_r50
```

**Phase 2** (about 15 h of GPU time; every step is restart-safe; set `OCULOGUARD_DATA_DIR`,
`OCULOGUARD_RUNS_DIR` and `OCULOGUARD_LOG_DIR` to run from any checkout):

```bash
python scripts/prepare_data.py idrid_dg eyepacs_dg --variants crop             # multi-domain partitions, 256 px cache
python scripts/dedup_check.py                                                  # writes data/processed/exclude_train.csv
python scripts/prepare_data.py aptos idrid eyepacs idrid_dg eyepacs_dg --size 440 --variants crop
python scripts/prepare_data.py aptos idrid eyepacs --size 585 --variants crop
bash scripts/run_hires.sh                             # 384 / 512 px, 3 seeds each        (~2.6 h)
bash scripts/run_lodo.sh                              # 4 methods x 3 held-out x 3 seeds  (~6.2 h)
bash scripts/run_phase2_post.sh                       # recalibration, probes, Grad-CAM   (~1 h)
bash scripts/run_combo.sh                             # 384 px pooled ERM, 3 seeds x 2    (~3 h)
python scripts/analyze_phase2.py --n-boot 1000        # results/phase2_table.md, phase2_paired.csv, phase2_uncertainty.md
python scripts/analyze_bn_adapt.py --n-boot 1000      # results/phase2_bn_adapt.md
```

A synthetic dataset (`scripts/make_synthetic.py`, `configs/smoke.yaml`) runs the whole pipeline
in about a minute without real data.

**GPU note:** on GTX 16xx cards (no tensor cores), fp16 mixed precision was about 6× *slower* than fp32,
and the `channels_last` memory layout made training 6× slower. Both are therefore off by default.
Set `amp: true` in `configs/base.yaml` on RTX, T4 or A100 GPUs.

## Repository layout

```
src/oculoguard/   preprocess, gpu_ops (augmentation + normalisation), data, models, train,
                  predict (TTA), ssl (SimCLR), dg (multi-domain ERM / GroupDRO / MixStyle / DANN),
                  metrics, gradcam
configs/          one YAML per experiment (inherits base.yaml); configs/dg/ for leave-one-domain-out
scripts/          phase 1: download, prepare, run_train, run_ssl, run_all / resume_all, postprocess, analyze,
                  gradcam_analysis, gradcam_lesions, quality_analysis, readme_tables, figure scripts
                  phase 2: dedup_check, run_hires, run_dg / run_lodo, recalibrate, foundation_probe,
                  run_combo, run_phase2_post, analyze_phase2, analyze_bn_adapt
app/              demo.py (FastAPI) + static/index.html: the "Shift Lab" page (prediction, uncertainty, Grad-CAM)
tests/            unit tests (metrics, data, DG components, recalibration); .github/workflows/tests.yml runs them
results/          tables (markdown + csv)       figures/   plots       logs/   per-run training logs
DATA.md  DECISIONS.md  MORNING_SUMMARY.md
```

## Ethics and intended use

- Research on robustness and failure modes only. **Not a medical device. Not validated
  clinically.** Not for screening, diagnosis or triage.
- The training data comes from a single hospital network in India. The external sets are small (IDRiD)
  or a sample (EyePACS). No demographic metadata is available, so fairness across age, sex or
  ethnicity **could not be assessed**.
- Cardiovascular-risk prediction from fundus images is **not** attempted. It needs linked outcome
  data such as UK Biobank, which this project does not have. It is listed as future work.
- The demo shows an uncertainty flag, but a low uncertainty does **not** mean the prediction is correct.
