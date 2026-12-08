# Status summary (updated 2026-12-08, after all runs)

> The first version of this file (07:45) had wrong IDRiD numbers, because of the id-collision
> bug fixed in issue #6. Everything below is from after the fix.

## What finished

| Step | Status |
|---|---|
| Data: APTOS (2,563/550/549 + 1,928 unlabelled), IDRiD 516, EyePACS 5,000 | ✅ |
| 26 training runs: baseline ×5, crop-only, CLAHE, EfficientNet-B0, camera aug, SimCLR, SimCLR + camera aug (×3 each) | ✅ |
| SimCLR pretraining | ✅ (epoch-90 checkpoint, DECISIONS C2) |
| TTA (BN-adapt, Tent) on baseline and camera aug | ✅ |
| Final analysis: tables, bootstrap CIs, gap, calibration, ensembles, risk-coverage, operating point | ✅ (PR #4, recomputed in PR #7) |
| Grad-CAM border check and IDRiD lesion-mask check, image-quality analysis | ✅ |
| README results section | ✅ |
| Gradio demo checked end to end (local only) | ✅ (PR #5) |

## Key results

| Baseline ResNet50 (5 seeds) | APTOS test | IDRiD | EyePACS |
|---|---|---|---|
| QWK | 0.899 ± 0.002 | 0.712 ± 0.030 | 0.393 ± 0.007 |
| AUC referable | 0.986 ± 0.001 | 0.927 ± 0.007 | 0.771 ± 0.003 |
| Sensitivity at a threshold frozen on APTOS val (90%) | 0.906 | 0.802 | **0.227** |

- **What helped, a little.** Camera-shift augmentation and CLAHE give about +0.05 QWK on EyePACS.
  BN-adapt and Tent give about +0.02 referable AUC on both external sets. Temperature scaling and
  ensembles improve calibration.
- **What did not help.** SimCLR (calibration only), SimCLR + camera aug (worse than camera aug
  alone), EfficientNet-B0, last-layer MC-dropout. No method closes the EyePACS gap.
- **Uncertainty.** It flags errors on the source and partly detects the IDRiD shift, but is
  blind to the EyePACS shift: the model is confidently wrong there.
- **Grad-CAM.** The maps focus on the retina, with lesions enriched about 1.5× over a uniform
  map. There is no border or optic-disc shortcut.

## Problems found and fixed today

1. **GPU memory spill.** After the reboot, PyTorch's cache spilled about 2 GB into shared system RAM
   (the Windows driver does that instead of raising out-of-memory), making training 3× slower.
   Fix: cap the allocator at 85% of VRAM (DECISIONS C4).
2. **C: drive full.** It broke Gradio uploads. The system pip cache was purged with your approval;
   the demo now keeps uploads on D: (DECISIONS C5, PR #5).
3. **IDRiD id-collision bug.** The 103 official test-set labels had been paired with training-set
   images. Fixed, regression-tested, and only the IDRiD predictions were recomputed (DECISIONS C6, PR #7).
   It had made the IDRiD gap look larger than it is and created a false "TTA hurts IDRiD calibration" finding.

## Recommended next steps

- Train at 384–512 px; grade 1–2 lesions are likely invisible at 224 px on EyePACS.
- Study recalibrating the operating point on a small labelled target sample. It is outside this
  study's protocol, but it is the most direct fix for the 0.227 EyePACS sensitivity.
- Use DINO/MoCo with more compute instead of small-batch SimCLR. Use the IDRiD lesion masks as
  auxiliary supervision.
- Add Messidor-2 if a licence becomes available.
