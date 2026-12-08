# Morning summary (2026-12-08, stopped 07:45 for PC shutdown)

## What finished

| Step | Status |
|---|---|
| Data: APTOS (2,563/550/549 + 1,928 unlabelled), IDRiD 516, EyePACS 5,000 | ✅ cached |
| Baseline ResNet50 (5 seeds, with BN-adapt and Tent) | ✅ |
| Crop-only, CLAHE, EfficientNet-B0 (3 seeds each) | ✅ |
| Camera-shift augmentation (3 seeds, with BN-adapt and Tent) | ✅ |
| SimCLR pretraining | ⏸️ stopped at epoch 92/100; epoch-90 checkpoint kept (DECISIONS C2) |
| SimCLR fine-tune, SimCLR + camera aug (3 seeds each) | ❌ not started (~1 h) |
| Final analysis, Grad-CAM, README results, demo check | ❌ not done (interim analysis only) |

## Key results so far (interim, `results/interim_2026-12-08/`)

QWK / AUC for referable DR (grade ≥ 2), mean ± std over seeds, no TTA:

| | APTOS test (source) | IDRiD | EyePACS |
|---|---|---|---|
| Baseline ResNet50 (5 seeds) | 0.899 ± 0.002 / 0.986 | 0.616 ± 0.024 / 0.856 | 0.393 ± 0.007 / 0.771 |
| Camera-shift aug (3 seeds) | 0.917 ± 0.015 / 0.987 | 0.601 ± 0.005 / 0.861 | 0.434 ± 0.004 / 0.780 |
| CLAHE (3 seeds) | 0.896 ± 0.011 / 0.987 | 0.629 ± 0.005 / 0.860 | 0.446 ± 0.017 / 0.780 |
| Baseline, 5-model ensemble | 0.902 / 0.988 | 0.632 / 0.862 | 0.403 / 0.786 |

1. **There is a large generalisation gap.** QWK drops by 0.28 on IDRiD and by 0.51 on EyePACS.
2. **The decision threshold does not transfer.** A threshold set for 90% sensitivity on APTOS
   validation gives 0.91 sensitivity on APTOS test, 0.82 on IDRiD and **0.23 on EyePACS**.
   The model misses most referable DR in EyePACS.
3. **Camera-shift augmentation and CLAHE help a little, on one dataset.** They raise EyePACS QWK
   by about +0.05 (paired bootstrap CI excludes 0) and improve calibration, but they do **not**
   improve IDRiD QWK or referable AUC.
4. **Crop-only preprocessing and EfficientNet-B0** are no different from the baseline.
5. **TTA (BN-adapt, Tent) is mixed.** EyePACS referable AUC improves by +0.020 (significant), and
   BN-adapt lifts EyePACS sensitivity at the frozen threshold from 0.23 to 0.62. However,
   calibration gets **worse** on IDRiD (ECE +0.07, significant) and QWK does not improve.
6. **Calibration:** temperature scaling and the ensemble lower ECE everywhere, but external
   ECE stays at about 0.13–0.21 (APTOS: 0.04–0.05).
7. **Uncertainty:**
   - Errors are flagged well on the source (AUROC about 0.84) and less well externally (0.65–0.72).
   - Last-layer MC-dropout adds nothing over softmax entropy.
   - Uncertainty partly detects the IDRiD shift (AUROC about 0.73) but **not the EyePACS shift
     (about 0.47–0.52)**: there the model is confidently wrong.
8. **Image quality does not explain the errors.** Sharpness is barely correlated with errors
   (|ρ| < 0.08).
9. **Grad-CAM (baseline seed 0, IDRiD lesion masks):**
   - The heat map puts 1.56× more mass on lesions than a uniform map would.
   - Its peak lands on a lesion 48% of the time, against 18% for a random point.
   - The optic disc is not used as a shortcut.

## Decisions taken overnight (details in DECISIONS.md)

- **FOV-aware Ben Graham.** The textbook filter created halos on truncated discs (P2).
- **fp32 and no channels_last.** On the GTX 1660 Ti, fp16 was 6× slower and channels_last was
  6× slower for training (T4).
- **TTA only on the baseline and camera-augmentation models,** to save about 3.5 h (C1).
- **SimCLR epoch-90 checkpoint accepted on resume** (C2).

## Problems

- Tent and BN-adapt inference is unusually slow on this GPU (Tent about 14 img/s). Not investigated.
- The PC shutdown interrupted the suite before the SimCLR comparison.

## To resume (about 1.5 h in total)

```bash
cd D:/rayanportfolio/oculoguard
bash scripts/resume_all.sh      # skips finished runs; uses the epoch-90 SimCLR checkpoint; ~1 h
bash scripts/postprocess.sh     # final tables (1,000 bootstraps), Grad-CAM, lesions, quality; ~20 min
```

After that: fill in the README results section, check the Gradio demo locally
(`python app/demo.py --exp baseline_r50`, no share link), then commit and push.

## Recommended next steps

- Higher resolution (384–512 px) for grade 1–2 lesions, which are likely invisible at 224 px on EyePACS.
- Recalibrating the operating point on a small labelled target sample (the protocol of this study does not allow it).
- Lesion-level supervision (IDRiD masks) or DINO/MoCo instead of small-batch SimCLR.
