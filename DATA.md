# Data sources, licences and preparation

None of the images are redistributed in this repository. Each user has to obtain the data
under the original terms. Read each licence before downloading.

| Role | Dataset | Images used | Labels | Origin | Licence / terms |
|---|---|---|---|---|---|
| Source (train/val/test) | **APTOS 2019 Blindness Detection** | 3,662 labelled (70/15/15 stratified split, seed 2019) + 1,928 unlabelled (SSL only) | ICDR grade 0–4 | Aravind Eye Hospital, India; Kaggle competition `aptos2019-blindness-detection` | Kaggle competition rules (accept on kaggle.com); research / non-commercial use |
| External test | **IDRiD**, part B "Disease Grading" | 516 (official train + test, all used as test) | ICDR grade 0–4, DME risk | Eye clinic in Nanded, India; Porwal et al., *Data* 3(3):25, 2018 | CC BY 4.0 (IEEE DataPort / grand-challenge) |
| External test | **Messidor-2** | gradable images only (~1,744) | adjudicated ICDR grade 0–4 (Krause et al., *Ophthalmology* 2018) | France (Brest/LaTIM and Messidor program partners); Decencière et al. 2014, Abràmoff et al. 2013 | Licence agreement with ADCIS/LaTIM required (research use, no redistribution); adjudicated grades released by Google on Kaggle |
| External test | **EyePACS** (Kaggle DR Detection 2015) | stratified random subset of 5,000 labelled training images (seed 2015) | grade 0–4 | EyePACS screening network, USA; Kaggle competition `diabetic-retinopathy-detection` | Kaggle competition rules |

Kaggle mirrors of IDRiD / Messidor-2 / resized EyePACS are third-party re-uploads. They are
convenient, but the original terms still apply: in particular, you should hold a Messidor-2
licence before you use any copy of it.

## Label harmonisation

All four datasets use the 5-level International Clinical DR scale (0 none, 1 mild NPDR,
2 moderate NPDR, 3 severe NPDR, 4 PDR), so no remapping is needed. *Referable DR* is defined
as grade ≥ 2. The grading protocols still differ: single graders vs adjudicated panels,
different reading centres. Part of any "domain gap" is therefore label shift, not image shift.
The report discusses this as a limitation.

## Metadata

None of these public releases provide patient age or sex alongside the DR labels (IDRiD
also gives a DME risk grade). There is therefore **no demographic subgroup analysis**, and
**no cardiovascular-risk prediction**: that needs linked outcome data such as UK Biobank and
is listed as future work.

## Preparation

```
python scripts/download_data.py aptos idrid messidor2 eyepacs     # needs ~/.kaggle/kaggle.json
python scripts/prepare_data.py aptos idrid messidor2 eyepacs      # -> data/processed/<name>/
```

`prepare_data.py` processes each image as follows:
1. Detect the fundus disc (gray > 10) and crop its bounding box.
2. Pad to a square and resize to 256 px.
3. Black out everything outside the circle. This removes the camera frame and corner markers
   that could identify the dataset.
4. Save two caches: `crop` (no colour processing) and `clahe` (CLAHE on the LAB L channel).

Ben Graham normalisation runs on the GPU at training and evaluation time, *after*
augmentation (see `src/oculoguard/gpu_ops.py`).
