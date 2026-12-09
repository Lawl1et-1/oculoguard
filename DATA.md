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

## Phase 2: multi-domain splits (issue #9)

For leave-one-domain-out (LODO) training, every dataset has a labelled **training partition**
(train/val) and a **locked test split**. Locked test splits are never used for training, model
selection, early stopping, threshold choice or calibration; they are only scored at the end.

| Domain (cache name) | Train | Val | Locked test | Unit of split | Notes |
|---|---|---|---|---|---|
| APTOS (`aptos`) | 2,563 | 550 | 549 | image (no patient ids) | phase-1 split, seed 2019 |
| IDRiD (`idrid_dg`) | 330 | 83 | 103 (official test set) | image (no patient ids) | 80/20 stratified split of the official training set, seed 2026 |
| EyePACS (`eyepacs_dg`) | 4,248 (2,124 patients) | 748 (374 patients) | 5,000 (4,640 patients; the phase-1 test subset) | **patient** | training partition sampled from patients *not* in the locked test (stratified by worst-eye grade, seed 2026), split train/val by patient |

The phase-1 caches (`idrid` = all 516 IDRiD images, `eyepacs` = the 5k test subset) are unchanged, so
phase-1 results stay reproducible. When a domain is held out in LODO, the model is evaluated on
that domain's whole training partition (train + val); the locked tests are scored as well.

### Near-duplicate check (`scripts/dedup_check.py`, `results/duplicates.md`)

All three datasets are compared with each other. Raw thumbnails are useless for this, because
every fundus photo is a bright disc on black. Instead, a 256-bit hash of the high-passed central
disc pre-selects candidates, which are then confirmed by correlation of the high-passed central
region (radius < 0.6, inside even flat-cut fields of view). The threshold (≥ 0.90) was calibrated:
- random pairs of different images reach 0.69 at the 99.9th percentile;
- the same image after resizing, JPEG-60 compression and an exposure change has a median of 0.98.

Findings:
- **APTOS contains 321 near-exact duplicate pairs (≥ 0.98), and 43 of them carry different grades.**
  This is direct evidence of label noise in the source dataset. 60 of these pairs link an APTOS
  train/val/unlabelled image with an APTOS test image, so the phase-1 APTOS-test score is slightly optimistic.
- **IDRiD:** 6 near-exact pairs (3 with different grades); one crosses the official train/test split.
- **EyePACS:** 8 near-exact pairs, 3 of them across patient-disjoint partitions, i.e. the same image
  under different patient ids. The 175 lower-tier EyePACS matches were mostly false positives in a
  visual check (low-contrast photos with similar framing).
- **Across datasets:** no near-exact copies.

The 82 training-partition images that match a locked-test image at either tier are excluded from
phase-2 training (conservative: a false positive only costs training data).

### Label harmonisation and noise

All datasets use the 5-grade ICDR scale; *referable DR* is grade ≥ 2 everywhere. The grading
protocols differ:
- APTOS: clinicians at a single hospital network
- IDRiD: experts, with a separate DME grade
- EyePACS: a large screening programme, labels released without adjudication

The Kaggle EyePACS labels are widely regarded as noisy. This project does not measure their noise
directly; the only direct evidence here is the conflicting grades found by the duplicate check,
inside APTOS (43 pairs) and IDRiD (3 pairs). Part of any measured "domain gap" may therefore be
label shift or label noise rather than model failure.

## RETFound (phase 2, blocked: issue #10)

RETFound (Zhou et al., "A foundation model for generalizable disease detection from retinal images",
*Nature* 2023), colour-fundus MAE weights. Checked against the official sources on 2026-12-09:
the code repository `github.com/rmaphoh/RETFound_MAE` (LICENSE file) and the model card
`huggingface.co/YukunZhou/RETFound_mae_natureCFP`.

- **Licence:** code and weights are both **CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial
  4.0 International). Use is **non-commercial only**, attribution is required, and the authors ask for
  the Nature 2023 paper to be cited. This repository is a non-commercial research project, so a
  probe is permitted under these terms. The weights must never be redistributed through this repository.
- **Access:** the model is **gated**. You need a Hugging Face account, have to accept the model's
  conditions and fill in its access form, and wait for approval. Only then can you download it with a
  personal access token. Anonymous download is refused. Unofficial mirrors are deliberately not used.
- **File:** `RETFound_mae_natureCFP.pth`, about 3.95 GB (a pickled PyTorch checkpoint; only the
  encoder weights are loaded, and decoder and mask-token keys are dropped).
- **Status (2026-12-09):** access was granted to the project owner. The frozen-feature linear probe was run
  with the owner's token read from the user environment: never printed, logged or written to a file. The
  checkpoint loaded with no missing or unexpected encoder keys. The 3.95 GB file is in the git-ignored
  `.cache/huggingface/` on D: and is **not** redistributed. Results: README "Phase 2", section C.

**To reproduce the probe** (requires your own approved access) (frozen features + logistic regression, same
APTOS-only training, same locked tests and bootstrap as the other probes; fp32 inference with batch 32 peaked at
1.45 GB of GPU memory and about 13 min for 15k images with the same ViT-L architecture):

```bash
# set the token for this shell only; never write it into a file in the repository
export HF_TOKEN=...            # PowerShell: $env:HF_TOKEN = "..."
export HF_HOME=D:/path/outside/the/repo/.cache/huggingface   # the 3.95 GB file stays out of Git
python scripts/foundation_probe.py --backbones retfound_cfp --batch 32
python scripts/analyze_phase2.py --n-boot 1000                 # adds probe_retfound_cfp to the tables
```
