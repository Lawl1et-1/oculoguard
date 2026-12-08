# OculoGuard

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

RESULTS_PLACEHOLDER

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

## Reproduce

```bash
# 1. environment (torch first, with the CUDA wheel that matches your driver)
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -m pytest tests -q                              # 6 fast sanity tests

# 2. data (Kaggle API token in ~/.kaggle/, APTOS competition rules accepted)
python scripts/download_data.py aptos idrid eyepacs
python scripts/prepare_data.py aptos idrid eyepacs

# 3. everything (~7 h on a GTX 1660 Ti; restart-safe)
bash scripts/resume_all.sh
python scripts/analyze.py
python scripts/gradcam_analysis.py runs/baseline_r50/seed0

# 4. demo (local only)
python app/demo.py --exp baseline_r50
```

A synthetic dataset (`scripts/make_synthetic.py`, `configs/smoke.yaml`) runs the whole pipeline
in about a minute without real data.

**GPU note:** on GTX 16xx cards (no tensor cores), fp16 mixed precision was about 6× *slower* than fp32,
and the `channels_last` memory layout made training 6× slower. Both are therefore off by default.
Set `amp: true` in `configs/base.yaml` on RTX, T4 or A100 GPUs.

## Repository layout

```
src/oculoguard/   preprocess, gpu_ops (augmentation + normalisation), data, models, train,
                  predict (TTA), ssl (SimCLR), metrics, gradcam
configs/          one YAML per experiment (inherits base.yaml)
scripts/          download, prepare, run_train, run_ssl, run_all / resume_all, analyze,
                  gradcam_analysis, figure scripts
app/demo.py       Gradio demo (prediction + uncertainty + Grad-CAM)
results/          tables (markdown + csv)       figures/   plots
DATA.md  DECISIONS.md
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
