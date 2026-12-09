# Design decisions

This file records every non-obvious choice made in the project: what was decided, why,
and the main alternative. The rule behind all of them: **the external datasets (IDRiD,
EyePACS) are never used for training, model selection, early stopping, hyper-parameter
choice or calibration.** They are evaluated only once the models are final.

## Data

| # | Decision | Why | Alternative |
|---|---|---|---|
| D1 | Source = APTOS 2019 (3,662 labelled), split 70/15/15 stratified by grade, seed 2019 | Small enough to train many runs on a 6 GB laptop GPU. EyePACS (88 GB) is too large to train on here | EyePACS as source (much more data, but not feasible here) |
| D2 | Messidor-2 **not used** | No licence from ADCIS/LaTIM (the Kaggle copies do not remove that requirement) | Use a Kaggle mirror without a licence (rejected) |
| D3 | External sets = IDRiD (all 516 graded images, official train+test) + a stratified random 5,000-image EyePACS 2015 subset (seed 2015) | IDRiD: CC BY 4.0, different camera (Kowa) and population. EyePACS: US screening, many cameras. The 5k subset keeps disk and inference time reasonable while keeping the original class proportions | All 35k EyePACS images (7× slower inference, same conclusions expected) |
| D4 | The 1,928 unlabelled APTOS competition test images are used **only** for SimCLR | They are source-domain, unlabelled data | Using target (external) images in SSL would turn the setting into unsupervised domain adaptation |
| D5 | EyePACS is used at image level; 360 patients contribute both eyes | It is not used for training, so there is no leakage. Bootstrap CIs assume independence and are therefore slightly too narrow on EyePACS | Patient-level bootstrap (not done; noted as a limitation) |
| D6 | Referable DR = grade ≥ 2 | The standard screening threshold (moderate NPDR or worse) | Any DR (≥1) is also reported (`auc_any_dr` in metrics_long.csv) |

## Preprocessing

| # | Decision | Why | Alternative |
|---|---|---|---|
| P1 | Circular crop to the disc bounding box, pad to square, 256 px, black outside the disc | Removes camera frames and corner text, which are dataset-identifying shortcuts | Raw resize (keeps borders) |
| P2 | **FOV-aware Ben Graham**: normalised convolution G*(x·m)/G*m with the real per-image field-of-view mask (eroded 2%), grey outside | The textbook version created strong bright/dark halos on truncated discs (flat top/bottom edges are common in IDRiD and APTOS). That is itself a dataset-specific artifact a model could exploit | Textbook Ben Graham + circular mask (rejected after visual inspection: `figures/preprocessing_examples.png`) |
| P3 | Ben Graham is applied on the GPU **after** augmentation | Simulated camera shifts should happen before normalisation, as in reality | Ben Graham baked into the cache (then the colour augmentation would act on an already-normalised image) |
| P4 | Input 224 px from the 256 px cache | Fits the 6 GB GPU with batch 32 in fp32 | 384–512 px (better for microaneurysms, but not feasible here; noted as a limitation) |

## Training

| # | Decision | Why | Alternative |
|---|---|---|---|
| T1 | 5-class softmax + cross-entropy; QWK from the argmax | Simple, gives calibrated-able probabilities for uncertainty | Regression + thresholds (often higher QWK on APTOS, but no proper class probabilities) |
| T2 | Model selection = best **APTOS validation** QWK over 15 epochs | No external data in selection | Last epoch |
| T3 | AdamW, lr 3e-4 (ResNet50) / 1e-3 (EfficientNet-B0), cosine schedule, 1 warm-up epoch, dropout 0.3 before the classifier | Standard fine-tuning settings; not tuned on any test set | |
| T4 | **fp32, no channels_last** on this GPU | On the GTX 1660 Ti, fp16 matmuls ran at 0.6 TFLOPS vs 3.4 in fp32 (no tensor cores), and channels_last made training 6× slower (13 vs 78 img/s) | AMP (enable `amp: true` on RTX/T4/A100) |
| T5 | Deterministic cuDNN | Reproducibility (verified: identical loss/QWK when a run is repeated). Costs ~20% speed | `benchmark=True` |
| T6 | Seeds: 5 for the baseline (also used as the deep ensemble), 3 for every other configuration | The ensemble needs ≥5 members; 3 seeds give a mean ± std for each method | |

## Methods

| # | Decision | Why | Alternative |
|---|---|---|---|
| M1 | "Camera" augmentation = colour cast, brightness/contrast/saturation, gamma, uneven illumination, defocus blur, low resolution, sensor noise, truncated field of view, each applied with some probability | Covers the main acquisition differences between fundus cameras | RandAugment / AugMix |
| M2 | SimCLR: ResNet50 starting from ImageNet weights, source images only, 160 px, batch 48 (2 views), 100 epochs, τ = 0.2 | Pretraining from scratch is infeasible on this GPU. Batch 64 spilled past 6 GB (4× slower). Small-batch SimCLR is known to be weaker, so a null result here is not conclusive about SSL in general | DINO / MoCo (better with small batches; future work) |
| M3 | BN-adapt uses **all** images of the target set to re-estimate the BatchNorm statistics (transductive, no labels); Tent: online, one pass, batch 32, Adam lr 1e-4 on BN affine parameters only | Standard settings from the papers; the Tent learning rate was not tuned on target labels | Tuning the Tent lr on target labels (would break the protocol) |
| M4 | MC-dropout = last-layer dropout (p = 0.3, 20 samples) with BatchNorm frozen | The network has dropout only before the classifier (timm `drop_rate`); this is the cheap, common variant | Dropout in every block (needs retraining with a different architecture) |
| M5 | Temperature scaling fitted on APTOS validation only | Same protocol rule | Fitting on target data (not allowed) |
| M6 | Grad-CAM on the last convolutional block, predicted class, up to 400 images per set; shortcut check = share of CAM mass on the outer rim / outside the disc | A simple, quantitative artefact check | Lesion-overlap scores with the IDRiD segmentation masks (only 81 images; future work) |

## Changes made while running

Changes made while the experiments run (for example, cost reductions) are added below, with a timestamp.

**C1 (2026-12-08 02:58), TTA only on two configurations.** BN-adapt and Tent turned out to be slow at inference on this GPU (about 4 and 8 min per model, mostly on EyePACS). Running them on all 26 models would have added about 5 h. TTA is now evaluated on `baseline_r50` (5 seeds) and `camera_aug_r50` (3 seeds, to test whether augmentation and adaptation combine). All other ablations get plain predictions only, and TTA is no longer applied to APTOS validation, which is only used without TTA. *Alternative:* TTA on every model. The extra rows would not change the question being asked, which is whether TTA helps the baseline.

**C2 (2026-12-08 07:45), SimCLR stopped at epoch 92 of 100 because the PC had to be shut down.** The saved backbone is the epoch-90 checkpoint (checkpoints are written every 10 epochs). On resume, `resume_all.sh` uses this checkpoint instead of re-running the full 1.5 h pretraining. At epoch 90 the cosine learning rate was already about 2% of its peak (the loss went 0.71 → 0.70 over epochs 83–92), so the last 10 epochs would barely change the weights. *Alternative:* retrain SimCLR for the full 100 epochs (`rm` nothing, set the threshold back to 100).

**C3, interim results.** `results/interim_2026-12-08/` holds tables computed before the SimCLR runs existed (200 bootstrap resamples instead of 1,000). The final tables in `results/` replace them once `scripts/postprocess.sh` has run.

**C4 (2026-12-08 09:15), GPU memory cap.** After the reboot, the training process spilled about 2 GB of GPU memory into shared system RAM: on Windows, the NVIDIA driver falls back to system memory instead of raising out-of-memory. That made epochs about 3× slower (100 s instead of 36 s). `utils.device()` now caps the PyTorch allocator at 85% of VRAM (`OCULOGUARD_GPU_MEM_FRACTION`), so cached blocks are freed instead. This does not change the computation: deterministic cuDNN, same batch size and same data order. The partly trained `simclr_r50` seed 1 that was running during the spill was set aside (moved to `runs_smoke/`, not deleted) and retrained from scratch. `simclr_r50` seed 0 (trained before the cap) was kept: the cap only affects speed.

**C5 (2026-12-08 09:00), C: drive full.** The system drive reached 0 MB free, which broke Gradio file uploads and temp files. With the user's approval, only the system pip download cache (2.7 GB, from an earlier project) was purged. Nothing else on C: was touched.

**C6 (2026-12-08 10:40), IDRiD id-collision bug, fixed (issue #6).** IDRiD numbers its official training and testing images independently, so both folders contain `IDRiD_001`–`IDRiD_103`. The adapter resolved paths by file name (first hit wins), so the 103 testing-set labels were paired with the training-set images of the same number. That made 20% of the IDRiD evaluation wrong: duplicate images carrying other labels. The bug was found during the demo check. Fix: paths are resolved inside each split's own folder, testing ids get a `_test` suffix, and a regression test checks that cached paths and ids are unique. No model was retrained, because IDRiD was never used for training or selection. Only the IDRiD predictions of all 26 models were recomputed, followed by the analysis. The buggy cache (`data/processed/idrid_buggy_issue6`) and the old predictions (`runs_smoke/idrid_preds_buggy_issue6/preds.tar`) are kept, not deleted. **All IDRiD numbers produced before this fix, including `results/interim_2026-12-08/` and the first MORNING_SUMMARY, are superseded.**

## Phase 2

| # | Decision | Why | Alternative |
|---|---|---|---|
| P2-1 | Each domain gets a training partition plus a locked test (DATA.md, phase 2). IDRiD locked test = official test set (103). EyePACS locked test = the phase-1 5k subset; its new training partition is **patient-disjoint** from it | Matches the clarified protocol. Keeps phase-1 results comparable | Using the EyePACS official Kaggle test set (53k images, not downloaded: disk and time) |
| P2-2 | Near-duplicate detection on high-passed central-disc structure, threshold 0.90 calibrated on random vs degraded pairs; the region was restricted to r < 0.6 after a visual check showed flat-cut fields of view causing false matches at r < 0.8 | Raw thumbnails match every fundus photo; the first version flagged thousands of false pairs | Perceptual hashes on raw images (unusable here) |
| P2-3 | Exclude from phase-2 training every training-partition image that matches a locked-test image at either tier (82 images) | Conservative: a false positive costs a little training data, a missed duplicate leaks | Exclude only near-exact copies (64 pairs) |
| P2-4 | Phase-1 results are **not** recomputed after removing APTOS train↔test duplicates | Phase 1 is frozen as reported; the 60 near-exact APTOS cross pairs are reported as a limitation (the source-test score is slightly optimistic) | Re-split APTOS (would break comparability with all phase-1 runs) |
| P2-5 | RETFound skipped: gated weights need an HF account, access form and token (issue #10). The code path will be prepared and smoke-tested with random weights | No credentials available; unofficial mirrors not used | Using a mirror (rejected: provenance and licence) |
| P2-6 | The resolution study re-runs `baseline_r50` (not another phase-1 variant) at 384 and 512 px | APTOS-validation QWK of all ResNet50 variants lies within 0.005 (0.901–0.907, seed noise), so picking a "best" one on validation would be arbitrary; the baseline keeps every other factor identical | Re-running CLAHE or camera-aug at high resolution (left for later) |
| P2-7 | 384 px: micro-batch 16; 512 px: micro-batch 8 with 4-step gradient accumulation (effective batch 32). BatchNorm sees micro-batch statistics | Measured peak memory under the 85% cap: 4.2 GB (384, micro 16), 3.8 GB (512, micro 8); fp32 only | Smaller effective batch (would change the optimisation, not just the resolution) |
| P2-8 | The first 512 px seed-0 run was discarded at epoch 13 and retrained from scratch (kept in `runs_smoke/hires512_r50_seed0_interrupted`) | The demo ran in parallel and evicted the memory-mapped 585 px cache from RAM (D: is a spinning disk): epochs went from 178 s to 763 s, which would corrupt the time-cost measurement; then the PC was shut down | Resuming from a checkpoint (not supported; would also mix timings) |
| P2-9 | 512 px time cost is reported from seeds 0 and 1 only | The Shift Lab demo was opened at 19:57 during seed 2 and its RAM use evicted the memory-mapped 585 px cache (epochs 178 s → 301 s). Metrics are unaffected (deterministic training); only wall-clock time is | Killing the demo (it was in use) |
| P2-10 | LODO evaluates on the held-out domain's labelled **training partition** (APTOS 3,113, EyePACS 4,996, IDRiD 413) and also on its locked test | The training partition is never seen by the held-out run, so it is a larger, still-untouched target sample. The locked tests are reported too, so every model can be compared on the same images | Locked tests only (IDRiD n = 103 gives very wide CIs) |
| P2-11 | Model selection and the frozen threshold use only the training domains' validation sets (mean QWK; 90 % sensitivity) | Pure DG: no target labels are touched for any choice | Oracle selection on the target (would overstate DG) |
| P2-12 | Fixed DG hyper-parameters, not tuned: GroupDRO eta 0.01, MixStyle p 0.5 / alpha 0.1 on stages 1–3, DANN lambda_max 0.1 with a GRL ramp; 1,200 steps of domain-balanced batches (32) | Common published defaults. A per-method search would cost about 3× the GPU time and could only use source validation, which the results below show does not track target performance | Small grid on source validation |
| P2-13 | 3 seeds per method × held-out domain (36 runs); the APTOS-only baseline keeps its 5 seeds | Budget: about 9 h of GPU time for the suite | 5 seeds (about 15 h) |
| P2-14 | Target recalibration is reported **separately from DG**, as target adaptation. BN statistics are re-estimated on the target's *unlabelled* training-partition images (EyePACS 4,996; IDRiD 413) and evaluated on the locked test | It uses target images, so it is not domain generalisation. It still needs no labels, which is a realistic setting for a new clinic | Test-time BN on the test batch itself (phase-1 `bn_adapt`; it mixes the evaluation images into the adaptation) |
| P2-15 | Re-estimating BN changes the scores, but **no label-free threshold recalibration is claimed**. The source-frozen threshold is reapplied after adaptation | Choosing a threshold for a target sensitivity needs target labels | Quantile matching of score distributions (assumes the same prevalence) |
| P2-16 | Few-shot threshold: N = 10/25/50 labelled images drawn from the target's training partition, 20 draws per N (seed 1000·N + r); threshold = 90% sensitivity on the draw; evaluated on the locked test. Draws with no referable case keep the source threshold and are counted | The spread over draws is the honest quantity: one lucky draw would overstate the method. Official test labels are never used for calibration | A single draw; a stratified draw (would need labels to stratify) |
| P2-17 | The combination experiment (#20) pools domains with **ERM only** at 384 px (cache 440, micro-batch 16, memory-mapped), with EyePACS and IDRiD held out; 3 seeds | ERM was as good as any DG method at 224 px (P2-12 results), and the DG losses would need per-domain micro-batching that changes their statistics. APTOS held out was skipped: it is not the target of interest, and that saves about 1.5 h | All four methods at 384 px (about 6 h more) |
| P2-18 | Foundation-backbone comparison = **linear probe only** (frozen features, mean-pooled tokens after the checkpoint's final LayerNorm, 224 px; logistic regression with C ∈ {0.001, 0.01, 0.1, 1} chosen on APTOS val), one seed. Partial fine-tuning was not run | Without RETFound (gated, #10) the question "does a fundus foundation model generalise better?" cannot be answered. The ImageNet MAE ViT-L probe is the control RETFound would be compared against, and the code path is ready for when a token is available. Fine-tuning a ViT-L under fp32 on 6 GB would need about 4 h per run for a control | Partial fine-tune of the ImageNet ViT-L (budget) |
| P2-19 | The first ViT probe run was discarded: ViTs were built with `fc_norm`, so MAE failed to load and the supervised ViT-L lost its trained final norm. Fixed (`fc_norm=False`) and both re-extracted. Old features kept in `data/features/vit_l_in21k_fcnorm_v1`, old run in `runs_smoke/` | Every probe uses the checkpoint as published | — |
| P2-20 | #26 tests whether 384 px and BN adaptation stack, in two paired comparisons on the locked tests: (a) each 384 px model with vs without BN adaptation, (b) two BN-adapted models against each other, each with its own source-frozen threshold. Same 3 seeds, same bootstrap (1,000 resamples, patient-level on EyePACS) | (b) is the real question: does the training-side gain survive adaptation? (a) alone would mostly re-measure the threshold shift | Unpaired comparison of separate tables |
| P2-21 | The few-shot rows for `hires384_r50` without adaptation are missing: that model was never predicted on the targets' training partitions, which the few-shot draws use. Not filled in (about 45 min of GPU time); the BN-adapted few-shot rows and every locked-test comparison are complete | The few-shot result is already established on 5 models; this row cannot change the #26 conclusion | Re-predict hires384 on eyepacs_dg/idrid_dg trainval |
