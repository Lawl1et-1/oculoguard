# Phase 2: method × held-out domain

Seed-averaged predictions (seeds 0–2). 95% CI from bootstrap: **patient-level on EyePACS**, image-level on APTOS/IDRiD.
*Sens/spec* use a threshold frozen on each model's **own training-domain validation** set (90% sensitivity there).
*Gap* = metric on the target minus the same metric on the model's own training domains' locked tests.
QWK seed mean ± sd is over all seeds. No target data is used anywhere in this table (pure domain generalisation).

## Target EyePACS, locked test (n = 5000)

| model | trained on | QWK [95% CI] | QWK seeds | AUC ref [95% CI] | ECE [95% CI] | sens @ frozen thr [CI] | spec | gap QWK | gap AUC | gap sens |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_r50 | APTOS | 0.398 [0.358, 0.431] | 0.393 ± 0.007 (n=5) | 0.784 [0.767, 0.800] | 0.191 [0.177, 0.205] | 0.227 [0.197, 0.256] | 0.976 | -0.500 | -0.203 | -0.679 |
| hires384_r50 | APTOS | 0.432 [0.394, 0.469] | 0.432 ± 0.016 (n=3) | 0.814 [0.799, 0.827] | 0.191 [0.180, 0.204] | 0.272 [0.244, 0.304] | 0.979 | -0.478 | -0.176 | -0.621 |

## Target IDRiD, locked test (n = 103)

| model | trained on | QWK [95% CI] | QWK seeds | AUC ref [95% CI] | ECE [95% CI] | sens @ frozen thr [CI] | spec | gap QWK | gap AUC | gap sens |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_r50 | APTOS | 0.506 [0.344, 0.655] | 0.551 ± 0.035 (n=5) | 0.851 [0.773, 0.913] | 0.354 [0.286, 0.454] | 0.766 [0.672, 0.855] | 0.744 | -0.391 | -0.136 | -0.141 |
| hires384_r50 | APTOS | 0.638 [0.516, 0.745] | 0.630 ± 0.004 (n=3) | 0.869 [0.799, 0.927] | 0.295 [0.247, 0.413] | 0.766 [0.667, 0.864] | 0.821 | -0.272 | -0.121 | -0.127 |

## Paired differences (same images, same bootstrap resamples; `*` = 95% CI excludes 0)

| target   | eval        | model        | vs           | Δqwk                     | Δauc_ref                 | Δece                    | Δsens                    |
|:---------|:------------|:-------------|:-------------|:-------------------------|:-------------------------|:------------------------|:-------------------------|
| EyePACS  | locked test | hires384_r50 | baseline_r50 | +0.034 [+0.011, +0.057]* | +0.030 [+0.021, +0.040]* | +0.000 [-0.008, +0.008] | +0.045 [+0.027, +0.063]* |
| IDRiD    | locked test | hires384_r50 | baseline_r50 | +0.132 [+0.018, +0.256]* | +0.018 [-0.018, +0.050]  | -0.059 [-0.119, +0.031] | +0.000 [-0.046, +0.045]  |
