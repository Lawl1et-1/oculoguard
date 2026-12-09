# Label-free BN adaptation on the target (target adaptation, not pure DG)

BatchNorm statistics re-estimated on the target's **unlabelled** training-partition images; evaluated on the target's **locked test**. Seed-averaged probabilities (seeds 0–2). Threshold frozen on the model's own training-domain validation set (no target labels). Paired bootstrap (1000 resamples; patient-level on EyePACS). `*` = 95% CI excludes 0.

| model | target | n | metric | no adaptation | BN-adapted | Δ [95% CI] |
|---|---|---|---|---|---|---|
| baseline_r50 | EyePACS | 5000 | qwk | 0.398 | 0.398 | +0.000 [-0.032, +0.033] |
| baseline_r50 | EyePACS | 5000 | auc_ref | 0.784 | 0.804 | +0.020 [+0.011, +0.029]* |
| baseline_r50 | EyePACS | 5000 | ece | 0.191 | 0.168 | -0.023 [-0.037, -0.010]* |
| baseline_r50 | EyePACS | 5000 | sens | 0.227 | 0.616 | +0.389 [+0.360, +0.417]* |
| baseline_r50 | EyePACS | 5000 | spec | 0.976 | 0.815 | -0.161 [-0.172, -0.150]* |
| baseline_r50 | IDRiD | 103 | qwk | 0.506 | 0.626 | +0.120 [+0.032, +0.230]* |
| baseline_r50 | IDRiD | 103 | auc_ref | 0.851 | 0.882 | +0.031 [+0.000, +0.062]* |
| baseline_r50 | IDRiD | 103 | ece | 0.354 | 0.261 | -0.093 [-0.189, -0.014]* |
| baseline_r50 | IDRiD | 103 | sens | 0.766 | 0.766 | +0.000 [+0.000, +0.000] |
| baseline_r50 | IDRiD | 103 | spec | 0.744 | 0.949 | +0.205 [+0.087, +0.333]* |
| lodo_E_dann | EyePACS | 5000 | qwk | 0.427 | 0.332 | -0.095 [-0.129, -0.061]* |
| lodo_E_dann | EyePACS | 5000 | auc_ref | 0.791 | 0.807 | +0.016 [+0.008, +0.024]* |
| lodo_E_dann | EyePACS | 5000 | ece | 0.161 | 0.202 | +0.041 [+0.026, +0.056]* |
| lodo_E_dann | EyePACS | 5000 | sens | 0.231 | 0.712 | +0.481 [+0.449, +0.513]* |
| lodo_E_dann | EyePACS | 5000 | spec | 0.980 | 0.761 | -0.220 [-0.233, -0.207]* |
| lodo_I_groupdro | IDRiD | 103 | qwk | 0.585 | 0.573 | -0.011 [-0.144, +0.132] |
| lodo_I_groupdro | IDRiD | 103 | auc_ref | 0.861 | 0.910 | +0.049 [+0.016, +0.089]* |
| lodo_I_groupdro | IDRiD | 103 | ece | 0.197 | 0.213 | +0.017 [-0.075, +0.107] |
| lodo_I_groupdro | IDRiD | 103 | sens | 0.875 | 0.781 | -0.094 [-0.167, -0.030]* |
| lodo_I_groupdro | IDRiD | 103 | spec | 0.410 | 0.974 | +0.564 [+0.419, +0.724]* |
