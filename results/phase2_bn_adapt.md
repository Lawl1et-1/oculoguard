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
| hires384_r50 | EyePACS | 5000 | qwk | 0.432 | 0.448 | +0.017 [-0.017, +0.051] |
| hires384_r50 | EyePACS | 5000 | auc_ref | 0.814 | 0.820 | +0.006 [-0.002, +0.014] |
| hires384_r50 | EyePACS | 5000 | ece | 0.191 | 0.141 | -0.050 [-0.062, -0.038]* |
| hires384_r50 | EyePACS | 5000 | sens | 0.272 | 0.612 | +0.340 [+0.310, +0.371]* |
| hires384_r50 | EyePACS | 5000 | spec | 0.979 | 0.844 | -0.135 [-0.146, -0.124]* |
| hires384_r50 | IDRiD | 103 | qwk | 0.638 | 0.630 | -0.007 [-0.114, +0.092] |
| hires384_r50 | IDRiD | 103 | auc_ref | 0.869 | 0.902 | +0.033 [+0.009, +0.064]* |
| hires384_r50 | IDRiD | 103 | ece | 0.295 | 0.242 | -0.053 [-0.127, +0.013] |
| hires384_r50 | IDRiD | 103 | sens | 0.766 | 0.734 | -0.031 [-0.081, +0.000] |
| hires384_r50 | IDRiD | 103 | spec | 0.821 | 0.897 | +0.077 [+0.000, +0.174] |
| lodo384_E_erm | EyePACS | 5000 | qwk | 0.401 | 0.357 | -0.045 [-0.079, -0.005]* |
| lodo384_E_erm | EyePACS | 5000 | auc_ref | 0.802 | 0.806 | +0.004 [-0.004, +0.012] |
| lodo384_E_erm | EyePACS | 5000 | ece | 0.172 | 0.170 | -0.003 [-0.019, +0.013] |
| lodo384_E_erm | EyePACS | 5000 | sens | 0.204 | 0.684 | +0.480 [+0.448, +0.512]* |
| lodo384_E_erm | EyePACS | 5000 | spec | 0.981 | 0.779 | -0.202 [-0.216, -0.189]* |
| lodo384_I_erm | IDRiD | 103 | qwk | 0.513 | 0.615 | +0.102 [-0.056, +0.264] |
| lodo384_I_erm | IDRiD | 103 | auc_ref | 0.912 | 0.942 | +0.030 [+0.001, +0.065]* |
| lodo384_I_erm | IDRiD | 103 | ece | 0.134 | 0.198 | +0.064 [-0.028, +0.143] |
| lodo384_I_erm | IDRiD | 103 | sens | 0.953 | 0.828 | -0.125 [-0.207, -0.047]* |
| lodo384_I_erm | IDRiD | 103 | spec | 0.359 | 0.949 | +0.590 [+0.417, +0.750]* |

## Both models BN-adapted: paired difference (each with its own frozen threshold)

| model | vs | target | metric | model | vs | Δ [95% CI] |
|---|---|---|---|---|---|---|
| hires384_r50 | baseline_r50 | EyePACS | qwk | 0.448 | 0.398 | +0.050 [+0.028, +0.072]* |
| hires384_r50 | baseline_r50 | EyePACS | auc_ref | 0.820 | 0.804 | +0.016 [+0.008, +0.025]* |
| hires384_r50 | baseline_r50 | EyePACS | ece | 0.141 | 0.168 | -0.027 [-0.038, -0.017]* |
| hires384_r50 | baseline_r50 | EyePACS | sens | 0.612 | 0.616 | -0.003 [-0.028, +0.021] |
| hires384_r50 | baseline_r50 | EyePACS | spec | 0.844 | 0.815 | +0.029 [+0.020, +0.039]* |
| hires384_r50 | baseline_r50 | IDRiD | qwk | 0.630 | 0.626 | +0.004 [-0.046, +0.051] |
| hires384_r50 | baseline_r50 | IDRiD | auc_ref | 0.902 | 0.882 | +0.020 [-0.015, +0.060] |
| hires384_r50 | baseline_r50 | IDRiD | ece | 0.242 | 0.261 | -0.018 [-0.069, +0.059] |
| hires384_r50 | baseline_r50 | IDRiD | sens | 0.734 | 0.766 | -0.031 [-0.083, +0.000] |
| hires384_r50 | baseline_r50 | IDRiD | spec | 0.897 | 0.949 | -0.051 [-0.139, +0.000] |
| lodo384_E_erm | hires384_r50 | EyePACS | qwk | 0.357 | 0.448 | -0.091 [-0.116, -0.067]* |
| lodo384_E_erm | hires384_r50 | EyePACS | auc_ref | 0.806 | 0.820 | -0.014 [-0.021, -0.006]* |
| lodo384_E_erm | hires384_r50 | EyePACS | ece | 0.170 | 0.141 | +0.028 [+0.015, +0.039]* |
| lodo384_E_erm | hires384_r50 | EyePACS | sens | 0.684 | 0.612 | +0.072 [+0.050, +0.095]* |
| lodo384_E_erm | hires384_r50 | EyePACS | spec | 0.779 | 0.844 | -0.065 [-0.075, -0.054]* |
| lodo384_I_erm | hires384_r50 | IDRiD | qwk | 0.615 | 0.630 | -0.016 [-0.128, +0.084] |
| lodo384_I_erm | hires384_r50 | IDRiD | auc_ref | 0.942 | 0.902 | +0.040 [+0.016, +0.071]* |
| lodo384_I_erm | hires384_r50 | IDRiD | ece | 0.198 | 0.242 | -0.044 [-0.115, +0.028] |
| lodo384_I_erm | hires384_r50 | IDRiD | sens | 0.828 | 0.734 | +0.094 [+0.032, +0.170]* |
| lodo384_I_erm | hires384_r50 | IDRiD | spec | 0.949 | 0.897 | +0.051 [+0.000, +0.133] |
