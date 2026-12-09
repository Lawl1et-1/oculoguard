Best new model per target (chosen on training-domain validation only) vs baseline; seed ensemble (seeds 0-2) on the target's locked test. shift AUROC: target test vs the model's own source test sets (0.5 = shift invisible).

| target   | model           | selected_by         |   val_selection |   error_rate |   err_auroc_entropy |   err_auroc_mi |   risk@80%_entropy |   shift_auroc_mi |   shift_auroc_entropy |
|:---------|:----------------|:--------------------|----------------:|-------------:|--------------------:|---------------:|-------------------:|-----------------:|----------------------:|
| EyePACS  | lodo_E_dann     | training-domain val |           0.884 |        0.304 |               0.720 |          0.698 |              0.238 |            0.561 |                 0.506 |
| EyePACS  | baseline_r50    | reference           |         nan     |        0.301 |               0.721 |          0.703 |              0.225 |            0.514 |                 0.471 |
| IDRiD    | lodo_I_groupdro | training-domain val |           0.746 |        0.544 |               0.676 |          0.572 |              0.506 |            0.611 |                 0.738 |
| IDRiD    | baseline_r50    | reference           |         nan     |        0.592 |               0.645 |          0.620 |              0.566 |            0.762 |                 0.751 |
| APTOS    | lodo_A_dann     | training-domain val |           0.746 |        0.282 |               0.764 |          0.765 |              0.216 |            0.544 |                 0.335 |