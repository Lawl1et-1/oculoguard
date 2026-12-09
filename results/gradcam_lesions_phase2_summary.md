Grad-CAM vs IDRiD lesion masks (81 images with DR; lesions dilated 3 px at 224 px). enrichment = CAM share on lesions / lesion share of FOV (1 = uniform map). pointing = CAM peak on a lesion; pointing_chance = expected hit rate of a random point.

| exp             |   n |   lesion_mass |   lesion_area |   enrichment_median |   pointing |   pointing_chance |   od_mass |   od_enrichment_median |
|:----------------|----:|--------------:|--------------:|--------------------:|-----------:|------------------:|----------:|-----------------------:|
| baseline_r50    | 243 |         0.261 |         0.176 |               1.497 |      0.412 |             0.176 |     0.02  |                  0.561 |
| lodo_E_dann     | 243 |         0.277 |         0.176 |               1.541 |      0.403 |             0.176 |     0.025 |                  0.73  |
| lodo_I_groupdro | 243 |         0.267 |         0.176 |               1.569 |      0.329 |             0.176 |     0.016 |                  0.592 |