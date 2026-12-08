Grad-CAM vs IDRiD lesion masks (81 images with DR; lesions dilated 3 px at 224 px). enrichment = CAM share on lesions / lesion share of FOV (1 = uniform map). pointing = CAM peak on a lesion; pointing_chance = expected hit rate of a random point.

| exp               |   n |   lesion_mass |   lesion_area |   enrichment_median |   pointing |   pointing_chance |   od_mass |   od_enrichment_median |
|:------------------|----:|--------------:|--------------:|--------------------:|-----------:|------------------:|----------:|-----------------------:|
| baseline_effb0    | 243 |         0.238 |         0.176 |               1.351 |      0.407 |             0.176 |     0.019 |                  0.494 |
| baseline_r50      | 243 |         0.261 |         0.176 |               1.497 |      0.412 |             0.176 |     0.02  |                  0.561 |
| camera_aug_r50    | 243 |         0.278 |         0.176 |               1.592 |      0.37  |             0.176 |     0.014 |                  0.392 |
| clahe_r50         | 243 |         0.253 |         0.176 |               1.412 |      0.3   |             0.176 |     0.024 |                  0.864 |
| raw_r50           | 243 |         0.255 |         0.176 |               1.415 |      0.358 |             0.176 |     0.028 |                  1.022 |
| simclr_camera_r50 | 243 |         0.267 |         0.176 |               1.504 |      0.342 |             0.176 |     0.026 |                  1.01  |
| simclr_r50        | 243 |         0.258 |         0.176 |               1.492 |      0.337 |             0.176 |     0.022 |                  0.762 |