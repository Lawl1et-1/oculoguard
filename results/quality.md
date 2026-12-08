Image-quality proxies vs errors of the `baseline_r50` seed ensemble (no TTA). Quartiles of sharpness are computed within each set (Q1 = blurriest).

| set | median sharpness | median brightness | median FOV frac | ρ(sharpness, error) | ρ(sharpness, entropy) |
|---|---|---|---|---|---|
| aptos/test | 50.8 | 76.6 | 0.693 | -0.050 | -0.228 |
| idrid/test | 66.6 | 77.4 | 0.723 | -0.015 | -0.242 |
| eyepacs/test | 65.6 | 87.0 | 0.735 | -0.079 | -0.239 |

| set | sharpness quartile | n | error rate | referable miss rate (among grade ≥ 2) | mean entropy |
|---|---|---|---|---|---|
| aptos/test | Q1 | 138 | 0.232 | 0.105 | 0.445 |
| aptos/test | Q2 | 137 | 0.146 | 0.033 | 0.333 |
| aptos/test | Q3 | 137 | 0.146 | 0.025 | 0.249 |
| aptos/test | Q4 | 137 | 0.168 | 0.085 | 0.255 |
| idrid/test | Q1 | 129 | 0.403 | 0.112 | 0.656 |
| idrid/test | Q2 | 129 | 0.450 | 0.114 | 0.701 |
| idrid/test | Q3 | 129 | 0.504 | 0.158 | 0.630 |
| idrid/test | Q4 | 129 | 0.388 | 0.311 | 0.446 |
| eyepacs/test | Q1 | 1250 | 0.352 | 0.646 | 0.375 |
| eyepacs/test | Q2 | 1250 | 0.289 | 0.756 | 0.276 |
| eyepacs/test | Q3 | 1249 | 0.281 | 0.805 | 0.245 |
| eyepacs/test | Q4 | 1250 | 0.258 | 0.851 | 0.180 |
