**Quadratic weighted kappa (5 grades)**

| Method | APTOS test (source) | IDRiD | EyePACS |
|---|---|---|---|
| Baseline ResNet50 (5 seeds) | 0.899 ± 0.002 | 0.712 ± 0.030 | 0.393 ± 0.007 |
| Crop only (no Ben Graham) | 0.904 ± 0.006 | 0.698 ± 0.060 | 0.389 ± 0.028 |
| CLAHE | 0.896 ± 0.011 | 0.728 ± 0.015 | 0.446 ± 0.017 |
| EfficientNet-B0 | 0.886 ± 0.016 | 0.694 ± 0.059 | 0.390 ± 0.016 |
| Camera-shift augmentation | 0.917 ± 0.015 | 0.689 ± 0.014 | 0.434 ± 0.004 |
| SimCLR init | 0.895 ± 0.003 | 0.709 ± 0.031 | 0.398 ± 0.007 |
| SimCLR + camera aug | 0.905 ± 0.008 | 0.691 ± 0.020 | 0.400 ± 0.005 |
| Baseline + BN-adapt | 0.897 ± 0.004 | 0.727 ± 0.007 | 0.372 ± 0.007 |
| Baseline + Tent | 0.890 ± 0.005 | 0.698 ± 0.023 | 0.369 ± 0.012 |
| Camera aug + BN-adapt | 0.910 ± 0.014 | 0.699 ± 0.023 | 0.386 ± 0.014 |
| Baseline + temperature scaling | 0.899 ± 0.002 | 0.712 ± 0.030 | 0.393 ± 0.007 |
| Baseline deep ensemble (5) | 0.902 | 0.723 | 0.403 |
| Camera aug ensemble (3) | 0.919 | 0.702 | 0.445 |

**AUC, referable DR (grade ≥ 2)**

| Method | APTOS test (source) | IDRiD | EyePACS |
|---|---|---|---|
| Baseline ResNet50 (5 seeds) | 0.986 ± 0.001 | 0.927 ± 0.007 | 0.771 ± 0.003 |
| Crop only (no Ben Graham) | 0.989 ± 0.002 | 0.930 ± 0.024 | 0.752 ± 0.028 |
| CLAHE | 0.987 ± 0.001 | 0.938 ± 0.005 | 0.780 ± 0.005 |
| EfficientNet-B0 | 0.983 ± 0.004 | 0.926 ± 0.019 | 0.773 ± 0.008 |
| Camera-shift augmentation | 0.987 ± 0.001 | 0.935 ± 0.006 | 0.780 ± 0.009 |
| SimCLR init | 0.984 ± 0.001 | 0.929 ± 0.005 | 0.764 ± 0.008 |
| SimCLR + camera aug | 0.985 ± 0.001 | 0.930 ± 0.011 | 0.767 ± 0.008 |
| Baseline + BN-adapt | 0.986 ± 0.002 | 0.952 ± 0.003 | 0.793 ± 0.006 |
| Baseline + Tent | 0.984 ± 0.002 | 0.946 ± 0.006 | 0.787 ± 0.008 |
| Camera aug + BN-adapt | 0.986 ± 0.000 | 0.948 ± 0.003 | 0.787 ± 0.005 |
| Baseline + temperature scaling | 0.986 ± 0.001 | 0.927 ± 0.007 | 0.771 ± 0.003 |
| Baseline deep ensemble (5) | 0.988 | 0.935 | 0.786 |
| Camera aug ensemble (3) | 0.988 | 0.940 | 0.791 |

**Expected calibration error (top-1, 15 bins), lower is better**

| Method | APTOS test (source) | IDRiD | EyePACS |
|---|---|---|---|
| Baseline ResNet50 (5 seeds) | 0.085 ± 0.010 | 0.276 ± 0.044 | 0.230 ± 0.007 |
| Crop only (no Ben Graham) | 0.071 ± 0.016 | 0.291 ± 0.129 | 0.204 ± 0.014 |
| CLAHE | 0.075 ± 0.032 | 0.280 ± 0.009 | 0.195 ± 0.034 |
| EfficientNet-B0 | 0.115 ± 0.008 | 0.293 ± 0.025 | 0.235 ± 0.012 |
| Camera-shift augmentation | 0.043 ± 0.008 | 0.195 ± 0.013 | 0.164 ± 0.006 |
| SimCLR init | 0.065 ± 0.014 | 0.211 ± 0.014 | 0.194 ± 0.016 |
| SimCLR + camera aug | 0.057 ± 0.015 | 0.190 ± 0.029 | 0.172 ± 0.028 |
| Baseline + BN-adapt | 0.085 ± 0.010 | 0.256 ± 0.010 | 0.245 ± 0.015 |
| Baseline + Tent | 0.086 ± 0.010 | 0.264 ± 0.018 | 0.243 ± 0.016 |
| Camera aug + BN-adapt | 0.050 ± 0.004 | 0.211 ± 0.012 | 0.166 ± 0.007 |
| Baseline + temperature scaling | 0.041 ± 0.010 | 0.184 ± 0.046 | 0.183 ± 0.004 |
| Baseline deep ensemble (5) | 0.052 | 0.193 | 0.192 |
| Camera aug ensemble (3) | 0.061 | 0.166 | 0.133 |

