# K1-K2 with the In situ filter: ens_w6 (filtered) + v3 (Validation only, no source used)

- Reproduced: filtered ens_w6 0.665153 (outputs/final 0.665153, 65 of 86 components dropped); v3 0.628398.
- K3 not run: v3's per-member probabilities were requested on #2 (comment 2026-12-19).

## K1: how to combine

| Option | mIoU | Other | Invasive | In situ | Normal | IS→Inv | per-ROI mIoU | TCGA mIoU (IS) | RUMC mIoU (IS) | JB mIoU (IS) | Δ mIoU vs ens_w6 (95% CI) | Δ In situ | Δ Normal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ens_w6 alone (filtered) | 0.6652 | 0.816 | 0.703 | 0.376 | 0.765 | 0.362 | 0.710 | 0.568 (0.215) | 0.732 (0.603) | 0.804 (0.721) | – | – | – |
| v3 alone | 0.6284 | 0.814 | 0.702 | 0.368 | 0.629 | 0.267 | 0.669 | 0.580 (0.385) | 0.621 (0.394) | 0.644 (0.146) | -0.0368 (-0.137 to +0.049) | -0.008 | -0.136 |
| weight v3 0.50 (filtered) | 0.6266 | 0.818 | 0.699 | 0.239 | 0.750 | 0.508 | 0.701 | 0.521 (0.106) | 0.725 (0.570) | 0.611 (0.000) | -0.0386 (-0.104 to +0.009) | -0.137 | -0.015 |
| weight v3 0.20 (filtered) | 0.6673 | 0.817 | 0.705 | 0.378 | 0.768 | 0.358 | 0.714 | 0.565 (0.223) | 0.735 (0.597) | 0.803 (0.712) | +0.0021 (-0.003 to +0.009) | +0.003 | +0.002 |
| per-class weights [0.5, 0.8, 0.4, 0.0] (filtered) | 0.6320 | 0.819 | 0.699 | 0.242 | 0.769 | 0.513 | 0.707 | 0.535 (0.106) | 0.730 (0.583) | 0.611 (0.000) | -0.0331 (-0.098 to +0.012) | -0.134 | +0.004 |

One weight for v3 (0 = filtered ens_w6, 1 = v3 rounded, filtered):

| w | 0.00 | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 | 1.00 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mIoU | 0.6652 | 0.6655 | 0.6660 | 0.6665 | 0.6673 | 0.6669 | 0.6290 | 0.6296 | 0.6294 | 0.6288 | 0.6266 | 0.6219 | 0.6196 | 0.6127 | 0.6017 | 0.5993 | 0.5956 | 0.5921 | 0.5878 | 0.5799 | 0.5782 |

## Split-half check (fit on 14 patients, score on the other 15, 20 halves)

| Option | mean gain | sd | ahead |
|---|---|---|---|
| equal_minus_ens_w6 | -0.0264 | 0.0203 | 2/20 |
| one_weight_minus_ens_w6 | -0.0046 | 0.0222 | 10/20 |
| one_weight_minus_equal | +0.0217 | 0.0247 | 17/20 |
| per_class_minus_ens_w6 | -0.0384 | 0.0384 | 2/20 |
| per_class_minus_equal | -0.0120 | 0.0270 | 8/20 |
| pick_among_K1_minus_ens_w6 | -0.0193 | 0.0417 | 9/20 |

Weights fitted per half: [0.2, 0.0, 0.25, 0.2, 0.25, 0.25, 0.0, 0.25, 0.2, 0.0, 0.05, 0.8, 0.25, 0.2, 0.0, 0.2, 0.25, 0.05, 0.25, 0.2]

Picks per half: ['weight v3 0.20 (filtered)', 'ens_w6 alone (filtered)', 'v3 alone', 'weight v3 0.20 (filtered)', 'weight v3 0.25 (filtered)', 'weight v3 0.25 (filtered)', 'ens_w6 alone (filtered)', 'v3 alone', 'v3 alone', 'ens_w6 alone (filtered)', 'weight v3 0.05 (filtered)', 'weight v3 0.80 (filtered)', 'weight v3 0.25 (filtered)', 'weight v3 0.20 (filtered)', 'ens_w6 alone (filtered)', 'weight v3 0.20 (filtered)', 'weight v3 0.25 (filtered)', 'weight v3 0.05 (filtered)', 'weight v3 0.25 (filtered)', 'weight v3 0.20 (filtered)']

## K2: does each part still help inside the combination

| Option | mIoU | Other | Invasive | In situ | Normal | IS→Inv | per-ROI mIoU | TCGA mIoU (IS) | RUMC mIoU (IS) | JB mIoU (IS) | Δ mIoU vs ens_w6 (95% CI) | Δ In situ | Δ Normal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| combination, filtered (share from the averaged probabilities) w=0.20 | 0.6673 | 0.817 | 0.705 | 0.378 | 0.768 | 0.358 | 0.714 | 0.565 (0.223) | 0.735 (0.597) | 0.803 (0.712) | +0.0021 (-0.003 to +0.009) | +0.003 | +0.002 |
| combination without the filter w=0.20 | 0.6586 | 0.818 | 0.697 | 0.352 | 0.768 | 0.341 | 0.674 | 0.559 (0.207) | 0.735 (0.596) | 0.799 (0.700) | -0.0066 (-0.041 to +0.013) | -0.024 | +0.002 |
| combination, filter on our In situ models' share w=0.20 | 0.6667 | 0.818 | 0.705 | 0.377 | 0.768 | 0.357 | 0.707 | 0.565 (0.220) | 0.735 (0.597) | 0.805 (0.721) | +0.0015 (-0.005 to +0.008) | +0.001 | +0.002 |
| without the In situ fusion (ens_w4 + v3, no filter) w=0.20 | 0.6205 | 0.818 | 0.694 | 0.204 | 0.767 | 0.558 | 0.693 | 0.511 (0.014) | 0.735 (0.598) | 0.661 (0.184) | -0.0446 (-0.101 to -0.000) | -0.172 | +0.002 |
| In situ share from our In situ models (filtered) w=0.20 | 0.6665 | 0.817 | 0.705 | 0.376 | 0.768 | 0.364 | 0.713 | 0.563 (0.216) | 0.736 (0.598) | 0.806 (0.723) | +0.0013 (-0.003 to +0.007) | -0.000 | +0.003 |
| In situ share from v3 (filtered) w=0.20 | 0.6168 | 0.818 | 0.695 | 0.200 | 0.754 | 0.546 | 0.702 | 0.536 (0.109) | 0.678 (0.449) | 0.611 (0.000) | -0.0483 (-0.124 to +0.006) | -0.176 | -0.011 |
| In situ share from our In situ models averaged with v3 (filtered) w=0.20 | 0.6315 | 0.818 | 0.697 | 0.244 | 0.767 | 0.503 | 0.705 | 0.535 (0.104) | 0.736 (0.599) | 0.612 (0.000) | -0.0337 (-0.099 to +0.011) | -0.132 | +0.002 |
| combination, filtered (share from the averaged probabilities) w=0.50 | 0.6266 | 0.818 | 0.699 | 0.239 | 0.750 | 0.508 | 0.701 | 0.521 (0.106) | 0.725 (0.570) | 0.611 (0.000) | -0.0386 (-0.104 to +0.009) | -0.137 | -0.015 |
| combination without the filter w=0.50 | 0.6599 | 0.818 | 0.703 | 0.363 | 0.755 | 0.338 | 0.687 | 0.556 (0.226) | 0.726 (0.571) | 0.802 (0.710) | -0.0053 (-0.040 to +0.018) | -0.013 | -0.010 |
| combination, filter on our In situ models' share w=0.50 | 0.6632 | 0.818 | 0.707 | 0.373 | 0.754 | 0.351 | 0.703 | 0.558 (0.229) | 0.725 (0.570) | 0.802 (0.710) | -0.0020 (-0.023 to +0.015) | -0.002 | -0.011 |
| without the In situ fusion (ens_w4 + v3, no filter) w=0.50 | 0.6196 | 0.818 | 0.696 | 0.209 | 0.755 | 0.546 | 0.689 | 0.508 (0.038) | 0.726 (0.572) | 0.649 (0.144) | -0.0456 (-0.104 to -0.001) | -0.167 | -0.010 |
| In situ share from our In situ models (filtered) w=0.50 | 0.6626 | 0.818 | 0.706 | 0.371 | 0.756 | 0.367 | 0.702 | 0.555 (0.218) | 0.729 (0.574) | 0.801 (0.716) | -0.0026 (-0.017 to +0.012) | -0.005 | -0.009 |
| In situ share from v3 (filtered) w=0.50 | 0.5998 | 0.819 | 0.698 | 0.199 | 0.683 | 0.523 | 0.705 | 0.528 (0.112) | 0.652 (0.434) | 0.611 (0.000) | -0.0654 (-0.155 to +0.009) | -0.176 | -0.082 |
| In situ share from our In situ models averaged with v3 (filtered) w=0.50 | 0.6267 | 0.818 | 0.699 | 0.239 | 0.751 | 0.509 | 0.701 | 0.521 (0.107) | 0.725 (0.570) | 0.611 (0.000) | -0.0385 (-0.104 to +0.009) | -0.137 | -0.015 |
| without v3 | = ens_w6 alone (filtered, K1) | | | | | | | | | | | | |
| without ens_w6 | = v3 alone (K1) | | | | | | | | | | | | |

Δ against the filtered combination at the same weight:

| Option | Δ mIoU (95% CI) | Δ In situ | Δ Normal | Δ per-ROI mIoU |
|---|---|---|---|---|
| combination without the filter w=0.20 | -0.0087 (-0.043 to +0.008) | -0.026 | -0.000 | -0.039 |
| combination, filter on our In situ models' share w=0.20 | -0.0006 (-0.004 to +0.001) | -0.002 | +0.000 | -0.007 |
| without the In situ fusion (ens_w4 + v3, no filter) w=0.20 | -0.0467 (-0.102 to -0.001) | -0.175 | -0.000 | -0.021 |
| In situ share from our In situ models (filtered) w=0.20 | -0.0008 (-0.004 to +0.001) | -0.003 | +0.000 | -0.000 |
| In situ share from v3 (filtered) w=0.20 | -0.0504 (-0.123 to +0.003) | -0.178 | -0.013 | -0.012 |
| In situ share from our In situ models averaged with v3 (filtered) w=0.20 | -0.0358 (-0.098 to +0.006) | -0.135 | -0.000 | -0.009 |
| combination without the filter w=0.50 | +0.0333 (-0.011 to +0.089) | +0.124 | +0.005 | -0.014 |
| combination, filter on our In situ models' share w=0.50 | +0.0366 (-0.004 to +0.098) | +0.134 | +0.004 | +0.002 |
| without the In situ fusion (ens_w4 + v3, no filter) w=0.50 | -0.0070 (-0.036 to +0.012) | -0.030 | +0.004 | -0.012 |
| In situ share from our In situ models (filtered) w=0.50 | +0.0360 (-0.006 to +0.098) | +0.132 | +0.006 | +0.001 |
| In situ share from v3 (filtered) w=0.50 | -0.0268 (-0.082 to +0.005) | -0.040 | -0.067 | +0.004 |
| In situ share from our In situ models averaged with v3 (filtered) w=0.50 | +0.0001 (-0.000 to +0.000) | -0.000 | +0.000 | +0.000 |
