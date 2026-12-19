# K1-K2: ens_w6 + v3 (Validation only, no source used)

- Reproduced: ens_w6 0.6549, ens_w4 0.6254, v3 0.628398 (Kevin's 0.628398).
- K3 not run: v3's per-member probabilities were not provided (only the 1/7 average).

## K1: how to combine

| Option | mIoU | Other | Invasive | In situ | Normal | IS→Inv | per-ROI mIoU | TCGA mIoU (IS) | RUMC mIoU (IS) | JB mIoU (IS) | Δ mIoU vs ens_w6 (95% CI) | Δ In situ | Δ Normal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ens_w6 alone | 0.6549 | 0.816 | 0.694 | 0.344 | 0.765 | 0.345 | 0.665 | 0.562 (0.198) | 0.732 (0.602) | 0.794 (0.686) | – | – | – |
| v3 alone | 0.6284 | 0.814 | 0.702 | 0.368 | 0.629 | 0.267 | 0.669 | 0.580 (0.385) | 0.621 (0.394) | 0.644 (0.146) | -0.0265 (-0.113 to +0.053) | +0.024 | -0.136 |
| weight v3 0.50 | 0.6599 | 0.818 | 0.703 | 0.363 | 0.755 | 0.338 | 0.687 | 0.556 (0.226) | 0.726 (0.571) | 0.802 (0.710) | +0.0049 (-0.013 to +0.023) | +0.019 | -0.010 |
| weight v3 0.40 | 0.6618 | 0.818 | 0.702 | 0.363 | 0.764 | 0.337 | 0.681 | 0.559 (0.222) | 0.732 (0.582) | 0.805 (0.720) | +0.0069 (-0.004 to +0.021) | +0.019 | -0.000 |
| per-class weights [0.5, 0.8, 0.4, 0.0] | 0.6673 | 0.819 | 0.704 | 0.377 | 0.769 | 0.330 | 0.683 | 0.570 (0.243) | 0.732 (0.589) | 0.792 (0.676) | +0.0124 (+0.002 to +0.026) | +0.033 | +0.004 |

One weight for v3 (0 = ens_w6, 1 = v3):

| w | 0.00 | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 | 1.00 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mIoU | 0.6549 | 0.6557 | 0.6567 | 0.6576 | 0.6586 | 0.6594 | 0.6600 | 0.6612 | 0.6618 | 0.6615 | 0.6599 | 0.6591 | 0.6571 | 0.6545 | 0.6472 | 0.6423 | 0.6400 | 0.6373 | 0.6333 | 0.6313 | 0.6285 |

## Split-half check (fit on 14 patients, score on the other 15, 20 halves)

| Option | mean gain | sd | ahead |
|---|---|---|---|
| equal_minus_ens_w6 | +0.0073 | 0.0099 | 16/20 |
| one_weight_minus_ens_w6 | -0.0029 | 0.0258 | 11/20 |
| one_weight_minus_equal | -0.0102 | 0.0230 | 8/20 |
| per_class_minus_ens_w6 (1/16 px) | -0.0048 | 0.0239 | 11/20 |
| per_class_minus_equal (1/16 px) | -0.0122 | 0.0197 | 8/20 |
| pick_among_K1_minus_ens_w6 | -0.0029 | 0.0259 | 11/20 |

Weights fitted per half: [0.45, 0.0, 1.0, 0.4, 0.4, 0.4, 0.0, 1.0, 0.55, 0.15, 0.45, 0.4, 0.4, 0.5, 0.0, 0.55, 0.25, 0.4, 0.35, 0.4]

Picks per half: ['weight v3 0.45', 'ens_w6 alone', 'v3 alone', 'weight v3 0.40', 'weight v3 0.40', 'weight v3 0.40', 'ens_w6 alone', 'v3 alone', 'weight v3 0.55', 'weight v3 0.15', 'weight v3 0.45', 'weight v3 0.40', 'weight v3 0.40', 'weight v3 0.50', 'ens_w6 alone', 'weight v3 0.55', 'weight v3 0.25', 'weight v3 0.40', 'weight v3 0.35', 'weight v3 0.40']

## K2: does each part still help inside the combination

| Option | mIoU | Other | Invasive | In situ | Normal | IS→Inv | per-ROI mIoU | TCGA mIoU (IS) | RUMC mIoU (IS) | JB mIoU (IS) | Δ mIoU vs ens_w6 (95% CI) | Δ In situ | Δ Normal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| combination (share from the averaged probabilities) w=0.40 | 0.6618 | 0.818 | 0.702 | 0.363 | 0.764 | 0.337 | 0.681 | 0.559 (0.222) | 0.732 (0.582) | 0.805 (0.720) | +0.0069 (-0.004 to +0.021) | +0.019 | -0.000 |
| without the In situ fusion (ens_w4 + v3) w=0.40 | 0.6219 | 0.818 | 0.695 | 0.210 | 0.764 | 0.548 | 0.695 | 0.511 (0.034) | 0.732 (0.583) | 0.652 (0.151) | -0.0331 (-0.086 to +0.017) | -0.135 | -0.001 |
| In situ share from our In situ models w=0.40 | 0.6551 | 0.818 | 0.697 | 0.343 | 0.764 | 0.348 | 0.666 | 0.552 (0.200) | 0.733 (0.584) | 0.794 (0.687) | +0.0002 (-0.009 to +0.012) | -0.002 | -0.001 |
| In situ share from v3 w=0.40 | 0.6720 | 0.819 | 0.704 | 0.407 | 0.758 | 0.275 | 0.695 | 0.601 (0.383) | 0.717 (0.549) | 0.647 (0.133) | +0.0171 (-0.041 to +0.061) | +0.063 | -0.007 |
| In situ share from our In situ models averaged with v3 w=0.40 | 0.6627 | 0.818 | 0.703 | 0.366 | 0.764 | 0.337 | 0.696 | 0.560 (0.226) | 0.733 (0.584) | 0.801 (0.705) | +0.0078 (-0.005 to +0.024) | +0.022 | -0.001 |
| combination (share from the averaged probabilities) w=0.50 | 0.6599 | 0.818 | 0.703 | 0.363 | 0.755 | 0.338 | 0.687 | 0.556 (0.226) | 0.726 (0.571) | 0.802 (0.710) | +0.0049 (-0.013 to +0.023) | +0.019 | -0.010 |
| without the In situ fusion (ens_w4 + v3) w=0.50 | 0.6196 | 0.818 | 0.696 | 0.209 | 0.755 | 0.546 | 0.689 | 0.508 (0.038) | 0.726 (0.572) | 0.649 (0.144) | -0.0354 (-0.088 to +0.016) | -0.135 | -0.010 |
| In situ share from our In situ models w=0.50 | 0.6528 | 0.818 | 0.697 | 0.341 | 0.756 | 0.349 | 0.666 | 0.548 (0.201) | 0.729 (0.574) | 0.792 (0.683) | -0.0021 (-0.016 to +0.013) | -0.004 | -0.009 |
| In situ share from v3 w=0.50 | 0.6678 | 0.819 | 0.704 | 0.405 | 0.743 | 0.273 | 0.692 | 0.597 (0.383) | 0.709 (0.537) | 0.647 (0.135) | +0.0129 (-0.047 to +0.060) | +0.061 | -0.022 |
| In situ share from our In situ models averaged with v3 w=0.50 | 0.6600 | 0.818 | 0.703 | 0.363 | 0.755 | 0.338 | 0.693 | 0.556 (0.227) | 0.726 (0.571) | 0.801 (0.706) | +0.0051 (-0.012 to +0.023) | +0.019 | -0.010 |
| without v3 | = ens_w6 alone (K1) | | | | | | | | | | | | |
| without ens_w6 | = v3 alone (K1) | | | | | | | | | | | | |

Δ against the combination at the same weight:

| Option | Δ mIoU (95% CI) | Δ In situ | Δ Normal |
|---|---|---|---|
| without the In situ fusion (ens_w4 + v3) w=0.40 | -0.0399 (-0.093 to +0.007) | -0.153 | -0.000 |
| In situ share from our In situ models w=0.40 | -0.0066 (-0.016 to -0.001) | -0.020 | -0.001 |
| In situ share from v3 w=0.40 | +0.0102 (-0.051 to +0.055) | +0.044 | -0.006 |
| In situ share from our In situ models averaged with v3 w=0.40 | +0.0010 (-0.001 to +0.004) | +0.003 | -0.001 |
| without the In situ fusion (ens_w4 + v3) w=0.50 | -0.0403 (-0.093 to +0.005) | -0.154 | -0.000 |
| In situ share from our In situ models w=0.50 | -0.0070 (-0.019 to +0.001) | -0.022 | +0.001 |
| In situ share from v3 w=0.50 | +0.0079 (-0.052 to +0.053) | +0.042 | -0.012 |
| In situ share from our In situ models averaged with v3 w=0.50 | +0.0001 (-0.000 to +0.001) | +0.000 | -0.000 |
