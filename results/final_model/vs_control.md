
## Pooled pixel metrics (validation)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ens/w2b_nobias | 0.555 (0.46–0.61) | 0.813 | 0.686 | 0.129 | 0.592 | 0.834 | 0.707 | 0.613 | 0.852 | 0.701 |
| ens/w3_nobias | 0.577 (0.48–0.65) | 0.819 | 0.697 | 0.202 | 0.589 | 0.838 | 0.709 | 0.522 | 0.859 | 0.714 |
| ens/w2b_bias | 0.582 (0.49–0.65) | 0.819 | 0.681 | 0.193 | 0.635 | 0.830 | 0.721 | 0.501 | 0.855 | 0.704 |
| ens/w3_bias | 0.588 (0.49–0.66) | 0.822 | 0.696 | 0.230 | 0.604 | 0.836 | 0.714 | 0.475 | 0.860 | 0.716 |
| t1_sf2_r0_sd42:best | 0.471 (0.39–0.57) | 0.800 | 0.660 | 0.074 | 0.350 | 0.823 | 0.616 | 0.691 | 0.838 | 0.672 |
| t1_sf2_r0_sd43:best | 0.466 (0.40–0.54) | 0.796 | 0.640 | 0.108 | 0.320 | 0.817 | 0.602 | 0.623 | 0.829 | 0.656 |
| t1_sf2_r0_sd44:best | 0.456 (0.37–0.54) | 0.783 | 0.630 | 0.125 | 0.285 | 0.807 | 0.581 | 0.614 | 0.823 | 0.644 |

## Complementary metrics (validation)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ens/w2b_nobias | 0.637 | 0.330 | 0.622 | 0.079 | 0.369 | 0.465 | 0.169 | 0.771 | 0.129 |
| ens/w3_nobias | 0.658 | 0.343 | 0.643 | 0.134 | 0.373 | 0.491 | 0.377 | 0.680 | 0.202 |
| ens/w2b_bias | 0.634 | 0.297 | 0.624 | 0.123 | 0.342 | 0.471 | 0.254 | 0.663 | 0.193 |
| ens/w3_bias | 0.651 | 0.337 | 0.630 | 0.154 | 0.313 | 0.489 | 0.344 | 0.649 | 0.230 |
| t1_sf2_r0_sd42:best | 0.570 | 0.238 | 0.555 | 0.039 | 0.205 | — | — | — | 0.074 |
| t1_sf2_r0_sd43:best | 0.574 | 0.237 | 0.540 | 0.062 | 0.172 | — | — | — | 0.108 |
| t1_sf2_r0_sd44:best | 0.513 | 0.222 | 0.511 | 0.062 | 0.104 | — | — | — | 0.125 |

## Difference from the baseline (t1_sf2_r0_sd42:best, t1_sf2_r0_sd43:best, t1_sf2_r0_sd44:best), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| ens/w2b_nobias | +0.091 (+0.004 to +0.153) | 0.019 | +0.027 (-0.036 to +0.092) | +0.273 (-0.026 to +0.488) | +0.019 (+0.008 to +0.030) | -0.029 (-0.099 to +0.016) |
| ens/w3_nobias | +0.112 (+0.012 to +0.193) | 0.013 | +0.099 (-0.006 to +0.223) | +0.271 (-0.084 to +0.545) | +0.022 (+0.012 to +0.032) | -0.120 (-0.288 to +0.002) |
| ens/w2b_bias | +0.118 (+0.006 to +0.199) | 0.017 | +0.091 (+0.008 to +0.173) | +0.317 (-0.071 to +0.608) | +0.015 (+0.003 to +0.024) | -0.141 (-0.301 to -0.023) |
| ens/w3_bias | +0.124 (+0.012 to +0.210) | 0.011 | +0.128 (-0.001 to +0.269) | +0.286 (-0.090 to +0.572) | +0.020 (+0.008 to +0.031) | -0.167 (-0.385 to -0.008) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ens/w2b_nobias | +0.084 (+0.053 to +0.117) | +0.097 (+0.040 to +0.135) | +0.087 (+0.043 to +0.131) | — | — | — | — | — |
| ens/w3_nobias | +0.106 (+0.073 to +0.142) | +0.111 (+0.047 to +0.148) | +0.108 (+0.061 to +0.155) | — | — | — | — | — |
| ens/w2b_bias | +0.081 (+0.046 to +0.120) | +0.064 (+0.010 to +0.112) | +0.088 (+0.046 to +0.133) | — | — | — | — | — |
| ens/w3_bias | +0.099 (+0.067 to +0.133) | +0.104 (+0.043 to +0.138) | +0.095 (+0.051 to +0.143) | — | — | — | — | — |

## Rank agreement with mIoU over 7 sources (Kendall tau; 1 = same order)

| Metric | tau |
|---|--:|
| pixel_acc | 0.90 |
| kappa | 0.90 |
| balanced_acc | 0.62 |
| tumour_Dice | 0.71 |
| mIoU_3class | 0.90 |
| roi_mIoU | 0.62 |
| roi_mIoU_worst10 | 0.71 |
| patient_mIoU | 0.81 |
| mBF | 0.33 |
| lesion_F1_2 | 0.33 |
| lesion_F1_3 | -1.00 |
| min_IoU | 0.62 |
