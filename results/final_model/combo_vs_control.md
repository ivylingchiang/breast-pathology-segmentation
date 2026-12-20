
## Pooled pixel metrics (validation)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| pred_combo/best_a0.1 | 0.577 (0.48–0.65) | 0.819 | 0.697 | 0.199 | 0.594 | 0.838 | 0.711 | 0.525 | 0.859 | 0.714 |
| pred_combo/half50 | 0.569 (0.47–0.63) | 0.817 | 0.693 | 0.169 | 0.599 | 0.837 | 0.712 | 0.560 | 0.856 | 0.710 |
| pred_combo/union6 | 0.575 (0.47–0.65) | 0.818 | 0.696 | 0.189 | 0.598 | 0.837 | 0.712 | 0.536 | 0.858 | 0.712 |
| t1_sf2_r0_sd42:best | 0.471 (0.39–0.57) | 0.800 | 0.660 | 0.074 | 0.350 | 0.823 | 0.616 | 0.691 | 0.838 | 0.672 |
| t1_sf2_r0_sd43:best | 0.466 (0.40–0.54) | 0.796 | 0.640 | 0.108 | 0.320 | 0.817 | 0.602 | 0.623 | 0.829 | 0.656 |
| t1_sf2_r0_sd44:best | 0.456 (0.37–0.54) | 0.783 | 0.630 | 0.125 | 0.285 | 0.807 | 0.581 | 0.614 | 0.823 | 0.644 |

## Complementary metrics (validation)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| pred_combo/best_a0.1 | 0.652 | 0.343 | 0.643 | 0.124 | 0.374 | 0.493 | 0.414 | 0.683 | 0.199 |
| pred_combo/half50 | 0.652 | 0.338 | 0.647 | 0.109 | 0.416 | 0.484 | 0.294 | 0.706 | 0.169 |
| pred_combo/union6 | 0.654 | 0.339 | 0.650 | 0.119 | 0.416 | 0.488 | 0.392 | 0.706 | 0.189 |
| t1_sf2_r0_sd42:best | 0.570 | 0.238 | 0.555 | 0.039 | 0.205 | — | — | — | 0.074 |
| t1_sf2_r0_sd43:best | 0.574 | 0.237 | 0.540 | 0.062 | 0.172 | — | — | — | 0.108 |
| t1_sf2_r0_sd44:best | 0.513 | 0.222 | 0.511 | 0.062 | 0.104 | — | — | — | 0.125 |

## Difference from the baseline (t1_sf2_r0_sd42:best, t1_sf2_r0_sd43:best, t1_sf2_r0_sd44:best), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| pred_combo/best_a0.1 | +0.113 (+0.012 to +0.194) | 0.013 | +0.097 (-0.007 to +0.222) | +0.276 (-0.078 to +0.548) | +0.022 (+0.012 to +0.032) | -0.117 (-0.283 to +0.003) |
| pred_combo/half50 | +0.105 (+0.007 to +0.178) | 0.017 | +0.066 (-0.014 to +0.160) | +0.281 (-0.060 to +0.534) | +0.021 (+0.011 to +0.031) | -0.082 (-0.208 to +0.004) |
| pred_combo/union6 | +0.111 (+0.010 to +0.189) | 0.013 | +0.086 (-0.013 to +0.204) | +0.280 (-0.067 to +0.542) | +0.021 (+0.012 to +0.031) | -0.106 (-0.264 to +0.004) |

## Rank agreement with mIoU over 6 sources (Kendall tau; 1 = same order)

| Metric | tau |
|---|--:|
| pixel_acc | 1.00 |
| kappa | 1.00 |
| balanced_acc | 0.60 |
| tumour_Dice | 1.00 |
| mIoU_3class | 0.73 |
| roi_mIoU | 0.73 |
| roi_mIoU_worst10 | 1.00 |
| patient_mIoU | 0.73 |
| mBF | 1.00 |
| lesion_F1_2 | 1.00 |
| lesion_F1_3 | -1.00 |
| min_IoU | 0.60 |
