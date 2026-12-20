scored ~/final_w7/out
scored outputs/final
scored outputs/final_ens_w4
scored outputs/t1_sf2_r0_sd42/pred_test_plain
scored outputs/t1_sf2_r0_sd43/pred_test_plain
scored outputs/t1_sf2_r0_sd44/pred_test_plain

wrote ~/final_w7/eval_test_vs_control.json

## Pooled pixel metrics (test)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ~/final_w7/out | 0.601 (0.48–0.71) | 0.832 | 0.710 | 0.381 | 0.481 | 0.846 | 0.682 | 0.297 | 0.870 | 0.736 |
| outputs/final | 0.595 (0.47–0.70) | 0.830 | 0.706 | 0.384 | 0.460 | 0.844 | 0.674 | 0.308 | 0.868 | 0.732 |
| outputs/final_ens_w4 | 0.565 (0.45–0.67) | 0.831 | 0.697 | 0.271 | 0.462 | 0.845 | 0.675 | 0.476 | 0.865 | 0.723 |
| outputs/t1_sf2_r0_sd42/pred_test_plain | 0.483 (0.44–0.53) | 0.861 | 0.722 | 0.131 | 0.220 | 0.870 | 0.617 | 0.583 | 0.874 | 0.745 |
| outputs/t1_sf2_r0_sd43/pred_test_plain | 0.485 (0.42–0.56) | 0.850 | 0.691 | 0.121 | 0.275 | 0.867 | 0.630 | 0.560 | 0.857 | 0.715 |
| outputs/t1_sf2_r0_sd44/pred_test_plain | 0.489 (0.42–0.56) | 0.855 | 0.711 | 0.187 | 0.204 | 0.864 | 0.607 | 0.604 | 0.869 | 0.738 |

## Complementary metrics (test)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ~/final_w7/out | 0.710 | 0.290 | 0.672 | 0.218 | 0.372 | 0.514 | 0.551 | 0.688 | 0.381 |
| outputs/final | 0.709 | 0.311 | 0.670 | 0.219 | 0.402 | 0.509 | 0.545 | 0.641 | 0.384 |
| outputs/final_ens_w4 | 0.698 | 0.281 | 0.655 | 0.126 | 0.402 | 0.516 | 0.490 | 0.690 | 0.271 |
| outputs/t1_sf2_r0_sd42/pred_test_plain | 0.655 | 0.315 | 0.627 | 0.087 | 0.184 | 0.381 | 0.106 | 0.434 | 0.131 |
| outputs/t1_sf2_r0_sd43/pred_test_plain | 0.626 | 0.292 | 0.595 | 0.084 | 0.166 | 0.360 | 0.142 | 0.421 | 0.121 |
| outputs/t1_sf2_r0_sd44/pred_test_plain | 0.616 | 0.270 | 0.575 | 0.095 | 0.145 | 0.357 | 0.265 | 0.203 | 0.187 |

## Difference from the baseline (outputs/t1_sf2_r0_sd42/pred_test_plain, outputs/t1_sf2_r0_sd43/pred_test_plain, outputs/t1_sf2_r0_sd44/pred_test_plain), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| ~/final_w7/out | +0.115 (+0.013 to +0.206) | 0.016 | +0.235 (+0.065 to +0.394) | +0.248 (-0.032 to +0.518) | -0.021 (-0.110 to +0.031) | -0.286 (-0.374 to -0.024) |
| outputs/final | +0.109 (+0.015 to +0.188) | 0.015 | +0.237 (+0.068 to +0.393) | +0.226 (-0.018 to +0.437) | -0.023 (-0.104 to +0.025) | -0.274 (-0.345 to -0.026) |
| outputs/final_ens_w4 | +0.079 (-0.012 to +0.166) | 0.048 | +0.124 (-0.010 to +0.334) | +0.228 (-0.018 to +0.441) | -0.022 (-0.104 to +0.026) | -0.107 (-0.241 to +0.034) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ~/final_w7/out | +0.078 (+0.033 to +0.119) | -0.002 (-0.140 to +0.120) | +0.073 (+0.021 to +0.118) | +0.148 (+0.048 to +0.222) | +0.369 (-0.111 to +0.543) | +0.192 (-0.067 to +0.565) | +10.3 (-0.7 to +30.0) | +7.7 (-1.7 to +23.3) |
| outputs/final | +0.077 (+0.034 to +0.118) | +0.019 (-0.115 to +0.119) | +0.071 (+0.021 to +0.115) | +0.143 (+0.039 to +0.217) | +0.369 (-0.111 to +0.543) | +0.167 (-0.067 to +0.487) | +10.3 (-0.7 to +30.0) | +6.7 (-1.7 to +20.3) |
| outputs/final_ens_w4 | +0.066 (+0.023 to +0.108) | -0.012 (-0.124 to +0.078) | +0.056 (+0.007 to +0.099) | +0.150 (+0.037 to +0.221) | +0.262 (-0.111 to +0.460) | +0.167 (-0.067 to +0.487) | +7.3 (-1.0 to +23.0) | +6.7 (-1.7 to +20.3) |

## Rank agreement with mIoU over 6 sources (Kendall tau; 1 = same order)

| Metric | tau |
|---|--:|
| pixel_acc | 0.07 |
| kappa | -0.07 |
| balanced_acc | 1.00 |
| tumour_Dice | -0.73 |
| mIoU_3class | 0.60 |
| roi_mIoU | 0.60 |
| roi_mIoU_worst10 | -0.20 |
| patient_mIoU | 0.60 |
| mBF | 0.33 |
| lesion_F1_2 | 1.00 |
| lesion_F1_3 | 0.33 |
| min_IoU | 0.73 |
