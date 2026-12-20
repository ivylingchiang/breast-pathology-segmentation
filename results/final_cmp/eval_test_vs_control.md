scored outputs/final
scored ~/final_cmp/v3/pred_test
scored outputs/t1_sf2_r0_sd42/pred_test_plain
scored outputs/t1_sf2_r0_sd43/pred_test_plain
scored outputs/t1_sf2_r0_sd44/pred_test_plain

wrote ~/final_cmp/eval_test_vs_control.json

## Pooled pixel metrics (test)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | 0.595 (0.47–0.70) | 0.830 | 0.706 | 0.384 | 0.460 | 0.844 | 0.674 | 0.308 | 0.868 | 0.732 |
| ~/final_cmp/v3/pred_test | 0.596 (0.50–0.69) | 0.855 | 0.722 | 0.339 | 0.466 | 0.867 | 0.696 | 0.428 | 0.879 | 0.756 |
| outputs/t1_sf2_r0_sd42/pred_test_plain | 0.483 (0.44–0.53) | 0.861 | 0.722 | 0.131 | 0.220 | 0.870 | 0.617 | 0.583 | 0.874 | 0.745 |
| outputs/t1_sf2_r0_sd43/pred_test_plain | 0.485 (0.42–0.56) | 0.850 | 0.691 | 0.121 | 0.275 | 0.867 | 0.630 | 0.560 | 0.857 | 0.715 |
| outputs/t1_sf2_r0_sd44/pred_test_plain | 0.489 (0.42–0.56) | 0.855 | 0.711 | 0.187 | 0.204 | 0.864 | 0.607 | 0.604 | 0.869 | 0.738 |

## Complementary metrics (test)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | 0.709 | 0.311 | 0.670 | 0.219 | 0.402 | 0.509 | 0.545 | 0.641 | 0.384 |
| ~/final_cmp/v3/pred_test | 0.680 | 0.301 | 0.652 | 0.133 | 0.320 | 0.479 | 0.450 | 0.545 | 0.339 |
| outputs/t1_sf2_r0_sd42/pred_test_plain | 0.655 | 0.315 | 0.627 | 0.087 | 0.184 | 0.381 | 0.106 | 0.434 | 0.131 |
| outputs/t1_sf2_r0_sd43/pred_test_plain | 0.626 | 0.292 | 0.595 | 0.084 | 0.166 | 0.360 | 0.142 | 0.421 | 0.121 |
| outputs/t1_sf2_r0_sd44/pred_test_plain | 0.616 | 0.270 | 0.575 | 0.095 | 0.145 | 0.357 | 0.265 | 0.203 | 0.187 |

## Difference from the baseline (outputs/t1_sf2_r0_sd42/pred_test_plain, outputs/t1_sf2_r0_sd43/pred_test_plain, outputs/t1_sf2_r0_sd44/pred_test_plain), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| outputs/final | +0.109 (+0.015 to +0.188) | 0.015 | +0.237 (+0.068 to +0.393) | +0.226 (-0.018 to +0.437) | -0.023 (-0.104 to +0.025) | -0.274 (-0.345 to -0.026) |
| ~/final_cmp/v3/pred_test | +0.110 (+0.030 to +0.180) | 0.004 | +0.192 (-0.010 to +0.311) | +0.233 (+0.023 to +0.430) | -0.000 (-0.041 to +0.028) | -0.154 (-0.302 to +0.039) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | +0.077 (+0.034 to +0.118) | +0.019 (-0.115 to +0.119) | +0.071 (+0.021 to +0.115) | +0.143 (+0.039 to +0.217) | +0.369 (-0.111 to +0.543) | +0.167 (-0.067 to +0.487) | +10.3 (-0.7 to +30.0) | +6.7 (-1.7 to +20.3) |
| ~/final_cmp/v3/pred_test | +0.048 (+0.020 to +0.076) | +0.009 (-0.011 to +0.046) | +0.053 (+0.018 to +0.088) | +0.113 (+0.041 to +0.179) | +0.298 (-0.111 to +0.433) | +0.192 (-0.000 to +0.524) | +8.3 (-0.7 to +24.0) | +7.7 (+0.0 to +20.3) |

## Rank agreement with mIoU over 5 sources (Kendall tau; 1 = same order)

| Metric | tau |
|---|--:|
| pixel_acc | 0.20 |
| kappa | 0.20 |
| balanced_acc | 1.00 |
| tumour_Dice | -0.40 |
| mIoU_3class | 0.60 |
| roi_mIoU | 0.20 |
| roi_mIoU_worst10 | -0.20 |
| patient_mIoU | 0.20 |
| mBF | 0.20 |
| lesion_F1_2 | 0.80 |
| lesion_F1_3 | 0.20 |
| min_IoU | 0.60 |
