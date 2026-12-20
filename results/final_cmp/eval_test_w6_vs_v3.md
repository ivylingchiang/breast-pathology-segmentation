scored outputs/final
scored ~/final_cmp/v3/pred_test

wrote ~/final_cmp/eval_test_w6_vs_v3.json

## Pooled pixel metrics (test)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | 0.595 (0.47–0.70) | 0.830 | 0.706 | 0.384 | 0.460 | 0.844 | 0.674 | 0.308 | 0.868 | 0.732 |
| ~/final_cmp/v3/pred_test | 0.596 (0.50–0.69) | 0.855 | 0.722 | 0.339 | 0.466 | 0.867 | 0.696 | 0.428 | 0.879 | 0.756 |

## Complementary metrics (test)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | 0.709 | 0.311 | 0.670 | 0.219 | 0.402 | 0.509 | 0.545 | 0.641 | 0.384 |
| ~/final_cmp/v3/pred_test | 0.680 | 0.301 | 0.652 | 0.133 | 0.320 | 0.479 | 0.450 | 0.545 | 0.339 |

## Difference from the baseline (~/final_cmp/v3/pred_test), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| outputs/final | -0.001 (-0.052 to +0.062) | 0.507 | +0.045 (-0.043 to +0.188) | -0.006 (-0.172 to +0.225) | -0.023 (-0.064 to +0.004) | -0.120 (-0.223 to +0.005) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | +0.029 (-0.003 to +0.064) | +0.010 (-0.116 to +0.082) | +0.019 (-0.016 to +0.056) | +0.030 (-0.030 to +0.078) | +0.071 (+0.000 to +0.125) | -0.025 (-0.294 to +0.087) | +2.0 (+0.0 to +6.0) | -1.0 (-7.0 to +4.0) |
