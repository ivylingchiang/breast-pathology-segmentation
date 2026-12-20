scored ~/final_w7/out
scored outputs/final/pred_test

wrote ~/final_w7/eval_test_vs_ens_w6.json

## Pooled pixel metrics (test)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ~/final_w7/out | 0.601 (0.48–0.71) | 0.832 | 0.710 | 0.381 | 0.481 | 0.846 | 0.682 | 0.297 | 0.870 | 0.736 |
| outputs/final/pred_test | 0.595 (0.47–0.70) | 0.830 | 0.706 | 0.384 | 0.460 | 0.844 | 0.674 | 0.308 | 0.868 | 0.732 |

## Complementary metrics (test)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ~/final_w7/out | 0.710 | 0.290 | 0.672 | 0.218 | 0.372 | 0.514 | 0.551 | 0.688 | 0.381 |
| outputs/final/pred_test | 0.709 | 0.311 | 0.670 | 0.219 | 0.402 | 0.509 | 0.545 | 0.641 | 0.384 |

## Difference from the baseline (outputs/final/pred_test), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| ~/final_w7/out | +0.006 (-0.004 to +0.023) | 0.180 | -0.002 (-0.005 to +0.003) | +0.021 (-0.017 to +0.087) | +0.002 (-0.006 to +0.008) | -0.011 (-0.031 to +0.010) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ~/final_w7/out | +0.001 (-0.005 to +0.005) | -0.021 (-0.061 to +0.006) | +0.001 (-0.007 to +0.008) | +0.005 (-0.004 to +0.014) | +0.000 (+0.000 to +0.000) | +0.025 (+0.000 to +0.081) | +0.0 (+0.0 to +0.0) | +1.0 (+0.0 to +3.0) |
