scored outputs/final
scored outputs/final_ens_w6_nofilter/pred_test

wrote /home/ivy/k123/eval_filter_test_vs_nofilter.json

## Pooled pixel metrics (test)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | 0.595 (0.47–0.70) | 0.830 | 0.706 | 0.384 | 0.460 | 0.844 | 0.674 | 0.308 | 0.868 | 0.732 |
| outputs/final_ens_w6_nofilter/pred_test | 0.589 (0.47–0.69) | 0.831 | 0.699 | 0.366 | 0.462 | 0.845 | 0.675 | 0.295 | 0.866 | 0.728 |

## Complementary metrics (test)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | 0.709 | 0.311 | 0.670 | 0.219 | 0.402 | 0.509 | 0.545 | 0.641 | 0.384 |
| outputs/final_ens_w6_nofilter/pred_test | 0.690 | 0.293 | 0.653 | 0.169 | 0.402 | 0.496 | 0.441 | 0.690 | 0.366 |

## Difference from the baseline (outputs/final_ens_w6_nofilter/pred_test), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| outputs/final | +0.005 (-0.003 to +0.027) | 0.193 | +0.017 (-0.015 to +0.100) | -0.002 (-0.009 to -0.000) | -0.000 (-0.001 to -0.000) | +0.013 (+0.000 to +0.041) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | +0.019 (+0.002 to +0.040) | +0.018 (-0.001 to +0.058) | +0.018 (-0.001 to +0.042) | +0.013 (-0.008 to +0.031) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) |
