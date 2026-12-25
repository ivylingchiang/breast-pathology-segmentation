scored /home/ivy/final_w7/out
scored /home/ivy/final_cmp/v3/pred_test

wrote /home/ivy/final_cmp/w7_vs_v3/eval_test_w7_vs_v3.json

## Pooled pixel metrics (test)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| /home/ivy/final_w7/out | 0.601 (0.48–0.71) | 0.832 | 0.710 | 0.381 | 0.481 | 0.846 | 0.682 | 0.297 | 0.870 | 0.736 |
| /home/ivy/final_cmp/v3/pred_test | 0.596 (0.50–0.69) | 0.855 | 0.722 | 0.339 | 0.466 | 0.867 | 0.696 | 0.428 | 0.879 | 0.756 |

## Complementary metrics (test)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| /home/ivy/final_w7/out | 0.710 | 0.290 | 0.672 | 0.218 | 0.372 | 0.514 | 0.551 | 0.688 | 0.381 |
| /home/ivy/final_cmp/v3/pred_test | 0.680 | 0.301 | 0.652 | 0.133 | 0.320 | 0.479 | 0.450 | 0.545 | 0.339 |

## Difference from the baseline (/home/ivy/final_cmp/v3/pred_test), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| /home/ivy/final_w7/out | +0.006 (-0.051 to +0.077) | 0.419 | +0.043 (-0.046 to +0.190) | +0.015 (-0.186 to +0.272) | -0.021 (-0.069 to +0.010) | -0.132 (-0.238 to +0.006) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| /home/ivy/final_w7/out | +0.030 (-0.003 to +0.065) | -0.011 (-0.141 to +0.085) | +0.020 (-0.016 to +0.058) | +0.035 (-0.028 to +0.084) | +0.071 (+0.000 to +0.125) | +0.000 (-0.286 to +0.138) | +2.0 (+0.0 to +6.0) | +0.0 (-6.0 to +6.0) |
