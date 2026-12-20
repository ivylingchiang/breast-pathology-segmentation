scored ~/final_w7/out
scored outputs/final/pred_validation

wrote ~/final_w7/eval_validation_vs_ens_w6.json

## Pooled pixel metrics (validation)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ~/final_w7/out | 0.672 (0.57–0.75) | 0.820 | 0.706 | 0.377 | 0.785 | 0.841 | 0.777 | 0.361 | 0.866 | 0.732 |
| outputs/final/pred_validation | 0.665 (0.56–0.74) | 0.816 | 0.703 | 0.376 | 0.765 | 0.838 | 0.768 | 0.362 | 0.864 | 0.727 |

## Complementary metrics (validation)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ~/final_w7/out | 0.713 | 0.378 | 0.703 | 0.332 | 0.488 | 0.584 | 0.571 | 0.699 | 0.377 |
| outputs/final/pred_validation | 0.710 | 0.375 | 0.698 | 0.330 | 0.475 | 0.574 | 0.500 | 0.693 | 0.376 |

## Difference from the baseline (outputs/final/pred_validation), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| ~/final_w7/out | +0.007 (+0.001 to +0.020) | 0.006 | +0.002 (-0.002 to +0.008) | +0.020 (-0.001 to +0.068) | +0.002 (-0.002 to +0.006) | -0.001 (-0.003 to +0.001) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ~/final_w7/out | +0.003 (-0.004 to +0.009) | +0.003 (-0.009 to +0.006) | +0.005 (-0.001 to +0.011) | +0.011 (-0.002 to +0.027) | +0.000 (+0.000 to +0.000) | -0.034 (-0.087 to +0.000) | +0.0 (+0.0 to +0.0) | -1.0 (-3.0 to +0.0) |
