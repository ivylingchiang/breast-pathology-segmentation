scored outputs/final
scored ~/final_cmp/v3/pred_validation

wrote ~/final_cmp/eval_val_w6_vs_v3.json

## Pooled pixel metrics (validation)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | 0.665 (0.56–0.74) | 0.816 | 0.703 | 0.376 | 0.765 | 0.838 | 0.768 | 0.362 | 0.864 | 0.727 |
| ~/final_cmp/v3/pred_validation | 0.628 (0.52–0.70) | 0.814 | 0.702 | 0.368 | 0.629 | 0.836 | 0.720 | 0.267 | 0.861 | 0.723 |

## Complementary metrics (validation)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | 0.710 | 0.375 | 0.698 | 0.330 | 0.475 | 0.574 | 0.500 | 0.693 | 0.376 |
| ~/final_cmp/v3/pred_validation | 0.669 | 0.307 | 0.639 | 0.193 | 0.369 | 0.518 | 0.322 | 0.633 | 0.368 |

## Difference from the baseline (~/final_cmp/v3/pred_validation), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| outputs/final | +0.037 (-0.049 to +0.137) | 0.230 | +0.008 (-0.198 to +0.306) | +0.136 (-0.041 to +0.346) | +0.003 (-0.006 to +0.014) | +0.095 (-0.190 to +0.265) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | +0.041 (+0.006 to +0.091) | +0.068 (+0.002 to +0.107) | +0.059 (+0.011 to +0.113) | +0.056 (-0.019 to +0.134) | +0.333 (+0.000 to +0.750) | -0.138 (-0.333 to +0.000) | +3.0 (+0.0 to +8.0) | -4.0 (-11.0 to +0.0) |
