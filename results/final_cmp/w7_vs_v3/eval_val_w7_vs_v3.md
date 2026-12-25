scored /home/ivy/final_w7/out
scored /home/ivy/final_cmp/v3/pred_validation

wrote /home/ivy/final_cmp/w7_vs_v3/eval_val_w7_vs_v3.json

## Pooled pixel metrics (validation)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| /home/ivy/final_w7/out | 0.672 (0.57–0.75) | 0.820 | 0.706 | 0.377 | 0.785 | 0.841 | 0.777 | 0.361 | 0.866 | 0.732 |
| /home/ivy/final_cmp/v3/pred_validation | 0.628 (0.52–0.70) | 0.814 | 0.702 | 0.368 | 0.629 | 0.836 | 0.720 | 0.267 | 0.861 | 0.723 |

## Complementary metrics (validation)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| /home/ivy/final_w7/out | 0.713 | 0.378 | 0.703 | 0.332 | 0.488 | 0.584 | 0.571 | 0.699 | 0.377 |
| /home/ivy/final_cmp/v3/pred_validation | 0.669 | 0.307 | 0.639 | 0.193 | 0.369 | 0.518 | 0.322 | 0.633 | 0.368 |

## Difference from the baseline (/home/ivy/final_cmp/v3/pred_validation), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| /home/ivy/final_w7/out | +0.044 (-0.042 to +0.150) | 0.191 | +0.009 (-0.198 to +0.315) | +0.156 (-0.010 to +0.377) | +0.005 (-0.006 to +0.017) | +0.094 (-0.189 to +0.262) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| /home/ivy/final_w7/out | +0.044 (+0.006 to +0.091) | +0.071 (+0.000 to +0.111) | +0.064 (+0.014 to +0.117) | +0.066 (-0.014 to +0.153) | +0.333 (+0.000 to +0.750) | -0.172 (-0.417 to +0.000) | +3.0 (+0.0 to +8.0) | -5.0 (-14.0 to +0.0) |
