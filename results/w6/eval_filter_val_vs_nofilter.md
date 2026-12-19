scored outputs/final
scored outputs/final_ens_w6_nofilter/pred_validation

wrote /home/ivy/k123/eval_filter_val_vs_nofilter.json

## Pooled pixel metrics (validation)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | 0.665 (0.56–0.74) | 0.816 | 0.703 | 0.376 | 0.765 | 0.838 | 0.768 | 0.362 | 0.864 | 0.727 |
| outputs/final_ens_w6_nofilter/pred_validation | 0.655 (0.56–0.73) | 0.816 | 0.694 | 0.344 | 0.765 | 0.839 | 0.768 | 0.345 | 0.860 | 0.721 |

## Complementary metrics (validation)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | 0.710 | 0.375 | 0.698 | 0.330 | 0.475 | 0.574 | 0.500 | 0.693 | 0.376 |
| outputs/final_ens_w6_nofilter/pred_validation | 0.665 | 0.374 | 0.641 | 0.199 | 0.474 | 0.559 | 0.319 | 0.693 | 0.344 |

## Difference from the baseline (outputs/final_ens_w6_nofilter/pred_validation), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| outputs/final | +0.010 (-0.007 to +0.046) | 0.177 | +0.031 (-0.030 to +0.165) | +0.000 (+0.000 to +0.002) | -0.000 (-0.001 to +0.000) | +0.017 (+0.000 to +0.059) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | +0.046 (+0.018 to +0.080) | +0.001 (-0.003 to +0.004) | +0.057 (+0.019 to +0.103) | +0.014 (+0.000 to +0.048) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) |
