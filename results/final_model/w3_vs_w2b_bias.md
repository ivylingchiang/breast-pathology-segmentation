
## Pooled pixel metrics (validation)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ens/w3_bias | 0.588 (0.49–0.66) | 0.822 | 0.696 | 0.230 | 0.604 | 0.836 | 0.714 | 0.475 | 0.860 | 0.716 |
| ens/w2b_bias | 0.582 (0.49–0.65) | 0.819 | 0.681 | 0.193 | 0.635 | 0.830 | 0.721 | 0.501 | 0.855 | 0.704 |

## Complementary metrics (validation)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ens/w3_bias | 0.651 | 0.337 | 0.630 | 0.154 | 0.313 | 0.489 | 0.344 | 0.649 | 0.230 |
| ens/w2b_bias | 0.634 | 0.297 | 0.624 | 0.123 | 0.342 | 0.471 | 0.254 | 0.663 | 0.193 |

## Difference from the baseline (ens/w2b_bias), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| ens/w3_bias | +0.006 (-0.010 to +0.029) | 0.295 | +0.037 (-0.012 to +0.117) | -0.031 (-0.066 to -0.007) | +0.005 (+0.001 to +0.010) | -0.026 (-0.119 to +0.023) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ens/w3_bias | +0.018 (-0.015 to +0.055) | +0.040 (-0.022 to +0.090) | +0.006 (-0.032 to +0.044) | +0.017 (-0.003 to +0.045) | +0.111 (+0.000 to +0.300) | -0.034 (-0.176 to +0.000) | +1.0 (+0.0 to +3.0) | -1.0 (-3.0 to +0.0) |
