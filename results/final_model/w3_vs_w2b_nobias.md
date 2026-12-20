
## Pooled pixel metrics (validation)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ens/w3_nobias | 0.577 (0.48–0.65) | 0.819 | 0.697 | 0.202 | 0.589 | 0.838 | 0.709 | 0.522 | 0.859 | 0.714 |
| ens/w2b_nobias | 0.555 (0.46–0.61) | 0.813 | 0.686 | 0.129 | 0.592 | 0.834 | 0.707 | 0.613 | 0.852 | 0.701 |

## Complementary metrics (validation)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ens/w3_nobias | 0.658 | 0.343 | 0.643 | 0.134 | 0.373 | 0.491 | 0.377 | 0.680 | 0.202 |
| ens/w2b_nobias | 0.637 | 0.330 | 0.622 | 0.079 | 0.369 | 0.465 | 0.169 | 0.771 | 0.129 |

## Difference from the baseline (ens/w2b_nobias), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| ens/w3_nobias | +0.022 (-0.002 to +0.048) | 0.035 | +0.072 (+0.000 to +0.159) | -0.003 (-0.067 to +0.059) | +0.003 (-0.003 to +0.008) | -0.091 (-0.215 to -0.004) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ens/w3_nobias | +0.021 (+0.002 to +0.049) | +0.013 (-0.005 to +0.031) | +0.021 (+0.002 to +0.048) | +0.027 (+0.002 to +0.058) | +0.222 (+0.000 to +0.600) | +0.000 (+0.000 to +0.000) | +2.0 (+0.0 to +6.0) | +0.0 (+0.0 to +0.0) |
