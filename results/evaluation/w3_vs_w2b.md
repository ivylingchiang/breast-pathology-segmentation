
## Pooled pixel metrics (validation)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs_live/ens_w3 | 0.577 (0.48–0.65) | 0.819 | 0.697 | 0.202 | 0.589 | 0.838 | 0.709 | 0.522 | 0.859 | 0.714 |
| outputs_live/ens_w2b | 0.582 (0.49–0.65) | 0.819 | 0.681 | 0.193 | 0.635 | 0.830 | 0.721 | 0.501 | 0.855 | 0.704 |

## Complementary metrics (validation)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs_live/ens_w3 | 0.658 | 0.343 | 0.643 | 0.134 | 0.373 | 0.491 | 0.377 | 0.680 | 0.202 |
| outputs_live/ens_w2b | 0.634 | 0.297 | 0.624 | 0.123 | 0.342 | 0.471 | 0.254 | 0.663 | 0.193 |

## Difference from the baseline (outputs_live/ens_w2b), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| outputs_live/ens_w3 | -0.005 (-0.028 to +0.020) | 0.707 | +0.009 (-0.024 to +0.077) | -0.046 (-0.125 to +0.012) | +0.007 (+0.003 to +0.014) | +0.021 (-0.049 to +0.073) |
