
## Pooled pixel metrics (validation)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| pred_combo/best_a0.1 | 0.577 (0.48–0.65) | 0.819 | 0.697 | 0.199 | 0.594 | 0.838 | 0.711 | 0.525 | 0.859 | 0.714 |
| pred_combo/half50 | 0.569 (0.47–0.63) | 0.817 | 0.693 | 0.169 | 0.599 | 0.837 | 0.712 | 0.560 | 0.856 | 0.710 |
| pred_combo/union6 | 0.575 (0.47–0.65) | 0.818 | 0.696 | 0.189 | 0.598 | 0.837 | 0.712 | 0.536 | 0.858 | 0.712 |
| outputs_live/ens_w2b | 0.582 (0.49–0.65) | 0.819 | 0.681 | 0.193 | 0.635 | 0.830 | 0.721 | 0.501 | 0.855 | 0.704 |

## Complementary metrics (validation)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| pred_combo/best_a0.1 | 0.652 | 0.343 | 0.643 | 0.124 | 0.374 | — | — | — | 0.199 |
| pred_combo/half50 | 0.652 | 0.338 | 0.647 | 0.109 | 0.416 | — | — | — | 0.169 |
| pred_combo/union6 | 0.654 | 0.339 | 0.650 | 0.119 | 0.416 | — | — | — | 0.189 |
| outputs_live/ens_w2b | 0.634 | 0.297 | 0.624 | 0.123 | 0.342 | — | — | — | 0.193 |

## Difference from the baseline (outputs_live/ens_w2b), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| pred_combo/best_a0.1 | -0.005 (-0.028 to +0.020) | 0.695 | +0.006 (-0.027 to +0.074) | -0.042 (-0.124 to +0.020) | +0.007 (+0.003 to +0.014) | +0.024 (-0.044 to +0.075) |
| pred_combo/half50 | -0.013 (-0.035 to +0.009) | 0.887 | -0.025 (-0.046 to +0.009) | -0.036 (-0.120 to +0.038) | +0.006 (+0.001 to +0.013) | +0.059 (+0.026 to +0.107) |
| pred_combo/union6 | -0.007 (-0.030 to +0.017) | 0.755 | -0.004 (-0.037 to +0.058) | -0.037 (-0.121 to +0.033) | +0.007 (+0.002 to +0.014) | +0.035 (-0.025 to +0.092) |

## Rank agreement with mIoU over 4 sources (Kendall tau; 1 = same order)

| Metric | tau |
|---|--:|
| pixel_acc | 0.00 |
| kappa | 0.00 |
| balanced_acc | 1.00 |
| tumour_Dice | 0.00 |
| mIoU_3class | 0.33 |
| roi_mIoU | -0.33 |
| roi_mIoU_worst10 | 0.00 |
| patient_mIoU | -0.67 |
| mBF | — |
| lesion_F1_2 | — |
| lesion_F1_3 | — |
| min_IoU | 0.67 |
