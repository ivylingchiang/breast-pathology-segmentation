
## Pooled pixel metrics (validation)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs_live/ens_w2a | 0.582 (0.49–0.64) | 0.819 | 0.681 | 0.193 | 0.635 | 0.830 | 0.721 | 0.501 | 0.855 | 0.704 |
| w_pfm_e6_lr5e-05_base_sd42:tta | 0.523 (0.41–0.60) | 0.806 | 0.677 | 0.062 | 0.545 | 0.831 | 0.687 | 0.677 | 0.845 | 0.688 |
| w_cnx_e15_lr5e-05_lovasz_sd42:tta | 0.459 (0.38–0.54) | 0.789 | 0.609 | 0.072 | 0.364 | 0.808 | 0.610 | 0.637 | 0.812 | 0.625 |

## Complementary metrics (validation)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (48px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs_live/ens_w2a | 0.634 | 0.297 | 0.624 | 0.123 | 0.342 | 0.647 | 0.254 | 0.663 | 0.193 |
| w_pfm_e6_lr5e-05_base_sd42:tta | 0.626 | 0.250 | 0.618 | 0.045 | 0.296 | 0.629 | 0.288 | 0.587 | 0.062 |
| w_cnx_e15_lr5e-05_lovasz_sd42:tta | 0.570 | 0.253 | 0.563 | 0.063 | 0.211 | 0.573 | 0.137 | 0.621 | 0.072 |

## Rank agreement with mIoU over 3 sources (Kendall tau; 1 = same order)

| Metric | tau |
|---|--:|
| pixel_acc | 1.00 |
| kappa | 1.00 |
| balanced_acc | 1.00 |
| tumour_Dice | 0.33 |
| mIoU_3class | 1.00 |
| roi_mIoU | 1.00 |
| roi_mIoU_worst10 | 0.33 |
| patient_mIoU | 1.00 |
| mBF | 1.00 |
| lesion_F1_2 | 0.33 |
| lesion_F1_3 | 0.33 |
| min_IoU | 0.33 |
