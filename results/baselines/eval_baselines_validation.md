
## Pooled pixel metrics (validation)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/t1_unet_r0_sd42/pred_validation_plain | 0.415 (0.34–0.50) | 0.778 | 0.621 | 0.004 | 0.256 | 0.800 | 0.567 | 0.764 | 0.819 | 0.632 |
| outputs/t1_unet_r0_sd43/pred_validation_plain | 0.409 (0.34–0.49) | 0.784 | 0.619 | 0.000 | 0.231 | 0.799 | 0.560 | 0.781 | 0.820 | 0.634 |
| outputs/t1_unet_r0_sd44/pred_validation_plain | 0.412 (0.34–0.49) | 0.789 | 0.620 | 0.026 | 0.215 | 0.801 | 0.557 | 0.702 | 0.821 | 0.635 |
| outputs/t1_dlv3_r0_sd42/pred_validation_plain | 0.450 (0.36–0.54) | 0.782 | 0.591 | 0.095 | 0.332 | 0.794 | 0.591 | 0.629 | 0.811 | 0.615 |
| outputs/t1_dlv3_r0_sd43/pred_validation_plain | 0.450 (0.36–0.54) | 0.775 | 0.599 | 0.113 | 0.311 | 0.794 | 0.582 | 0.599 | 0.809 | 0.616 |
| outputs/t1_dlv3_r0_sd44/pred_validation_plain | 0.439 (0.35–0.51) | 0.771 | 0.551 | 0.088 | 0.345 | 0.791 | 0.590 | 0.572 | 0.787 | 0.578 |
| ~/evalcheck/pred_cpu/t1_sf2_r0_sd42/pred_validation_plain | 0.471 (0.39–0.57) | 0.800 | 0.660 | 0.074 | 0.349 | 0.823 | 0.616 | 0.691 | 0.838 | 0.672 |
| ~/evalcheck/pred_cpu/t1_sf2_r0_sd43/pred_validation_plain | 0.466 (0.40–0.54) | 0.796 | 0.640 | 0.107 | 0.319 | 0.817 | 0.602 | 0.623 | 0.829 | 0.656 |
| ~/evalcheck/pred_cpu/t1_sf2_r0_sd44/pred_validation_plain | 0.456 (0.37–0.54) | 0.783 | 0.630 | 0.125 | 0.286 | 0.807 | 0.582 | 0.614 | 0.823 | 0.644 |

## Complementary metrics (validation)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/t1_unet_r0_sd42/pred_validation_plain | 0.553 | 0.222 | 0.549 | 0.004 | 0.090 | 0.324 | 0.000 | 0.334 | 0.004 |
| outputs/t1_unet_r0_sd43/pred_validation_plain | 0.521 | 0.197 | 0.517 | 0.000 | 0.083 | 0.299 | — | 0.256 | 0.000 |
| outputs/t1_unet_r0_sd44/pred_validation_plain | 0.519 | 0.193 | 0.507 | 0.015 | 0.074 | 0.310 | 0.000 | 0.279 | 0.026 |
| outputs/t1_dlv3_r0_sd42/pred_validation_plain | 0.541 | 0.241 | 0.535 | 0.061 | 0.169 | 0.328 | 0.242 | 0.416 | 0.095 |
| outputs/t1_dlv3_r0_sd43/pred_validation_plain | 0.534 | 0.215 | 0.537 | 0.078 | 0.127 | 0.330 | 0.207 | 0.434 | 0.113 |
| outputs/t1_dlv3_r0_sd44/pred_validation_plain | 0.536 | 0.229 | 0.521 | 0.088 | 0.120 | 0.334 | 0.238 | 0.421 | 0.088 |
| ~/evalcheck/pred_cpu/t1_sf2_r0_sd42/pred_validation_plain | 0.570 | 0.238 | 0.555 | 0.039 | 0.205 | 0.417 | 0.000 | 0.537 | 0.074 |
| ~/evalcheck/pred_cpu/t1_sf2_r0_sd43/pred_validation_plain | 0.574 | 0.237 | 0.540 | 0.062 | 0.172 | 0.394 | 0.211 | 0.491 | 0.107 |
| ~/evalcheck/pred_cpu/t1_sf2_r0_sd44/pred_validation_plain | 0.513 | 0.222 | 0.511 | 0.062 | 0.104 | 0.336 | 0.139 | 0.248 | 0.125 |

## Rank agreement with mIoU over 9 sources (Kendall tau; 1 = same order)

| Metric | tau |
|---|--:|
| pixel_acc | 0.39 |
| kappa | 0.33 |
| balanced_acc | 0.44 |
| tumour_Dice | 0.44 |
| mIoU_3class | 0.78 |
| roi_mIoU | 0.33 |
| roi_mIoU_worst10 | 0.61 |
| patient_mIoU | 0.39 |
| mBF | 0.83 |
| lesion_F1_2 | 0.12 |
| lesion_F1_3 | 0.56 |
| min_IoU | 0.50 |
