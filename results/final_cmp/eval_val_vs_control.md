scored outputs/final
scored ~/final_cmp/v3/pred_validation
scored t1_sf2_r0_sd42:best
scored t1_sf2_r0_sd43:best
scored t1_sf2_r0_sd44:best

wrote ~/final_cmp/eval_val_vs_control.json

## Pooled pixel metrics (validation)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | 0.665 (0.56–0.74) | 0.816 | 0.703 | 0.376 | 0.765 | 0.838 | 0.768 | 0.362 | 0.864 | 0.727 |
| ~/final_cmp/v3/pred_validation | 0.628 (0.52–0.70) | 0.814 | 0.702 | 0.368 | 0.629 | 0.836 | 0.720 | 0.267 | 0.861 | 0.723 |
| t1_sf2_r0_sd42:best | 0.471 (0.39–0.57) | 0.800 | 0.660 | 0.074 | 0.350 | 0.823 | 0.616 | 0.691 | 0.838 | 0.672 |
| t1_sf2_r0_sd43:best | 0.466 (0.40–0.54) | 0.796 | 0.640 | 0.108 | 0.320 | 0.817 | 0.602 | 0.623 | 0.829 | 0.656 |
| t1_sf2_r0_sd44:best | 0.456 (0.37–0.54) | 0.783 | 0.630 | 0.125 | 0.285 | 0.807 | 0.581 | 0.614 | 0.823 | 0.644 |

## Complementary metrics (validation)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | 0.710 | 0.375 | 0.698 | 0.330 | 0.475 | 0.574 | 0.500 | 0.693 | 0.376 |
| ~/final_cmp/v3/pred_validation | 0.669 | 0.307 | 0.639 | 0.193 | 0.369 | 0.518 | 0.322 | 0.633 | 0.368 |
| t1_sf2_r0_sd42:best | 0.570 | 0.238 | 0.555 | 0.039 | 0.205 | — | — | — | 0.074 |
| t1_sf2_r0_sd43:best | 0.574 | 0.237 | 0.540 | 0.062 | 0.172 | — | — | — | 0.108 |
| t1_sf2_r0_sd44:best | 0.513 | 0.222 | 0.511 | 0.062 | 0.104 | — | — | — | 0.125 |

## Difference from the baseline (t1_sf2_r0_sd42:best, t1_sf2_r0_sd43:best, t1_sf2_r0_sd44:best), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| outputs/final | +0.201 (+0.113 to +0.275) | 0.000 | +0.273 (+0.099 to +0.494) | +0.447 (+0.196 to +0.688) | +0.023 (+0.010 to +0.036) | -0.280 (-0.533 to -0.091) |
| ~/final_cmp/v3/pred_validation | +0.164 (+0.035 to +0.261) | 0.004 | +0.266 (+0.080 to +0.426) | +0.311 (-0.109 to +0.638) | +0.020 (+0.009 to +0.032) | -0.375 (-0.569 to -0.192) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | +0.158 (+0.107 to +0.206) | +0.143 (+0.069 to +0.196) | +0.163 (+0.105 to +0.218) | — | — | — | — | — |
| ~/final_cmp/v3/pred_validation | +0.117 (+0.067 to +0.160) | +0.075 (-0.017 to +0.151) | +0.104 (+0.055 to +0.155) | — | — | — | — | — |

## Rank agreement with mIoU over 5 sources (Kendall tau; 1 = same order)

| Metric | tau |
|---|--:|
| pixel_acc | 1.00 |
| kappa | 1.00 |
| balanced_acc | 0.20 |
| tumour_Dice | 1.00 |
| mIoU_3class | 1.00 |
| roi_mIoU | 0.80 |
| roi_mIoU_worst10 | 1.00 |
| patient_mIoU | 1.00 |
| mBF | 1.00 |
| lesion_F1_2 | 1.00 |
| lesion_F1_3 | 1.00 |
| min_IoU | 0.40 |
