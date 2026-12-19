scored outputs/final
scored outputs/final_ens_w4
scored t1_sf2_r0_sd42:best
scored t1_sf2_r0_sd43:best
scored t1_sf2_r0_sd44:best

wrote /home/ivy/w6/eval_final_validation.json

## Pooled pixel metrics (validation)

| Source | mIoU (95% CI) | IoU Other | IoU Invasive | IoU In situ | IoU Normal | Tumour Dice | 3-class mIoU | In situ→Inv | Pixel acc | Kappa |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | 0.655 (0.56–0.73) | 0.816 | 0.694 | 0.344 | 0.765 | 0.839 | 0.768 | 0.345 | 0.860 | 0.721 |
| outputs/final_ens_w4 | 0.625 (0.53–0.70) | 0.816 | 0.693 | 0.227 | 0.764 | 0.839 | 0.768 | 0.533 | 0.858 | 0.716 |
| t1_sf2_r0_sd42:best | 0.471 (0.39–0.57) | 0.800 | 0.660 | 0.074 | 0.350 | 0.823 | 0.616 | 0.691 | 0.838 | 0.672 |
| t1_sf2_r0_sd43:best | 0.466 (0.40–0.54) | 0.796 | 0.640 | 0.108 | 0.320 | 0.817 | 0.602 | 0.623 | 0.829 | 0.656 |
| t1_sf2_r0_sd44:best | 0.456 (0.37–0.54) | 0.783 | 0.630 | 0.125 | 0.285 | 0.807 | 0.581 | 0.614 | 0.823 | 0.644 |

## Complementary metrics (validation)

| Source | ROI mIoU | ROI worst 10% | Patient mIoU | ROI IoU In situ | ROI IoU Normal | Boundary F1 (16px) | Lesion F1 In situ | Lesion F1 Normal | Worst class IoU |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | 0.665 | 0.374 | 0.641 | 0.199 | 0.474 | 0.559 | 0.319 | 0.693 | 0.344 |
| outputs/final_ens_w4 | 0.689 | 0.334 | 0.682 | 0.194 | 0.431 | 0.546 | 0.392 | 0.693 | 0.227 |
| t1_sf2_r0_sd42:best | 0.570 | 0.238 | 0.555 | 0.039 | 0.205 | — | — | — | 0.074 |
| t1_sf2_r0_sd43:best | 0.574 | 0.237 | 0.540 | 0.062 | 0.172 | — | — | — | 0.108 |
| t1_sf2_r0_sd44:best | 0.513 | 0.222 | 0.511 | 0.062 | 0.104 | — | — | — | 0.125 |

## Difference from the baseline (t1_sf2_r0_sd42:best, t1_sf2_r0_sd43:best, t1_sf2_r0_sd44:best), paired patient bootstrap

| Source | Δ mIoU (95% CI) | P(Δ≤0) | Δ IoU In situ | Δ IoU Normal | Δ Tumour Dice | Δ In situ→Inv (lower is better) |
|---|--:|--:|--:|--:|--:|--:|
| outputs/final | +0.191 (+0.103 to +0.262) | 0.000 | +0.242 (+0.084 to +0.418) | +0.447 (+0.195 to +0.688) | +0.023 (+0.011 to +0.037) | -0.298 (-0.537 to -0.103) |
| outputs/final_ens_w4 | +0.161 (+0.069 to +0.228) | 0.000 | +0.125 (-0.041 to +0.316) | +0.446 (+0.195 to +0.687) | +0.023 (+0.011 to +0.037) | -0.110 (-0.330 to +0.049) |

## Complementary metrics: difference from the baseline, paired patient bootstrap

| Source | Δ ROI mIoU | Δ ROI worst 10% | Δ Patient mIoU | Δ Boundary F1 | Δ Lesion recall In situ | Δ Lesion recall Normal | Δ In situ regions found | Δ Normal regions found |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| outputs/final | +0.112 (+0.064 to +0.156) | +0.142 (+0.067 to +0.196) | +0.106 (+0.057 to +0.157) | — | — | — | — | — |
| outputs/final_ens_w4 | +0.137 (+0.088 to +0.180) | +0.102 (+0.049 to +0.136) | +0.147 (+0.089 to +0.204) | — | — | — | — | — |

## Rank agreement with mIoU over 5 sources (Kendall tau; 1 = same order)

| Metric | tau |
|---|--:|
| pixel_acc | 1.00 |
| kappa | 1.00 |
| balanced_acc | 0.40 |
| tumour_Dice | 0.80 |
| mIoU_3class | 1.00 |
| roi_mIoU | 0.60 |
| roi_mIoU_worst10 | 1.00 |
| patient_mIoU | 0.80 |
| mBF | 1.00 |
| lesion_F1_2 | -1.00 |
| lesion_F1_3 | — |
| min_IoU | 0.40 |
