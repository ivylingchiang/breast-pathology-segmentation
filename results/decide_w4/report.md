# Final model decision (w4)

**switch final to ens_w4**

- Reference final: w_pfm_e6_lr5e-05_base_sd46:tta, w_sf2_e25_lr0.0001_geo+hed+lovasz+ls+roicrop+samp_sd44:tta_slide; bias [0.0, -0.5, 0.0, 1.0]
- Candidate ens_w4: w_uni2h_e6_lr5e-05_base_sd43:tta, w_hopt0_e6_lr5e-05_base_sd43:tta; bias [0.0, 0.0, 0.0, 0.0]

## A. Like for like: both without class bias, paired patient bootstrap

| | mIoU | IoU Other | IoU Invasive | IoU In situ | IoU Normal |
|---|--:|--:|--:|--:|--:|
| final | 0.5550 | 0.813 | 0.686 | 0.129 | 0.592 |
| ens_w4 | 0.6254 | 0.816 | 0.693 | 0.227 | 0.764 |

| Metric | Δ (candidate − reference) | 95% CI |
|---|--:|--:|
| mIoU | +0.0704 | +0.0096 to +0.1310 |
| IoU Other | +0.0035 | -0.0089 to +0.0172 |
| IoU Invasive | +0.0071 | -0.0093 to +0.0279 |
| IoU In situ | +0.0980 | -0.0650 to +0.2993 |
| IoU Normal | +0.1728 | +0.0677 to +0.2903 |

Passes when the mIoU CI excludes 0: **pass**

## B. Members re-selected on half the patients, scored on the other half

Pools: reference 46 candidates, candidate 60; 20 halves, pixels subsampled 4x, no bias.

- Reference pool on B: 0.4763; candidate pool on B: 0.5529
- Gain +0.0766 ± 0.0460; candidate ahead in 19 of 20

Passes when the mean gain is above 0: **pass**
