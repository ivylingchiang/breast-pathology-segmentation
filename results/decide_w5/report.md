# Final model decision (w5)

**keep final; no clear difference**

- Reference final: w_uni2h_e6_lr5e-05_base_sd43:tta, w_hopt0_e6_lr5e-05_base_sd43:tta; bias [0.0, 0.0, 0.0, 0.0]
- Candidate ens_w5: w_uni2h_e6_lr5e-05_base_sd43:tta, w_hopt0_e6_lr5e-05_base_sd43:tta, w_uni2h_e6_lr5e-05_roicrop_c1024_sd42:tta, w_uni2h_e6_lr5e-05_adapter_frz_sd43:tta; bias [0.0, 0.0, 0.0, 0.0]

## A. Like for like: both without class bias, paired patient bootstrap

| | mIoU | IoU Other | IoU Invasive | IoU In situ | IoU Normal |
|---|--:|--:|--:|--:|--:|
| final | 0.6254 | 0.816 | 0.693 | 0.227 | 0.764 |
| ens_w5 | 0.6296 | 0.818 | 0.694 | 0.259 | 0.747 |

| Metric | Δ (candidate − reference) | 95% CI |
|---|--:|--:|
| mIoU | +0.0041 | -0.0135 to +0.0228 |
| IoU Other | +0.0015 | -0.0037 to +0.0062 |
| IoU Invasive | +0.0009 | -0.0045 to +0.0081 |
| IoU In situ | +0.0318 | -0.0055 to +0.0923 |
| IoU Normal | -0.0176 | -0.0620 to +0.0014 |

Passes when the mIoU CI excludes 0: **fail**

## B. Members re-selected on half the patients, scored on the other half

Pools: reference 60 candidates, candidate 69; 20 halves, pixels subsampled 4x, no bias.

- Reference pool on B: 0.5529; candidate pool on B: 0.5584
- Gain +0.0055 ± 0.0278; candidate ahead in 14 of 20

Passes when the mean gain is above 0: **pass**
