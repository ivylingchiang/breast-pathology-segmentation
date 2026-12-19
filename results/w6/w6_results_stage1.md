# Week 6: In situ vs Invasive loss (Validation, tta, no bias)

## Single models (mean of seeds)

| Setting | seeds | mIoU (sd) | Other | Invasive | In situ | Normal | IS→Inv | JB IS | RUMC IS | TCGA IS |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| UNI2-h 512 (control) | 3 | 0.5916 (0.0228) | 0.810 | 0.684 | 0.192 | 0.680 | 0.548 | 0.370 | 0.516 | 0.012 |
| UNI2-h 512 + subtype loss | 3 | 0.5980 (0.0174) | 0.809 | 0.685 | 0.215 | 0.683 | 0.521 | 0.371 | 0.543 | 0.037 |
| UNI2-h c1024 (control) | 3 | 0.5973 (0.0046) | 0.818 | 0.678 | 0.290 | 0.604 | 0.391 | 0.549 | 0.646 | 0.130 |

Per seed: w_uni2h_e6_lr5e-05_base_sd42: 0.5818 (IS 0.177, N 0.652); w_uni2h_e6_lr5e-05_base_sd43: 0.6177 (IS 0.244, N 0.727); w_uni2h_e6_lr5e-05_base_sd44: 0.5753 (IS 0.155, N 0.661); w6_uni2h_e6_lr5e-05_subtype0.5w2_sd42: 0.5819 (IS 0.151, N 0.685); w6_uni2h_e6_lr5e-05_subtype0.5w2_sd43: 0.6166 (IS 0.262, N 0.707); w6_uni2h_e6_lr5e-05_subtype0.5w2_sd44: 0.5956 (IS 0.231, N 0.657); w_uni2h_e6_lr5e-05_roicrop_c1024_sd42: 0.6023 (IS 0.267, N 0.647); w_uni2h_e6_lr5e-05_roicrop_c1024_sd43: 0.5966 (IS 0.285, N 0.607); w_uni2h_e6_lr5e-05_roicrop_c1024_sd44: 0.5932 (IS 0.318, N 0.558)

## Differences of seed means (patient bootstrap 95% CI; rule: mIoU gain > 0.0134)

- UNI2-h 512 + subtype loss - UNI2-h 512 (control) (seeds 3 vs 3): mIoU +0.0064 (-0.0016 to +0.0133), IoU_0 -0.0009 (-0.0038 to +0.0016), IoU_1 +0.0008 (-0.0025 to +0.0043), IoU_2 +0.0228 (+0.0059 to +0.0455), IoU_3 +0.0030 (-0.0171 to +0.0140), insitu_as_invasive -0.0271 (-0.0516 to -0.0079)

## Ensembles with the ens_w4 members

| Combination | mIoU | Δ vs ens_w4 (95% CI) | Other | Invasive | In situ | Normal | IS→Inv | JB IS | RUMC IS | TCGA IS |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ens_w4 (reference) | 0.6254 |  | 0.816 | 0.693 | 0.227 | 0.764 | 0.533 | 0.468 | 0.598 | 0.010 |
| H + 512+sub sd42 (replaces UNI2-h) | 0.5946 | -0.0308 (-0.0871 to +0.0004) | 0.816 | 0.691 | 0.160 | 0.711 | 0.603 | 0.027 | 0.541 | 0.001 |
| ens_w4 + 512+sub sd42 | 0.6116 | -0.0139 (-0.0397 to -0.0005) | 0.815 | 0.690 | 0.186 | 0.755 | 0.575 | 0.085 | 0.584 | 0.007 |
| H + 512+sub sd43 (replaces UNI2-h) | 0.6284 | +0.0030 (-0.0051 to +0.0153) | 0.816 | 0.693 | 0.242 | 0.762 | 0.518 | 0.574 | 0.581 | 0.029 |
| ens_w4 + 512+sub sd43 | 0.6286 | +0.0031 (-0.0081 to +0.0224) | 0.814 | 0.692 | 0.254 | 0.753 | 0.503 | 0.700 | 0.595 | 0.015 |
| H + 512+sub sd44 (replaces UNI2-h) | 0.5993 | -0.0261 (-0.0760 to +0.0037) | 0.815 | 0.691 | 0.177 | 0.715 | 0.581 | 0.063 | 0.536 | 0.024 |
| ens_w4 + 512+sub sd44 | 0.6152 | -0.0103 (-0.0230 to -0.0023) | 0.814 | 0.691 | 0.215 | 0.741 | 0.540 | 0.359 | 0.584 | 0.011 |
| ens_w4 + 512+sub mean of 3 (one vote) | 0.6202 | -0.0052 (-0.0117 to -0.0012) | 0.815 | 0.692 | 0.221 | 0.753 | 0.537 | 0.399 | 0.592 | 0.010 |

Honest pick (best of the 8 combinations on half the patients, scored on the other half vs ens_w4): gain -0.0053 ± 0.0118, ahead 4/20; picks ['ens_w4 (reference)', 'ens_w4 (reference)', 'H + 512+sub sd44 (replaces UNI2-h)', 'ens_w4 + 512+sub sd43', 'H + 512+sub sd43 (replaces UNI2-h)', 'ens_w4 + 512+sub sd43', 'ens_w4 (reference)', 'H + 512+sub sd43 (replaces UNI2-h)', 'ens_w4 + 512+sub sd43', 'ens_w4 + 512+sub sd43', 'ens_w4 + 512+sub sd43', 'H + 512+sub sd43 (replaces UNI2-h)', 'H + 512+sub sd43 (replaces UNI2-h)', 'ens_w4 + 512+sub sd43', 'ens_w4 (reference)', 'ens_w4 + 512+sub sd43', 'ens_w4 + 512+sub sd43', 'ens_w4 + 512+sub sd43', 'ens_w4 + 512+sub sd43', 'H + 512+sub sd43 (replaces UNI2-h)']
