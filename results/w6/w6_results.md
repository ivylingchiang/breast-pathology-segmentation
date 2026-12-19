# Week 6: In situ vs Invasive loss (Validation, tta, no bias)

## Single models (mean of seeds)

| Setting | seeds | mIoU (sd) | Other | Invasive | In situ | Normal | IS→Inv | JB IS | RUMC IS | TCGA IS |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| UNI2-h 512 (control) | 3 | 0.5916 (0.0228) | 0.810 | 0.684 | 0.192 | 0.680 | 0.548 | 0.370 | 0.516 | 0.012 |
| UNI2-h 512 + subtype loss | 3 | 0.5980 (0.0174) | 0.809 | 0.685 | 0.215 | 0.683 | 0.521 | 0.371 | 0.543 | 0.037 |
| UNI2-h c1024 (control) | 3 | 0.5973 (0.0046) | 0.818 | 0.678 | 0.290 | 0.604 | 0.391 | 0.549 | 0.646 | 0.130 |
| UNI2-h c1024 + subtype loss | 3 | 0.5989 (0.0109) | 0.816 | 0.674 | 0.325 | 0.580 | 0.332 | 0.518 | 0.641 | 0.192 |

Per seed: w_uni2h_e6_lr5e-05_base_sd42: 0.5818 (IS 0.177, N 0.652); w_uni2h_e6_lr5e-05_base_sd43: 0.6177 (IS 0.244, N 0.727); w_uni2h_e6_lr5e-05_base_sd44: 0.5753 (IS 0.155, N 0.661); w6_uni2h_e6_lr5e-05_subtype0.5w2_sd42: 0.5819 (IS 0.151, N 0.685); w6_uni2h_e6_lr5e-05_subtype0.5w2_sd43: 0.6166 (IS 0.262, N 0.707); w6_uni2h_e6_lr5e-05_subtype0.5w2_sd44: 0.5956 (IS 0.231, N 0.657); w_uni2h_e6_lr5e-05_roicrop_c1024_sd42: 0.6023 (IS 0.267, N 0.647); w_uni2h_e6_lr5e-05_roicrop_c1024_sd43: 0.5966 (IS 0.285, N 0.607); w_uni2h_e6_lr5e-05_roicrop_c1024_sd44: 0.5932 (IS 0.318, N 0.558); w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd42: 0.6090 (IS 0.321, N 0.636); w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd43: 0.5873 (IS 0.309, N 0.545); w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd44: 0.6004 (IS 0.346, N 0.560)

## Differences of seed means (patient bootstrap 95% CI; rule: mIoU gain > 0.0134)

- UNI2-h 512 + subtype loss - UNI2-h 512 (control) (seeds 3 vs 3): mIoU +0.0064 (-0.0016 to +0.0133), IoU_0 -0.0009 (-0.0038 to +0.0016), IoU_1 +0.0008 (-0.0025 to +0.0043), IoU_2 +0.0228 (+0.0059 to +0.0455), IoU_3 +0.0030 (-0.0171 to +0.0140), insitu_as_invasive -0.0271 (-0.0516 to -0.0079)
- UNI2-h c1024 + subtype loss - UNI2-h c1024 (control) (seeds 3 vs 3): mIoU +0.0016 (-0.0152 to +0.0208), IoU_0 -0.0019 (-0.0040 to +0.0001), IoU_1 -0.0039 (-0.0103 to +0.0033), IoU_2 +0.0356 (-0.0146 to +0.0825), IoU_3 -0.0235 (-0.0583 to +0.0274), insitu_as_invasive -0.0583 (-0.1105 to +0.0002)
- UNI2-h c1024 + subtype loss - UNI2-h 512 (control) (seeds 3 vs 3): mIoU +0.0073 (-0.0540 to +0.0661), IoU_0 +0.0056 (-0.0077 to +0.0197), IoU_1 -0.0101 (-0.0376 to +0.0180), IoU_2 +0.1334 (-0.0204 to +0.2830), IoU_3 -0.0996 (-0.2996 to +0.0641), insitu_as_invasive -0.2156 (-0.4125 to -0.0434)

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
| H + c1024+sub sd42 (replaces UNI2-h) | 0.6058 | -0.0196 (-0.0806 to +0.0178) | 0.822 | 0.694 | 0.234 | 0.674 | 0.501 | 0.289 | 0.622 | 0.059 |
| ens_w4 + c1024+sub sd42 | 0.6226 | -0.0029 (-0.0205 to +0.0102) | 0.820 | 0.695 | 0.260 | 0.716 | 0.487 | 0.617 | 0.622 | 0.033 |
| H + c1024+sub sd43 (replaces UNI2-h) | 0.5908 | -0.0346 (-0.1191 to +0.0179) | 0.821 | 0.695 | 0.217 | 0.629 | 0.529 | 0.143 | 0.571 | 0.073 |
| ens_w4 + c1024+sub sd43 | 0.6106 | -0.0148 (-0.0592 to +0.0080) | 0.819 | 0.695 | 0.257 | 0.671 | 0.491 | 0.557 | 0.617 | 0.033 |
| H + c1024+sub sd44 (replaces UNI2-h) | 0.5978 | -0.0276 (-0.0985 to +0.0164) | 0.821 | 0.697 | 0.237 | 0.637 | 0.508 | 0.313 | 0.588 | 0.064 |
| ens_w4 + c1024+sub sd44 | 0.6137 | -0.0117 (-0.0472 to +0.0076) | 0.819 | 0.696 | 0.261 | 0.679 | 0.489 | 0.586 | 0.619 | 0.034 |
| ens_w4 + c1024+sub mean of 3 (one vote) | 0.6163 | -0.0092 (-0.0405 to +0.0085) | 0.819 | 0.695 | 0.259 | 0.692 | 0.489 | 0.589 | 0.619 | 0.033 |

Honest pick (best of the 15 combinations on half the patients, scored on the other half vs ens_w4): gain -0.0216 ± 0.0257, ahead 1/20; picks ['ens_w4 (reference)', 'H + c1024+sub sd43 (replaces UNI2-h)', 'H + c1024+sub sd42 (replaces UNI2-h)', 'ens_w4 + 512+sub sd43', 'H + c1024+sub sd43 (replaces UNI2-h)', 'ens_w4 + 512+sub sd43', 'H + c1024+sub sd43 (replaces UNI2-h)', 'H + c1024+sub sd42 (replaces UNI2-h)', 'ens_w4 + 512+sub sd43', 'ens_w4 + 512+sub sd43', 'ens_w4 + 512+sub sd43', 'H + c1024+sub sd42 (replaces UNI2-h)', 'H + 512+sub sd43 (replaces UNI2-h)', 'ens_w4 + 512+sub sd43', 'H + c1024+sub sd43 (replaces UNI2-h)', 'ens_w4 + 512+sub sd43', 'ens_w4 + 512+sub sd43', 'ens_w4 + 512+sub sd43', 'ens_w4 + 512+sub sd43', 'H + 512+sub sd43 (replaces UNI2-h)']
