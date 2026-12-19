# 2026-12-19 ablations and fixes of ens_w6 (Validation only)

## E4. In situ source: {512, 1024 px} x {no loss, subtype loss} (fusion a = 1)

| In situ share from (3-seed mean) | no loss | subtype loss (0.5, In situ x2) |
|---|--:|--:|
| 512 px patches | **0.6216** (new) | 0.6246 |
| 1024 px ROI crops | 0.6429 | 0.6549 (= ens_w6) |
| none (ens_w4) | 0.6254 | |

| Option | mIoU | Δ (95% CI) | Other | Invasive | In situ | Normal | IS→Inv | JB mIoU / IS | RUMC mIoU / IS | TCGA mIoU / IS |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 512, no loss, a=0.25 (Δ vs ens_w6) | 0.6233 | -0.0316 (-0.0825 to +0.0159) | 0.816 | 0.693 | 0.220 | 0.764 | 0.541 | 0.712 / 0.377 | 0.732 / 0.604 | 0.515 / 0.010 |
| 512, no loss, a=0.5 (Δ vs ens_w6) | 0.6224 | -0.0325 (-0.0836 to +0.0151) | 0.817 | 0.692 | 0.217 | 0.764 | 0.543 | 0.708 / 0.363 | 0.732 / 0.603 | 0.514 / 0.008 |
| 512, no loss, a=0.75 (Δ vs ens_w6) | 0.6220 | -0.0329 (-0.0843 to +0.0146) | 0.817 | 0.692 | 0.216 | 0.763 | 0.544 | 0.706 / 0.357 | 0.731 / 0.602 | 0.514 / 0.008 |
| 512, no loss, a=1.0 (Δ vs ens_w6) | 0.6216 | -0.0333 (-0.0850 to +0.0138) | 0.817 | 0.692 | 0.215 | 0.763 | 0.545 | 0.705 / 0.353 | 0.731 / 0.601 | 0.514 / 0.008 |

## FP. Square In situ false positives

Grid: In situ models predicted per patch (tta, as in ens_w6), with overlapping 1024 px windows (slide), or per patch with all 12 c1024 + loss runs of the weight sweep averaged (tta12); In situ components of the stitched ROI dropped when smaller than A px (A in (0, 2000, 5000, 10000, 20000, 50000)) or when their mean In situ share is below t (t in (0.0, 0.6, 0.7, 0.8)); dropped pixels take the best other class. 72 options; ens_w6 = tta, A = 0, t = 0.

| Option | mIoU | Δ vs ens_w6 (95% CI) | In situ | Normal | per-ROI mIoU | Δ per-ROI (95% CI) | worst-10% ROI | In situ lesion F1 | found / predicted In situ regions |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| In situ models tta, drop In situ components < 0 px or mean share < 0.0 | 0.6549 |  | 0.344 | 0.765 | 0.665 |  | 0.374 | 0.319 | 6 / 43 |
| In situ models slide, drop In situ components < 0 px or mean share < 0.0 | 0.6272 | -0.0278 (-0.0675 to +0.0100) | 0.234 | 0.765 | 0.682 | +0.017 (-0.016 to +0.057) | 0.353 | 0.295 | 2 / 25 |
| In situ models tta, drop In situ components < 2000 px or mean share < 0.8 | 0.6652 | +0.0102 (-0.0074 to +0.0461) | 0.376 | 0.765 | 0.710 | +0.046 (+0.018 to +0.080) | 0.375 | 0.500 | 6 / 20 |
| In situ models tta, drop In situ components < 50000 px or mean share < 0.8 | 0.6645 | +0.0096 (-0.0089 to +0.0459) | 0.380 | 0.758 | 0.711 | +0.046 (+0.016 to +0.083) | 0.361 | 0.550 | 5 / 11 |
| In situ models slide, drop In situ components < 10000 px or mean share < 0.0 | 0.6276 | -0.0273 (-0.0669 to +0.0101) | 0.235 | 0.765 | 0.683 | +0.018 (-0.012 to +0.057) | 0.327 | 0.326 | 2 / 18 |
| In situ models tta12, drop In situ components < 2000 px or mean share < 0.8 | 0.6589 | +0.0040 (-0.0155 to +0.0376) | 0.352 | 0.765 | 0.703 | +0.038 (+0.011 to +0.069) | 0.374 | 0.452 | 5 / 21 |

Best on all of Validation: pooled mIoU In situ models tta, drop In situ components < 2000 px or mean share < 0.8; per-ROI mIoU In situ models tta, drop In situ components < 50000 px or mean share < 0.8.

Honest pick vs ens_w6 (pooled mIoU): gain +0.0031 ± 0.0082, ahead 14/20 (72 options); picks {'In situ models tta, drop In situ components < 50000 px or mean share < 0.8': 2, 'In situ models tta, drop In situ components < 0 px or mean share < 0.8': 3, 'In situ models tta, drop In situ components < 20000 px or mean share < 0.0': 3, 'In situ models tta, drop In situ components < 2000 px or mean share < 0.6': 1, 'In situ models tta, drop In situ components < 2000 px or mean share < 0.8': 6, 'In situ models tta, drop In situ components < 5000 px or mean share < 0.6': 2, 'In situ models tta, drop In situ components < 50000 px or mean share < 0.0': 3}

Honest pick vs ens_w6 (per-ROI mIoU, picked and scored on per-ROI mIoU): gain +0.0367 ± 0.0143, ahead 20/20 (72 options); picks {'In situ models tta, drop In situ components < 50000 px or mean share < 0.8': 3, 'In situ models tta, drop In situ components < 10000 px or mean share < 0.8': 7, 'In situ models tta, drop In situ components < 20000 px or mean share < 0.0': 2, 'In situ models tta, drop In situ components < 2000 px or mean share < 0.8': 4, 'In situ models tta, drop In situ components < 0 px or mean share < 0.8': 2, 'In situ models tta, drop In situ components < 2000 px or mean share < 0.6': 2}

ROIs whose mIoU changes by more than 0.005 with In situ models tta, drop In situ components < 2000 px or mean share < 0.8:

| ROI | source | In situ in truth | ROI mIoU ens_w6 → option | In situ IoU ens_w6 → option |
|---|---|---|--:|--:|
| roi_0216 | TCGA | yes | 0.553 → 0.493 | 0.529 → 0.407 |
| roi_0166 | TCGA | no | 0.375 → 0.381 | 0.000 → 0.000 |
| roi_0194 | TCGA | yes | 0.622 → 0.630 | 0.527 → 0.537 |
| roi_0153 | JB | yes | 0.699 → 0.728 | 0.691 → 0.721 |
| roi_0168 | TCGA | no | 0.550 → 0.826 | 0.000 → – |
| roi_0245 | TCGA | no | 0.571 → 0.861 | 0.000 → – |
| roi_0114 | TCGA | no | 0.583 → 0.876 | 0.000 → – |
| roi_0285 | JB | no | 0.591 → 0.888 | 0.000 → – |
| roi_0221 | JB | no | 0.614 → 0.921 | 0.000 → – |
| roi_0117 | JB | no | 0.635 → 0.953 | 0.000 → – |
| roi_0260 | TCGA | no | 0.576 → 0.923 | 0.000 → – |

ROIs whose mIoU changes by more than 0.005 with In situ models tta, drop In situ components < 50000 px or mean share < 0.8:

| ROI | source | In situ in truth | ROI mIoU ens_w6 → option | In situ IoU ens_w6 → option |
|---|---|---|--:|--:|
| roi_0145 | RUMC | no | 0.401 → 0.289 | 0.000 → 0.000 |
| roi_0216 | TCGA | yes | 0.553 → 0.493 | 0.529 → 0.407 |
| roi_0230 | RUMC | yes | 0.416 → 0.411 | 0.771 → 0.754 |
| roi_0194 | TCGA | yes | 0.622 → 0.630 | 0.527 → 0.537 |
| roi_0153 | JB | yes | 0.699 → 0.723 | 0.691 → 0.711 |
| roi_0166 | TCGA | no | 0.375 → 0.507 | 0.000 → – |
| roi_0168 | TCGA | no | 0.550 → 0.826 | 0.000 → – |
| roi_0245 | TCGA | no | 0.571 → 0.861 | 0.000 → – |
| roi_0114 | TCGA | no | 0.583 → 0.876 | 0.000 → – |
| roi_0285 | JB | no | 0.591 → 0.888 | 0.000 → – |
| roi_0221 | JB | no | 0.614 → 0.921 | 0.000 → – |
| roi_0117 | JB | no | 0.635 → 0.953 | 0.000 → – |
| roi_0260 | TCGA | no | 0.576 → 0.923 | 0.000 → – |

Full grid (pooled mIoU / per-ROI mIoU):

| Source | A \ t | 0.0 | 0.6 | 0.7 | 0.8 |
|---|--:|--:|--:|--:|--:|
| tta | 0 | 0.6549 / 0.665 | 0.6566 / 0.684 | 0.6531 / 0.689 | 0.6650 / 0.697 |
| tta | 2000 | 0.6552 / 0.678 | 0.6568 / 0.697 | 0.6532 / 0.702 | 0.6652 / 0.710 |
| tta | 5000 | 0.6555 / 0.688 | 0.6569 / 0.701 | 0.6532 / 0.699 | 0.6651 / 0.707 |
| tta | 10000 | 0.6553 / 0.694 | 0.6563 / 0.701 | 0.6526 / 0.699 | 0.6647 / 0.710 |
| tta | 20000 | 0.6561 / 0.695 | 0.6568 / 0.701 | 0.6531 / 0.700 | 0.6647 / 0.710 |
| tta | 50000 | 0.6573 / 0.702 | 0.6573 / 0.702 | 0.6535 / 0.700 | 0.6645 / 0.711 |
| slide | 0 | 0.6272 / 0.682 | 0.6234 / 0.681 | 0.6189 / 0.680 | 0.6150 / 0.679 |
| slide | 2000 | 0.6272 / 0.685 | 0.6235 / 0.685 | 0.6190 / 0.684 | 0.6151 / 0.683 |
| slide | 5000 | 0.6274 / 0.682 | 0.6236 / 0.682 | 0.6191 / 0.681 | 0.6152 / 0.680 |
| slide | 10000 | 0.6276 / 0.683 | 0.6239 / 0.682 | 0.6193 / 0.681 | 0.6153 / 0.680 |
| slide | 20000 | 0.6248 / 0.682 | 0.6224 / 0.682 | 0.6179 / 0.681 | 0.6153 / 0.680 |
| slide | 50000 | 0.6226 / 0.682 | 0.6226 / 0.682 | 0.6180 / 0.681 | 0.6155 / 0.680 |
| tta12 | 0 | 0.6501 / 0.665 | 0.6508 / 0.682 | 0.6559 / 0.682 | 0.6588 / 0.689 |
| tta12 | 2000 | 0.6503 / 0.682 | 0.6509 / 0.695 | 0.6561 / 0.695 | 0.6589 / 0.703 |
| tta12 | 5000 | 0.6498 / 0.679 | 0.6509 / 0.692 | 0.6560 / 0.692 | 0.6589 / 0.700 |
| tta12 | 10000 | 0.6496 / 0.685 | 0.6504 / 0.692 | 0.6556 / 0.693 | 0.6584 / 0.700 |
| tta12 | 20000 | 0.6506 / 0.693 | 0.6506 / 0.693 | 0.6558 / 0.693 | 0.6584 / 0.700 |
| tta12 | 50000 | 0.6500 / 0.693 | 0.6500 / 0.693 | 0.6561 / 0.693 | 0.6582 / 0.700 |

## E1. Pathology pre-training: H-optimus-0 vs DINOv2 ViT-g/14 (natural images)

Same timm architecture (vit_giant_patch14_reg4_dinov2), layers 9/19/29/39, UPerNet, week-4 recipe (6 epochs, encoder LR 5e-5, EMA, batch 8 x 2); tta, final.pt.

| Setting | seeds | mIoU (sd) | Other | Invasive | In situ | Normal | IS→Inv | JB mIoU / IS | RUMC mIoU / IS | TCGA mIoU / IS |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| H-optimus-0 (pathology, 500k+ WSIs) | 3 | 0.5921 (0.0126) | 0.816 | 0.693 | 0.176 | 0.684 | 0.587 | 0.584 / 0.000 | 0.698 / 0.556 | 0.515 / 0.024 |
| DINOv2 ViT-g/14 reg4 (natural images, LVD-142M) | 3 | 0.5378 (0.0093) | 0.808 | 0.661 | 0.101 | 0.581 | 0.617 | 0.548 / 0.000 | 0.587 / 0.274 | 0.479 / 0.060 |

Per seed: w_hopt0_e6_lr5e-05_base_sd42: 0.6026; w_hopt0_e6_lr5e-05_base_sd43: 0.5781; w_hopt0_e6_lr5e-05_base_sd44: 0.5955; a1_dinov2g_e6_lr5e-05_base_sd42: 0.5272; a1_dinov2g_e6_lr5e-05_base_sd43: 0.5422; a1_dinov2g_e6_lr5e-05_base_sd44: 0.5442

Differences of seed means (patient bootstrap 95% CI; a recipe change counts when the mIoU gain > 0.0134):

- **H-optimus-0 (pathology, 500k+ WSIs) - DINOv2 ViT-g/14 reg4 (natural images, LVD-142M)** (3 vs 3 seeds): mIoU +0.0542 (-0.0211 to +0.1127); IoU_0 +0.008 (-0.003 to +0.018), IoU_1 +0.032 (-0.002 to +0.080), IoU_2 +0.075 (-0.054 to +0.261), IoU_3 +0.103 (-0.152 to +0.262), insitu_as_invasive -0.030 (-0.216 to +0.091)

## E2. Decoder on UNI2-h

Week-4 UNI2-h recipe; only model.decoder changes; tta, final.pt. Read: UPerNet - no-PPM = what pyramid pooling (the DeepLabV3+/PSP idea) adds; no-PPM - MLP = what the FPN top-down pathway with 3x3 convs (the U-Net skip idea) adds.

| Setting | seeds | mIoU (sd) | Other | Invasive | In situ | Normal | IS→Inv | JB mIoU / IS | RUMC mIoU / IS | TCGA mIoU / IS |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| UPerNet (PPM + FPN, week 4) | 3 | 0.5916 (0.0228) | 0.810 | 0.684 | 0.192 | 0.680 | 0.548 | 0.708 / 0.370 | 0.672 / 0.516 | 0.497 / 0.012 |
| UPerNet without pyramid pooling | 3 | 0.6018 (0.0062) | 0.812 | 0.682 | 0.212 | 0.701 | 0.512 | 0.757 / 0.532 | 0.689 / 0.558 | 0.501 / 0.024 |
| SegFormer-style MLP head | 3 | 0.5918 (0.0131) | 0.812 | 0.678 | 0.183 | 0.694 | 0.530 | 0.743 / 0.476 | 0.667 / 0.502 | 0.507 / 0.019 |

Per seed: w_uni2h_e6_lr5e-05_base_sd42: 0.5818; w_uni2h_e6_lr5e-05_base_sd43: 0.6177; w_uni2h_e6_lr5e-05_base_sd44: 0.5753; a2_uni2h_e6_lr5e-05_noppm_sd42: 0.5978; a2_uni2h_e6_lr5e-05_noppm_sd43: 0.6089; a2_uni2h_e6_lr5e-05_noppm_sd44: 0.5987; a2_uni2h_e6_lr5e-05_mlp_sd42: 0.5876; a2_uni2h_e6_lr5e-05_mlp_sd43: 0.6065; a2_uni2h_e6_lr5e-05_mlp_sd44: 0.5812

Differences of seed means (patient bootstrap 95% CI; a recipe change counts when the mIoU gain > 0.0134):

- **UPerNet (PPM + FPN, week 4) - UPerNet without pyramid pooling** (3 vs 3 seeds): mIoU -0.0102 (-0.0237 to +0.0028); IoU_0 -0.001 (-0.004 to +0.001), IoU_1 +0.002 (-0.006 to +0.013), IoU_2 -0.020 (-0.066 to +0.009), IoU_3 -0.021 (-0.041 to +0.006), insitu_as_invasive +0.036 (+0.001 to +0.092)
- **UPerNet (PPM + FPN, week 4) - SegFormer-style MLP head** (3 vs 3 seeds): mIoU -0.0002 (-0.0158 to +0.0230); IoU_0 -0.002 (-0.004 to +0.001), IoU_1 +0.006 (-0.006 to +0.026), IoU_2 +0.009 (-0.034 to +0.071), IoU_3 -0.014 (-0.032 to +0.019), insitu_as_invasive +0.018 (-0.021 to +0.058)
- **UPerNet without pyramid pooling - SegFormer-style MLP head** (3 vs 3 seeds): mIoU +0.0100 (-0.0030 to +0.0248); IoU_0 -0.000 (-0.002 to +0.002), IoU_1 +0.004 (-0.002 to +0.014), IoU_2 +0.029 (-0.005 to +0.077), IoU_3 +0.007 (-0.016 to +0.029), insitu_as_invasive -0.018 (-0.057 to +0.012)

## SW. Subtype loss weights at 1024 px, single models

UNI2-h c1024 recipe + subtype loss (weight, In situ weight inside it); tta, final.pt.

| Setting | seeds | mIoU (sd) | Other | Invasive | In situ | Normal | IS→Inv | JB mIoU / IS | RUMC mIoU / IS | TCGA mIoU / IS |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.5, In situ x2 (week 6, ens_w6) | 3 | 0.5989 (0.0109) | 0.816 | 0.674 | 0.325 | 0.580 | 0.332 | 0.680 / 0.518 | 0.690 / 0.641 | 0.522 / 0.192 |
| 0.25, In situ x2 | 3 | 0.6004 (0.0071) | 0.817 | 0.679 | 0.316 | 0.590 | 0.366 | 0.679 / 0.513 | 0.689 / 0.621 | 0.515 / 0.174 |
| 1, In situ x2 | 3 | 0.6003 (0.0080) | 0.817 | 0.678 | 0.301 | 0.605 | 0.391 | 0.699 / 0.564 | 0.694 / 0.627 | 0.509 / 0.138 |
| 0.5, In situ x1 | 3 | 0.5989 (0.0015) | 0.817 | 0.679 | 0.288 | 0.611 | 0.406 | 0.702 / 0.559 | 0.695 / 0.628 | 0.500 / 0.122 |

Per seed: w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd42: 0.6090; w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd43: 0.5873; w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd44: 0.6004; w6_uni2h_e6_lr5e-05_c1024_subtype0.25w2_sd42: 0.5953; w6_uni2h_e6_lr5e-05_c1024_subtype0.25w2_sd43: 0.5973; w6_uni2h_e6_lr5e-05_c1024_subtype0.25w2_sd44: 0.6085; w6_uni2h_e6_lr5e-05_c1024_subtype1w2_sd42: 0.6001; w6_uni2h_e6_lr5e-05_c1024_subtype1w2_sd43: 0.5924; w6_uni2h_e6_lr5e-05_c1024_subtype1w2_sd44: 0.6085; w6_uni2h_e6_lr5e-05_c1024_subtype0.5w1_sd42: 0.5988; w6_uni2h_e6_lr5e-05_c1024_subtype0.5w1_sd43: 0.6005; w6_uni2h_e6_lr5e-05_c1024_subtype0.5w1_sd44: 0.5975

Differences of seed means (patient bootstrap 95% CI; a recipe change counts when the mIoU gain > 0.0134):

- **0.25, In situ x2 - 0.5, In situ x2 (week 6, ens_w6)** (3 vs 3 seeds): mIoU +0.0014 (-0.0100 to +0.0151); IoU_0 +0.001 (-0.000 to +0.003), IoU_1 +0.005 (-0.002 to +0.012), IoU_2 -0.010 (-0.033 to +0.032), IoU_3 +0.010 (-0.023 to +0.039), insitu_as_invasive +0.033 (+0.012 to +0.051)
- **1, In situ x2 - 0.5, In situ x2 (week 6, ens_w6)** (3 vs 3 seeds): mIoU +0.0014 (-0.0163 to +0.0232); IoU_0 +0.001 (-0.001 to +0.002), IoU_1 +0.004 (-0.004 to +0.011), IoU_2 -0.024 (-0.078 to +0.052), IoU_3 +0.025 (-0.002 to +0.052), insitu_as_invasive +0.058 (-0.003 to +0.119)
- **0.5, In situ x1 - 0.5, In situ x2 (week 6, ens_w6)** (3 vs 3 seeds): mIoU -0.0000 (-0.0201 to +0.0220); IoU_0 +0.001 (-0.001 to +0.004), IoU_1 +0.005 (-0.004 to +0.014), IoU_2 -0.037 (-0.091 to +0.032), IoU_3 +0.031 (-0.019 to +0.076), insitu_as_invasive +0.074 (+0.010 to +0.136)

### As the In situ source of the fusion (Δ vs ens_w6)

| Option | mIoU | Δ (95% CI) | Other | Invasive | In situ | Normal | IS→Inv | JB mIoU / IS | RUMC mIoU / IS | TCGA mIoU / IS |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.5, In situ x2 (week 6, ens_w6), a=0.25 | 0.6329 | -0.0220 (-0.0709 to +0.0276) | 0.817 | 0.695 | 0.256 | 0.765 | 0.499 | 0.795 / 0.687 | 0.733 / 0.604 | 0.518 / 0.022 |
| 0.5, In situ x2 (week 6, ens_w6), a=0.5 | 0.6386 | -0.0163 (-0.0604 to +0.0280) | 0.817 | 0.696 | 0.277 | 0.765 | 0.470 | 0.802 / 0.713 | 0.732 / 0.603 | 0.527 / 0.056 |
| 0.5, In situ x2 (week 6, ens_w6), a=0.75 | 0.6527 | -0.0022 (-0.0122 to +0.0087) | 0.817 | 0.696 | 0.334 | 0.765 | 0.374 | 0.799 / 0.701 | 0.732 / 0.603 | 0.556 / 0.172 |
| 0.5, In situ x2 (week 6, ens_w6), a=1.0 | 0.6549 |  | 0.816 | 0.694 | 0.344 | 0.765 | 0.345 | 0.794 / 0.686 | 0.732 / 0.602 | 0.562 / 0.198 |
| 0.25, In situ x2, a=0.25 | 0.6317 | -0.0232 (-0.0719 to +0.0263) | 0.817 | 0.695 | 0.251 | 0.765 | 0.504 | 0.795 / 0.686 | 0.730 / 0.596 | 0.517 / 0.018 |
| 0.25, In situ x2, a=0.5 | 0.6353 | -0.0196 (-0.0653 to +0.0266) | 0.817 | 0.695 | 0.264 | 0.765 | 0.487 | 0.800 / 0.705 | 0.730 / 0.595 | 0.522 / 0.039 |
| 0.25, In situ x2, a=0.75 | 0.6542 | -0.0008 (-0.0166 to +0.0202) | 0.817 | 0.699 | 0.337 | 0.765 | 0.387 | 0.795 / 0.689 | 0.730 / 0.595 | 0.556 / 0.169 |
| 0.25, In situ x2, a=1.0 | 0.6531 | -0.0019 (-0.0110 to +0.0082) | 0.816 | 0.696 | 0.336 | 0.765 | 0.369 | 0.787 / 0.662 | 0.729 / 0.594 | 0.558 / 0.181 |
| 1, In situ x2, a=0.25 | 0.6316 | -0.0234 (-0.0739 to +0.0270) | 0.817 | 0.695 | 0.250 | 0.765 | 0.505 | 0.795 / 0.685 | 0.732 / 0.604 | 0.516 / 0.014 |
| 1, In situ x2, a=0.5 | 0.6355 | -0.0195 (-0.0663 to +0.0280) | 0.817 | 0.695 | 0.265 | 0.765 | 0.487 | 0.800 / 0.704 | 0.732 / 0.603 | 0.522 / 0.036 |
| 1, In situ x2, a=0.75 | 0.6502 | -0.0047 (-0.0312 to +0.0263) | 0.817 | 0.699 | 0.321 | 0.765 | 0.414 | 0.798 / 0.699 | 0.732 / 0.602 | 0.547 / 0.134 |
| 1, In situ x2, a=1.0 | 0.6536 | -0.0013 (-0.0173 to +0.0186) | 0.816 | 0.698 | 0.335 | 0.765 | 0.386 | 0.789 / 0.667 | 0.732 / 0.602 | 0.555 / 0.167 |
| 0.5, In situ x1, a=0.25 | 0.6313 | -0.0236 (-0.0738 to +0.0268) | 0.817 | 0.694 | 0.250 | 0.765 | 0.506 | 0.795 / 0.686 | 0.731 / 0.600 | 0.516 / 0.014 |
| 0.5, In situ x1, a=0.5 | 0.6348 | -0.0201 (-0.0670 to +0.0271) | 0.817 | 0.695 | 0.263 | 0.765 | 0.490 | 0.801 / 0.707 | 0.731 / 0.600 | 0.521 / 0.033 |
| 0.5, In situ x1, a=0.75 | 0.6442 | -0.0108 (-0.0362 to +0.0142) | 0.817 | 0.695 | 0.300 | 0.765 | 0.427 | 0.797 / 0.696 | 0.731 / 0.600 | 0.541 / 0.112 |
| 0.5, In situ x1, a=1.0 | 0.6464 | -0.0085 (-0.0229 to +0.0030) | 0.816 | 0.693 | 0.311 | 0.765 | 0.394 | 0.789 / 0.669 | 0.731 / 0.599 | 0.548 / 0.145 |
| all 4 weights (12 runs), a=0.25 | 0.6319 | -0.0230 (-0.0728 to +0.0273) | 0.817 | 0.695 | 0.252 | 0.765 | 0.503 | 0.795 / 0.686 | 0.732 / 0.603 | 0.516 / 0.016 |
| all 4 weights (12 runs), a=0.5 | 0.6351 | -0.0198 (-0.0668 to +0.0277) | 0.817 | 0.695 | 0.264 | 0.765 | 0.488 | 0.801 / 0.707 | 0.732 / 0.603 | 0.521 / 0.034 |
| all 4 weights (12 runs), a=0.75 | 0.6549 | -0.0001 (-0.0175 to +0.0230) | 0.817 | 0.699 | 0.339 | 0.765 | 0.388 | 0.798 / 0.699 | 0.732 / 0.602 | 0.555 / 0.167 |
| all 4 weights (12 runs), a=1.0 | 0.6501 | -0.0048 (-0.0152 to +0.0047) | 0.816 | 0.694 | 0.325 | 0.765 | 0.379 | 0.789 / 0.670 | 0.732 / 0.602 | 0.553 / 0.164 |

Honest pick vs ens_w6 (source and a on half the patients, incl. ens_w4): gain -0.0066 ± 0.0164, ahead 1/20 (21 options); picks {'all 4 weights (12 runs), a=0.75': 4, '0.5, In situ x2 (week 6, ens_w6), a=1.0': 13, '0.5, In situ x2 (week 6, ens_w6), a=0.5': 1, '1, In situ x2, a=0.5': 1, '1, In situ x2, a=0.75': 1}

## PH. Phikon-v2 + UPerNet with the near-baseline recipe vs the control (B3 recipe)

t1_pfm_r0: Phikon-v2 ViT-L + UPerNet, 10 epochs, LR 2e-5, batch 8, no EMA, warm-up 200 steps (close to the B3 baseline's schedule). Control: SegFormer MiT-B2 with the B3 recipe. Both best.pt (best Validation epoch), plain, from the per-patch confusion matrices written in training.

| Setting | seed | mIoU | Other | Invasive | In situ | Normal | IS→Inv | JB mIoU / IS | RUMC mIoU / IS | TCGA mIoU / IS |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Phikon-v2 + UPerNet, near-baseline recipe (t1_pfm_r0) | 42 | 0.5219 | 0.798 | 0.671 | 0.079 | 0.540 | 0.660 | 0.613 / 0.160 | 0.530 / 0.162 | 0.425 / 0.029 |
| Phikon-v2 + UPerNet, near-baseline recipe (t1_pfm_r0) | 43 | 0.5141 | 0.817 | 0.670 | 0.051 | 0.519 | 0.666 | 0.558 / 0.000 | 0.504 / 0.126 | 0.435 / 0.025 |
| Phikon-v2 + UPerNet, near-baseline recipe (t1_pfm_r0) | 44 | 0.5131 | 0.792 | 0.659 | 0.128 | 0.474 | 0.560 | 0.554 / 0.044 | 0.502 / 0.149 | 0.411 / 0.129 |
| Phikon-v2 + UPerNet, near-baseline recipe (t1_pfm_r0), mean (sd) | | **0.5164** (0.0048) | | | | | |  |  |  |
| SegFormer MiT-B2, B3 recipe (control, t1_sf2_r0) | 42 | 0.4709 | 0.800 | 0.660 | 0.074 | 0.350 | 0.691 | 0.418 / 0.000 | 0.529 / 0.187 | 0.453 / 0.034 |
| SegFormer MiT-B2, B3 recipe (control, t1_sf2_r0) | 43 | 0.4659 | 0.796 | 0.640 | 0.108 | 0.320 | 0.623 | 0.440 / 0.000 | 0.523 / 0.245 | 0.455 / 0.073 |
| SegFormer MiT-B2, B3 recipe (control, t1_sf2_r0) | 44 | 0.4559 | 0.783 | 0.630 | 0.125 | 0.285 | 0.614 | 0.421 / 0.000 | 0.560 / 0.421 | 0.403 / 0.037 |
| SegFormer MiT-B2, B3 recipe (control, t1_sf2_r0), mean (sd) | | **0.4643** (0.0077) | | | | | |  |  |  |

- **Phikon-v2 + UPerNet, near-baseline recipe (t1_pfm_r0) − SegFormer MiT-B2, B3 recipe (control, t1_sf2_r0)**: mIoU +0.0521 (-0.0506 to +0.1415); IoU_0 +0.009 (-0.002 to +0.021), IoU_1 +0.023 (+0.006 to +0.040), IoU_2 -0.017 (-0.113 to +0.080), IoU_3 +0.193 (-0.222 to +0.521), insitu_as_invasive -0.014 (-0.164 to +0.140)
- Reproducibility: t1_pfm_r0 seed 42 retrained with today's code: 0.5245 (original 0.5219).

