# M1-M3 on the three baselines (Validation, best.pt, plain, 3 seeds)

Written by `scripts/ablation_table.py` from each track's `evaluate.py` JSON.

| Track (branch) | Change against its own baseline | Seeds | mIoU (sd) | Δ mIoU vs baseline | Seeds with CI > 0 | ≥ 0.0134? | Other | Invasive | In situ | Normal gland |
|---|---|--:|--:|--:|--:|:-:|--:|--:|--:|--:|
| **B1 U-Net R34** (`b1-experiments`) | baseline `u0 (30 epochs, CE)` | 3 | 0.442 | | | | 0.778 | 0.588 | 0.091 | 0.310 |
| | M1 + M2 + M3 (sampling, CE + Dice, HED + colour) (`uc2`) | 3 | 0.471 (0.005) | +0.029 | 0 of 3 | yes | 0.773 | 0.576 | 0.147 | 0.387 |
| **B2 DeepLabV3+ R34** (`b2-experiments`) | baseline `b2_base` | 3 | 0.433 | | | | 0.767 | 0.608 | 0.081 | 0.274 |
| | M1 class-aware sampling (`b2_m1_samp`) | 3 | 0.456 (0.019) | +0.023 | 2 of 3 | yes | 0.774 | 0.573 | 0.127 | 0.348 |
| | M2 CE + Dice (`b2_m2_dice`) | 3 | 0.443 (0.003) | +0.010 | 0 of 3 | no | 0.775 | 0.584 | 0.119 | 0.292 |
| | M3 HED + colour augmentation (`b2_m3_hed`) | 3 | 0.454 (0.020) | +0.021 | 1 of 3 | yes | 0.777 | 0.591 | 0.105 | 0.342 |
| | M1 + M3 (`b2_m13_samp_hed`) | 3 | 0.481 (0.011) | +0.049 | 1 of 3 | yes | 0.770 | 0.550 | 0.122 | 0.484 |
| | M1 + M2 + M3 (`b2_m13_dice`) | 3 | 0.472 (0.009) | +0.039 | 2 of 3 | yes | 0.770 | 0.576 | 0.147 | 0.394 |
| **B3 SegFormer MiT-B2** (`exp/b3-mods-v2`) | baseline `v2_b3` | 3 | 0.462 | | | | 0.802 | 0.634 | 0.103 | 0.308 |
| | M1 class-aware sampling (`v2_b3_m1_sampling`) | 3 | 0.479 (0.020) | +0.017 | 0 of 3 | yes | 0.801 | 0.624 | 0.114 | 0.376 |
| | M2 CE + Dice (`v2_b3_m2_ce_dice`) | 3 | 0.481 (0.018) | +0.019 | 1 of 3 | yes | 0.798 | 0.649 | 0.150 | 0.325 |
| | M3 HED augmentation (`v2_b3_m3_hed`) | 3 | 0.483 (0.002) | +0.021 | 0 of 3 | yes | 0.799 | 0.643 | 0.141 | 0.348 |
| | M2 + M3 (`v2_b3_m2m3_ce_dice_hed`) | 3 | 0.484 (0.018) | +0.022 | 1 of 3 | yes | 0.801 | 0.638 | 0.147 | 0.348 |
| | M1 + M3 (`v2_b3_m1m3_sampling_hed`) | 3 | 0.473 (0.015) | +0.012 | 0 of 3 | no | 0.796 | 0.629 | 0.113 | 0.356 |
| | M1 + M3, B2 settings (`v2_b3_m1m3_b2recipe`) | 3 | 0.514 (0.021) | +0.052 | 0 of 3 | yes | 0.796 | 0.622 | 0.160 | 0.479 |
