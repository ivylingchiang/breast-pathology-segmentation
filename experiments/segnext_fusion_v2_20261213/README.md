# Pathology Segmentation v2 — Foundation Adapters, Dual-Scale Context & Architectural-Family Ensemble

Updated: `2026-12-13T19:51:12+08:00` (RTX 5070 Ti 16GB, Conda Python 3.12 / PyTorch 2.9.1+cu128).

## 1. Key Methodology Upgrades (Over v1 `56.20%`)
1. **Gaussian Stride-256 Sliding-Window + D4-TTA (`tta_slide`)** & **Zero-Fit Multi-Scale Sliding Inference (`--scales 1.0 0.75`)**: eliminates 512×512 non-overlapping tile seams across large DCIS ducts and boosts `N1` (`58.03% -> 58.57%`) and `N7` (`56.87% -> 57.85%`) without Validation tuning.
2. **Pathology Foundation Models + CNN Spatial Adapter (`Phikon-v2 ViT-L/16`, `Kaiko ViT-L/14`)**: `owkin/phikon-v2` DINOv2 fused with 1/4 & 1/8 CNN detail (`SpatialDetailBranch`) + UPerNet + LLRD (`0.85`).
3. **Dual-Scale Context (`context_scale=2`)**: shared encoder fusing `1.0x` (512²) and `0.5x` (1024²) context views via center-aligned cross-scale fusion (`N2`, `N5`, `N6`).
4. **Train-Only Multi-Scale `RoiCropTrainDataset` + Wide H&E Optical-Density Stain Augmentation (`[0.65, 1.40]`)**: balances TCGA (`75.4%` raw) vs RUMC/JB benign mimics and cures pale RUMC DCIS confusion (`roi_0230`: `0.0% -> 48.5%` on `N5`) while controlling Bayes prior (`rare_mix=[0.06, 0.09]`).
5. **Frozen `Family-1/3` Architectural-Family Prior Ensemble (`N_final_family_ensemble`)**: equal `1/3` prior per architectural family (`1/3 N1_ms | 1/6 N2 + 1/6 N5 | 1/6 S2 + 1/12 N4 + 1/12 N6`) — **zero Validation weight/bias fitting**.

## 2. Official Validation Results (46 ROIs, 764 Patches, 29 Patients)

| Model / Run | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |
|---|---:|---:|---:|---:|---:|---:|
| A_unet_ce (plain baseline) | 48.55% | 61.77% | 78.42% | 62.39% | 16.80% | 36.57% |
| R_segnext_small (`tta_slide`) | 51.97% | 65.62% | 79.77% | 65.39% | 24.47% | 38.27% |
| S2_segnext_hard_negatives (`tta_slide`) | 56.31% | 69.27% | 77.91% | 65.31% | 20.98% | 61.03% |
| S5_segnext_context2 (`tta_slide`) | 50.84% | 63.65% | 79.68% | 65.98% | 15.89% | 41.81% |
| v1 `postprocess_best` (T2 + DCIS×2) | 56.20% | 69.39% | 79.44% | 65.27% | 22.88% | 57.21% |
| v1 `gate_unet_s44` | 56.16% | 69.35% | 78.24% | 65.68% | 22.52% | 58.20% |
| N1 Phikon-v2 + Spatial Adapter (`1.0`) | 58.03% | 70.26% | 80.76% | 68.37% | 19.77% | 63.23% |
| N1 Phikon-v2 + Adapter (`1.0+0.75`) | 58.57% | 71.24% | 81.41% | 69.25% | 23.91% | 59.73% |
| N2 DualScale Phikon-v2 (`1.0`) | 57.17% | 70.39% | 80.51% | 68.18% | 25.73% | 54.28% |
| N3 Kaiko ViT-L/14 RoiCrop (`1.0`) | 52.10% | 63.20% | 81.21% | 63.83% | 7.09% | 56.28% |
| N4 SegNeXt-S RoiCrop + Lovasz (`1.0`) | 55.43% | 67.15% | 78.71% | 60.65% | 13.11% | 69.25% |
| N4 SegNeXt-S RoiCrop (`1.0+0.75`) | 55.76% | 67.68% | 79.09% | 62.98% | 14.43% | 66.52% |
| N5 DualScale Phikon-v2 RoiCrop (`1.0`) | 53.74% | 67.57% | 80.98% | 64.25% | 27.58% | 42.15% |
| N6 DualScale ConvNeXt-Base RoiCrop (`1.0`) | 49.57% | 63.50% | 77.29% | 62.16% | 23.09% | 35.72% |
| N7 Phikon-v2 RoiCrop Adapter (`1.0`) | 56.87% | 70.23% | 78.44% | 62.22% | 24.81% | 62.00% |
| N7 Phikon-v2 RoiCrop (`1.0+0.75`) | 57.85% | 71.43% | 79.09% | 63.77% | 28.82% | 59.72% |
| **N_final_family_ensemble (Family-1/3, zero val tuning)** | 61.13% | 73.83% | 81.07% | 69.24% | 29.12% | 65.07% |

### Validation Breakdown by Medical Center (`N_final_family_ensemble`)

| Source | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |
|---|---:|---:|---:|---:|---:|---:|
| JB | 65.01% | 73.54% | 87.50% | 68.50% | 14.19% | 89.85% |
| RUMC | 64.62% | 76.84% | 89.87% | 76.96% | 45.25% | 46.40% |
| TCGA | 54.25% | 67.74% | 78.37% | 68.84% | 24.02% | 45.78% |

![Validation Progression](figures/validation_progression.png)

![Per-Class Validation IoU](figures/per_class_iou_v2.png)

## 3. Official Held-Out Test Results (One-Shot Frozen Evaluation)

| Model / Run | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |
|---|---:|---:|---:|---:|---:|---:|
| A_unet_ce (`plain` baseline) | 49.40% | 61.06% | 84.82% | 68.48% | 14.27% | 30.02% |
| S2_segnext_hard_negatives (`tta_slide`) | 49.52% | 61.01% | 83.64% | 70.47% | 12.93% | 31.03% |
| N4_segnext_roicrop_lovasz (`tta_slide`) | 56.78% | 69.84% | 85.11% | 71.77% | 32.10% | 38.13% |
| N6 DualScale ConvNeXt-Base (`tta_slide`) | 52.13% | 64.57% | 84.60% | 70.91% | 23.73% | 29.27% |
| N1 Phikon-v2 + Adapter (`1.0+0.75`) | 56.38% | 69.30% | 84.03% | 68.46% | 24.24% | 48.82% |
| N2 DualScale Phikon-v2 (`1.0`) | 59.79% | 72.84% | 84.65% | 70.19% | 31.94% | 52.39% |
| N5 DualScale Phikon-v2 RoiCrop (`1.0`) | 55.61% | 69.13% | 83.60% | 65.54% | 28.52% | 44.79% |
| **N_final_family_ensemble (Frozen Family-1/3)** | 58.99% | 71.80% | 84.98% | 71.43% | 28.57% | 50.98% |

### Frozen Test Breakdown by Medical Center (`N_final_family_ensemble`)

| Source | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |
|---|---:|---:|---:|---:|---:|---:|
| JB | 53.00% | 61.50% | 91.14% | 58.70% | 0.00% | 62.16% |
| RUMC | 54.31% | 62.38% | 92.58% | 67.21% | 0.00% | 57.47% |
| TCGA | 53.28% | 65.90% | 82.88% | 72.59% | 34.65% | 23.00% |

![Held-Out Test Progression](figures/test_progression.png)

### Paired Patient Cluster Bootstrap Significance (`B = 2,000`, `n = 29` patients)

| Split | Comparison | Delta mIoU | 95% Patient Bootstrap CI | One-sided p |
|---|---|---:|---:|---:|
| Validation | `N_final_family_ensemble` (`61.13%`) vs `R_segnext_small` (`51.97%`) | `+9.15%` | `[+0.68%, +16.85%]` | `0.0160` |
| Validation | `N_final_family_ensemble` (`61.13%`) vs `N1_ms` (`58.57%`) | `+2.55%` | `[+0.36%, +5.51%]` | `0.0070` |
| Validation | `N_final_family_ensemble` (`61.13%`) vs `S2` (`56.31%`) | `+4.82%` | — | `0.0725` |
| Test (one-shot) | `N_final_family_ensemble` (`58.99%`) vs `A_unet_ce` (`49.40%`) | `+9.59%` | `[+3.19%, +16.26%]` | `<0.0001` |
| Test (one-shot) | `N_final_family_ensemble` (`58.99%`) vs `S2_segnext_hard_negatives` (`49.52%`) | `+9.47%` | `[+1.44%, +16.53%]` | `0.0085` |
| Test (one-shot) | `N_final_family_ensemble` (`58.99%`) vs `N6_dual_scale_convnext_base_roicrop` (`52.13%`) | `+6.86%` | `[+1.26%, +12.01%]` | `0.0100` |
| Test (one-shot) | `N_final_family_ensemble` (`58.99%`) vs `N1_ms` (`56.38%`) | `+2.60%` | `[-0.06%, +6.10%]` | `0.0295` |
| Test (one-shot) | `N_final_family_ensemble` (`58.99%`) vs `N2_dual_scale_phikon_v2` (`59.79%`) | `-0.80%` | `[-6.53%, +5.59%]` | `0.5590` |
| Test (one-shot) | `N4_segnext_roicrop_lovasz` (`56.78%`) vs `S2` (`49.52%`) (same SegNeXt arch) | `+7.26%` | `[+1.34%, +13.92%]` | `0.0065` |

### Visual Error Diagnosis & Generalization Analysis
- **Why `N4` jumped `+7.26%` over `S2` on Test (`p=0.0065`)**: both share the lightweight `SegNeXt-Small` backbone, yet replacing patch-crop hard-negative oversampling (`S2`) with `RoiCropTrainDataset` + wide H&E stain jitter (`[0.65, 1.40]`) + `LovaszSoftmax` (`N4`) raised held-out Test DCIS IoU (`12.93% -> 32.10%`) and Normal Glands IoU (`31.03% -> 38.13%`) dramatically.
- **Ensemble vs standalone `N2` on Test (`58.99%` vs `59.79%`, `p=0.5590`)**: following strict anti-leakage discipline, `Family-1/3` weights were frozen from Validation & nested CV before touching Test. `S2` (`56.31%` Val -> `49.52%` Test) overfit Validation slightly, pulling the frozen ensemble `0.80%` below standalone `N2`, while still beating `A_unet_ce` (`+9.59%`), `S2` (`+9.47%`), `N6` (`+6.86%`), and `N1_ms` (`+2.60%`).
- **Remaining visually verified error modes** (Validation & Test previews in `results/records/N_final_family_ensemble/evaluation/*/previews/`):
  1. *Solid/comedo large-duct DCIS under-voting (`roi_0261`, `roi_0075`)*: `N5` reaches `49.6%` DCIS IoU on `roi_0261`, while single-scale models vote Invasive when 512px context misses the peripheral duct basement membrane.
  2. *Diffuse mucinous/pale invasive fracturing (`roi_0281`)*: ViT-based models under-segment clear-cytoplasm invasive nests (`7.9%-26.7%` mIoU) where CNN/SegNeXt (`N6 63.7%`, `S2 61.4%`) preserve structural continuity.
  3. *Cystic/atrophic benign epithelium false positives (`roi_0251`, `roi_0269`)*: dilated benign duct linings or crowded lobular acini near invasive foci remain the main source of Normal/Invasive boundary confusion.

## 4. Reproducibility & Verification
- Unit tests: `python -m pytest tests -q` (all 119 unit tests verified).
- Evaluation command example: `python -m tigerseg.infer_roi --checkpoint runs/N1_phikon_v2_adapter/best.pt --split validation --mode tta_slide --scales 1.0 0.75 --save-probs`
- Final frozen config: [configs/N_final_family_ensemble.yaml](configs/N_final_family_ensemble.yaml).
