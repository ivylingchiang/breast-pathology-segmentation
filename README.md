# Breast Cancer Pathology Segmentation (4-class)

## RTX 5070 Ti experiment release — `v3` (`2026-12-14T12:32:14+08:00`)

The synchronized release snapshot is in [experiments/segnext_fusion_v3_20261214](experiments/segnext_fusion_v3_20261214/README.md).
Dataset images (`Tiger/`), probability caches (`*.npy`), and large checkpoints (`*.pt`) stay local outside Git.

**Current Frozen Ensemble (`N_final_v3_ensemble`, Equal-`1/7` Blend, zero Validation parameter fitting)**:
- **Official Validation**: **mIoU = 62.84%**, **Macro Dice = 75.83%** (`46` ROIs, `764` patches, `29` patients; Val Nested 5-Fold OOF `60.97%`)
- **Official Held-Out Test (one-shot frozen ensemble)**: **mIoU = 59.55%**, **Macro Dice = 72.56%** (`43` ROIs, `766` patches, `29` patients)
- **Best Single Model Held-Out Test (`N8_midnight_518_roicrop_hier`, `tta_slide_ms`)**: **mIoU = 62.05%**, **Macro Dice = 74.87%** (Val `57.49%` / `71.30%`)

## Validation Summary

| Model / Run | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |
|---|---:|---:|---:|---:|---:|---:|
| A_unet_ce (plain baseline) | 48.55% | 61.77% | 78.42% | 62.39% | 16.80% | 36.57% |
| R_segnext_small (`tta_slide`) | 51.97% | 65.62% | 79.77% | 65.39% | 24.47% | 38.27% |
| S2_segnext_hard_negatives (`tta_slide`) | 56.31% | 69.27% | 77.91% | 65.31% | 20.98% | 61.03% |
| S5_segnext_context2 (`tta_slide`) | 50.84% | 63.65% | 79.68% | 65.98% | 15.89% | 41.81% |
| v1 `postprocess_best` (T2 + DCIS×2) | 56.20% | 69.39% | 79.44% | 65.27% | 22.88% | 57.21% |
| N1 Phikon-v2 + Spatial Adapter (`1.0+0.75`) | 58.57% | 71.24% | 81.41% | 69.25% | 23.91% | 59.73% |
| N2 DualScale Phikon-v2 (`1.0`) | 57.17% | 70.39% | 80.51% | 68.18% | 25.73% | 54.28% |
| N2 DualScale Phikon-v2 (`1.0+0.75`) | 57.91% | 71.35% | 81.04% | 69.08% | 29.96% | 51.58% |
| N3 Kaiko ViT-L/14 RoiCrop (`1.0`) | 52.10% | 63.20% | 81.21% | 63.83% | 7.09% | 56.28% |
| N4 SegNeXt-S RoiCrop (`1.0+0.75`) | 55.76% | 67.68% | 79.09% | 62.98% | 14.43% | 66.52% |
| N5 DualScale Phikon-v2 RoiCrop (`1.0+0.75`) | 54.17% | 68.02% | 81.10% | 64.33% | 28.38% | 42.89% |
| N6 DualScale ConvNeXt-Base RoiCrop (`1.0`) | 49.57% | 63.50% | 77.29% | 62.16% | 23.09% | 35.72% |
| N7 Phikon-v2 RoiCrop (`1.0+0.75`) | 57.85% | 71.43% | 79.09% | 63.77% | 28.82% | 59.72% |
| v2 `N_final_family_ensemble` (Family-1/3) | 61.13% | 73.83% | 81.07% | 69.24% | 29.12% | 65.07% |
| N8 Midnight-12k 518px + Hier/Boundary (`1.0`) | 56.57% | 70.32% | 80.76% | 69.37% | 33.85% | 42.29% |
| N8 Midnight-12k 518px + Hier/Boundary (`1.0+0.75`) | 57.49% | 71.30% | 80.61% | 69.84% | 37.08% | 42.44% |
| N9 Tri-Scale `[1,2,4]` Phikon-v2 + Hier (`1.0+0.75`) | 56.69% | 69.13% | 80.86% | 68.89% | 19.23% | 57.80% |
| N10 Kaiko ViT-B/8 + Hier/Boundary (`1.0`) | 58.44% | 72.41% | 77.72% | 66.59% | 34.48% | 54.99% |
| N10 Kaiko ViT-B/8 + Hier/Boundary (`1.0+0.75`) | 59.64% | 73.50% | 78.97% | 68.62% | 38.18% | 52.78% |
| N11 DualScale Kaiko ViT-B/8 + Hier (`1.0`) | 56.50% | 69.98% | 81.51% | 66.28% | 27.32% | 50.90% |
| N11 DualScale Kaiko ViT-B/8 + Hier (`1.0+0.75`) | 57.76% | 71.28% | 81.55% | 66.98% | 30.13% | 52.38% |
| N12 ConvNeXt-Large CLIP + Hier (`1.0+0.75`) | 52.58% | 65.43% | 79.90% | 57.91% | 15.65% | 56.87% |
| N13 SegNeXt-S + Hier/Boundary (`1.0+0.75`) | 54.04% | 66.68% | 80.63% | 66.45% | 17.12% | 51.95% |
| **N_final_v3_ensemble (Frozen Equal-1/7 Blend, zero val tuning)** | 62.84% | 75.83% | 81.42% | 70.22% | 36.81% | 62.90% |

## Held-Out Test Summary (One-Shot Frozen)

| Model / Run | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |
|---|---:|---:|---:|---:|---:|---:|
| A_unet_ce (`plain` baseline) | 49.40% | 61.06% | 84.82% | 68.48% | 14.27% | 30.02% |
| S2_segnext_hard_negatives (`tta_slide`) | 49.52% | 61.01% | 83.64% | 70.47% | 12.93% | 31.03% |
| N12 ConvNeXt-Large CLIP (`1.0+0.75`) | 48.91% | 61.44% | 85.08% | 59.20% | 15.09% | 36.28% |
| N6 DualScale ConvNeXt-Base (`tta_slide`) | 52.13% | 64.57% | 84.60% | 70.91% | 23.73% | 29.27% |
| N5 DualScale Phikon-v2 RoiCrop (`1.0+0.75`) | 54.42% | 67.97% | 83.57% | 64.56% | 27.68% | 41.85% |
| N1 Phikon-v2 + Adapter (`1.0+0.75`) | 56.38% | 69.30% | 84.03% | 68.46% | 24.24% | 48.82% |
| N4 SegNeXt-S RoiCrop (`tta_slide`) | 56.78% | 69.84% | 85.11% | 71.77% | 32.10% | 38.13% |
| N11 DualScale Kaiko ViT-B/8 (`1.0+0.75`) | 58.89% | 72.37% | 83.91% | 69.61% | 44.86% | 37.19% |
| N10 Kaiko ViT-B/8 (`1.0+0.75`) | 59.48% | 72.87% | 84.09% | 70.22% | 37.19% | 46.41% |
| N2 DualScale Phikon-v2 (`1.0`) | 59.79% | 72.84% | 84.65% | 70.19% | 31.94% | 52.39% |
| v2 `N_final_family_ensemble` (Frozen Family-1/3) | 58.99% | 71.80% | 84.98% | 71.43% | 28.57% | 50.98% |
| **N_final_v3_ensemble (Frozen Equal-1/7 Blend)** | 59.55% | 72.56% | 85.55% | 72.19% | 33.86% | 46.61% |
| **N8 Midnight-12k 518px (`1.0+0.75`, single model)** | 62.05% | 74.87% | 85.11% | 71.77% | 35.30% | 56.00% |

### Frozen Test Breakdown by Medical Center (`N_final_v3_ensemble`)

| Source | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |
|---|---:|---:|---:|---:|---:|---:|
| JB | 55.10% | 63.00% | 92.26% | 59.67% | 0.00% | 68.45% |
| RUMC | 50.29% | 58.95% | 92.60% | 64.35% | 0.00% | 44.21% |
| TCGA | 54.54% | 66.79% | 83.43% | 73.68% | 41.50% | 19.53% |

### Frozen Test Breakdown by Medical Center (`N8_midnight_518_roicrop_hier` (`tta_slide_ms`))

| Source | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |
|---|---:|---:|---:|---:|---:|---:|
| JB | 50.95% | 59.72% | 92.10% | 50.31% | 0.00% | 61.37% |
| RUMC | 55.21% | 63.12% | 91.17% | 69.79% | 0.00% | 59.88% |
| TCGA | 58.82% | 71.95% | 83.12% | 73.10% | 46.68% | 32.38% |

## Dataset Split

| Split | Patients | ROIs | Patches |
|---|---:|---:|---:|
| Train | 137 | 199 | 3,583 |
| Validation | 29 | 46 | 764 |
| Test | 29 | 43 | 766 |

Classes: `0=Other`, `1=Invasive tumor`, `2=In-situ carcinoma (DCIS)`, `3=Normal glands`, `255=Ignore`.
