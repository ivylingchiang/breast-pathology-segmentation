# Breast Cancer Pathology Segmentation (4-class)

## RTX 5070 Ti experiment release — `v2` (`2026-12-13T19:51:12+08:00`)

The synchronized release snapshot is in [experiments/segnext_fusion_v2_20261213](experiments/segnext_fusion_v2_20261213/README.md).
Dataset images (`Tiger/`), probability caches (`*.npy`), and large checkpoints (`*.pt`) stay local outside Git.

**Current Best Frozen System (`N_final_family_ensemble`, zero Validation parameter fitting)**:
- **Official Validation**: **mIoU = 61.13%**, **Macro Dice = 73.83%** (`46` ROIs, `764` patches, `29` patients)
- **Official Held-Out Test (one-shot frozen)**: **mIoU = 58.99%**, **Macro Dice = 71.80%** (`43` ROIs, `766` patches, `29` patients)

## Validation Summary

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

## Held-Out Test Summary (One-Shot Frozen)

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

## Dataset Split

| Split | Patients | ROIs | Patches |
|---|---:|---:|---:|
| Train | 137 | 199 | 3,583 |
| Validation | 29 | 46 | 764 |
| Test | 29 | 43 | 766 |

Classes: `0=Other`, `1=Invasive tumor`, `2=In-situ carcinoma (DCIS)`, `3=Normal glands`, `255=Ignore`.
