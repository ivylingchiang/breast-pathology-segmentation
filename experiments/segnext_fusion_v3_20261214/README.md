# Breast Cancer Pathology Segmentation v3 — Midnight-518, Kaiko ViT-B/8, Hierarchical/Boundary Losses & Equal-7 Ensemble

Updated: `2026-12-18T10:44:24+08:00` (RTX 5070 Ti 16GB, Conda Python 3.12 / PyTorch 2.9.1+cu128).

## 1. Key Methodology Upgrades in v3 (Over v1 `56.20%` and v2 `61.13%` Val / `58.99%` Test)
1. **Open-Weight TCGA/H&E Pathology Foundation Models (`kaiko-ai/midnight`, `Kaiko ViT-B/8`) + `ConvNeXt-Large CLIP`**: added `kaiko-ai/midnight` (`ViT-g/14` @ `518px`, `dim=1536`, SwiGLU, top 10/40 blocks unfrozen — **`N8`**), `Kaiko ViT-B/8` (`1/8` dense `64×64` token pyramid — **`N10`** single-scale best Val `59.64%` and **`N11`** dual-scale `44.86%` Test DCIS IoU), and `ConvNeXt-Large CLIP` (`N12`).
2. **Pathology Hierarchical Tree Loss + Safe 5×5-Eroded Boundary Contour Loss ([tigerseg/objectives.py](tigerseg/objectives.py))**: supervises Epithelial-vs-Other BCE, Benign-Gland-vs-Neoplastic BCE, conditional masked `DCIS vs Invasive` focal BCE (`dcis_pos_weight`), and `5×5`-eroded valid boundary Dice+L1 (`hier_weight=0.20, boundary_weight=0.10`).
3. **Multi-FOV Context (`context_scales=[1, 2, 4]`, `N9`) & Memory-Safe Streaming Ensemble Engine ([tigerseg/prob_ensemble.py](tigerseg/prob_ensemble.py))**: `np.load(..., mmap_mode='r')` + `uint8` targets/argmax (`191 MB` vs `1.53 GB` FP64) + `chunk_size=16` ROI-by-ROI evaluation prevented host RAM OOM (verified at `2.4 GiB` peak RSS across full Test bootstrap).
4. **Frozen Equal-Weight `1/7` Multi-Architecture Ensemble (`N_final_v3_ensemble`, [configs/N_final_v3_ensemble.yaml](configs/N_final_v3_ensemble.yaml))**: uniform `1/7` linear probability average across 7 models from 4 encoder families (`N11_ms`, `N8_ms`, `N1_ms`, `N5_ms`, `N4`, `N6`, `N12_ms`) — **zero Validation weight or threshold fitting** (Nested 5-fold Patient CV over zero-fit priors: OOF `60.97%` mIoU / `74.24%` Dice).


## 1.5 Architecture Diagrams & Ensemble Composition

![Model Architecture Overview](figures/architecture_overview.png)

### `N10_kaiko_vitb8_roicrop_hier` (Best Single Val Model: `59.64%` mIoU, `94.7M` Params)
- **High-Density `1/8` Token Grid**: `Kaiko ViT-B/8` (`patch=8`, `dim=768`, `12` blocks) produces `64×64 = 4,096` spatial tokens at `512×512` (4× denser than `ViT-L/16`). Multi-layer `[2, 5, 8, 11]` features build the `[1/4, 1/8, 1/16, 1/32]` `_ViTPyramidHead` (`256ch`).
- **Parallel CNN Spatial Adapter (`SpatialDetailBranch`)**: Extracts crisp `1/4` (`64ch -> 256ch`) and `1/8` (`128ch -> 256ch`) CNN features directly from RGB and fuses them into ViT pyramid levels `0` and `1` via learnable channel gates `gamma4`, `gamma8` (`init=0.2`), then decodes via `UPerNetDecoder` (`256ch`).

### `N_final_v3_ensemble` (4 Architectural Families, 7 Models = `2,193.6M` Total Params, Equal `1/7` Blend)

| Family | Member | Architecture & Pretraining | Params (Total / Trainable) | Loss / Context | Inference (`stride=256`) |
|---|---|---|---:|---|---|
| 1. High-Res / Giant ViT | `N11` ([YAML](configs/N11_dual_scale_kaiko_vitb8_roicrop_hier.yaml)) | Dual-Scale `Kaiko ViT-B/8` + `SpatialDetailBranch` + `UPerNet` | `96.3M / 96.3M` | `context_scale=2`, Hier `0.15` + Bnd `0.10` | `tta_slide (1.0 + 0.75)` |
| 1. High-Res / Giant ViT | `N8` ([YAML](configs/N8_midnight_518_roicrop_hier.yaml)) | `kaiko-ai/midnight` `ViT-g/14` (freeze 30/40) + Adapter + `UPerNet` | `1,146.7M / 293.6M` | `RoiCrop`, Hier `0.20` + Bnd `0.15` | `tta_slide (1.0 + 0.75)` |
| 2. `Phikon-v2` ViT-L/16 | `N1` ([YAML](configs/N1_phikon_v2_adapter.yaml)) | `owkin/phikon-v2` + `SpatialDetailBranch` + `UPerNet` | `313.1M / 313.1M` | `ce_dice_lovasz`, `stain_augment` | `tta_slide (1.0 + 0.75)` |
| 2. `Phikon-v2` ViT-L/16 | `N5` ([YAML](configs/N5_dual_scale_phikon_v2_roicrop.yaml)) | Dual-Scale `owkin/phikon-v2` (freeze 4/24) + Adapter + `UPerNet` | `314.9M / 263.5M` | `context_scale=2`, `RoiCrop`, Wide H&E | `tta_slide (1.0 + 0.75)` |
| 3. Strip-Attention CNN | `N4` ([YAML](configs/N4_segnext_roicrop_lovasz.yaml)) | OpenMMLab `MSCAN-S` + `LightHamHead` (`NMF2D` rank-16) | `13.9M / 13.9M` | `RoiCrop`, `ce_dice_lovasz` | `tta_slide (1.0)` |
| 4. Large-Kernel CNN | `N6` ([YAML](configs/N6_dual_scale_convnext_base_roicrop.yaml)) | Dual-Scale `ConvNeXt-Base` (`IN-22k`) + `UPerNet` | `100.5M / 100.5M` | `context_scale=2`, `RoiCrop` | `tta_slide (1.0)` |
| 4. Large-Kernel CNN | `N12` ([YAML](configs/N12_convnext_large_clip_roicrop_hier.yaml)) | `ConvNeXt-Large CLIP` (`LAION-2B+IN12k`) + `UPerNet` | `208.2M / 208.2M` | `RoiCrop [0.85..1.35]`, Hier `0.20` + Bnd `0.15` | `tta_slide (1.0 + 0.75)` |

## 2. Official Validation Results (46 ROIs, 764 Patches, 29 Patients)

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

### Validation Breakdown by Medical Center (`N_final_v3_ensemble`)

| Source | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |
|---|---:|---:|---:|---:|---:|---:|
| JB | 64.44% | 73.29% | 87.27% | 67.64% | 14.62% | 88.22% |
| RUMC | 62.09% | 74.55% | 88.85% | 75.92% | 39.35% | 44.23% |
| TCGA | 58.01% | 71.95% | 79.08% | 70.10% | 38.46% | 44.42% |

![Validation Progression](figures/validation_progression.png)

![Per-Class Validation IoU](figures/per_class_iou_v3.png)

![Training Convergence & Model Footprint](figures/training_dynamics.png)

## 3. Official Held-Out Test Results & Cross-Branch Comparison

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

![Held-Out Test Progression](figures/test_progression.png)

![Cross-Branch Repository Comparison](figures/branch_comparison.png)

![Confusion Matrix & Hospital Domain Breakdown](figures/confusion_and_sources.png)

### Paired Patient Cluster Bootstrap Significance (`B = 2,000`, `n = 29` patients)

| Split | Comparison | Delta mIoU | 95% Patient Bootstrap CI | One-sided p | Delta Dice |
|---|---|---:|---:|---:|---:|
| Validation | `N_final_v3_ensemble` (`62.84%`) vs `R_segnext_small` (`51.97%`) | `+10.87%` | — | `0.0120` | — |
| Validation | `N_final_v3_ensemble` (`62.84%`) vs `S2` (`56.31%`) | `+6.53%` | — | `0.0470` | — |
| Validation | `N_final_v3_ensemble` (`62.84%`) vs `N1_ms` (`58.57%`) | `+4.26%` | — | `0.0360` | — |
| Validation | `N_final_v3_ensemble` (`62.84%`) vs `N10_ms` (`59.64%`) | `+3.20%` | — | `0.0475` | — |
| Validation | `N_final_v3_ensemble` (`62.84%`) vs `v2` (`61.13%`) | `+1.71%` | — | `0.2170` | `+2.00%` |
| Test (one-shot) | `N_final_v3_ensemble` (`59.55%`) vs `A_unet_ce` (`49.40%`) | `+10.16%` | `[+3.28%, +17.26%]` | `0.0005` | `+11.50%` |
| Test (one-shot) | `N_final_v3_ensemble` (`59.55%`) vs `S2` (`49.52%`) | `+10.04%` | `[+2.03%, +16.99%]` | `0.0040` | `+11.55%` |
| Test (one-shot) | `N_final_v3_ensemble` (`59.55%`) vs `N1_ms` (`56.38%`) | `+3.17%` | `[-1.27%, +8.74%]` | `0.0825` | `+3.26%` |
| Test (one-shot) | `N_final_v3_ensemble` (`59.55%`) vs `v2` (`58.99%`) | `+0.56%` | `[-1.96%, +3.82%]` | `0.3480` | `+0.76%` |
| Test (one-shot) | `N8_midnight_518_roicrop_hier` (`62.05%`) vs `A_unet_ce` (`49.40%`) | `+12.65%` | `[+4.19%, +21.47%]` | `0.0000` | `+13.81%` |
| Test (one-shot) | `N8_midnight_518_roicrop_hier` (`62.05%`) vs `S2` (`49.52%`) | `+12.53%` | `[+2.25%, +21.30%]` | `0.0075` | `+13.87%` |
| Test (one-shot) | `N8_midnight_518_roicrop_hier` (`62.05%`) vs `v2` (`58.99%`) | `+3.06%` | `[-0.83%, +8.70%]` | `0.0830` | `+3.08%` |
| Test (one-shot) | `N8_midnight_518_roicrop_hier` (`62.05%`) vs `v3` (`59.55%`) | `+2.49%` | `[-2.86%, +8.83%]` | `0.2190` | `+2.31%` |

### Visual Error Diagnosis & Honest Analysis (`N_final_v3_ensemble` vs `N8_ms`)
- **Ensemble Selection vs Held-Out Generalization Gap (`v3` `59.55%` vs `N8_ms` `62.05%` on Test)**: Following strict zero-leakage protocol, `N_final_v3_ensemble` was frozen on Validation (`62.84%`, Val Nested CV `60.97%`) before seeing Test. On Validation, `N8_ms` only scored `57.49%` because `Midnight-12k` misclassified rare Validation `RUMC` sebaceous lobules (`roi_0145`) and pale Validation DCIS (`roi_0230`), whereas `v3` achieved `62.84%`. On held-out Test (`RUMC 55.21%`, `TCGA 58.82%`, `Normal 56.00%`, `DCIS 35.30%`), `N8_ms` reached **`62.05%` mIoU / `74.87%` Dice** without test-set tuning, while `N_final_v3_ensemble` still beat `v2` on overall mIoU (`59.55%` vs `58.99%`) and Test DCIS IoU (`33.86%` vs `28.57%`) and beat `A_unet_ce` (`p=0.0005`) and `S2` (`p=0.0040`). Meanwhile `N11_dual_scale_kaiko_vitb8` achieved the highest Test DCIS IoU overall (`44.86%`).
- **Visually inspected Test & Validation previews (`results/records/{N_final_v3_ensemble,N8_midnight_518_roicrop_hier}/evaluation/*/previews/`)**:
  1. *Solid/comedo large-duct DCIS (`roi_0134` Val, `roi_0261` Test, `roi_0236` Test)*: v3 dramatically improves DCIS recall over v2 (`roi_0134` `0.02% -> 36.06%`; `roi_0261` `0.59% -> 16.51%`; `roi_0236` `73.28%`), while `roi_0244` (JB Test, `mIoU=0.4082`) still shows horizontal boundary context transition where the smoother lower edge of a large circumscribed invasive nest is voted DCIS.
  2. *Diffuse clear-cytoplasm / mucinous invasive nests (`roi_0281` TCGA Test)*: `N_final_v3_ensemble` (`mIoU=0.3233`) preserves more invasive continuity than pure-ViT `N8_ms` (`0.2799`) thanks to CNN/SegNeXt members (`N4`, `N12`), though clear cytoplasm still fractures into `Other`.
  3. *Cystic tumor-associated pseudolumen & benign gland confusion (`roi_0251` TCGA Test, `mIoU=0.3297`; `roi_0145` RUMC Val)*: flattened malignant cells lining necrotic/cystic spaces (`roi_0251`) and benign sebaceous/lobular mimics (`roi_0145`) remain the top source of Normal Gland false positives across TCGA (`Normal IoU 19.53%` in `v3` Test vs `32.38%` in `N8_ms`).

## 4. Reproducibility & Verification
- Unit tests: `OPENBLAS_NUM_THREADS=1 python -m pytest tests -q` (`120` unit tests verified passing including streaming memmap ensemble tests).
- Evaluation command example: `python -m tigerseg.infer_roi --checkpoint runs/N8_midnight_518_roicrop_hier/best.pt --split test --mode tta_slide --scales 1.0 0.75 --save-probs`
- Final frozen config: [configs/N_final_v3_ensemble.yaml](configs/N_final_v3_ensemble.yaml).
