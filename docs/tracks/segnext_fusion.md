# SegNeXt fusion v3 (RTX 5070 Ti release)

> Moved from the top-level README of branch `exp/segnext-fusion` (git author: kevin) when it was merged into `main` on 2026-12-18, and updated from it on 2026-12-19 (commit d854319); that README had replaced the project README. The text is unchanged; only the title and relative link paths were adjusted. The full release, code and records are in [experiments/segnext_fusion_v3_20261214/](../../experiments/segnext_fusion_v3_20261214/).

## RTX 5070 Ti experiment release — `v3` (`2026-12-19T14:33:26+08:00`)

Full release snapshot & tables: [experiments/segnext_fusion_v3_20261214/README.md](../../experiments/segnext_fusion_v3_20261214/README.md).
Dataset images (`Tiger/`), probability caches (`*.npy`), and large checkpoints (`*.pt`) stay local outside Git.

**Current Frozen Ensemble (`N_final_v3_ensemble`, Equal-`1/7` Blend, zero Validation parameter fitting)**:
- **Official Validation**: **mIoU = 62.84%**, **Macro Dice = 75.83%** (`46` ROIs, `764` patches, `29` patients; Val Nested 5-Fold OOF `60.97%`)
- **Official Held-Out Test (frozen ensemble)**: **mIoU = 59.55%**, **Macro Dice = 72.56%** (`43` ROIs, `766` patches, `29` patients; **DCIS IoU `33.86%`**)
- **Best Single Model Validation (`N10_kaiko_vitb8_roicrop_hier`, `tta_slide_ms`)**: **mIoU = 59.64%**, **Macro Dice = 73.50%** (Test `59.48%` / `72.87%`)
- **Best Single Model Held-Out Test (`N8_midnight_518_roicrop_hier`, `tta_slide_ms`)**: **mIoU = 62.05%**, **Macro Dice = 74.87%** (Val `57.49%` / `71.30%`; **TCGA Test DCIS `46.68%`**)

---

## Cross-Branch Comparison (All Group K Branches on GitHub)

Standardized pixel-level & per-source metrics cross-verified against `origin/results-w4` (`results/branches/compare_branches.txt`, Validation `144,239,542` px & Test `144,221,316` px):

| Branch | Method / Best Entry | Val mIoU | Test mIoU | Test DCIS | Test Normal | TCGA Test DCIS |
|---|---|---:|---:|---:|---:|---:|
| `exp/segnext-fusion` (**v3 Ensemble**) | 4-family 7-model equal blend (`N_final_v3_ensemble`) | **62.84%** | **59.55%** | **33.86%** | 46.61% | **41.50%** |
| `exp/segnext-fusion` (**N8 single**) | `Midnight-12k ViT-g/14 @ 518px` + Adapter + Hier/Bnd Loss | 57.49% | **62.05%** | **35.30%** | **56.00%** | **46.68%** |
| `results-w4` (`ens_w4`) | `UNI2-h` + `H-optimus-0` 2-model blend (`tta`) | 62.54% | 56.49% | 27.06% | 46.15% | 33.60% |
| `exp/b3-mods-v2` | `SegFormer MiT-B2` + sampling + HED (3-seed mean) | 51.40% | — | — | — | — |
| `exp/b3` | `SegFormer MiT-B2` + CE+Dice+HED (seed 42) | 50.47% | — | — | — | — |
| `b2-experiments` | `DeepLabV3+ R34` + sampling + HED (`b2_m13_samp_hed`) | 48.10% | — | — | — | — |
| `b1-experiments` | `U-Net R34` (`uc2` 3-seed best / `ud4` seed 42) | 47.30% | — | — | — | — |
| `main` (GPU Control) | `SegFormer MiT-B2` B3 recipe (`t1_sf2_r0`, 3 seeds) | 46.40% | 48.60% | 14.60% | 23.30% | — |

![Cross-Branch Repository Comparison](../../experiments/segnext_fusion_v3_20261214/figures/branch_comparison.png)

---

## Model Architectures (`N_final_v3_ensemble` & `N10_kaiko_vitb8_roicrop_hier`)

![Model Architecture Overview](../../experiments/segnext_fusion_v3_20261214/figures/architecture_overview.png)

### 1. `N10_kaiko_vitb8_roicrop_hier` (Best Single Val Model — `94.7M` params, Val `59.64%`)
- **Encoder**: `Kaiko ViT-B/8` ([YAML](../../experiments/segnext_fusion_v3_20261214/configs/N10_kaiko_vitb8_roicrop_hier.yaml), `timm` `patch_size=8`, `dim=768`, `depth=12`) yields `64×64 = 4,096` tokens on `512×512` inputs (4× denser than `ViT-L/16`). Multi-layer `[2, 5, 8, 11]` features build the `1/8` `_ViTPyramidHead` (`[1/4, 1/8, 1/16, 1/32]`, `256ch`).
- **CNN Adapter (`SpatialDetailBranch`)**: Parallel `1/4` (`64ch -> 256ch`) and `1/8` (`128ch -> 256ch`) CNN convolutions merge into the pyramid via learnable channel gates `gamma4, gamma8` before `UPerNetDecoder` (`256ch`).
- **Loss & Training**: `ce_dice_lovasz` (`dice=0.35`, `lovasz=0.30`, `ls=0.03`) + **3-level clinical hierarchical tree loss** (`Epi/Stroma -> Benign/Tumor -> Masked DCIS/Invasive Focal BCE`, `hier_weight=0.25`, `dcis_pos_weight=2.0`) + **5×5-eroded boundary Dice+L1** (`boundary_weight=0.15`), trained with `RoiCropTrainDataset`, wide H&E stain jitter `[0.65, 1.40]`, `AdamW` (`lr=5e-5`, `head_lr×8`, `LLRD=0.85`).

### 2. `N_final_v3_ensemble` (4 Architectural Families, 7 Models = `2,193.6M` params, Equal `1/7` Blend)

| Family | Member | Backbone / Decoder | Params (Total / Train) | Special Ingredients | Eval Scale (`tta_slide`) |
|---|---|---|---:|---|---|
| 1. High-Res / Giant ViT | `N11` ([YAML](../../experiments/segnext_fusion_v3_20261214/configs/N11_dual_scale_kaiko_vitb8_roicrop_hier.yaml)) | Dual-Scale `Kaiko ViT-B/8` + Adapter + `UPerNet` | `96.3M / 96.3M` | `context_scale=2`, Hier `0.15` + Bnd `0.10` | `1.0 + 0.75` |
| 1. High-Res / Giant ViT | `N8` ([YAML](../../experiments/segnext_fusion_v3_20261214/configs/N8_midnight_518_roicrop_hier.yaml)) | `kaiko-ai/midnight` `ViT-g/14` (freeze 30/40) + Adapter + `UPerNet` | `1,146.7M / 293.6M` | `518px`, `RoiCrop`, Hier `0.20` + Bnd `0.15` | `1.0 + 0.75` |
| 2. `Phikon-v2` ViT-L/16 | `N1` ([YAML](../../experiments/segnext_fusion_v3_20261214/configs/N1_phikon_v2_adapter.yaml)) | `owkin/phikon-v2` + `SpatialDetailBranch` + `UPerNet` | `313.1M / 313.1M` | `ce_dice_lovasz`, `stain_augment` | `1.0 + 0.75` |
| 2. `Phikon-v2` ViT-L/16 | `N5` ([YAML](../../experiments/segnext_fusion_v3_20261214/configs/N5_dual_scale_phikon_v2_roicrop.yaml)) | Dual-Scale `owkin/phikon-v2` (freeze 4/24) + Adapter + `UPerNet` | `314.9M / 263.5M` | `context_scale=2`, `RoiCrop`, Wide H&E | `1.0 + 0.75` |
| 3. Strip-Attention CNN | `N4` ([YAML](../../experiments/segnext_fusion_v3_20261214/configs/N4_segnext_roicrop_lovasz.yaml)) | OpenMMLab `MSCAN-S` + `LightHamHead` (`NMF2D`) | `13.9M / 13.9M` | `RoiCrop`, `ce_dice_lovasz` | `1.0` |
| 4. Large-Kernel CNN | `N6` ([YAML](../../experiments/segnext_fusion_v3_20261214/configs/N6_dual_scale_convnext_base_roicrop.yaml)) | Dual-Scale `ConvNeXt-Base` (`IN-22k`) + `UPerNet` | `100.5M / 100.5M` | `context_scale=2`, `RoiCrop` | `1.0` |
| 4. Large-Kernel CNN | `N12` ([YAML](../../experiments/segnext_fusion_v3_20261214/configs/N12_convnext_large_clip_roicrop_hier.yaml)) | `ConvNeXt-Large CLIP` (`LAION-2B+IN12k`) + `UPerNet` | `208.2M / 208.2M` | `RoiCrop [0.85..1.35]`, Hier + Bnd | `1.0 + 0.75` |

---

## Performance Charts & Domain Analysis

![Validation Progression](../../experiments/segnext_fusion_v3_20261214/figures/validation_progression.png)

![Per-Class Validation IoU](../../experiments/segnext_fusion_v3_20261214/figures/per_class_iou_v3.png)

![Held-Out Test Progression](../../experiments/segnext_fusion_v3_20261214/figures/test_progression.png)

![Confusion Matrix & Hospital Domain Breakdown](../../experiments/segnext_fusion_v3_20261214/figures/confusion_and_sources.png)

![Training Convergence & Model Footprint](../../experiments/segnext_fusion_v3_20261214/figures/training_dynamics.png)

---

## Visual ROI Predictions & Error Analysis (`Image | Ground Truth | Prediction`)

Color legend: **Gray** = Other | **Red** = Invasive tumor | **Blue** = In-situ carcinoma (DCIS) | **Green** = Normal glands | **Dark** = Ignore (`255`). Note smooth seam-free predictions from Gaussian stride-256 sliding windows.

### Successes: Recovering TCGA DCIS & Preserving Benign Glands

**1. Validation `roi_0134` (TCGA)** — `v3` recovers the large TCGA DCIS duct (`mIoU 62.05%`, **DCIS `36.06%`** vs `0.00%` in control & `ens_w4` baseline):
![Val roi_0134 TCGA DCIS Recovery](../../experiments/segnext_fusion_v3_20261214/results/records/N_final_v3_ensemble/evaluation/validation/previews/roi_0134.png)

**2. Validation `roi_0194` (TCGA)** & **Test `roi_0236` (TCGA)** — Crisp solid/cribriform DCIS segmentation (**DCIS `77.15%` Val**, **`73.28%` Test**):
![Val roi_0194 TCGA DCIS](../../experiments/segnext_fusion_v3_20261214/results/records/N_final_v3_ensemble/evaluation/validation/previews/roi_0194.png)
![Test roi_0236 TCGA DCIS](../../experiments/segnext_fusion_v3_20261214/results/records/N_final_v3_ensemble/evaluation/test/previews/roi_0236.png)

**3. Validation `roi_0117` (JB)** & **Test `roi_0056` (RUMC)** — Normal Gland preservation (**Normal IoU `87.2%` Val**, **`77.3%` Test**):
![Val roi_0117 JB Normal Gland](../../experiments/segnext_fusion_v3_20261214/results/records/N_final_v3_ensemble/evaluation/validation/previews/roi_0117.png)
![Test roi_0056 RUMC Normal Gland](../../experiments/segnext_fusion_v3_20261214/results/records/N_final_v3_ensemble/evaluation/test/previews/roi_0056.png)

### Remaining Error Modes on Held-Out Test ROIs
- **`roi_0261` (TCGA Test, `mIoU 27.59%`, `DCIS 16.51%`)**: Large comedo DCIS ducts partially under-voted as Invasive when peripheral duct contour cues are faint.
![Test roi_0261 Comedo DCIS](../../experiments/segnext_fusion_v3_20261214/results/records/N_final_v3_ensemble/evaluation/test/previews/roi_0261.png)
- **`roi_0281` (TCGA Test, `mIoU 32.33%`)**: Diffuse clear-cytoplasm/mucinous invasive sheet fractures in clear stroma (CNN/SegNeXt members recover continuity over pure-ViT `N8 27.99%`).
![Test roi_0281 Clear-Cytoplasm Invasive](../../experiments/segnext_fusion_v3_20261214/results/records/N_final_v3_ensemble/evaluation/test/previews/roi_0281.png)
- **`roi_0251` (TCGA Test, `mIoU 32.97%`)**: Flattened malignant cells lining necrotic cyst pseudolumen predicted as Normal Gland (main source of TCGA Normal FP).
![Test roi_0251 Cystic Pseudolumen FP](../../experiments/segnext_fusion_v3_20261214/results/records/N_final_v3_ensemble/evaluation/test/previews/roi_0251.png)
- **`roi_0244` (JB Test, `mIoU 40.82%`)**: Lower smooth boundary of a circumscribed invasive nest voted DCIS.
![Test roi_0244 Circumscribed Nest Boundary](../../experiments/segnext_fusion_v3_20261214/results/records/N_final_v3_ensemble/evaluation/test/previews/roi_0244.png)

## Issue #4 Ablation K4 (Validation — Source of v3 In situ Gain)

Full per-patient & per-patch 4×4 confusion matrices and paired patient bootstrap CIs (`B=2,000`): [`experiments/segnext_fusion_v3_20261214/results/ablation_k4/`](../../experiments/segnext_fusion_v3_20261214/results/ablation_k4/k4_ablation_summary.json).

| Ablation Entry (Validation) | mIoU | Other | Invasive | DCIS | Normal | IS→Inv | TCGA mIoU (IS) | RUMC mIoU (IS) | JB mIoU (IS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v3` as-is (`1.0+0.75` for 5, `1.0` for 2)** | **62.84%** | 81.4% | 70.2% | **36.8%** | 62.9% | 26.7% | **58.0% (38.5%)** | 62.1% (39.4%) | 64.4% (14.6%) |
| **`v3` Scale `1.0` only (all 7 members)** | 62.22% | 81.4% | 69.6% | 32.5% | **65.4%** | 31.4% | 56.9% (30.5%) | **63.6% (42.1%)** | 64.4% (14.5%) |
| **`N10` Full 3-Level Hier (`hier=0.25`, `1.0+0.75`)** | **59.64%** | 79.0% | 68.6% | **38.2%** | 52.8% | 18.5% | **54.2% (36.7%)** | 58.3% (31.2%) | 79.8% (70.0%) |
| **`N10` No Hier (`hier=0.0`, `1.0+0.75`)** | 58.14% | 79.1% | 66.6% | 33.5% | **53.3%** | **13.1%** | 52.3% (29.2%) | 59.5% (33.9%) | **81.5% (78.2%)** |
| **`N10` DCIS-only Hier (`dcis_only`, `1.0+0.75`)** | 56.84% | 80.6% | 68.7% | 36.2% | 41.8% | 23.6% | 47.2% (33.3%) | 55.4% (30.4%) | 75.4% (75.6%) |
| `N10` Full 3-Level Hier (`1.0` only) | 58.44% | 77.7% | 66.6% | 34.5% | 55.0% | 22.5% | 53.1% (32.0%) | 60.3% (34.3%) | 71.3% (54.7%) |
| `N10` No Hier (`1.0` only) | 56.22% | 78.1% | 64.5% | 29.9% | 52.4% | 16.7% | 50.9% (25.1%) | 61.5% (37.1%) | 72.9% (65.3%) |
| `N10` DCIS-only Hier (`1.0` only) | 55.13% | 80.2% | 68.0% | 30.2% | 42.1% | 30.6% | 44.8% (24.4%) | 55.7% (29.0%) | 75.6% (75.4%) |

- **Key K4 Findings**: (1) Two-scale inference (`1.0+0.75`) adds `+0.62%` mIoU / `+4.27%` DCIS IoU (`+8.0%` TCGA DCIS) on `v3` while trading `-2.48%` Normal; even at scale `1.0` alone `v3` holds `32.54%` DCIS. (2) Full 3-level hierarchical loss adds `+1.50%` mIoU / `+4.66%` DCIS (`+7.5%` TCGA DCIS) at `1.0+0.75` (`+2.23%` mIoU / `+4.59%` DCIS at `1.0`) over matched `N10` without hierarchy. (3) Using ONLY the DCIS-vs-Invasive term (`dcis_only`) lifts DCIS (`+2.70%` at `ms`) but drops Normal Gland by `-11.48%` (`53.3% -> 41.8%`), showing why the upper two hierarchy levels (Epithelial/Other & Benign/Neoplastic) are essential in a single end-to-end model.
- **Issue #2 FP16 Probabilities**: Exact `N_final_v3_ensemble` Validation (`0.6284`) & Test (`0.5955`) FP16 `(N, 4, 512, 512)` probability arrays and ordered `patch_id` JSON manifests are published in GitHub Release tag **`v3-ensemble-probs`**.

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

## Held-Out Test Summary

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

| Split | Patients | ROIs | Patches | Pixel Share (`Other / Invasive / DCIS / Normal`) |
|---|---:|---:|---:|---|
| Train | 137 | 199 | 3,583 | `62.8% / 33.1% / 3.3% / 0.8%` |
| Validation | 29 | 46 | 764 | `63.1% / 32.9% / 3.2% / 0.8%` |
| Test | 29 | 43 | 766 | `63.0% / 32.9% / 3.3% / 0.8%` |

Classes: `0=Other`, `1=Invasive tumor`, `2=In-situ carcinoma (DCIS)`, `3=Normal glands`, `255=Ignore`.
