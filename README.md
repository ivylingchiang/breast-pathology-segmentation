# Breast Cancer Pathology Segmentation (4-class)

Final project for **2026 Machine Learning**, Department of Electrical Engineering, National Cheng Kung University.

We train semantic segmentation models on H&E-stained breast cancer pathology images. The model assigns every valid pixel to one of four classes.

| Label | Class |
|------:|-------|
| 0 | Other |
| 1 | Invasive tumor |
| 2 | Carcinoma in situ |
| 3 | Normal gland |
| 255 | Ignored (outside ROI or padding). Excluded from loss and evaluation. |

Masks keep their integer values. Do not divide masks by 255.

## Dataset

Download `Tiger.zip` from the course link. It contains two zip files:

- **Patch package**: 5,113 patches of 512×512 for training and evaluation.
- **Full ROI package**: 288 full ROIs for reference and visualization.

Extract both zip files into `data/`. They merge into one folder, `data/TIGER_4class_student/`. The `data/` folder is not tracked by git.

| Split | Patients | ROIs | Patches |
|-------|---------:|-----:|--------:|
| Train | 137 | 199 | 3,583 |
| Validation | 29 | 46 | 764 |
| Test | 29 | 43 | 766 |

Rules:

- Use the provided split lists. Do not merge and re-split.
- Train on Train. Select models and settings on Validation.
- Use Test only for the final evaluation.

## Dataset analysis

Full analysis: [report/main.pdf](report/main.pdf) (Section 2). Script: [scripts/analyze_dataset.py](scripts/analyze_dataset.py). Numbers: [docs/dataset_stats.json](docs/dataset_stats.json).

Key findings:

- **Clean data.** Checksums pass, mask values are only {0, 1, 2, 3, 255}, and no patient appears in more than one split.
- **Strong class imbalance.** Other 62.9%, Invasive 33.0%, In situ 3.3%, Normal gland 0.8% of valid pixels. The shares are the same across splits.
- **Few rare-class cases.** In situ appears in 271 training patches and Normal gland in 127. In Test, In situ comes from only 5 patients, so its score will be noisy.
- **Source shift.** TCGA (73% of patches) is stained darker and has almost no Normal gland. Normal glands come mostly from the paler RUMC and JB slides.
- **Ignored areas contain tissue.** Exclude pixels labeled 255 from the loss; do not treat them as background. When stitching ROIs, fill missing grid cells and padding with 255.

![Class pixel share per split](docs/figures/class_pixel_share.png)

## Key challenges

Ranked by how much they limit the score. The planned modifications below refer to these IDs.

| ID | Challenge | Evidence | What it means for us |
|----|-----------|----------|----------------------|
| C1 | **Strong class imbalance** | In situ is 3.3% and Normal gland 0.8% of valid pixels (Other : Normal gland ≈ 78 : 1). Only 271 and 127 training patches contain them. B1 scores IoU 0 on both. | With plain cross-entropy the model predicts only Other and Invasive. The two rare classes decide most of the mIoU gap. |
| C2 | **In situ vs. invasive tumor needs context** | Both look alike at cell level; the difference is whether tumor cells stay inside a duct. A 512 px patch covers about 250 µm, often less than one duct. B1 labels most In situ pixels as Invasive. HookNet reports DCIS F1 0.47 at 0.5 µm/px and 0.84 with low-magnification context. | Needs a larger receptive field or multi-resolution input. |
| C3 | **Stain and source shift** | TCGA (73% of patches) is stained about twice as dark as RUMC. Normal gland is 0.1% of TCGA pixels but 2–4% of RUMC and JB pixels. | The model may learn "pale = Normal gland". Needs color augmentation and per-source evaluation. |
| C4 | **Noisy scores for rare classes** | In Test, In situ comes from only 5 patients, and one ROI holds 38% of its pixels. In Validation, each rare class comes from 7 patients. | Small differences between runs may be noise. Report this limit; use more than one seed when comparing. |
| C5 | **Ignored regions and ROI stitching** | Pixels labeled 255 still contain tissue. 1,798 patches have padding, and 527 grid cells (44 ROIs) have no patch. | Exclude 255 from loss and metrics; never map it to Other. Fill missing cells and padding with 255 when stitching. |
| C6 | **Coarse annotations** | Masks come from polygon annotations merged into 4 classes, without pixel-level review. "Other" may include unlabeled content. | Boundary pixels cap the achievable IoU, especially for small rare-class regions. |

## Baselines

We train three baselines with the same data, loss, and schedule. They have a similar size (22–25M parameters), so differences between them come from the architecture. Each one uses context in a different way, which matters for telling carcinoma in situ apart from invasive tumor.

| ID | Architecture | Encoder (ImageNet) | Params | How it uses context | Config |
|----|--------------|--------------------|-------:|---------------------|--------|
| B1 | U-Net | ResNet34 | 24.4M | Skip connections at every scale; keeps fine boundaries | [b1_unet_r34.yaml](configs/b1_unet_r34.yaml) |
| B2 | DeepLabV3+ | ResNet34 | 22.4M | ASPP with dilation 12/24/36 plus global pooling; wider receptive field | [b2_deeplabv3plus_r34.yaml](configs/b2_deeplabv3plus_r34.yaml) |
| B3 | SegFormer | MiT-B2 | 24.7M | Hierarchical Transformer with global self-attention | [b3_segformer_mitb2.yaml](configs/b3_segformer_mitb2.yaml) |

Shared setup:

| Item | Setting |
|------|---------|
| Input | 512×512 RGB patch at native resolution (about 0.49 µm/px), ImageNet mean/std |
| Augmentation | Random horizontal and vertical flips, 90° rotations (no interpolation, masks stay exact) |
| Sampling | Uniform random |
| Loss | Cross-entropy with `ignore_index=255`, no class weights |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4 |
| Schedule | 200-step linear warmup, then cosine decay to 0; 10 epochs, batch size 8 |
| Model selection | Best Validation mIoU over epochs |
| Metrics | Per-class IoU and Dice from a confusion matrix summed over the whole split, 255 excluded; mIoU is the main score (see [Evaluation protocol](#evaluation-protocol)) |
| Seed | 42 (one run per baseline) |
| Hardware | Apple Silicon (PyTorch MPS); 26 min for B1 and B2, 46 min for B3 |

Baselines deliberately skip class balancing and color augmentation, so each planned modification can be measured against them.

### Initial results (Validation)

| ID | Best epoch | mIoU | mDice | Pixel acc | IoU Other | IoU Invasive | IoU In situ | IoU Normal gland |
|----|-----------:|-----:|------:|----------:|----------:|-------------:|------------:|-----------------:|
| B1 U-Net R34 | 10 | 0.352 | 0.413 | 0.821 | 0.783 | 0.623 | 0.003 | 0.000 |
| B2 DeepLabV3+ R34 | 9 | 0.437 | 0.556 | 0.807 | 0.775 | 0.601 | 0.081 | 0.290 |
| B3 SegFormer MiT-B2 | 8 | **0.483** | **0.610** | **0.828** | **0.790** | **0.644** | **0.141** | **0.358** |

- **B3 is the best baseline.** The planned modifications start from B3.
- **The gap comes from the rare classes.** Other and Invasive tumor score about the same in all three models. In situ and Normal gland go from almost 0 in B1 to 0.14 and 0.36 in B3.
- **In situ is the hardest class (C2).** Even B3 labels 58% of In situ pixels as Invasive tumor and gets only 20% right.
- **B1 never predicts Normal gland.** B2 and B3 use the same loss and data and do predict it, so the architecture matters, not only the class imbalance.
- **Scores are noisy (C4).** B3's mIoU moves by 0.02–0.03 between neighboring epochs, and only one seed was run. The B2–B3 gap (0.05) needs more seeds to confirm. The gap to B1 is clearly larger than the noise.

## Evaluation protocol

Definitions, the survey of alternative metrics, and the reasons for each choice: [docs/evaluation.md](docs/evaluation.md).

- **Primary metric: mIoU over the 4 classes, pooled over the split** (one confusion matrix, 255 excluded). It gives the rare classes equal weight and, unlike a per-patch average, needs no rule for classes absent from a patch. Only mIoU is used to choose.
- **Complementary metrics** cover what pooled mIoU misses:
  - per-class precision and recall;
  - tumour-vs-rest Dice and the In situ→Invasive rate, which separate "tumour missed" from "wrong subtype";
  - per-ROI, worst-10% ROI and per-patient mIoU, where every case counts once;
  - boundary F1 within 16 px;
  - lesion-level F1 for In situ and Normal gland;
  - per-source mIoU.
- **Uncertainty.** Patient bootstrap 95% CI for every score; paired patient bootstrap for the difference between two models.
- **Control.** The B3 recipe trained with seeds 42–44 on the GPU machine (`t1_sf2_r0_sd42`–`44`).
- **When a difference counts.** Between 3-seed means, Δ ≥ 0.0134 (seed noise σ = 0.0164). For the final model against the control, the paired-bootstrap 95% CI of ΔmIoU must exclude 0. The full step-by-step rule, and where the pipeline applies it, is in [Section 5.4](docs/evaluation.md#54-deciding-that-one-model-is-better).
- **Metric reference.** The formula, unit, direction (higher or lower is better) and output key of every metric are in [Section 8](docs/evaluation.md#8-metric-reference-formulas-units-and-keys). All scores are fractions from 0 to 1, not percentages. `scripts/evaluate.py` computes all of them. It gives every score a patient-bootstrap CI and every difference a paired-bootstrap CI, including the per-ROI, per-patient, boundary and lesion metrics.
- **Test.** Once per model, on a list fixed before any Test run (the final model and the control). Nothing changes after Test.

Pixel accuracy, kappa and per-patch averages are reported only for comparison with other groups.

## Planned modifications

Each modification changes one thing from the best baseline and is compared on Validation only.

| ID | Modification | Challenge | References |
|----|--------------|--------------------|------------|
| M1 | Class-weighted patch sampling (oversample patches with In situ or Normal gland) | C1 | [Biototem](https://github.com/biototem/TIGER_challenge_2022), [Buda et al. 2018](https://arxiv.org/abs/1710.05381) |
| M2 | Loss: CE + Dice, or CE + Lovász-Softmax | C1 | [Lovász-Softmax](https://arxiv.org/abs/1705.08790), [TIAger](https://arxiv.org/abs/2311.06185) |
| M3 | HED stain augmentation (no stain normalization) | C3 | [Tellez et al. 2019](https://arxiv.org/abs/1902.06543), [RandStainNA](https://arxiv.org/abs/2206.12694) |
| M4 | Stronger encoder or decoder: EfficientNet U-Net, UPerNet | Overall mIoU | [TIAger code](https://github.com/adamshephard/TIAger), [UPerNet](https://arxiv.org/abs/1807.10221) |
| M5 | Multi-resolution context from neighboring patches (HookNet-style) | C2 | [HookNet](https://arxiv.org/abs/2006.12230) |
| M6 | Inference: overlapping sliding window, flip/rotation TTA, ensemble | C5, final model | [TIAger](https://arxiv.org/abs/2206.11943) |
| M7 (optional) | Pathology foundation model encoder (for example Phikon-v2) with a CNN decoder | Overall mIoU | [Phikon-v2](https://arxiv.org/abs/2409.09173), [PFM-DenseBench](https://arxiv.org/abs/2602.03887) |

Order: run the three baselines, then M1–M3 (cheap and independent), then M4 or M5, and apply M6 to the final model. M5 depends on whether neighboring patches may be combined; we will check with the TAs.

## Repository layout

```
.
├── configs/     # Experiment configs
├── scripts/     # Entry points: train, predict, evaluate, stitch ROIs, analysis
├── src/         # Library code: datasets, models, losses, metrics
├── notebooks/   # Exploratory notebooks only; final code goes in src/ and scripts/
├── docs/        # Dataset statistics, figures, evaluation protocol
├── report/      # LaTeX report (arXiv style)
├── data/        # Dataset (not tracked)
├── outputs/     # Predictions, logs (not tracked)
├── weights/     # Model checkpoints (not tracked)
└── slide/       # Course slides
```

## Setup

Python 3.9 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` includes PyTorch 2.8 and segmentation_models_pytorch 0.5. Training picks CUDA, then Apple MPS, then CPU.

## Usage

Dataset analysis:

```bash
python scripts/analyze_dataset.py --data data/TIGER_4class_student --out docs
```

Build the report (A4, requires TeX Live with XeLaTeX):

```bash
cd report && make
```

Train a model. The best checkpoint by Validation mIoU goes to `weights/<name>/best.pt`, and logs go to `outputs/<name>/`:

```bash
python scripts/train.py --config configs/b1_unet_r34.yaml
```

Predict and score a split. Metrics (overall, per source, patient-bootstrap 95% CI) go to `outputs/<name>/metrics_<split>_<mode>.json`; `--save-png` writes masks to `outputs/<name>/pred_<split>_<mode>/`. Modes: `plain`, `tta` (8 flips/rotations), `slide` and `tta_slide` (overlapping windows over the full ROI; these use neighbouring patches' images and need `ALLOW_ROI_CONTEXT=1`):

```bash
python scripts/predict.py --weights weights/b1_unet_r34/best.pt --split validation --mode tta --save-png
```

Compare runs (training scores; add `--mode tta` for `predict.py` scores):

```bash
python scripts/compare.py b1_unet_r34 b2_deeplabv3plus_r34 b3_segformer_mitb2
```

Full metric panel, with a paired comparison against the control ([docs/evaluation.md](docs/evaluation.md)). Boundary and lesion metrics need `opencv-python-headless` from `requirements-gpu.txt`:

```bash
python scripts/check_metrics.py         # sanity checks on synthetic cases
python scripts/evaluate.py outputs/final w_pfm_e6_lr5e-05_base_sd42:tta \
    --baseline t1_sf2_r0_sd42:best t1_sf2_r0_sd43:best t1_sf2_r0_sd44:best
```

Run Test once per model, on a list fixed before any Test run (the final model and the control). `predict.py`, `ensemble.py` and `evaluate.py` refuse Test unless `--final` is given.

### SOTA experiments (unattended GPU run)

Two more models: **CNX** (UPerNet + ConvNeXt-Small, [configs/base/cnx.yaml](configs/base/cnx.yaml)) and **PFM** (Phikon-v2 ViT-L pathology foundation model + UPerNet, [configs/base/pfm.yaml](configs/base/pfm.yaml), [src/pfm.py](src/pfm.py)). [scripts/plan.py](scripts/plan.py) defines the stages (LR sweep, single-change screening, full recipe with leave-one-out ablation, final seeds, TTA/ensemble, distillation); [scripts/runner.py](scripts/runner.py) runs them in order and makes the between-stage choices on Validation only.

```bash
pip install -r requirements.txt -r requirements-gpu.txt
python scripts/cache_data.py            # decode PNGs once into data/cache/ (about 9 GB)
python scripts/check_data.py            # augmentation and sampler sanity checks
python scripts/download_weights.py      # then export HF_HUB_OFFLINE=1
python scripts/benchmark.py             # speed per model family -> outputs/benchmark.json
python scripts/runner.py --smoke        # every stage with a few batches, in outputs/_smoke/
python scripts/runner.py --dry-run --deadline "2026-12-11 12:00"
DEADLINE="2026-12-11 12:00" ./scripts/run_all.sh   # tmux session "exp"; safe to rerun
```

Progress: `outputs/LEADERBOARD.md` and `outputs/decisions.md`. Report tables: `python scripts/report_tables.py`. A run killed mid-way resumes from `weights/<run>/last.pt`.

To be added: ROI stitching.

## Results

Baselines: see [Initial results](#initial-results-validation).

### B2 modifications (Validation)

We applied M1–M3 to B2 (DeepLabV3+ R34) one change at a time, then combined the changes that helped. Configs: [configs/b2/](configs/b2/). Comparisons follow the [Evaluation protocol](#evaluation-protocol).

Setup: same as the baselines, except training ran on a CUDA GPU (Quadro RTX 4000) with fp16 mixed precision. The reference is B2 rerun under these settings, `b2_base`, with seeds 42–44, so every comparison below uses the same code, hardware and precision. Its best mIoU over three seeds is 0.433 ± 0.015, close to the 0.437 measured on Apple MPS. The protocol's control (B3 recipe, `t1_sf2_r0`) was trained on another machine, so B2 is not compared with it here.

**Recommended B2 recipe: M3 (`b2_m3_hed`), HED + colour augmentation.**

#### Decision on stable mIoU

Weights: stable mIoU, the mean Validation mIoU over the last 20% of evaluations (the last 2 of 10 epochs). Values are mean ± SD over seeds 42–44, and per-class IoU is also the stable value. For 3-seed rows, Δ is against the 3-seed mean of `b2_base`. For one-seed screen rows, Δ is against `b2_base` seed 42 (0.406), the same pairing as `scripts/plan.py`. A difference counts when Δ ≥ 0.0134 between 3-seed means, or Δ ≥ 0.0164 for a one-seed screen ([docs/evaluation.md](docs/evaluation.md#53-when-a-difference-counts), Section 5.3).

| Config | Change | Seeds | Stable mIoU | Δ | Counts? | Best mIoU | IoU Other | IoU Invasive | IoU In situ | IoU Normal gland |
|--------|--------|------:|------------:|--:|---------|----------:|----------:|-------------:|------------:|-----------------:|
| `b2_base` | none | 3 | 0.417 ± 0.012 | | | 0.433 ± 0.015 | 0.773 | 0.554 | 0.086 | 0.255 |
| `b2_m1_samp` | M1 class-aware sampling | 3 | 0.435 ± 0.016 | +0.018 | Yes, just | 0.456 ± 0.018 | 0.762 | 0.551 | 0.082 | 0.345 |
| `b2_m3_hed` | M3 HED + colour augmentation | 3 | 0.451 ± 0.021 | +0.034 | Yes | 0.454 ± 0.021 | 0.777 | 0.579 | 0.111 | 0.335 |
| `b2_m2_dice` | M2 CE + Dice | 3 | 0.428 ± 0.005 | +0.011 | No; passed the screen (+0.017) | 0.443 ± 0.003 | 0.771 | 0.557 | 0.096 | 0.289 |
| `b2_m13_samp_hed` | M1 + M3 | 3 | 0.459 ± 0.007 | +0.042 | Yes; not against M3 (+0.008) | 0.481 ± 0.011 | 0.767 | 0.563 | 0.099 | 0.406 |
| `b2_m13_dice` | M1 + M3 + M2 CE + Dice | 3 | 0.461 ± 0.006 | +0.044 | Yes; not against M1 + M3 (+0.002) | 0.472 ± 0.009 | 0.769 | 0.574 | 0.105 | 0.396 |
| `b2_m2_lovasz` | M2 CE + Lovász | 1 | 0.412 | +0.006 | No (screen) | 0.447 | 0.774 | 0.539 | 0.078 | 0.258 |
| `b2_m2_wce` | M2 weighted CE | 1 | 0.416 | +0.010 | No (screen) | 0.427 | 0.747 | 0.546 | 0.086 | 0.283 |

- Screen (seed 42 against `b2_base` seed 42, threshold 0.0164): M1 (+0.048), M3 (+0.025) and CE + Dice (+0.017) passed, and were rerun with seeds 43 and 44. Lovász (+0.006) and weighted CE (+0.010) did not pass.
- M3, M1 + M3 and M1 + M3 + Dice beat `b2_base` by more than 0.0134. M1 alone (+0.018) only just passes. CE + Dice (+0.011) does not pass on 3 seeds, so it is not adopted.
- M1 + M3 beats M3 by 0.008, below 0.0134. With no clear difference, the protocol keeps the simpler option, M3 (Section 5.4, step 4). Adding Dice to M1 + M3 adds 0.002.

#### Must-check metrics

Weights: best Validation epoch (`best.pt`), plain inference. Predictions were saved as PNG and scored with `scripts/evaluate.py` against the three `b2_base` seeds. Δ is the 3-seed mean minus the `b2_base` 3-seed mean. The threshold is each metric's threshold for 3-seed means (Section 5.3); a move against mIoU larger than it is a flag.

| Metric | `b2_base` | Δ M1 | Δ M3 | Δ CE + Dice | Δ M1 + M3 | Δ M1 + M3 + Dice | Threshold |
|--------|----------:|-----:|-----:|------------:|----------:|-----------------:|----------:|
| mIoU | 0.433 | +0.023 | +0.021 | +0.010 | +0.049 | +0.039 | 0.013 |
| IoU Invasive | 0.608 | −0.034 | −0.016 | −0.023 | −0.057 | −0.032 | 0.010 |
| IoU In situ | 0.081 | +0.046 | +0.024 | +0.038 | +0.041 | +0.066 | 0.017 |
| IoU Normal gland | 0.274 | +0.073 | +0.068 | +0.017 | +0.209 | +0.119 | 0.021 |
| In situ→Invasive rate (lower is better) | 0.666 | −0.149 | −0.041 | −0.102 | −0.166 | −0.174 | 0.021 |
| Per-ROI mIoU | 0.513 | −0.041 | +0.034 | −0.028 | −0.051 | −0.042 | 0.013 |
| Per-patient mIoU | 0.502 | −0.035 | +0.047 | −0.001 | −0.036 | −0.032 | 0.016 |
| Boundary F1 (16 px) | 0.304 | +0.033 | +0.031 | +0.032 | +0.049 | +0.053 | 0.006 |
| Lesion recall In situ | 0.185 | +0.111 | +0.037 | +0.222 | +0.148 | +0.111 | 0.063 |
| Lesion recall Normal gland | 0.414 | +0.149 | −0.011 | +0.184 | +0.218 | +0.172 | 0.028 |

Regions (3-seed means; a region is at least 1,000 px):

| Config | In situ regions found (of 9) | Normal gland regions found (of 29) | Predicted In situ regions | Predicted Normal gland regions |
|--------|----------------------------:|-----------------------------------:|--------------------------:|-------------------------------:|
| `b2_base` | 1.7 | 12.0 | 88 | 50 |
| M1 | 2.7 | 16.3 | 114 | 64 |
| M3 | 2.0 | 11.7 | 64 | 30 |
| CE + Dice | 3.7 | 17.3 | 76 | 75 |
| M1 + M3 | 3.0 | 18.3 | 101 | 62 |
| M1 + M3 + Dice | 2.7 | 17.0 | 135 | 56 |

"CI" below is the paired patient-bootstrap 95% CI of one seed against the `b2_base` seeds.

- **M3 improves every must-check metric except Invasive IoU.** Per-patient mIoU rises by 0.047 and per-ROI mIoU by 0.034; for each, the CI excludes 0 for 2 of 3 seeds. M3 predicts fewer rare-class regions than `b2_base` (64 vs. 88 In situ, 30 vs. 50 Normal gland), so it raises fewer false alarms. Invasive IoU falls by 0.016, a flag; its CI excludes 0 for 1 of 3 seeds.
- **M3's rare-class gains are uncertain.** Normal gland IoU rises by 0.068: per seed +0.029 (CI −0.052 to +0.146), +0.104 (+0.008 to +0.149) and +0.070 (−0.053 to +0.153). In situ IoU rises by 0.024, and its CI includes 0 for every seed. Lesion recall does not move beyond its threshold.
- **M1 trades per-case scores for rare-class recall.** With M1 + M3, more Normal gland regions are found (18.3 vs. 12.0 of 29; CI excludes 0 for 2 of 3 seeds), Normal gland IoU rises by 0.209 (2 of 3), and fewer In situ pixels are called Invasive (−0.166; 3 of 3). But the model also predicts the rare classes in ROIs that do not contain them, and each such false alarm scores 0 for that class in that ROI. Per-ROI mIoU falls by 0.051, with the CI excluding 0 for all 3 seeds, so by the protocol this is a real trade-off. Invasive IoU also falls by 0.057 (2 of 3).
- **CE + Dice helps In situ but not mIoU.** It finds 3.7 of the 9 In situ regions (`b2_base`: 1.7), the most of any B2 run, but the CI of lesion recall includes 0 for every seed. It labels fewer In situ pixels as Invasive (−0.102; CI excludes 0 for 2 of 3 seeds). In situ IoU rises by 0.038: per seed +0.088 (CI +0.017 to +0.174), +0.017 (−0.051 to +0.114) and +0.008 (−0.043 to +0.084). Its mIoU gain stays below the threshold (+0.010 at the best epoch, +0.011 stable), and per-ROI mIoU falls by 0.028 (seed 44: −0.088, CI −0.130 to −0.049). Only mIoU decides, so CE + Dice is not adopted.
- **At the best epoch, M1 + M3 leads M3 by 0.028 mIoU.** The decision uses stable mIoU (one rule per table, Section 5.3), where the lead is 0.008.
- **In situ remains the main error (C2).** M3 still labels 62% of In situ pixels as Invasive tumor (`b2_base`: 67%) and finds 2.0 of the 9 In situ regions.
- **TTA** (8 flips and rotations) changes mIoU by −0.008 to +0.008 per seed for `b2_base` and M1 + M3, so we do not use it.
- **Validation has only 29 patients.** The patient-bootstrap 95% CI of each model's mIoU is about 0.15 wide; for M3 it is 0.347–0.525, 0.401–0.541 and 0.370–0.522 over the three seeds.
- **Test.** B2 is not on the Test list (Section 5.5), so it has no Test score.

Reproduce (about 10 minutes per training run and 2 minutes per prediction on a Quadro RTX 4000):

```bash
./scripts/run_b2.sh                     # every config in configs/b2/ with seed 42
SEEDS="43 44" ./scripts/run_b2.sh configs/b2/b2_{base,m1_samp,m3_hed,m2_dice,m13_samp_hed,m13_dice}.yaml
python scripts/compare_seeds.py b2_ --ref b2_base      # decision table (stable mIoU)
for r in b2_{base,m1_samp,m3_hed,m2_dice,m13_samp_hed,m13_dice}_sd{42,43,44}; do
  python scripts/predict.py --run $r --split validation --mode plain --save-png
done
python scripts/evaluate.py outputs/b2_{m1_samp,m3_hed,m2_dice,m13_samp_hed,m13_dice}_sd{42,43,44}/pred_validation_plain \
    --baseline outputs/b2_base_sd{42,43,44}/pred_validation_plain --out outputs/b2_evaluation_validation.json
```

To be added: Validation scores for the other modifications, and Test scores for the final model and the control.

## References

- Data: course release derived from the [TIGER challenge](https://tiger.grand-challenge.org/) (CC BY-NC 4.0; TCGA images keep their original terms).

- Code: [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) 0.5.0 for all baseline architectures; ImageNet encoder weights through smp and [timm](https://github.com/huggingface/pytorch-image-models).
- Architectures: [U-Net](https://arxiv.org/abs/1505.04597), [DeepLabV3+](https://arxiv.org/abs/1802.02611), [SegFormer](https://arxiv.org/abs/2105.15203).

## Team

Group K: 鄭愷, 辜勤翰, 江佩霖, 王宇成, 鍾博丞, 鄧力豪, 洪梓毓.
