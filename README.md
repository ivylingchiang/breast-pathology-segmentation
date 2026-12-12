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

### B3 modifications (Validation)

We applied M1–M3 to B3 (SegFormer MiT-B2) one change at a time, then tried two combinations. Configs: [configs/b3_mods/](configs/b3_mods/). Comparisons follow the [Evaluation protocol](#evaluation-protocol).

Setup: same recipe as the baselines (10 epochs, batch size 8, AdamW lr 3e-4), trained in fp32 on a CUDA GPU (RTX 3060 12 GB), about 36–41 minutes per run. The reference is B3 rerun under these settings, `b3_sd42`–`44`, so every comparison below uses the same code, hardware and precision. Its best mIoU over three seeds is 0.462 ± 0.006, close to the protocol's control (0.464, same recipe on another machine) and below the 0.483 of the single Apple MPS run.

**Two options, listed side by side:**

- **M1 + M3 with the B2 recipe settings** (`m1m3_b2recipe`): the highest mIoU, but it raises Normal gland false alarms, which lowers per-ROI and per-patient mIoU.
- **M3, HED stain jitter** (`m3_hed`): a smaller gain, and no must-check metric moves against it.

#### Decision on stable mIoU

Weights: stable mIoU, the mean Validation mIoU over the last 20% of evaluations (the last 2 of 10 epochs). Values are mean ± SD over seeds 42–44 (M1 and M2 alone: seeds 42 and 43), and per-class IoU is also the stable value. Δ is against the 3-seed mean of B3. A difference counts when Δ ≥ 0.0134 between 3-seed means, or Δ ≥ 0.0164 for a one-seed screen ([docs/evaluation.md](docs/evaluation.md#53-when-a-difference-counts), Section 5.3).

| Config | Change | Seeds | Stable mIoU | Δ | Counts? | Best mIoU | IoU Other | IoU Invasive | IoU In situ | IoU Normal gland |
|---|---|--:|--:|--:|---|--:|--:|--:|--:|--:|
| `b3_sd4*` | none | 3 | 0.450 ± 0.009 | | | 0.462 ± 0.006 | 0.800 | 0.645 | 0.116 | 0.239 |
| `m1_sampling_sd4*` | M1 class-aware sampling (In situ +4, Normal gland +4) | 2 | 0.470 ± 0.002 | +0.020 | Yes (2 seeds; each passes 0.0164) | 0.488 ± 0.018 | 0.799 | 0.636 | 0.122 | 0.325 |
| `m2_ce_dice_sd4*` | M2 CE + Dice (1:1) | 2 | 0.470 ± 0.009 | +0.020 | Unclear (2 seeds; +0.013 and +0.026) | 0.483 ± 0.025 | 0.797 | 0.649 | 0.107 | 0.327 |
| `m3_hed_sd4*` | M3 HED stain jitter (scale ±0.25, shift ±0.05) | 3 | 0.472 ± 0.009 | +0.022 | Yes | 0.483 ± 0.002 | 0.798 | 0.645 | 0.125 | 0.319 |
| `m2m3_ce_dice_hed_sd4*` | M2 + M3 | 3 | 0.479 ± 0.016 | +0.029 | Yes; not against M3 (+0.007) | 0.484 ± 0.018 | 0.800 | 0.638 | 0.144 | 0.335 |
| `m1m3_sampling_hed_sd4*` | M1 + M3, our settings | 3 | 0.461 ± 0.014 | +0.011 | No | 0.473 ± 0.015 | 0.796 | 0.646 | 0.123 | 0.279 |
| `m1m3_b2recipe_sd4*` | M1 + M3, settings of `b2_m13_samp_hed` | 3 | 0.487 ± 0.011 | +0.037 | Yes; just against M3 (+0.015); not against M2 + M3 (+0.008) | 0.514 ± 0.021 | 0.800 | 0.653 | 0.133 | 0.362 |

Settings of the two M1 + M3 rows:

| | Class-aware sampling | Augmentation |
|---|---|---|
| Our settings | +4 for a patch with any In situ, +4 for any Normal gland | HED, scale U(0.75, 1.25), shift U(−0.05, 0.05) |
| B2 recipe | defaults: +3 for In situ share ≥ 1%, +6 for Normal gland share ≥ 1% | HED at the default strength (0.05) plus colour jitter |

Both keep fp32 like every other B3 run here (the B2 runs used fp16).

- M3, M2 + M3 and M1 + M3 with the B2 recipe beat B3 by more than 0.0134. M1 alone also passes on its two seeds. M2 alone passes on one of its two seeds.
- M1 + M3 with the B2 recipe beats M3 by 0.015, just above 0.0134. It beats M2 + M3 by only 0.008, which is no clear difference.
- M1 + M3 with our own settings gains 0.011, below the threshold.

#### Must-check metrics

Weights: best Validation epoch (`best.pt`), plain inference. Predictions were saved as PNG and scored with `scripts/evaluate.py` against the three B3 seeds. Δ is the 3-seed mean minus the B3 3-seed mean (M1 and M2: 2-seed means). The threshold is each metric's threshold for 3-seed means (Section 5.3); a move against mIoU larger than it is a flag.

| Metric | B3 | Δ M1 | Δ M2 | Δ M3 | Δ M2 + M3 | Δ M1 + M3 (ours) | Δ M1 + M3 (B2 recipe) | Threshold |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| mIoU | 0.462 | +0.026 | +0.021 | +0.021 | +0.022 | +0.012 | +0.052 | 0.013 |
| IoU Other | 0.802 | −0.002 | −0.006 | −0.003 | −0.001 | −0.006 | −0.006 | 0.004 |
| IoU Invasive | 0.634 | −0.014 | +0.015 | +0.009 | +0.005 | −0.005 | −0.012 | 0.010 |
| IoU In situ | 0.103 | +0.015 | +0.045 | +0.039 | +0.044 | +0.010 | +0.057 | 0.017 |
| IoU Normal gland | 0.308 | +0.106 | +0.030 | +0.040 | +0.040 | +0.047 | +0.171 | 0.021 |
| In situ→Invasive rate (lower is better) | 0.617 | −0.023 | −0.054 | −0.065 | −0.065 | −0.021 | −0.162 | 0.021 |
| Per-ROI mIoU | 0.567 | −0.056 | −0.023 | +0.001 | −0.023 | −0.042 | −0.063 | 0.013 |
| Per-patient mIoU | 0.546 | −0.047 | −0.002 | +0.003 | −0.011 | −0.032 | −0.049 | 0.016 |
| Boundary F1 (16 px) | 0.399 | −0.024 | +0.004 | +0.015 | +0.007 | −0.019 | −0.007 | 0.006 |
| Lesion recall In situ | 0.185 | +0.037 | +0.037 | +0.111 | +0.148 | +0.000 | +0.111 | 0.063 |
| Lesion recall Normal gland | 0.437 | +0.201 | +0.184 | +0.080 | +0.218 | +0.161 | +0.241 | 0.028 |

Regions (3-seed means, M1 and M2 2-seed means; a region is at least 1,000 px):

| Config | In situ regions found (of 9) | Normal gland regions found (of 29) | Predicted In situ regions | Predicted Normal gland regions |
|---|--:|--:|--:|--:|
| B3 | 1.7 | 12.7 | 76 | 49 |
| M1 | 2.0 | 18.5 | 90 | 66 |
| M2 | 2.0 | 18.0 | 75 | 72 |
| M3 | 2.7 | 15.0 | 86 | 46 |
| M2 + M3 | 3.0 | 19.0 | 70 | 76 |
| M1 + M3 (ours) | 1.7 | 17.3 | 87 | 71 |
| M1 + M3 (B2 recipe) | 2.7 | 19.7 | 118 | 79 |

"CI" below is the paired patient-bootstrap 95% CI of one seed against the B3 seeds.

- **M3 moves no must-check metric against mIoU.** In situ IoU rises by 0.039, Normal gland IoU by 0.040, and the In situ→Invasive rate falls by 0.065. Boundary F1 rises by 0.015, and per-ROI and per-patient mIoU stay level. It predicts no more Normal gland regions than B3 (46 vs. 49) but finds more of them (15.0 vs. 12.7 of 29). The gains are uncertain. For seeds 42, 43 and 44, the change in In situ IoU is +0.052 [−0.025, +0.144], +0.045 [−0.016, +0.116] and +0.020 [−0.088, +0.117], and in Normal gland IoU +0.046 [−0.051, +0.156], +0.018 [−0.091, +0.114] and +0.056 [−0.003, +0.149]. Every one of these CIs, and that of mIoU, includes 0. The best mIoU of its three seeds lies within 0.004 (0.481–0.485).
- **M1 + M3 with the B2 recipe trades per-case scores for rare-class recall.** It finds the most Normal gland regions (19.7 of 29). Normal gland IoU rises by 0.171: +0.176 [+0.006, +0.267], +0.167 [−0.253, +0.350] and +0.169 [−0.048, +0.309] for seeds 42, 43 and 44, so the CI excludes 0 for 1 of 3 seeds. In situ IoU rises by 0.057, with every CI including 0: +0.036 [−0.032, +0.103], +0.084 [−0.025, +0.180] and +0.052 [−0.076, +0.194]. The In situ→Invasive rate falls by 0.162. But it also predicts Normal gland in ROIs and patients that have none: Normal gland appears in the truth or the prediction for 14–21 of the 29 patients, against 10–14 for B3. Each such false alarm scores 0 for that class in that ROI or patient. Per-ROI mIoU falls by 0.063 and per-patient mIoU by 0.049, with the CI excluding 0 for 2 of 3 seeds, so by the protocol this is a real trade-off. Invasive IoU (−0.012), Other IoU (−0.006) and boundary F1 (−0.007) are also flags.
- **Every change with M1 shows the same trade-off.** M1 alone and M1 + M3 with our settings also lower per-ROI and per-patient mIoU beyond their thresholds. The B2 results (branch `b2-experiments`) show the same with M1.
- **The settings of M1 + M3 matter.** With our sampling weights and a stronger HED jitter without colour jitter, M1 + M3 gains only 0.011 stable mIoU, and its In situ gain disappears. With the B2 recipe it gains 0.037, close to its 0.042 on B2. The two rows differ in both the sampling weights and the augmentation, so we cannot say which of the two matters more.
- **M2 (CE + Dice) depends on the seed.** Its two seeds gain +0.013 and +0.026 in stable mIoU. M2 + M3 is higher than M3 by 0.007, which is no clear difference, and its three seeds spread over 0.465–0.500 at the best epoch.
- **In situ remains the main error (C2).** M3 still labels 55% of In situ pixels as Invasive tumor (B3: 62%) and finds 2.7 of the 9 In situ regions.
- **Validation has only 29 patients.** The patient-bootstrap 95% CI of each model's mIoU is about 0.12–0.17 wide. For M3 it is 0.401–0.570, 0.412–0.549 and 0.406–0.564 over the three seeds.
- **These changes help B3 more than stronger models.** In the week-2 option runs in `docs/results.md` (branch `results-w2-w3`), HED and class-aware sampling moved the 3-seed stable mIoU of Phikon-v2 and ConvNeXt by −0.007 to +0.009.
- **Test.** These B3 runs are not on the Test list (Section 5.5), so they have no Test score.

Reproduce (about 36–41 minutes per training run and 1 minute per prediction on an RTX 3060, fp32):

```bash
# train and predict one run (repeat for each config in configs/b3_mods/)
python scripts/train.py --config configs/b3_mods/m3_hed_sd42.yaml
python scripts/predict.py --weights weights/v2_b3_m3_hed_sd42/best.pt --split validation --mode plain --save-png

# must-check metrics against the three B3 seeds
python scripts/evaluate.py outputs/v2_b3_m3_hed_sd42/pred_validation_plain \
    outputs/v2_b3_m1m3_b2recipe_sd42/pred_validation_plain \
    --baseline outputs/v2_b3_sd42/pred_validation_plain outputs/v2_b3_sd43/pred_validation_plain \
               outputs/v2_b3_sd44/pred_validation_plain
```

Code changes outside `configs/b3_mods/`: `src/transforms.py` and `src/config.py` gain one option, `aug.hed_beta_sigma`, so the HED shift can differ from the scale. Its default (`None`, shift = scale) keeps the earlier behaviour. Every existing config merges to the same settings as before, and with HED on at the default strength the augmentation output is pixel-identical.

To be added: Validation scores for the modifications, and Test scores for the final model and the control.

## References

- Data: course release derived from the [TIGER challenge](https://tiger.grand-challenge.org/) (CC BY-NC 4.0; TCGA images keep their original terms).

- Code: [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) 0.5.0 for all baseline architectures; ImageNet encoder weights through smp and [timm](https://github.com/huggingface/pytorch-image-models).
- Architectures: [U-Net](https://arxiv.org/abs/1505.04597), [DeepLabV3+](https://arxiv.org/abs/1802.02611), [SegFormer](https://arxiv.org/abs/2105.15203).

## Team

Group K: 鄭愷, 辜勤翰, 江佩霖, 王宇成, 鍾博丞, 鄧力豪, 洪梓毓.
