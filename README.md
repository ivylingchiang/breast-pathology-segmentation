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
| Metrics | Per-class IoU and Dice from a confusion matrix summed over the whole split, 255 excluded; mIoU is the main score |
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
├── docs/        # Dataset statistics and figures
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

Compare runs:

```bash
python scripts/compare.py b1_unet_r34 b2_deeplabv3plus_r34 b3_segformer_mitb2 --split validation
```

Run `--split test` only once, on the final model. Both `predict.py` and `ensemble.py` refuse Test unless `--final` is given.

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

### U-Net Direction A: data-side changes (Validation)

Plan: [docs/unet_experiment_plan.md](docs/unet_experiment_plan.md). Direction A changes only what the model sees during training (`data.*`). It keeps the B1 model (U-Net R34) and the B1 loss (plain cross-entropy).

**Why this direction.** B1 scores IoU 0.003 on In situ and 0.000 on Normal gland (see [Initial results](#initial-results-validation)). Two of the [key challenges](#key-challenges) explain most of this:

- **C1, class imbalance.** In situ and Normal gland are 3.3% and 0.8% of pixels and appear in only 271 and 127 training patches. With uniform sampling and plain cross-entropy, the model can predict only Other and Invasive tumor and still get a low training loss. Class-aware sampling (M1) shows patches that contain the rare classes more often.
- **C3, stain and source shift.** TCGA slides are stained about twice as dark as RUMC, and Normal gland comes mostly from the paler RUMC and JB slides. The model may learn "pale = Normal gland" instead of gland shape. HED stain augmentation (M3), with color and geometric augmentation as follow-ups, breaks this shortcut.

**Setup.** Same as B1 (U-Net R34, CE loss, AdamW lr 3e-4, warmup + cosine, batch 8, seed 42), except for 30 epochs instead of 10. Each run builds on the previous one, changing one setting:

| Run | Change | Config |
|-----|--------|--------|
| ud1 | Class-aware sampler; In situ ×3, Normal gland ×6 | `data.sampler=class_aware` |
| ud2 | Sampler weights ×6 / ×12 | `data.sampler_weights.insitu=6`, `normal=12` |
| ud3 | ud2 + HED stain augmentation | `data.aug.hed=true` |
| ud4 | ud3 + brightness/contrast/saturation jitter | `data.aug.color=true` |
| ud5 | ud4 + random scale and arbitrary-angle rotation | `data.aug.geo=true` |

ud3 uses ×6 / ×12 because ud2 scored higher than ud1. The plan defined ud5 as ud3 + geo, but the run that was done also has color jitter on, so it is ud4 + geo.

**Results.** "Stable" is the mean over the last 6 epochs. The plan selects settings by stable mIoU, because single-epoch scores move by 0.02–0.03 (C4). Per-class columns are stable IoU.

| Run | Best mIoU (epoch) | Stable mIoU | Other | Invasive | In situ | Normal gland |
|-----|------------------:|------------:|------:|---------:|--------:|-------------:|
| B1 (10 ep, reference) | 0.352 (10) | – | 0.783 | 0.623 | 0.003 | 0.000 |
| ud1 | 0.450 (10) | 0.427 | 0.778 | 0.554 | 0.061 | **0.315** |
| ud2 | 0.464 (10) | 0.439 | **0.787** | 0.568 | 0.091 | 0.312 |
| ud3 | 0.464 (16) | **0.447** | 0.783 | 0.585 | 0.108 | 0.312 |
| ud4 | **0.475** (16) | **0.447** | 0.786 | **0.611** | **0.116** | 0.273 |
| ud5 | 0.447 (20) | 0.424 | 0.777 | 0.540 | 0.094 | 0.286 |

- **The sampler fixes most of C1.** With class-aware sampling the U-Net starts predicting Normal gland (0 → about 0.31), and In situ rises from 0.003 to 0.06–0.09. This is the largest gain in Direction A.
- **The later steps are within noise.** ud1 → ud2 → ud3 → ud4 each change stable mIoU by less than 0.03, the threshold the plan set for a single seed. HED (ud3) and color jitter (ud4) raise In situ a little (0.09 → 0.11 → 0.12). ud3 and ud4 tie for the best stable mIoU (0.447).
- **Geometric augmentation hurts.** ud5 is 0.023 below ud4 and scores lower in almost every epoch from 15 to 30, mostly from a drop in Invasive tumor.
- **Common classes pay a cost.** Invasive tumor in ud1–ud5 (0.54–0.61) is mostly more than 0.02 below B1 (0.623). Oversampling the rare classes shifts some Invasive pixels to In situ. The B1 number is from a 10-epoch run, so this needs to be confirmed against a 30-epoch baseline.
- **In situ is still the weakest class (C2).** Even the best run reaches only about 0.12. Changing the data does not give the model the wider context it needs to tell In situ from Invasive tumor.

Limits: one seed per run; trained on Apple MPS (about 8 h per run); the 30-epoch baseline `u0_baseline` has not been run yet, so the B1 row is only a reference. Rerunning ud3 with the same seed gave identical metrics and weights, so the training is deterministic on this setup.
*------*
### U-Net Direction B: loss-side changes (Validation)

Plan: [docs/unet_experiment_plan.md](docs/unet_experiment_plan.md). Direction B changes only the loss (`loss.*`). It keeps the B1 model (U-Net R34) and the B1 data pipeline (uniform sampling, flips and 90° rotations only).

**Why this direction.** Direction A attacks C1 by changing how often the model *sees* rare classes. Direction B attacks C1 by changing how much the model *pays* for getting them wrong. With plain cross-entropy, a pixel of Normal gland (0.8%) costs the same as a pixel of Other (62.9%), so the model can ignore the rare classes. Region losses (Dice, Lovász) score each class as a whole, and class weights raise the cost of rare-class errors.

**Setup.** Same as B1 (U-Net R34, AdamW lr 3e-4, warmup + cosine, batch 8, seed 42), except for 30 epochs instead of 10. Trained on Kaggle (T4, about 2 h per run). Every run starts from the 30-epoch baseline and changes only the loss:

| Run | Change | Config |
|-----|--------|--------|
| u0 (b1_30ep) | 30-epoch baseline, plain CE | – |
| ul1 | CE + Dice | `loss.dice=1.0` |
| ul2 | CE + Lovász-Softmax | `loss.lovasz=1.0` |
| ul3 | Class-weighted CE, weights ∝ freq^-0.5 | `loss.class_weights=sqrt_inv` |
| ul4 | Focal loss only | `loss.ce=0`, `loss.focal=1.0` |
| ul5 | Class-weighted CE, weights ∝ freq^-0.25 | `loss.class_weights=[0.552, 0.648, 1.155, 1.644]` |
| ul6 | Class-weighted CE, weights ∝ freq^-1.0 | `loss.class_weights=[0.040, 0.076, 0.762, 3.123]` |
| ul1_cw (extra) | ul1 + hand-set weights | `loss.dice=1.0`, `loss.class_weights=[1, 1, 3, 2]` |

The plan defines ul5/ul6 as the best of ul1–ul4 with its weight ×0.5 and ×2.0. ul3 won, but multiplying all four class weights by one number only rescales the loss, so we changed the exponent instead (0.25 and 1.0 around ul3's 0.5). Weights are normalized to mean 1 from the training pixel shares (62.8 / 33.1 / 3.3 / 0.8%).

**Results.** "Stable" is the mean over the last 6 epochs; per-class columns are stable IoU. Δ is stable mIoU minus u0.

| Run | Best mIoU (epoch) | Stable mIoU | Δ | Other | Invasive | In situ | Normal gland |
|-----|------------------:|------------:|------:|------:|---------:|--------:|-------------:|
| u0 (b1_30ep) | 0.429 (20) | 0.417 | – | 0.781 | 0.560 | 0.065 | 0.263 |
| ul1 | 0.438 (14) | 0.429 | +0.012 | 0.776 | 0.560 | 0.059 | 0.324 |
| ul2 | 0.431 (27) | 0.426 | +0.009 | **0.781** | 0.542 | 0.062 | 0.317 |
| ul3 | **0.448** (26) | **0.441** | **+0.024** | 0.765 | 0.550 | 0.075 | **0.373** |
| ul4 | 0.442 (20) | 0.421 | +0.004 | 0.774 | **0.577** | **0.098** | 0.237 |
| ul5 | 0.443 (19) | 0.425 | +0.008 | 0.779 | 0.568 | 0.091 | 0.261 |
| ul6 | 0.368 (26) | 0.349 | −0.068 | 0.715 | 0.485 | 0.068 | 0.129 |
| ul1_cw | 0.433 (27) | 0.426 | +0.009 | 0.771 | 0.547 | 0.055 | 0.332 |

- **Class weights (ul3) give the largest gain.** Stable mIoU rises by 0.024, almost all from Normal gland (0.263 → 0.373), the highest Normal gland score in Directions A and B. This clears the 0.0164 single-seed threshold in the main plan but not the 0.03 used for Direction A, so it needs more seeds.
- **Dice and Lovász help Normal gland only.** Both lift it to about 0.32, but stable mIoU moves by about 0.01, within noise. Neither helps In situ.
- **Weighting strength has a sweet spot.** freq^-0.25 (ul5) is too weak to move Normal gland, freq^-0.5 (ul3) is best, and freq^-1.0 (ul6) collapses: Other gets weight 0.04, every class drops, and the score swings between epochs.
- **Focal loss trades Normal gland for In situ.** ul4 has the best In situ in Direction B (0.098) and the best Invasive tumor, but Normal gland falls below u0, so the net change is about zero.
- **In situ stays below 0.10 for every loss (C2).** Changing what the model pays for errors does not give it the context it needs.
- **Compared with Direction A**, the sampler (ud1–ud4) helps In situ more and class weights (ul3) help Normal gland more. They act on different classes, so ul3 is the Direction B candidate for the combined run.

Limits: one seed per run. u0 is the 30-epoch baseline for both directions; Direction A's numbers came from MPS and Direction B's from Kaggle, so small differences between the two directions may come from the hardware.
*------*
To be added: Test scores for the final model.(to be deleted)

*------*
### Combined runs (Direction A + B)

Both runs start from ud4 (class-aware sampler 6/12 + HED + color jitter) on B1 U-Net R34, 30 epochs. Δ is stable mIoU minus u0.

| Run | Change on top of ud4 | Seed | Best mIoU (epoch) | Stable mIoU | Δ | Other | Invasive | In situ | Normal gland |
|---|---|---|---|---|---|---|---|---|---|
| uc1 | + sqrt_inv class weights (ul3) | 42 | 0.450 (17) | 0.426 | +0.009 | 0.767 | 0.568 | 0.092 | 0.278 |
| uc2 | + Dice 1.0 (ul1) | 42 | 0.472 (16) | 0.453 | +0.036 | 0.781 | 0.597 | 0.119 | 0.316 |
| uc2 | + Dice 1.0 (ul1) | 43 | 0.468 (16) | 0.432 | +0.015 | 0.784 | 0.593 | 0.080 | 0.273 |
| uc2 | + Dice 1.0 (ul1) | 44 | 0.478 (7) | 0.437 | +0.020 | 0.779 | 0.596 | 0.111 | 0.261 |
| **uc2 mean ± std** | | 42–44 | 0.473 | **0.441 ± 0.011** | **+0.024** | 0.781 ± 0.003 | 0.595 ± 0.002 | 0.103 ± 0.021 | 0.283 ± 0.029 |

- **Stacking two rare-class boosts over-compensates (uc1).** The sampler and class weights both push In situ and Normal gland, and together they score below ud4 alone (0.426 vs 0.447).
- **Dice is the gentler partner (uc2).** Stable mIoU 0.441 ± 0.011 over 3 seeds, +0.024 over u0.
- **Seed variance is about 0.02.** Seed 42 alone (0.453) looked better than ud4 (0.447), but the 3-seed mean (0.441) does not. Other and Invasive barely move between seeds; In situ and Normal gland swing the most because they have few pixels.

### B1 conclusion

The best B1 configuration is uc2: class-aware sampler 6/12 + HED + color jitter + CE + Dice 1.0. Over 3 seeds its stable Val mIoU is 0.441 ± 0.011, +0.024 over u0 (0.417). The gain comes from the rare classes: In situ 0.065 → 0.103 and Normal gland 0.263 → 0.283, while Other and Invasive tumor stay about the same. Stacking two rare-class boosts (uc1) over-compensates. In situ remains the hardest class, and seed-to-seed variance (~0.02) is about as large as most single changes. The team's final model is chosen by comparing the best run of each baseline group (B1, B2, B3).
*------*

## References

- Data: course release derived from the [TIGER challenge](https://tiger.grand-challenge.org/) (CC BY-NC 4.0; TCGA images keep their original terms).

- Code: [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) 0.5.0 for all baseline architectures; ImageNet encoder weights through smp and [timm](https://github.com/huggingface/pytorch-image-models).
- Architectures: [U-Net](https://arxiv.org/abs/1505.04597), [DeepLabV3+](https://arxiv.org/abs/1802.02611), [SegFormer](https://arxiv.org/abs/2105.15203).

## Team

Group K: 鄭愷, 辜勤翰, 江佩霖, 王宇成, 鍾博丞, 鄧力豪, 洪梓毓.
