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

We applied M1–M3 to B2 (DeepLabV3+ R34) one change at a time, then combined the changes that helped. Configs: [configs/b2/](configs/b2/).

Setup: same as the baselines, except training ran on a CUDA GPU (Quadro RTX 4000) with fp16 mixed precision. We reran B2 under these settings as the reference, `b2_base`. Its best mIoU over three seeds is 0.433 ± 0.015, close to the 0.437 measured on Apple MPS.

The main score is **stable mIoU**: the mean Validation mIoU over the last 2 of 10 epochs. The best epoch is the luckiest of 10 noisy values, so it overstates the score. Values are mean ± std over seeds 42, 43 and 44. Δ is the difference to the three-seed mean of `b2_base`. Per-class IoU is also the stable value.

| Config | Change | Seeds | Stable mIoU | Δ | Best mIoU | IoU Other | IoU Invasive | IoU In situ | IoU Normal gland |
|--------|--------|------:|------------:|--:|----------:|----------:|-------------:|------------:|-----------------:|
| `b2_base` | none | 3 | 0.417 ± 0.012 | | 0.433 ± 0.015 | 0.773 | 0.554 | 0.086 | 0.255 |
| `b2_m1_samp` | M1 class-aware sampling | 3 | 0.435 ± 0.016 | +0.018 | 0.456 ± 0.018 | 0.762 | 0.551 | 0.082 | 0.345 |
| `b2_m3_hed` | M3 HED + colour augmentation | 3 | 0.451 ± 0.021 | +0.034 | 0.454 ± 0.021 | 0.777 | 0.579 | 0.111 | 0.335 |
| `b2_m13_samp_hed` | M1 + M3 | 3 | 0.459 ± 0.007 | +0.042 | 0.481 ± 0.011 | 0.767 | 0.563 | 0.099 | 0.406 |
| `b2_m13_dice` | M1 + M3 + M2 CE + Dice | 3 | 0.461 ± 0.006 | +0.044 | 0.472 ± 0.009 | 0.769 | 0.574 | 0.105 | 0.396 |
| `b2_m2_dice` | M2 CE + Dice | 1 | 0.422 | +0.005 | 0.442 | 0.769 | 0.578 | 0.107 | 0.235 |
| `b2_m2_lovasz` | M2 CE + Lovász | 1 | 0.412 | −0.005 | 0.447 | 0.774 | 0.539 | 0.078 | 0.258 |
| `b2_m2_wce` | M2 weighted CE | 1 | 0.416 | −0.002 | 0.427 | 0.747 | 0.546 | 0.086 | 0.283 |

Findings:

- **We recommend M1 + M3 as the B2 recipe.** It raises stable mIoU by 0.042, and each of its three seeds beats every `b2_base` seed. Adding Dice (`b2_m13_dice`) changes stable mIoU by only +0.002, well within noise, so we keep the simpler recipe.
- **M3 helps on its own (+0.034). M1 alone does not clearly help (+0.018).** On seed 42 alone, M1 looked like +0.048; seeds 43 and 44 did not confirm it (C4).
- **The gain is in Normal gland**: stable IoU goes from 0.25 to 0.41. At the best epoch it improves on all three sources. On TCGA it nearly doubles (0.17 to 0.31), which supports C3. The cost is Invasive tumor on TCGA (0.62 to 0.55).
- **In situ does not improve** (0.09 to 0.10). At the best epoch, M1 + M3 still labels half of the In situ pixels as Invasive tumor and gets only a quarter right (C2).
- **The M2 losses alone** are within noise on seed 42. We did not run more seeds for them.
- **TTA** (8 flips and rotations) changes mIoU by −0.008 to +0.008 per seed, so we do not use it.
- **Validation has only 29 patients.** The patient-bootstrap 95% intervals overlap (`b2_base` about 0.35–0.51, M1 + M3 about 0.41–0.54). The gain is consistent across seeds, but its size on new patients is uncertain.

Reproduce (about 10 minutes per run on a Quadro RTX 4000):

```bash
./scripts/run_b2.sh                     # every config in configs/b2/ with seed 42
SEEDS="43 44" ./scripts/run_b2.sh configs/b2/b2_base.yaml configs/b2/b2_m13_samp_hed.yaml
python scripts/compare_seeds.py b2_ --ref b2_base
python scripts/predict.py --run b2_m13_samp_hed_sd42 --split validation --mode tta
```

To be added: Validation scores for the other modifications, and Test scores for the final model and the control.

## References

- Data: course release derived from the [TIGER challenge](https://tiger.grand-challenge.org/) (CC BY-NC 4.0; TCGA images keep their original terms).

- Code: [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) 0.5.0 for all baseline architectures; ImageNet encoder weights through smp and [timm](https://github.com/huggingface/pytorch-image-models).
- Architectures: [U-Net](https://arxiv.org/abs/1505.04597), [DeepLabV3+](https://arxiv.org/abs/1802.02611), [SegFormer](https://arxiv.org/abs/2105.15203).

## Team

Group K: 鄭愷, 辜勤翰, 江佩霖, 王宇成, 鍾博丞, 鄧力豪, 洪梓毓.
