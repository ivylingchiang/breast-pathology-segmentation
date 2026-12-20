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

**Final model: `ens_w7`**, an ensemble of five pathology foundation model networks (UNI2-h and H-optimus-0 with UPerNet decoders). It reaches pooled mIoU **0.672 on Validation** and **0.601 on Test**, against 0.464 and 0.486 for the B3 SegFormer baseline (Test +0.115, 95% CI +0.013 to +0.206). Architecture, results and figures: [Results](#results). Commands: [Reproduce the final model](#reproduce-the-final-model-ens_w7).

## Course requirements and where to find them

The course slides ([slide/Final_project_1124.pdf](slide/Final_project_1124.pdf), pages 9–13) ask for the items below.

| Requirement | Where in this repository | Status |
|---|---|---|
| Code | [src/](src/): data, models, losses, inference and metrics. [scripts/](scripts/): train, predict, ensemble, evaluate, ROI stitching and analysis. The other tracks' code is merged into the same folders and [experiments/](experiments/) | Done |
| Model weights | Not in git: the five `final.pt` files of `ens_w7` total 7.8 GB, and weights fine-tuned from UNI2-h may not be redistributed. File names, sizes and SHA-256: [results/final_w7/weights_sha256.txt](results/final_w7/weights_sha256.txt). See [Weights](#weights) | **Open:** the team must decide how the weights reach the TAs |
| Validation and Test results | One prediction per patch from `ens_w7`: a 512×512 single-channel PNG with the patch's file name and values 0–3. [results/final_w7/out/pred_validation/](results/final_w7/out/pred_validation/) has 764 files; [pred_test/](results/final_w7/out/pred_test/) has 766. Scores per class and per source: `out/metrics_{validation,test}.json` and `eval_*.md` in [results/final_w7/](results/final_w7/). Whole-ROI predictions and per-ROI scores: `out/rois_{validation,test}/` | Done |
| Environment | [Setup](#setup): `requirements.txt`, `requirements-gpu.txt`, and the exact package list of the GPU machine in [results/env/pip_freeze_5090.txt](results/env/pip_freeze_5090.txt) | Done |
| README with training and inference commands | [Reproduce the final model](#reproduce-the-final-model-ens_w7). The inference commands were checked on 2026-12-20 on a clean copy of the repository | Done |
| One baseline and at least two modifications, compared on Validation | [Ablation study](#ablation-study): 3 baselines × 3 seeds, M1–M3 on each baseline, and each step from the baseline to `ens_w7` | Done |
| Train on Train, choose on Validation, use Test only for the final evaluation | [Evaluation protocol](#evaluation-protocol). `predict.py`, `ensemble.py` and `evaluate.py` refuse Test unless `--final` is given | Done |
| Own metrics, with the reasons and how they are computed | [docs/evaluation.md](docs/evaluation.md) | Done |
| Predictions stitched into whole ROIs: image, label, prediction | [scripts/stitch_rois.py](scripts/stitch_rois.py). Examples: [Validation](docs/figures/ens_w7/04_gallery_validation.jpg), [Test](docs/figures/ens_w7/05_gallery_test.jpg) | Done |
| Pretrained weights, code and tools disclosed | [References](#references) | Done |
| Report (A4, Word converted to PDF) and slides (PDF), with team roles, in `Group_K.zip` | [report/](report/) holds a LaTeX draft. The figures for the report are in [docs/figures/ens_w7/](docs/figures/ens_w7/) | **Open:** team |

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
- **Test.** Models, weights and settings are chosen on Validation only. Test only measures the chosen final model and the control: on 2026-12-16 for `ens_w4` and the control, on 2026-12-18 for `ens_w6`, chosen on Validation after week 6, on 2026-12-19 for `ens_w6` with the In situ filter, chosen on Validation after the 12/19 ablations, and on 2026-12-20 for `ens_w7`, chosen on Validation after week 7. Nothing is chosen or tuned on Test.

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

Outcome (details in [Results](#results)): M4 and M7 gave the large gains, and the final model uses two pathology foundation model encoders with UPerNet decoders. M1–M3 did not beat seed noise for the foundation models. M5 helped only SegFormer at half resolution until week 6, when 1024 px crops plus an In situ vs Invasive loss, used only to split the tumour into In situ and Invasive, raised In situ IoU in the final model. M6 is part of the final model: TTA and ensembling since week 2, and since week 7 (`ens_w7`) overlapping sliding windows for the two base members.

## Repository layout

```
.
├── configs/     # Experiment configs
├── scripts/     # Entry points: train, predict, evaluate, stitch ROIs, analysis
├── src/         # Library code: datasets, models, losses, metrics
├── notebooks/   # Exploratory notebooks only; final code goes in src/ and scripts/
├── docs/        # Dataset statistics, figures, evaluation protocol, results
│   └── tracks/  # Write-up of each merged experiment branch (B1, B2, B3, SegNeXt fusion)
├── experiments/ # Self-contained releases with their own code (segnext_fusion_v3_20261214)
├── results/     # Small result files behind docs/results.md (metrics, decisions, run configs)
├── report/      # LaTeX report (arXiv style)
├── data/        # Dataset (not tracked)
├── outputs/     # Predictions, logs (not tracked)
├── weights/     # Model checkpoints (not tracked)
└── slide/       # Course slides
```

## Setup

Python 3.9 or later. The final model was trained and run on Debian Linux with Python 3.11.18, PyTorch 2.8.0 with CUDA 12.8, one NVIDIA RTX 5090 (32 GB) and 62 GB of RAM. The first baselines ran on Apple Silicon (MPS); the other tracks trained on their own GPUs (Kaggle T4, Quadro RTX 4000, RTX 3060; see [docs/tracks/](docs/tracks/)). The exact package list of the GPU machine is in [results/env/pip_freeze_5090.txt](results/env/pip_freeze_5090.txt).

```bash
python3 -m venv .venv
source .venv/bin/activate
# CUDA build of PyTorch (skip on CPU or Apple MPS):
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt -r requirements-gpu.txt
```

`requirements.txt` includes PyTorch 2.8, segmentation_models_pytorch 0.5 and timm 1.0, and is enough for the baselines. `requirements-gpu.txt` adds transformers and OpenCV for the foundation models, the augmentations and the full metric panel. Training picks CUDA, then Apple MPS, then CPU.

## Reproduce the final model (`ens_w7`)

`ens_w7` has five members ([architecture diagram](docs/figures/ens_w7/00_architecture.png); spec: [results/final_w7/ensemble.json](results/final_w7/ensemble.json)):

- **Two base members** decide Other, Normal gland and how much of each pixel is tumour: UNI2-h + UPerNet and H-optimus-0 + UPerNet, both seed 43. Each is predicted on overlapping 512 px windows over the whole ROI, with 8-way flip/rotation TTA, averaged with the same pass on the ROI scaled to 0.75 (mode `slide512ms`).
- **Three In situ members** decide which share of the tumour is In situ: UNI2-h + UPerNet trained on 1024 px ROI crops with an extra In situ vs Invasive loss (seeds 42–44). Each 512 px patch is predicted separately with TTA (mode `tta`).
- **An In situ filter** then relabels In situ areas of each stitched ROI that are smaller than 2000 px or that the In situ members are less than 80% sure of.

Set `ALLOW_ROI_CONTEXT=1` for every step. The windows and the 1024 px crops use the images of neighbouring patches of the same ROI, never their labels.

**1. Data, cache and encoder weights.** Put the dataset in `data/TIGER_4class_student/` ([Dataset](#dataset)). UNI2-h and H-optimus-0 are gated on Hugging Face, so accept their terms with your account first.

```bash
export ALLOW_ROI_CONTEXT=1
python scripts/cache_data.py      # decodes the PNGs into data/cache/ (about 9 GB); training and window inference read it
huggingface-cli login
python scripts/download_weights.py --fm uni2h hopt0 --fm-only
export HF_HUB_OFFLINE=1
```

**2. Train the five members** on Train only. Each run has a fixed number of epochs, and `final.pt` holds the last epoch. On the RTX 5090 a run takes about 25 min (UNI2-h), 49 min (H-optimus-0) or 58 min (each 1024 px run), about 4.1 GPU hours in all.

```bash
for r in w_uni2h_e6_lr5e-05_base_sd43 w_hopt0_e6_lr5e-05_base_sd43 \
         w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd42 w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd43 \
         w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd44; do
  python scripts/train.py --config results/run_configs/$r.yaml      # writes weights/$r/final.pt
done
```

To skip training, put the five trained `final.pt` files in `weights/<run>/` ([Weights](#weights)).

**3. Predict, fuse, filter and write one PNG per patch.** `ensemble.py apply` predicts every member in the mode that the spec gives it. It then fuses the members, applies the In situ filter, and writes `metrics_<split>.json` and `pred_<split>/<patch_id>.png`.

```bash
python scripts/ensemble.py apply --ensemble results/final_w7/ensemble.json --split validation --out outputs/final_w7
python scripts/ensemble.py apply --ensemble results/final_w7/ensemble.json --split test --final --out outputs/final_w7
```

To keep each member's probabilities, for example to try other ensembles, predict the members first. `ensemble.py` then reads `outputs/<run>/probs_<split>_<mode>.npy` instead of predicting again:

```bash
python scripts/predict.py --run w_uni2h_e6_lr5e-05_base_sd43 --ckpt final --split validation --mode slide512ms --save-probs
python scripts/predict.py --run w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd42 --ckpt final --split validation --mode tta --save-probs
```

**4. Score the predictions and stitch them into whole ROIs.** `evaluate.py` computes the full metric panel ([docs/evaluation.md](docs/evaluation.md)). `stitch_rois.py` writes whole-ROI PNGs, figures (image | ground truth | prediction | errors) and per-ROI scores. Neither script runs a model.

```bash
python scripts/evaluate.py outputs/final_w7 --out outputs/final_w7/evaluation_validation.json
python scripts/evaluate.py outputs/final_w7 --split test --final --out outputs/final_w7/evaluation_test.json
python scripts/stitch_rois.py --split validation --pred ens_w7=outputs/final_w7/pred_validation --out outputs/final_w7/rois_validation
python scripts/stitch_rois.py --split test --pred ens_w7=outputs/final_w7/pred_test --out outputs/final_w7/rois_test
```

`evaluate.py` adds paired comparisons when it is given `--baseline` runs. The figures of the final model come from [results/final_w7/figures/](results/final_w7/figures/).

**Checked on 2026-12-20.** On a clean copy of the repository on the GPU machine (data and weights linked, `outputs/` empty), the Validation command of step 3 rebuilt `ens_w7` from the five `final.pt` files: mIoU 0.6722 with the same confusion matrix, and all 764 PNGs byte-identical to [results/final_w7/out/pred_validation/](results/final_w7/out/pred_validation/) ([results/final_w7/repro/](results/final_w7/repro/)).

**Inference cost.** Validation (764 patches, 46 ROIs) takes 33 min on one RTX 5090 for all five members, model loading included. Most of it is the two base members with `slide512ms`: on Test (766 patches) they took 11 min (UNI2-h) and 17 min (H-optimus-0). The window inference of the base members needs about 6 times as many forward passes as per-patch TTA.

## Weights

Weights are not in git (see `.gitignore`). The five `final.pt` files of `ens_w7` total 7.8 GB, and weights fine-tuned from UNI2-h may not be redistributed. They are stored on the team's GPU machine as `weights/<run>/final.pt`. Each file includes its training config, so `scripts/predict.py --weights <file>` needs no other file. Full SHA-256 hashes are in [results/final_w7/weights_sha256.txt](results/final_w7/weights_sha256.txt).

| Run | Role in `ens_w7` | Encoder (licence of its pretrained weights) | Size | SHA-256 (first 16 hex digits) |
|---|---|---|--:|---|
| `w_uni2h_e6_lr5e-05_base_sd43` | Base member (`slide512ms`) | [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) (CC-BY-NC-ND 4.0) | 1.38 GB | `b72e53e445dbbba5` |
| `w_hopt0_e6_lr5e-05_base_sd43` | Base member (`slide512ms`) | [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) (Apache 2.0) | 2.29 GB | `959f144896f332a4` |
| `w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd42` | In situ member (`tta`) | UNI2-h (CC-BY-NC-ND 4.0) | 1.38 GB | `4c8a5522d9901b15` |
| `w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd43` | In situ member (`tta`) | UNI2-h (CC-BY-NC-ND 4.0) | 1.38 GB | `5d0e6e7fad99b46d` |
| `w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd44` | In situ member (`tta`) | UNI2-h (CC-BY-NC-ND 4.0) | 1.38 GB | `428ed726fcc0b7b9` |

The checkpoints of weeks 2–3 are in a private Hugging Face repository of the team. Those of weeks 4–6, including these five, exist only on the GPU machine, as do the 3-seed baseline reruns ([results/baselines/](results/baselines/)). The other tracks trained on their own machines ([docs/tracks/](docs/tracks/)).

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

Run Test only for the final model chosen on Validation and the control. `predict.py`, `ensemble.py` and `evaluate.py` refuse Test unless `--final` is given.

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

Weeks 2–5 have their own plans, chosen with `PLAN`:

| Plan | Stages | What it tests |
|---|---|---|
| [scripts/plan_w2.py](scripts/plan_w2.py) (`PLAN=w2`) | 10–17 | Training length, recipe options and context, 3 seeds each |
| [scripts/plan_w3.py](scripts/plan_w3.py) (`PLAN=w3`) | 20–22 | Lower input resolution (scale 0.5, 0.25) and fine-tuning on upscaled input |
| [scripts/plan_w4.py](scripts/plan_w4.py) (`PLAN=w4`) | 30–35 | Four larger pathology foundation models in place of Phikon-v2 ([configs/base/pfm_*.yaml](configs/base/)), then [scripts/decide_final.py](scripts/decide_final.py) replaces the final model only if the new ensemble passes two checks |
| [scripts/plan_w5.py](scripts/plan_w5.py) (`PLAN=w5`) | 43–48 | Four more pathology foundation models (CONCH, Midnight-12k, Prov-GigaPath, H-optimus-1; a model without access is left out), and the best week-4 encoder with 1024 px crops or a frozen encoder + CNN adapter. The final-model check runs as a report only (`--dry-run`), because Test was already used |

The week-4 encoders and three of the week-5 ones are gated on Hugging Face. Accept each model's terms with your account, then:

```bash
huggingface-cli login
python scripts/download_weights.py --fm hibou hopt0 uni2h vir2 --fm-only
PLAN=w4 W4_MODELS=hibou,hopt0,uni2h,vir2 DEADLINE="..." ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh
python scripts/download_weights.py --fm conch midnight gigapath hopt1 --fm-only
PLAN=w5 W5_MODELS=conch,midnight,gigapath,hopt1 W5_ORDER=cheap DEADLINE=none ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh
```

Stitch saved patch predictions back into full ROIs. This writes full-ROI prediction PNGs, figures (image | ground truth | each prediction | errors), per-ROI scores, and checks against the provided ROI masks. It reads saved PNGs only and runs no model ([docs/results.md](docs/results.md), Section 9.1):

```bash
python scripts/stitch_rois.py --split validation \
    --pred ens_w6=outputs/final/pred_validation \
    --pred ens_w4=outputs/final_ens_w4/pred_validation \
    --pred control_sd42=outputs/t1_sf2_r0_sd42/pred_validation_plain \
    --out outputs/final/rois_validation
```

## Results

Numbers are on Validation (29 patients) unless marked Test. **Test was run on 2026-12-16** for `ens_w4` and the control, **on 2026-12-18** for `ens_w6`, the model chosen on Validation after week 6, **on 2026-12-19** for `ens_w6` with the In situ filter, and **on 2026-12-20** for `ens_w7`, the model chosen on Validation after week 7 (see [Test result](#test-result-2026-12-16-to-2026-12-20) below). Full write-up, with every decision and its numbers: [docs/results.md](docs/results.md). The files behind it (metrics, decisions, run configs, ensemble specs) are in [results/](results/).

### Progress

| Week | Model | Runs | mIoU | IoU In situ |
|---|---|---|--:|--:|
| 0 | B3 SegFormer MiT-B2 baseline (MPS) | 1 seed | 0.483 | 0.141 |
| 1 | Control: B3 recipe on the GPU machine | seeds 42–44 | 0.464 | 0.102 |
| 1–2 | Phikon-v2 + UPerNet, 6 epochs, TTA | 3 seeds | 0.515 | 0.055 |
| 3 | SegFormer MiT-B2 at scale 0.5, sliding window + TTA | 3 seeds | 0.529 | 0.190 |
| 2 | `ens_w2b`: Phikon-v2 + SegFormer, class bias (final until 12/12) | ensemble | 0.582 | 0.193 |
| 4 | UNI2-h + UPerNet, TTA | 3 seeds | 0.592 | 0.192 |
| 4 | H-optimus-0 + UPerNet, TTA | 3 seeds | 0.592 | 0.176 |
| 4 | `ens_w4`: UNI2-h + H-optimus-0 (final 12/12–12/18) | ensemble | 0.625 | 0.227 |
| 5 | Midnight-12k + UPerNet, TTA | 3 seeds | 0.533 | 0.139 |
| 5 | Prov-GigaPath + UPerNet, TTA | 3 seeds | 0.518 | 0.090 |
| 5 | CONCH + UPerNet, TTA | 3 seeds | 0.509 | 0.080 |
| 5 | UNI2-h, 1024 px ROI crops, TTA | 3 seeds | 0.597 | 0.290 |
| 5 | `ens_w5`: `ens_w4` + 2 UNI2-h week-5 runs (report only; ties with `ens_w4`) | ensemble | 0.630 | 0.259 |
| 6 | UNI2-h + In situ vs Invasive loss, TTA | 3 seeds | 0.598 | 0.215 |
| 6 | UNI2-h, 1024 px ROI crops + In situ vs Invasive loss, TTA | 3 seeds | 0.599 | 0.325 |
| 6 | `ens_w6` (12/18): `ens_w4`, with the In situ share from the three 1024 px + loss runs | ensemble | 0.655 | 0.344 |
| 6 | `ens_w6` since 12/19: the same + In situ filter (small or uncertain In situ areas dropped; per-ROI mIoU 0.665 → 0.710) | ensemble | 0.665 | 0.376 |
| 7 | **`ens_w7` (12/20): `ens_w6` with its two base members predicted on overlapping 512 px windows plus a 0.75-scale pass (final)** | ensemble | **0.672** | **0.377** |
| Test | `ens_w4` on Test (12/16) | ensemble | 0.565 | 0.271 |
| Test | `ens_w6` on Test (12/18, without the filter) | ensemble | 0.589 | 0.366 |
| Test | `ens_w6` on Test (12/19, with the filter) | ensemble | 0.595 | 0.384 |
| Test | **`ens_w7` on Test (12/20)** | ensemble | **0.601** | **0.381** |
| Test | Control on Test (12/16) | seeds 42–44 | 0.486 | 0.146 |

Single models are 3-seed means. Ensembles are scored once, and their members were chosen on Validation, so their scores are optimistic.

### Final model: `ens_w7` (since 2026-12-20)

`ens_w7` is `ens_w6` (below) with one change at inference. Its two base members, UNI2-h and H-optimus-0, no longer predict each 512 px patch on its own: they predict overlapping 512 px windows over the whole ROI (stride 256, Gaussian weights, D4 TTA), averaged with a second pass on the ROI scaled to 0.75, as the `exp/segnext-fusion` track does. The three In situ models, the fusion and the In situ filter are unchanged; the In situ models stay on per-patch TTA, because with windows they lose most of TCGA's In situ. On Validation this gains +0.007 over `ens_w6` (+0.001 to +0.020), and chosen on half the patients it stays ahead on the other half in 15 of 20 splits. Test, run once on 2026-12-20: 0.601, against 0.595 for `ens_w6` (+0.006, −0.004 to +0.023). The spec is [results/final_w7/ensemble.json](results/final_w7/ensemble.json) ([docs/results.md](docs/results.md), Section 15).

![Architecture of ens_w7: two base members on overlapping windows at two scales, three In situ members per patch, subtype fusion and the In situ filter](docs/figures/ens_w7/00_architecture.png)

`ens_w6` is `ens_w4` with a subtype fusion. The two `ens_w4` members decide Other, Normal gland and how much of each pixel is tumour, as before: [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) (ViT-H/14) and [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) (ViT-g/14, 1.1B parameters), each with a UPerNet decoder and the same recipe (6 epochs, encoder LR 5e-5, D4 augmentation, cross-entropy, EMA), 8-way flip/rotation TTA, probabilities averaged, no class bias. Inside the tumour, the share that is In situ comes from three more UNI2-h runs (seeds 42–44). They were trained on 1024 px ROI crops with an extra loss term: a cross-entropy between Invasive and In situ on the pixels labelled one of the two (weight 0.5, In situ weighted ×2; `loss.subtype` in [src/losses.py](src/losses.py)). Other and Normal gland therefore cannot change; only the split between In situ and Invasive moves. The spec is [results/ensembles/ens_w6/ensemble.json](results/ensembles/ens_w6/ensemble.json), applied by `scripts/ensemble.py`.

**Since 2026-12-19, `ens_w6` also has an In situ filter.** After the patches of each ROI are stitched, every In situ area smaller than 2000 px, or where the three In situ models' mean In situ share is below 0.8, is relabelled to the best other class. It uses only the predictions and the patch positions, never the source of a patch. On Validation it removes the square In situ false positives: pooled mIoU 0.655 → 0.665, per-ROI mIoU 0.665 → 0.710, In situ lesion F1 0.319 → 0.500, with the same 6 of 9 In situ regions found. It was chosen on Validation only ([docs/results.md](docs/results.md), Section 14.6, A6). Test was then run once for this version, on 2026-12-19: 0.595, against 0.589 for the 12/18 version (+0.005, −0.003 to +0.027), with per-ROI mIoU 0.690 → 0.709 (+0.019, +0.002 to +0.040).

The team's final model was to be decided together with Kevin's `exp/segnext-fusion` v3 ensemble. On Validation, adding v3, or any subset of its 7 members, to the filtered `ens_w6` gives no gain (K1–K3, [docs/results.md](docs/results.md), Sections 14.7 and 14.8), so the pick is our model alone. On Test the two tracks are close: `ens_w7` 0.601, `ens_w6` 0.595, v3 0.596.

| Metric | `ens_w7` Validation | `ens_w7` Test | `ens_w6` Validation | `ens_w6` Test |
|---|--:|--:|--:|--:|
| **mIoU** (95% patient-bootstrap CI) | **0.672** (0.57–0.75) | **0.601** (0.48–0.71) | 0.665 (0.56–0.74) | 0.595 (0.47–0.70) |
| IoU Other / Invasive / In situ / Normal gland | 0.820 / 0.706 / 0.377 / 0.785 | 0.832 / 0.710 / 0.381 / 0.481 | 0.816 / 0.703 / 0.376 / 0.765 | 0.830 / 0.706 / 0.384 / 0.460 |
| In situ→Invasive rate (lower is better) | 0.361 | 0.297 | 0.362 | 0.308 |
| In situ regions found / predicted | 6 of 9 / 16 | 15 of 28 / 30 | 6 of 9 / 20 | 15 of 28 / 27 |
| In situ lesion F1 | 0.571 | 0.551 | 0.500 | 0.545 |
| Per-ROI / per-patient mIoU | 0.713 / 0.703 | 0.710 / 0.672 | 0.710 / 0.698 | 0.709 / 0.670 |
| Worst-10% ROI mIoU | 0.378 | 0.290 | 0.375 | 0.311 |
| Boundary F1 (16 px) | 0.584 | 0.514 | 0.574 | 0.509 |
| mIoU by source: TCGA / RUMC / JB | 0.578 / 0.745 / 0.797 | 0.507 / 0.616 / 0.554 | 0.568 / 0.732 / 0.804 | 0.510 / 0.607 / 0.531 |
| Δ mIoU vs `ens_w6` (paired patient bootstrap) | +0.007 (+0.001 to +0.020) | +0.006 (−0.004 to +0.023) | | |
| **Δ mIoU vs the control** (paired patient bootstrap) | **+0.208 (+0.120 to +0.282)** | **+0.115 (+0.013 to +0.206)** | +0.201 (+0.113 to +0.275) | +0.109 (+0.015 to +0.188) |

- **Chosen on Validation only.** `ens_w7` was picked among 12 combinations of inference modes for the 5 models (and the same 12 without the filter); Test was then run for that pick alone ([docs/results.md](docs/results.md), Sections 15.2 and 15.4). For `ens_w6`, which model set gives the In situ share (three candidates) and how much weight it gets (0.25–1) were chosen among 13 options, `ens_w4` included. Chosen on half the patients and scored on the other half, the pick beat `ens_w4` in 17 of 20 splits (+0.011 ± 0.016). Test was then run for that pick alone ([docs/results.md](docs/results.md), Section 14). The filter was chosen on Validation in the same way, and Test was run once more for the filtered version alone.
- **What the windows change.** The gain of `ens_w7` over `ens_w6` is in Normal gland (Validation 0.765 → 0.785, Test 0.460 → 0.481) and at the Other / Invasive boundary; In situ does not move. On Test JB gains most (0.531 → 0.554); TCGA Normal gland stays the main failure (0.061).
- **The gain is In situ.** In situ IoU rises on every source; on Test (12/18 version, against `ens_w4`), RUMC and JB go from 0.000 to 0.163 and 0.193, and TCGA from 0.336 to 0.417. Against the control on Test, `ens_w6` is the first final model whose mIoU gain has a CI that excludes 0. Against `ens_w4` the gain has a CI that includes 0 on both splits, because In situ comes from few patients.
- **Small In situ false positives, and the filter.** In ROIs with no In situ, the 12/18 version sometimes called a few patches In situ (6 of 39 such ROIs on Validation, 2 of 38 on Test), with square edges because the share is decided per 512 px patch. Per-ROI and per-patient mIoU count In situ with IoU 0 in such a ROI, so they dropped slightly, as did In situ lesion F1. The filter removes most of these areas: predicted In situ regions fall from 43 to 20 on Validation and from 56 to 27 on Test, with the same regions found. On Test it also removes all of JB's In situ (In situ IoU on JB 0.193 → 0.000), while TCGA rises from 0.417 to 0.438 and RUMC from 0.163 to 0.173; Normal gland lesion F1 falls from 0.690 to 0.641.
- Inference runs 5 models: the 2 base members on overlapping windows at two scales, and the 3 In situ models per 512 px patch, all with 8-way flip/rotation TTA.

Figures of `ens_w7` (made by [results/final_w7/figures/](results/final_w7/figures/) from the saved predictions):

![IoU per class and mIoU of ens_w4, ens_w6 and ens_w7 on Validation and Test](docs/figures/ens_w7/01_iou_val_test.png)

![Confusion matrices of ens_w7 on Validation and Test, row-normalised](docs/figures/ens_w7/02_confusion_matrix.png)

![Pixels that moved between cells of the confusion matrix, ens_w7 minus ens_w6](docs/figures/ens_w7/03_confusion_change_vs_ens_w6.png)

Whole ROIs (image | ground truth | `ens_w7` | `ens_w6` | errors of `ens_w7`): [Validation](docs/figures/ens_w7/04_gallery_validation.jpg) and [Test](docs/figures/ens_w7/05_gallery_test.jpg). Each gallery shows ROIs that improved, a correct In situ, an In situ case that is still missed and a ROI that got worse.

![Test gallery of ens_w7](docs/figures/ens_w7/05_gallery_test.jpg)

![ens_w6 on a TCGA ROI where ens_w4 found no In situ](docs/figures/roi_val_0194_insitu_w6.jpg)

The previous final, `ens_w4` (2026-12-12 to 2026-12-18), is kept in `outputs/final_ens_w4` on the GPU machine. It had replaced `ens_w2b` after two checks: like for like without class bias, +0.070 (+0.010 to +0.131); and with the members re-selected on half the patients and scored on the other half, +0.077 ± 0.046, ahead in 19 of 20 splits ([docs/results.md](docs/results.md), Section 6.3).

### Test result (2026-12-16 to 2026-12-20)

Test was run on 2026-12-16 for `ens_w4` and the control (3 seeds), on 2026-12-18 for `ens_w6`, chosen on Validation after week 6, on 2026-12-19 for `ens_w6` with the In situ filter, chosen on Validation after the 12/19 ablations, and on 2026-12-20 for `ens_w7`, chosen on Validation after week 7. Nothing was chosen or tuned on Test ([docs/results.md](docs/results.md), Sections 1.1, 14.5 and 15.4; files in [results/test/](results/test/), [results/w6/](results/w6/) and [results/final_w7/](results/final_w7/)).

| Metric (Test) | `ens_w7` (12/20) | `ens_w6` (12/19, with the filter) | `ens_w6` (12/18) | `ens_w4` | Control (3-seed mean) | Δ `ens_w7` − control (95% CI) |
|---|--:|--:|--:|--:|--:|--:|
| **mIoU** | **0.601** (Validation 0.672) | 0.595 (Validation 0.665) | 0.589 (Validation 0.655) | 0.565 (Validation 0.625) | 0.486 (Validation 0.464) | **+0.115 (+0.013 to +0.206)** |
| IoU Other / Invasive / In situ / Normal gland | 0.832 / 0.710 / 0.381 / 0.481 | 0.830 / 0.706 / 0.384 / 0.460 | 0.831 / 0.699 / 0.366 / 0.462 | 0.831 / 0.697 / 0.271 / 0.462 | 0.855 / 0.708 / 0.146 / 0.233 | In situ +0.235 (+0.065 to +0.394) |
| In situ→Invasive rate (lower is better) | 0.297 | 0.308 | 0.295 | 0.476 | 0.582 | −0.286 (−0.374 to −0.024) |
| Per-ROI / per-patient mIoU | 0.710 / 0.672 | 0.709 / 0.670 | 0.690 / 0.653 | 0.698 / 0.655 | 0.632 / 0.599 | +0.078 (+0.033 to +0.119) / +0.073 (+0.021 to +0.118) |
| Boundary F1 (16 px) | 0.514 | 0.509 | 0.496 | 0.516 | 0.366 | +0.148 (+0.048 to +0.222) |
| Tumour Dice | 0.846 | 0.844 | 0.845 | 0.845 | 0.867 | −0.021 (−0.110 to +0.031) |
| mIoU by source: TCGA / RUMC / JB | 0.507 / 0.616 / 0.554 | 0.510 / 0.607 / 0.531 | 0.503 / 0.605 / 0.576 | 0.482 / 0.565 / 0.532 | 0.449 / 0.482 / 0.473 | |

- For `ens_w4`, the pooled-mIoU gain over the control on Test was +0.079 (−0.012 to +0.166), so the evaluation rules did not count it as "better" on the primary metric. For both versions of `ens_w6` and for `ens_w7` the CI excludes 0.
- `ens_w7` against `ens_w6` (12/19) on Test: +0.006 (−0.004 to +0.023), the same size as on Validation (+0.007), with Normal gland +0.021 and In situ −0.002.
- The filter on Test, against the 12/18 version: mIoU +0.005 (−0.003 to +0.027), per-ROI mIoU +0.019 (+0.002 to +0.040). JB's In situ is lost (0.193 → 0.000); this is reported, not tuned away, because the filter was chosen on Validation.
- Normal gland causes most of the drop from Validation, and `ens_w6` does not change it: 0.46 on Test, because of TCGA, where 533k pixels are predicted Normal gland and 47k of them correctly. Test has 29 patients, and In situ appears in only 11 of them. `ens_w7` raises Normal gland to 0.481, mostly on JB; TCGA's Normal gland stays at 0.06.

### What we learned

- **The encoder matters most.** With the recipe unchanged, UNI2-h and H-optimus-0 beat Phikon-v2 by +0.077 mIoU (3 seeds each). Hibou-L (+0.025), Midnight-12k (+0.018, week 5) and Virchow2 (+0.014) gain less, and CONCH (−0.006) and Prov-GigaPath (+0.003, both week 5) do not beat it at all. Size alone does not explain it: the two 1.1B encoders of week 5 score below the 0.68B UNI2-h. The gain is almost all in the rare classes: In situ IoU 0.055 → 0.18–0.19, Normal gland 0.53 → 0.68.
- **No recipe change beat seed noise** for the foundation models. Class-aware sampling, Lovász loss, HED augmentation, adapters, ROI crops, In situ oversampling and longer training never gained more than the threshold (0.0134 for 3-seed means) over the base recipe.
- **Models peak early.** Phikon-v2 runs of 30–45 epochs peaked between epochs 1 and 12, most by epoch 6. With 3 seeds, 6 epochs scored as well as 10 or 15.
- **Context trades classes.** 1024 px context raised In situ IoU but lowered Normal gland IoU. In week 5, 1024 px crops on UNI2-h raised In situ IoU from 0.191 to 0.290 and lowered Normal gland from 0.685 to 0.604 (mIoU +0.006, within noise). For SegFormer, input at half resolution (scale 0.5) with sliding-window inference was the one context change that passed (+0.025).
- **Ensemble choices need an honest check.** `ens_w3` looked better than `ens_w2b` only because its members were chosen on the same patients; with selection redone on other patients its lead disappeared. The final model is now replaced only if it passes that check.
- **In situ needed its own decision (week 6).** `ens_w4` labelled 53% of Validation In situ pixels as Invasive, with In situ IoU 0.010 on TCGA. A loss term that only separates In situ from Invasive, on 1024 px crops, gave the best In situ of any single model (0.325, 3 seeds) but also lost Normal gland (0.580). Used only to split the tumour that `ens_w4` finds, it raised In situ IoU from 0.227 to 0.344 on Validation and from 0.271 to 0.366 on Test, with Normal gland unchanged. A wider view at inference alone, with no retraining, did not help (best +0.002).
- **Overlapping windows help the base members only (week 7).** Predicting the two base members on overlapping 512 px windows plus a 0.75-scale pass, as `exp/segnext-fusion` does, raised Validation mIoU from 0.665 to 0.672, mostly in Normal gland; Test moved the same way (0.595 → 0.601). On the In situ models the same windows cost 0.023–0.040. Stain augmentation at v3's width did not help (−0.003 to −0.008 inside `ens_w6`).
- **What is left.** Normal gland on Test (0.460: false positives on TCGA). The In situ filter removes most of the small square In situ false positives, but on Test it also removes JB's In situ.

![ens_w4 on a RUMC In situ ROI and a JB Normal gland ROI](docs/figures/w4_predictions_good.jpg)

Colours: grey Other, red Invasive, blue In situ, green Normal gland. More examples, including TCGA failures, are in [docs/results.md](docs/results.md), Section 9.

### Still to do

- Week 5 ran on 12/16–12/17 ([docs/results.md](docs/results.md), Section 7). Three of the four new encoders ran: Midnight-12k (0.533), and on 12/17, once access was granted, Prov-GigaPath (0.518) and CONCH (0.509). None comes close to UNI2-h and H-optimus-0 (0.592). Their ensemble, `ens_w5`, ties with `ens_w4` on Validation (+0.004, −0.014 to +0.023). H-optimus-1 still waits for Bioptimus to approve access.
- Week 6 ran on 12/17–12/18 and replaced `ens_w4` with `ens_w6` ([docs/results.md](docs/results.md), Section 14). On 12/19 the ablations ran (Section 14.6), and an In situ filter added to `ens_w6` removed most of the In situ false positives above; Test was run once for that version (0.595). Combining `ens_w6` with Kevin's `exp/segnext-fusion` v3 ensemble (Sections 14.7 and 14.8): on Validation neither v3 nor any subset of its members adds to the filtered `ens_w6` (K1–K3). Week 7 (Section 15, 12/18–12/20): overlapping windows on the two base members gave `ens_w7` (Validation 0.672, Test 0.601); wider stain augmentation was not adopted.
- Done on 2026-12-20: the `slide512ms` mode is now part of `src/infer.py`, so the commands in [Reproduce the final model](#reproduce-the-final-model-ens_w7) rebuild `ens_w7` from its five weight files. The unified baseline-and-modifications table and its figure are in [Ablation study](#ablation-study), and the inference cost is in [Reproduce the final model](#reproduce-the-final-model-ens_w7).
- Open: the team's sign-off on the final model (K1–K3 point to our model alone); how the weights reach the TAs ([Weights](#weights)); v3's hierarchical loss on our In situ models (prepared in `results/final_cmp/hier/`, not run).

Weights are not in the repository. Weights fine-tuned from UNI2-h (CC-BY-NC-ND 4.0) must not be shared publicly, so neither `ens_w4`, `ens_w6` nor `ens_w7` is published as weights ([Weights](#weights)).

### Results by branch

Each experiment branch is merged into `main`, and its write-up is in [docs/tracks/](docs/tracks/). The numbers are the headline results as each branch reports them. They use different summaries (stable: mean of the last Validation epochs; best: best epoch; pooled: one confusion matrix over the split for the final model), so compare rows with care.

| Track | Branch (git author) | Model and recipe | Validation mIoU | Test mIoU |
|-------|---------------------|------------------|-----------------|-----------|
| [B1 U-Net](docs/tracks/b1_unet.md) | `b1-experiments` (wangyucheng, negyvosiosko, allendd3941) | U-Net R34, class-aware sampling + HED + colour + CE + Dice (`uc2`) | 0.441 ± 0.011 stable, 3 seeds | – |
| [B2 DeepLabV3+](docs/tracks/b2_deeplabv3plus.md) | `b2-experiments` (ChinHan Ku) | DeepLabV3+ R34, M3 HED + colour (`b2_m3_hed`, the recommended recipe) | 0.450 ± 0.021 stable, 3 seeds | – |
| [B3 SegFormer, seed-42 screen](docs/tracks/b3_segformer_seed42.md) | `exp/b3` (hank0528) | SegFormer MiT-B2, M2 + M3: CE + Dice + HED (`b3_m2_m3`) | 0.480 stable, 0.505 best, seed 42 | – |
| [B3 SegFormer, three seeds](docs/tracks/b3_segformer_mods_v2.md) | `exp/b3-mods-v2` (lihaodeng) | SegFormer MiT-B2, M1 + M3 with the B2 recipe (`m1m3_b2recipe`) | 0.487 ± 0.011 stable, 3 seeds | – |
| [SegNeXt fusion v3](docs/tracks/segnext_fusion.md) | `exp/segnext-fusion` (kevin) | Equal-weight ensemble of 7 models (`N_final_v3_ensemble`); code in [experiments/segnext_fusion_v3_20261214/](experiments/segnext_fusion_v3_20261214/) | 0.628 pooled | 0.596 pooled |
| [SOTA pipeline](docs/results.md) | `results-w4` (ivylingchiang) | UNI2-h + H-optimus-0 ensemble with the In situ share from three 1024 px UNI2-h runs, an In situ filter, and overlapping-window inference for the two base members (`ens_w7`, the model above; `ens_w6`: 0.665 / 0.595; `ens_w4`: 0.625 / 0.565) | 0.672 pooled | 0.601 pooled |

## Ablation study

The course asks for one baseline and at least two modifications, compared on Validation (slides pages 9 and 12). Every number in this section is pooled 4-class mIoU on Validation (29 patients). Test was used for none of these choices. A difference between 3-seed means counts only from 0.0134 up, the seed noise. CIs come from a paired patient bootstrap ([docs/evaluation.md](docs/evaluation.md), Section 5.4).

### 1. Three baselines, the same recipe, 3 seeds each

| Baseline | mIoU (sd) | Other | Invasive | In situ | Normal gland |
|---|--:|--:|--:|--:|--:|
| B1 U-Net R34 | 0.412 (0.003) | 0.784 | 0.620 | 0.010 | 0.234 |
| B2 DeepLabV3+ R34 | 0.446 (0.006) | 0.776 | 0.581 | 0.099 | 0.329 |
| **B3 SegFormer MiT-B2** (the control) | **0.464** (0.008) | 0.793 | 0.644 | 0.102 | 0.318 |

B3 − B1: +0.052 (+0.026 to +0.082). B3 − B2: +0.018 (−0.003 to +0.049). B3 is the baseline that every later step is compared with. Files: [results/baselines/](results/baselines/).

### 2. M1–M3 on each baseline (three tracks, 3 seeds each)

Each track changed one thing at a time on its own baseline: M1 class-aware sampling, M2 CE + Dice loss, M3 HED (and colour) augmentation, and their combinations. All tracks use the same protocol (issue #5): `best.pt`, plain inference, `scripts/evaluate.py`. [scripts/ablation_table.py](scripts/ablation_table.py) builds the table from each track's JSON file ([results/ablation/ablation_m1_m3.md](results/ablation/ablation_m1_m3.md)).

| Track (branch) | Change against its own baseline | Seeds | mIoU (sd) | Δ mIoU vs baseline | Seeds with CI > 0 | ≥ 0.0134? | Other | Invasive | In situ | Normal gland |
|---|---|--:|--:|--:|--:|:-:|--:|--:|--:|--:|
| **B1 U-Net R34** (`b1-experiments`) | baseline `u0` (30 epochs, CE) | 3 | 0.442 | | | | 0.778 | 0.588 | 0.091 | 0.310 |
| | M1 + M2 + M3 (`uc2`) | 3 | 0.471 (0.005) | +0.029 | 0 of 3 | yes | 0.773 | 0.576 | 0.147 | 0.387 |
| **B2 DeepLabV3+ R34** (`b2-experiments`) | baseline `b2_base` | 3 | 0.433 | | | | 0.767 | 0.608 | 0.081 | 0.274 |
| | M1 class-aware sampling | 3 | 0.456 (0.019) | +0.023 | 2 of 3 | yes | 0.774 | 0.573 | 0.127 | 0.348 |
| | M2 CE + Dice | 3 | 0.443 (0.003) | +0.010 | 0 of 3 | no | 0.775 | 0.584 | 0.119 | 0.292 |
| | M3 HED + colour augmentation | 3 | 0.454 (0.020) | +0.021 | 1 of 3 | yes | 0.777 | 0.591 | 0.105 | 0.342 |
| | M1 + M3 | 3 | 0.481 (0.011) | **+0.049** | 1 of 3 | yes | 0.770 | 0.550 | 0.122 | 0.484 |
| | M1 + M2 + M3 | 3 | 0.472 (0.009) | +0.039 | 2 of 3 | yes | 0.770 | 0.576 | 0.147 | 0.394 |
| **B3 SegFormer MiT-B2** (`exp/b3-mods-v2`) | baseline `v2_b3` | 3 | 0.462 | | | | 0.802 | 0.634 | 0.103 | 0.308 |
| | M1 class-aware sampling | 3 | 0.479 (0.020) | +0.017 | 0 of 3 | yes | 0.801 | 0.624 | 0.114 | 0.376 |
| | M2 CE + Dice | 3 | 0.481 (0.018) | +0.019 | 1 of 3 | yes | 0.798 | 0.649 | 0.150 | 0.325 |
| | M3 HED augmentation | 3 | 0.483 (0.002) | +0.021 | 0 of 3 | yes | 0.799 | 0.643 | 0.141 | 0.348 |
| | M2 + M3 | 3 | 0.484 (0.018) | +0.022 | 1 of 3 | yes | 0.801 | 0.638 | 0.147 | 0.348 |
| | M1 + M3 | 3 | 0.473 (0.015) | +0.012 | 0 of 3 | no | 0.796 | 0.629 | 0.113 | 0.356 |

![Δ mIoU of M1-M3 against each track's own baseline](docs/figures/ablation_m1_m3.png)

- **Single changes are small:** +0.010 to +0.023 over their own baseline. For no change do all 3 seeds have a CI above 0.
- **The best combination is M1 + M3 on DeepLabV3+** (+0.049, 0.481), mostly from Normal gland (0.274 → 0.484). The gains are in the rare classes; Other and Invasive barely move.
- **The best row of this table, 0.484, is still far below** a pathology foundation model trained with no such change (0.592, step 2 below).

### 3. From the baseline to `ens_w7`, one change at a time

| Step | Change (modification) | Validation mIoU | Δ (95% CI) | How it was kept | Details ([docs/results.md](docs/results.md)) |
|---|---|--:|---|---|---|
| 0 | B3 SegFormer MiT-B2, README recipe (the control) | 0.464 | | Baseline | Section 8 |
| 1 | Pathology foundation model encoder: Phikon-v2 + UPerNet, near-baseline recipe (M7) | 0.516 | +0.052 vs step 0 (−0.051 to +0.142) | Every seed above every control seed | Section 14.6, E3 |
| 2 | Larger pathology encoders: UNI2-h or H-optimus-0 + UPerNet, 6 epochs, TTA (M7) | 0.592 (both) | +0.077 vs Phikon-v2 with the same recipe | Encoder screen, 3 seeds | Section 6.1 |
| 3 | Ensemble of UNI2-h and H-optimus-0, seed 43 each (`ens_w4`, M6) | 0.625 | +0.161 vs step 0 (+0.069 to +0.228) | Split-half re-selection ahead in 19 of 20 | Sections 6.3 and 8 |
| 4 | In situ share from three UNI2-h runs trained on 1024 px crops with an In situ vs Invasive loss (`ens_w6`, M5) | 0.655 | +0.030 vs step 3 (−0.018 to +0.080); In situ 0.227 → 0.344 | Split-half pick ahead in 17 of 20 | Sections 14.4 and 14.6 |
| 5 | In situ filter on each stitched ROI | 0.665 | +0.010 (−0.007 to +0.046); per-ROI mIoU +0.046 (+0.018 to +0.080) | Per-ROI split-half ahead in 20 of 20 | Section 14.6, A6 |
| 6 | Base members on overlapping 512 px windows plus a 0.75-scale pass (`ens_w7`, M6) | **0.672** | +0.007 (+0.001 to +0.020) | Split-half ahead in 15 of 20 | Section 15.2 |
| Test | `ens_w7`, run once | 0.601 | +0.115 vs the control (+0.013 to +0.206) | | Section 15.4 |

The ensemble's seed pair (43, 43) is the best of the 9 UNI2-h × H-optimus-0 seed pairs, so steps 3–6 are optimistic. Over all 9 pairs `ens_w4` averages 0.604 and `ens_w6` 0.641. The In situ fusion helps for all 9 pairs (A2, Section 14.6).

### 4. What each part is worth, and what did not help

| Question | Answer (Validation) | Details ([docs/results.md](docs/results.md)) |
|---|---|---|
| E1. Pathology pretraining, or just a large ViT? | Pathology pretraining: H-optimus-0 0.592 against the same ViT-g/14 with natural-image (DINOv2) weights 0.538, +0.054 (−0.021 to +0.113). Every H-optimus-0 seed is above every DINOv2 seed | Section 14.6 |
| E2. Does the decoder matter? | No: UPerNet 0.592, UPerNet without pyramid pooling 0.602, SegFormer MLP head 0.592 | Section 14.6 |
| M1–M3 on the foundation models | No change clears 0.0134: class-aware sampling, Lovász loss, HED augmentation, longer training, ROI crops, In situ oversampling | Sections 3 and 6.2 |
| A1. Leave a part out of `ens_w6` | Without H-optimus-0: −0.014 (−0.027 to −0.004). Without the In situ fusion: −0.030 (−0.080 to +0.018) | Section 14.6 |
| A5. The 1024 px view or the loss in the In situ members? | Mostly the view: 512 px 0.622, 512 px + loss 0.625, 1024 px 0.643, 1024 px + loss 0.655 | Section 14.6 |
| A4. Does TTA help? | +0.011 on `ens_w4`; nothing on `ens_w6` | Section 14.6 |
| SW. Was the loss weight a lucky pick? | No: 0.5 with In situ ×2 is the best of 4 settings | Section 14.6 |
| S1. Windows on the In situ members too? | No: −0.023 to −0.040; they lose TCGA's In situ | Section 15.2 |
| S2. Wider stain augmentation (as in v3)? | No: −0.003 to −0.008 inside `ens_w6`; split-half ahead in 0 of 20 | Section 15.3 |
| K1–K3. Add Kevin's v3 or any subset of its 7 members? | No gain: best +0.002; split-half −0.005 | Sections 14.7 and 14.8 |

## References

- Data: course release derived from the [TIGER challenge](https://tiger.grand-challenge.org/) (CC BY-NC 4.0; TCGA images keep their original terms).

- Code: [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) 0.5.0 for all baseline architectures; ImageNet encoder weights through smp and [timm](https://github.com/huggingface/pytorch-image-models).
- Architectures: [U-Net](https://arxiv.org/abs/1505.04597), [DeepLabV3+](https://arxiv.org/abs/1802.02611), [SegFormer](https://arxiv.org/abs/2105.15203), [UPerNet](https://arxiv.org/abs/1807.10221), [ConvNeXt](https://arxiv.org/abs/2201.03545).
- Pathology foundation models on Hugging Face (the week-4 ones are gated; check each licence before sharing fine-tuned weights): [Phikon-v2](https://huggingface.co/owkin/phikon-v2), [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0), [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h), [Virchow2](https://huggingface.co/paige-ai/Virchow2), [Hibou-L](https://huggingface.co/histai/hibou-L); week 5: [CONCH](https://huggingface.co/MahmoodLab/conch), [Midnight-12k](https://huggingface.co/kaiko-ai/midnight), [Prov-GigaPath](https://huggingface.co/prov-gigapath/prov-gigapath). The final model `ens_w7` uses only UNI2-h and H-optimus-0. Ablation E1 uses [DINOv2](https://arxiv.org/abs/2304.07193) ViT-g/14 with registers (natural-image weights, through timm).
- Libraries: [PyTorch](https://pytorch.org/) 2.8, [timm](https://github.com/huggingface/pytorch-image-models) 1.0.30, [transformers](https://github.com/huggingface/transformers) 4.57, [OpenCV](https://opencv.org/), NumPy, pandas, Pillow, matplotlib (exact versions: [results/env/pip_freeze_5090.txt](results/env/pip_freeze_5090.txt)). Overlapping-window inference at two scales follows the `exp/segnext-fusion` track ([docs/tracks/segnext_fusion.md](docs/tracks/segnext_fusion.md)).

## Team

Group K: 鄭愷, 辜勤翰, 江佩霖, 王宇成, 鍾博丞, 鄧力豪, 洪梓毓.
