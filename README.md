# Breast Cancer Pathology Segmentation (4-class)

Final project for **2026 Machine Learning**, Department of Electrical Engineering, National Cheng Kung University. **Group K.**

We segment H&E-stained breast cancer pathology images. Every valid pixel gets one of four classes: 0 Other, 1 Invasive tumor, 2 Carcinoma in situ, 3 Normal gland.

**Final model: DualPFM-ISE**, a **Dual Pathology Foundation Model** ensemble with an **In Situ Expert** (internal name `ens_w7`).

| Pooled mIoU | Baseline (SegFormer MiT-B2) | DualPFM-ISE | Δ (95% CI) |
|---|--:|--:|---|
| Validation | 0.464 | **0.672** | +0.208 (+0.120 to +0.282) |
| Test | 0.486 | **0.601** | +0.115 (+0.013 to +0.206) |

**[Slides](slide/Final_presentation_GroupK.pdf)** · **[Report](report/main.pdf)** · **[Weights](https://huggingface.co/ivyyyyyy222/dualpfm-ise-weights)** (gated) · **[Full results](docs/results.md)**

![Architecture of DualPFM-ISE: two base models find the tumour, three expert models decide which part of it is In situ, and a filter removes small or uncertain In situ areas](docs/figures/ens_w7/architecture.png)

<sub>Sample: Validation ROI `roi_0153` with our prediction. The two maps in the middle of (a) are drawn from the final mask.</sub>

## Contents

1. [Project status](#project-status)
2. [Course deliverables](#course-deliverables)
3. [Task and data](#task-and-data)
4. [Key challenges](#key-challenges)
5. [Final model: DualPFM-ISE](#final-model-dualpfm-ise)
6. [Results](#results)
7. [Ablation study](#ablation-study)
8. [Setup](#setup)
9. [Reproduce the final model](#reproduce-the-final-model)
10. [Weights](#weights)
11. [Evaluation protocol](#evaluation-protocol)
12. [Repository layout](#repository-layout)
13. [Team](#team)
14. [References and licences](#references-and-licences)

## Project status

As of 2026-12-26:

- **Experiments: finished.** The final model has been fixed since 2026-12-20. The last experiment ended on 2026-12-21 and did not change it.
- **Slides: done.** [slide/Final_presentation_GroupK.pdf](slide/Final_presentation_GroupK.pdf) (31 pages, in English and Chinese).
- **Report: complete.** [report/main.pdf](report/main.pdf) (A4, in English), built from [report/main.tex](report/main.tex).
- **GPU machine: cleared.** Paths in the docs such as `~/final_w7` and `outputs/` were on that machine and no longer exist. The code, configs, scores and final predictions are in this repository, and the five final weights are on Hugging Face. The checkpoints of the other experiments are not available. To get one back, retrain it from its config in [results/run_configs/](results/run_configs/).

## Course deliverables

The course slides ([slide/Final_project_1124.pdf](slide/Final_project_1124.pdf), pages 9–13) ask for the following items:

| Requirement | Where |
|---|---|
| Code | [src/](src/) (data, models, losses, inference, metrics) and [scripts/](scripts/) (train, predict, ensemble, evaluate, stitch ROIs) |
| Model weights | One zip in a gated Hugging Face repository: [huggingface.co/ivyyyyyy222/dualpfm-ise-weights](https://huggingface.co/ivyyyyyy222/dualpfm-ise-weights). The TAs request access on that page, and we approve them by hand. Not in git. See [Weights](#weights) |
| Validation and Test results | One prediction per patch: a 512×512 single-channel PNG with values 0–3 and the patch's file name. [Validation](results/final_w7/out/pred_validation/) (764 files) and [Test](results/final_w7/out/pred_test/) (766 files). Scores: `results/final_w7/out/metrics_*.json`. Whole-ROI predictions: `results/final_w7/out/rois_*/` |
| Environment | [Setup](#setup) and [results/env/pip_freeze_5090.txt](results/env/pip_freeze_5090.txt) |
| Training and inference commands | [Reproduce the final model](#reproduce-the-final-model). Checked on a clean copy of the repository |
| Baseline + at least 2 modifications, compared on Validation | [Ablation study](#ablation-study) |
| Own metrics, with the reasons | [Evaluation protocol](#evaluation-protocol) and [docs/evaluation.md](docs/evaluation.md) |
| Whole ROIs: image, label, prediction | [scripts/stitch_rois.py](scripts/stitch_rois.py). Galleries: [Validation](docs/figures/ens_w7/04_gallery_validation.jpg), [Test](docs/figures/ens_w7/05_gallery_test.jpg) |
| Pretrained weights, code and tools disclosed | [References and licences](#references-and-licences) |
| Slides (PDF) | [slide/Final_presentation_GroupK.pdf](slide/Final_presentation_GroupK.pdf) |
| Report (PDF) | [report/main.pdf](report/main.pdf), built from [report/main.tex](report/main.tex) with `tectonic -X compile main.tex`, or `make` (XeLaTeX) |
| Team roles | [Team](#team) |

## Task and data

The data is a course release derived from the [TIGER challenge](https://tiger.grand-challenge.org/): 5,113 patches of 512×512 pixels (about 0.49 µm per pixel), cut from 288 regions of interest (ROIs) of 195 patients. We use the provided patient-level split.

| Split | Patients | ROIs | ROIs by source (TCGA / RUMC / JB) | Patches | Used for |
|---|--:|--:|--:|--:|---|
| Train | 137 | 199 | 107 / 54 / 38 | 3,583 | Training only |
| Validation | 29 | 46 | 22 / 15 / 9 | 764 | Every choice |
| Test | 29 | 43 | 22 / 12 / 9 | 766 | Measuring the chosen model |

| Class | Mask value | Share of valid pixels | Test patients that have it |
|---|--:|--:|--:|
| Other | 0 | 62.9% | 29 |
| Invasive tumor | 1 | 33.0% | – |
| Carcinoma in situ | 2 | 3.3% | 5 |
| Normal gland | 3 | 0.8% | 7 |
| Ignored (outside the ROI, padding) | 255 | – | – |

Masks keep their integer values; do not divide them by 255. Pixels labelled 255 are left out of the loss and the evaluation.

**Get the data.** Download `Tiger.zip` from the course link. Extract both zip files inside it into `data/`, so they merge into `data/TIGER_4class_student/`. The data is not tracked by git. Full analysis: [docs/background.md](docs/background.md).

## Key challenges

| Challenge | What we did | Effect (Validation, unless noted) |
|---|---|---|
| **Class imbalance.** Other has 78 times as many pixels as Normal gland | Encoders pre-trained on pathology images (UNI2-h, H-optimus-0) | mIoU 0.464 → 0.592 for a single model |
| **In situ looks like Invasive.** The cells are the same; only the duct wall tells them apart, and a 512 px patch often shows less than one duct | An In Situ Expert, trained on 1024 px crops, that only splits the tumour into Invasive and In situ | In situ IoU 0.227 → 0.344. In situ pixels called Invasive: 0.53 → 0.35 |
| **False In situ areas** in ROIs that have none | A filter on the stitched ROI that drops small or uncertain In situ areas | Per-ROI mIoU 0.665 → 0.710 |
| **Three sources with different stains.** TCGA is about twice as dark as RUMC and has almost no Normal gland | Two different encoders, and overlapping windows at two scales | Normal gland IoU 0.764 → 0.785. **Not solved:** 0.06 on TCGA in Test |
| **Few patients.** Each rare class comes from 5–7 patients in Validation and Test | 3 seeds, a paired patient bootstrap, and split-half checks of every choice | A difference between 3-seed means counts only from 0.0134 up |

## Final model: DualPFM-ISE

| Part | Models | What it decides | Inference |
|---|---|---|---|
| **Dual PFM** (2 base models) | [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) + UPerNet and [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) + UPerNet. Probabilities are averaged | Other, Normal gland, and how much of each pixel is tumour | Overlapping 512 px windows over the whole ROI (stride 256, Gaussian weights) with 8-way flip/rotation TTA, averaged with the same pass at scale 0.75 |
| **In Situ Expert** (3 models) | UNI2-h + UPerNet (3 seeds), trained on 1024 px ROI crops with an extra In situ vs Invasive loss | Which share of the tumour is In situ | Each 512 px patch, with TTA |
| **In situ filter** | No model: post-processing of each stitched ROI | Relabels In situ areas smaller than 2000 px, or with a mean In situ share below 0.8, to the next most likely class | |

**Fusion.** Let `p` be the mean probabilities of the two base models and `q` those of the three experts, for classes 0–3. The experts change only how the tumour is split:

```
r        = q2 / (q1 + q2)            In situ share of the tumour
Other    = p0
Normal   = p3
Invasive = (p1 + p2) * (1 - r)
In situ  = (p1 + p2) * r
```

The filter uses only the predictions and the patch positions, never the source of a patch.

**Training.** All five models are trained on Train only: AdamW, encoder learning rate 5e-5, decoder ×10, 6 epochs, EMA 0.999, flips and rotations only.

| | Base: UNI2-h | Base: H-optimus-0 | In Situ Expert: 3 × UNI2-h |
|---|---|---|---|
| Encoder | ViT-H/14 | ViT-g/14 | ViT-H/14 |
| Parameters, with decoder | 691.3M | 1,144.7M | 3 × 691.3M |
| Training input | 512 px patches | 512 px patches | 1024 px ROI crops: 2/3 at random, 1/6 centred on In situ, 1/6 on Normal gland |
| Loss | Cross-entropy | Cross-entropy | Cross-entropy + 0.5 × (In situ vs Invasive cross-entropy, In situ ×2) |
| Seeds | 43 | 43 | 42, 43, 44 |

In total: 3.91B parameters, 7.8 GB of weights, about 4.1 GPU hours of training, and 33 min to predict Validation, all on one RTX 5090. Spec: [results/final_w7/ensemble.json](results/final_w7/ensemble.json), applied by `scripts/ensemble.py`.

## Results

| | Validation: baseline | Validation: DualPFM-ISE | Test: baseline | Test: DualPFM-ISE |
|---|--:|--:|--:|--:|
| **mIoU** (95% patient-bootstrap CI) | 0.464 | **0.672** (0.57–0.75) | 0.486 | **0.601** (0.48–0.71) |
| IoU Other | 0.793 | 0.820 | 0.855 | 0.832 |
| IoU Invasive | 0.644 | 0.706 | 0.708 | 0.710 |
| IoU In situ | 0.102 | 0.377 | 0.146 | 0.381 |
| IoU Normal gland | 0.318 | 0.785 | 0.233 | 0.481 |
| Per-ROI mIoU | 0.552 | 0.713 | 0.632 | 0.710 |
| Per-patient mIoU | 0.535 | 0.703 | 0.599 | 0.672 |
| In situ→Invasive rate (lower is better) | 0.642 | 0.361 | 0.582 | 0.297 |
| Tumour Dice (tumour vs rest) | 0.816 | 0.841 | 0.867 | 0.846 |
| mIoU TCGA | 0.437 | 0.578 | 0.449 | 0.507 |
| mIoU RUMC | 0.537 | 0.745 | 0.482 | 0.616 |
| mIoU JB | 0.426 | 0.797 | 0.473 | 0.554 |

The baseline is B3 SegFormer MiT-B2, the mean of 3 seeds. On Test, the gain comes from the two rare classes. Finding the tumour itself does not improve: the differences in Other, Invasive and tumour Dice are within the noise. Files: [results/final_w7/](results/final_w7/).

![IoU per class on Validation and Test](docs/figures/ens_w7/01_iou_val_test.png)

![Confusion matrices on Validation and Test](docs/figures/ens_w7/02_confusion_matrix.png)

![Whole Test ROIs: image, ground truth, prediction, errors](docs/figures/ens_w7/05_gallery_test.jpg)

More figures are in [docs/figures/ens_w7/](docs/figures/ens_w7/), made by [results/final_w7/figures/](results/final_w7/figures/).

### Compared with our other track

One track of the team, `exp/segnext-fusion`, built its models independently ([docs/tracks/segnext_fusion.md](docs/tracks/segnext_fusion.md)). On Test, its best models score about the same as DualPFM-ISE (0.595 to 0.620) with fewer parameters:

| Model | Models | Parameters | Validation mIoU | Test mIoU |
|---|--:|--:|--:|--:|
| **DualPFM-ISE** (final) | 5 | 3.91B | **0.672** | 0.601 |
| v3 ensemble | 7 | 2.19B | 0.628 | 0.596 |
| N10, its best single model on Validation (Kaiko ViT-B/8) | 1 | 94.7M | 0.596 | 0.595 |
| N8, its best single model on Test (Midnight-12k) | 1 | 1.15B | 0.575 | 0.620 |

- **The final model was chosen on Validation**, where DualPFM-ISE leads. We did not switch to N8 for its Test score, because Test must not choose the model.
- **Against v3**, the difference on Test is +0.006 (95% CI −0.051 to +0.077), a tie. DualPFM-ISE is ahead per ROI and on In situ. v3 is ahead on Other, Invasive and TCGA.
- **Mixing v3 into DualPFM-ISE** gave no gain on Validation (K1–K3 in the ablation study).

Figures: [against v3](docs/figures/vs_v3/) and [against N10](docs/figures/vs_n10/). Numbers: [results/final_cmp/](results/final_cmp/).

### Limitations

- **Validation → Test drop (0.672 → 0.601).** It comes from Normal gland (0.785 → 0.481), and about half of it from one TCGA ROI (`roi_0251`), where the rim of a cavity is predicted as Normal gland. That ROI has 64% of all false Normal gland pixels on Test.
- **Few In situ patients.** In situ comes from 5 patients in Test and 7 in Validation, so In situ scores are noisy. On Test the In situ filter removes all of JB's In situ (IoU 0.00; the baseline scores 0.24 there).
- **Pale tumours.** The worst Test ROI (`roi_0281`, TCGA) is a pale Invasive tumour that is mostly predicted as Other. It has 23% of all wrong pixels on Test. Both ROIs are shown in [06_failures_test.jpg](docs/figures/ens_w7/06_failures_test.jpg).
- **Optimistic Validation numbers.** The ensemble's seed pair is the best of 9 pairs on Validation. Averaged over all 9 pairs, step 4 below (`ens_w6`) scores 0.641 instead of 0.655.
- **Test was measured four times,** once for each model that was final at the time ([Evaluation protocol](#evaluation-protocol)). The confidence intervals do not correct for that.
- **Cost.** Inference runs 5 large ViTs. Four of them carry a licence that forbids sharing the weights. Distilling DualPFM-ISE into a small open model such as N10 is the natural next step.

## Ablation study

Every number in this section is pooled 4-class mIoU on Validation (29 patients). Test was used for none of these choices. A difference between 3-seed means counts only from 0.0134 up (the seed noise). CIs come from a paired patient bootstrap ([docs/evaluation.md](docs/evaluation.md), Section 5.4).

### 1. Baselines (same recipe, 3 seeds each)

| Baseline | mIoU (sd) | Other | Invasive | In situ | Normal gland |
|---|--:|--:|--:|--:|--:|
| B1 U-Net R34 | 0.412 (0.003) | 0.784 | 0.620 | 0.010 | 0.234 |
| B2 DeepLabV3+ R34 | 0.446 (0.006) | 0.776 | 0.581 | 0.099 | 0.329 |
| **B3 SegFormer MiT-B2** (the baseline for all later steps) | **0.464** (0.008) | 0.793 | 0.644 | 0.102 | 0.318 |

Recipe, architectures and first results: [docs/background.md](docs/background.md). Files: [results/baselines/](results/baselines/).

### 2. Modifications M1–M3 on each baseline

M1 class-aware sampling, M2 CE + Dice loss, M3 HED (and colour) stain augmentation. Each track changed one thing at a time on its own baseline, with 3 seeds and the same protocol. The table is built by [scripts/ablation_table.py](scripts/ablation_table.py) ([results/ablation/](results/ablation/)).

| Track | Change | mIoU (sd) | Δ vs own baseline | Seeds with CI > 0 | ≥ 0.0134? | In situ | Normal gland |
|---|---|--:|--:|--:|:-:|--:|--:|
| B1 U-Net | baseline `u0` | 0.442 | | | | 0.091 | 0.310 |
| | M1 + M2 + M3 | 0.471 (0.005) | +0.029 | 0 of 3 | yes | 0.147 | 0.387 |
| B2 DeepLabV3+ | baseline | 0.433 | | | | 0.081 | 0.274 |
| | M1 | 0.456 (0.019) | +0.023 | 2 of 3 | yes | 0.127 | 0.348 |
| | M2 | 0.443 (0.003) | +0.010 | 0 of 3 | no | 0.119 | 0.292 |
| | M3 | 0.454 (0.020) | +0.021 | 1 of 3 | yes | 0.105 | 0.342 |
| | M1 + M3 | 0.481 (0.011) | **+0.049** | 1 of 3 | yes | 0.122 | 0.484 |
| | M1 + M2 + M3 | 0.472 (0.009) | +0.039 | 2 of 3 | yes | 0.147 | 0.394 |
| B3 SegFormer | baseline `v2_b3` | 0.462 | | | | 0.103 | 0.308 |
| | M1 | 0.479 (0.020) | +0.017 | 0 of 3 | yes | 0.114 | 0.376 |
| | M2 | 0.481 (0.018) | +0.019 | 1 of 3 | yes | 0.150 | 0.325 |
| | M3 | 0.483 (0.002) | +0.021 | 0 of 3 | yes | 0.141 | 0.348 |
| | M2 + M3 | 0.484 (0.018) | +0.022 | 1 of 3 | yes | 0.147 | 0.348 |
| | M1 + M3 | 0.473 (0.015) | +0.012 | 0 of 3 | no | 0.113 | 0.356 |
| | M1 + M3, with B2's settings | 0.514 (0.021) | **+0.052** | 0 of 3 | yes | 0.160 | 0.479 |

![Δ mIoU of M1-M3 against each track's own baseline](docs/figures/ablation_m1_m3.png)

The gains are small (+0.010 to +0.052) and come from the rare classes. They also have a cost: every row with M1 or M2 lowers the per-ROI mIoU (−0.023 to −0.070), and only M3 alone does not. The best row, 0.514, is well below a pathology foundation model with no such change (0.592, step 2 below).

### 3. From the baseline to DualPFM-ISE, one change at a time

| Step | Change | mIoU | Δ (95% CI) | How the change was kept |
|---|---|--:|---|---|
| 0 | Baseline B3 SegFormer MiT-B2 | 0.464 | | |
| 1 | Pathology foundation model encoder: Phikon-v2 + UPerNet, near-baseline recipe | 0.516 | +0.052 vs step 0 (−0.051 to +0.142) | Every seed above every baseline seed |
| 2 | Larger pathology encoder: UNI2-h or H-optimus-0 + UPerNet, TTA | 0.592 | +0.077 vs Phikon-v2, same recipe | Screen of 8 encoders, 3 seeds each |
| 3 | Average of the two (dual PFM, `ens_w4`) | 0.625 | +0.161 vs step 0 (+0.069 to +0.228) | Split-half re-selection ahead in 19 of 20 |
| 4 | + In Situ Expert decides the In situ share (`ens_w6`) | 0.655 | +0.030 (−0.018 to +0.080); In situ 0.227 → 0.344 | Split-half ahead in 17 of 20 |
| 5 | + In situ filter | 0.665 | +0.010 (−0.007 to +0.046); per-ROI +0.046 (+0.018 to +0.080) | Per-ROI split-half ahead in 20 of 20 |
| 6 | + overlapping windows at two scales for the base models (**DualPFM-ISE**, `ens_w7`) | **0.672** | +0.007 (+0.001 to +0.020) | Split-half ahead in 15 of 20 |
| Test | DualPFM-ISE | 0.601 | +0.115 vs the baseline (+0.013 to +0.206) | |

### 4. What each part is worth

| Question | Answer (Validation) |
|---|---|
| E1. Pathology pretraining, or just a large ViT? | Pathology pretraining: H-optimus-0 0.592 vs the same ViT-g/14 with natural-image (DINOv2) weights 0.538 (+0.054) |
| E2. Does the decoder matter? | No: UPerNet 0.592, UPerNet without pyramid pooling 0.602, SegFormer MLP head 0.592 |
| M1–M3 on the foundation models? | No change clears 0.0134 |
| A1. Leave a part out | Without H-optimus-0: −0.014 (−0.027 to −0.004). Without the In Situ Expert: −0.030 |
| A5. In Situ Expert: the 1024 px view or the loss? | Mostly the view: 512 px 0.622, + loss 0.625, 1024 px 0.643, 1024 px + loss 0.655 |
| S1. Windows for the In Situ Expert too? | No: −0.023 to −0.040 (it loses TCGA's In situ) |
| S2. Wider stain augmentation? | No: −0.003 to −0.008 |
| K1–K3. Add the `exp/segnext-fusion` v3 ensemble? | No gain: best +0.002; split-half −0.005 |
| H. Train the In Situ Expert with v3's hierarchical loss? | No: −0.023 to −0.031 (it keeps Normal gland but loses TCGA's In situ) |

Details for every row: [docs/results.md](docs/results.md), Sections 14.6–15. Earlier final models, every Test run and the lessons of each week: [docs/model_history.md](docs/model_history.md).

## Setup

Python 3.9 or later. Tested on Debian Linux with Python 3.11.18, PyTorch 2.8.0 + CUDA 12.8, one NVIDIA RTX 5090 (32 GB) and 62 GB of RAM. Exact packages: [results/env/pip_freeze_5090.txt](results/env/pip_freeze_5090.txt).

```bash
git clone https://github.com/ivylingchiang/breast-pathology-segmentation.git
cd breast-pathology-segmentation
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128   # skip on CPU or Apple MPS
pip install -r requirements.txt -r requirements-gpu.txt
```

`requirements.txt` is enough for the baselines. `requirements-gpu.txt` adds what the foundation models and the full metric panel need.

## Reproduce the final model

Set `ALLOW_ROI_CONTEXT=1` for every step. The windows and the 1024 px crops use the images of neighbouring patches of the same ROI, never their labels.

**1. Cache the data and download the encoders.** UNI2-h and H-optimus-0 are gated on Hugging Face: accept their terms with your account first.

```bash
export ALLOW_ROI_CONTEXT=1
python scripts/cache_data.py      # decodes the PNGs into data/cache/ (about 9 GB)
huggingface-cli login
python scripts/download_weights.py --fm uni2h hopt0 --fm-only
export HF_HUB_OFFLINE=1
```

**2. Train the five models** on Train only (about 4.1 GPU hours on an RTX 5090). To skip this step, unzip the weights from [Weights](#weights) at the repository root.

```bash
for r in w_uni2h_e6_lr5e-05_base_sd43 w_hopt0_e6_lr5e-05_base_sd43 \
         w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd42 w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd43 \
         w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd44; do
  python scripts/train.py --config results/run_configs/$r.yaml      # writes weights/$r/final.pt
done
```

**3. Predict, fuse, filter and write one PNG per patch.** `ensemble.py apply` predicts each model in the mode the spec gives it, fuses the models, applies the In situ filter, and writes `pred_<split>/<patch_id>.png` and `metrics_<split>.json`. Test needs `--final`.

```bash
python scripts/ensemble.py apply --ensemble results/final_w7/ensemble.json --split validation --out outputs/final_w7
python scripts/ensemble.py apply --ensemble results/final_w7/ensemble.json --split test --final --out outputs/final_w7
```

**4. Score the predictions and stitch them into whole ROIs.** Neither script runs a model.

```bash
python scripts/evaluate.py outputs/final_w7 --out outputs/final_w7/evaluation_validation.json
python scripts/evaluate.py outputs/final_w7 --split test --final --out outputs/final_w7/evaluation_test.json
python scripts/stitch_rois.py --split validation --pred DualPFM-ISE=outputs/final_w7/pred_validation --out outputs/final_w7/rois_validation
python scripts/stitch_rois.py --split test --pred DualPFM-ISE=outputs/final_w7/pred_test --out outputs/final_w7/rois_test
```

To predict a single model, use `scripts/predict.py`, for example with `--run w_uni2h_e6_lr5e-05_base_sd43 --ckpt final --split validation --mode slide512ms --save-probs`. Other scripts and the experiment pipeline: [docs/experiments.md](docs/experiments.md).

**Checked on 2026-12-20.** We ran step 3 on a clean copy of the repository, starting from the five weight files. It rebuilt the Validation result exactly: mIoU 0.6722, the same confusion matrix, and all 764 PNGs byte-identical to [results/final_w7/out/pred_validation/](results/final_w7/out/pred_validation/). Validation took 33 min on one RTX 5090 ([results/final_w7/repro/](results/final_w7/repro/)).

## Weights

The five `final.pt` files are in `DualPFM-ISE_weights.zip`: 7.8 GB, stored without compression. The zip also holds the notice and `SHA256SUMS`. It is in the gated Hugging Face repository **[huggingface.co/ivyyyyyy222/dualpfm-ise-weights](https://huggingface.co/ivyyyyyy222/dualpfm-ise-weights)**, not in git. The page is public. The files download only after we approve a request by hand, and we approve course staff only: sign in to Hugging Face, open the page and fill in the access form. Unzip it at the repository root, which puts the files in `weights/<run>/final.pt`. Then check them with `cd weights && sha256sum -c SHA256SUMS`. Each file includes its training config. Checksums of the five files and of the zip: [results/final_w7/weights_sha256.txt](results/final_w7/weights_sha256.txt). Building the encoders needs access to the gated UNI2-h and H-optimus-0 repositories on Hugging Face.

**Do not redistribute these weights.** Four of the five are fine-tuned from UNI2-h, whose licence (CC-BY-NC-ND 4.0) and terms of use allow non-commercial academic use only and forbid sharing the model or models derived from it. The training data (TIGER) is CC BY-NC 4.0. We share the weights with the course staff only so they can grade this project. A [notice](results/final_w7/WEIGHTS_NOTICE.md) goes with the weights.

| Run | Part | Encoder (licence) | Size |
|---|---|---|--:|
| `w_uni2h_e6_lr5e-05_base_sd43` | Dual PFM | UNI2-h (CC-BY-NC-ND 4.0) | 1.38 GB |
| `w_hopt0_e6_lr5e-05_base_sd43` | Dual PFM | H-optimus-0 (Apache 2.0) | 2.29 GB |
| `w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd42`, `_sd43`, `_sd44` | In Situ Expert | UNI2-h (CC-BY-NC-ND 4.0) | 3 × 1.38 GB |

## Evaluation protocol

- **Main metric:** 4-class mIoU pooled over the split: one confusion matrix, 255 left out. It gives the rare classes the same weight as the common ones. Only this metric is used to choose models.
- **Other metrics:**
  - per-class IoU;
  - per-ROI, worst-10% ROI and per-patient mIoU;
  - the In situ→Invasive rate;
  - boundary F1 and lesion F1;
  - mIoU per source.
- **Uncertainty:** patient-bootstrap 95% CIs, and a paired bootstrap for the difference between two models. A difference between 3-seed means counts from 0.0134 up.
- **Split-half check:** choose on half of the Validation patients, score the choice on the other half, repeat 20 times.
- **Test:** it measures the model chosen on Validation and chooses nothing. We first planned a single Test run. We then kept improving the model on Validation and measured each new final model once, so Test was measured four times in this track:

| Date | Model (step in the [ablation](#3-from-the-baseline-to-dualpfm-ise-one-change-at-a-time)) | Test mIoU | Δ vs the baseline (95% CI) |
|---|---|--:|---|
| 12/16 | Dual PFM (step 3) | 0.565 | +0.079 (−0.012 to +0.166) |
| 12/18 | + In Situ Expert (step 4) | 0.589 | +0.104 (+0.012 to +0.180) |
| 12/19 | + In situ filter (step 5) | 0.595 | +0.109 (+0.015 to +0.188) |
| 12/20 | **DualPFM-ISE** (step 6) | **0.601** | **+0.115** (+0.013 to +0.206) |

`predict.py`, `ensemble.py` and `evaluate.py` refuse Test without `--final`. Definitions and reasons: [docs/evaluation.md](docs/evaluation.md).

## Repository layout

```
src/          library code: datasets, models, losses, inference, metrics
scripts/      entry points: train, predict, ensemble, evaluate, stitch ROIs, analysis
configs/      experiment configs (baselines and tracks)
results/      result files behind the docs; final_w7/ = the final model (spec, predictions, figures, reproduction check),
              final_cmp/ = comparisons with the other track, run_configs/ = the config of every run
docs/         write-ups and figures (see below)
experiments/  self-contained release of the exp/segnext-fusion track
report/       report (LaTeX and PDF)
slide/        our final presentation, and the course's project slides
data/, outputs/, weights/   dataset, predictions and checkpoints (not tracked)
```

| Document | Contents |
|---|---|
| [docs/background.md](docs/background.md) | Dataset analysis, key challenges, baselines and the original plan (M1–M7) |
| [docs/evaluation.md](docs/evaluation.md) | Metrics: definitions, reasons, the rule for "better" |
| [docs/results.md](docs/results.md) | Full write-up: every experiment and decision, weeks 1–7 |
| [docs/model_history.md](docs/model_history.md) | Model by week, earlier final models, all Test runs, lessons, results by branch |
| [docs/experiments.md](docs/experiments.md) | Other commands and the experiment pipeline |
| [docs/tracks/](docs/tracks/) | Write-up of each team track (B1, B2, B3, SegNeXt fusion) |

## Team

Group K. Roles as listed in the [slides](slide/Final_presentation_GroupK.pdf) (page 26).

| Member | Contribution |
|---|---|
| 江佩霖 | Project structure and the shared evaluation protocol; comparison of 8 pathology foundation models; DualPFM-ISE; ablations A1–A6, E1–E3, S1–S2 and K1–K3; model integration; final figures; slides |
| 鄭愷 | Independent multi-model track (about 50 training setups; 7-model ensemble with Test mIoU 0.596); sliding-window inference at two scales and the In situ vs Invasive loss, both used in the final model; prediction probabilities; ablation K4; slides |
| 辜勤翰 | B2 DeepLabV3+ baseline and improvements; five modifications and their combinations; advice on stain augmentation; B2 figures; slides |
| 鄧力豪 | B3 SegFormer baseline and improvements; three modifications and two combinations with 3 seeds; analysis of the trade-off between overall and per-image or per-patient scores; B3 figures |
| 洪梓毓 | First B3 SegFormer screening: single-run comparison of seven setups, and its write-up |
| 鍾博丞 | B1 U-Net loss improvements; screening of six losses; the final B1 model (losses plus data-side changes) with 3 seeds; B1 stitched predictions; slide figures |
| 王宇成 | B1 U-Net experiment plan and data-side changes; screening of five of them; retraining and scoring of the B1 baseline and final model with 3 seeds each |

## References and licences

- Data: course release derived from the [TIGER challenge](https://tiger.grand-challenge.org/) (CC BY-NC 4.0; TCGA images keep their original terms).
- Pathology foundation models (Hugging Face; check each licence before sharing fine-tuned weights):
  - in the final model: [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) (CC-BY-NC-ND 4.0) and [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) (Apache 2.0);
  - compared: [Phikon-v2](https://huggingface.co/owkin/phikon-v2), [Virchow2](https://huggingface.co/paige-ai/Virchow2), [Hibou-L](https://huggingface.co/histai/hibou-L), [CONCH](https://huggingface.co/MahmoodLab/conch), [Midnight-12k](https://huggingface.co/kaiko-ai/midnight), [Prov-GigaPath](https://huggingface.co/prov-gigapath/prov-gigapath);
  - ablation E1 uses [DINOv2](https://arxiv.org/abs/2304.07193) ViT-g/14 (natural-image weights, through timm).
- Architectures: [U-Net](https://arxiv.org/abs/1505.04597), [DeepLabV3+](https://arxiv.org/abs/1802.02611), [SegFormer](https://arxiv.org/abs/2105.15203), [UPerNet](https://arxiv.org/abs/1807.10221), [ConvNeXt](https://arxiv.org/abs/2201.03545).
- Code and libraries: [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) 0.5.0, [timm](https://github.com/huggingface/pytorch-image-models) 1.0.30, [transformers](https://github.com/huggingface/transformers) 4.57, [PyTorch](https://pytorch.org/) 2.8, [OpenCV](https://opencv.org/), NumPy, pandas, Pillow, matplotlib. Exact versions: [results/env/pip_freeze_5090.txt](results/env/pip_freeze_5090.txt).
- Methods: HED stain augmentation ([Tellez et al. 2019](https://arxiv.org/abs/1902.06543)), Lovász-Softmax ([Berman et al. 2018](https://arxiv.org/abs/1705.08790)), multi-resolution context ([HookNet](https://arxiv.org/abs/2006.12230)). The overlapping-window inference at two scales follows the `exp/segnext-fusion` track ([docs/tracks/segnext_fusion.md](docs/tracks/segnext_fusion.md)).
