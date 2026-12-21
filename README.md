# Breast Cancer Pathology Segmentation (4-class)

Final project for **2026 Machine Learning**, Department of Electrical Engineering, National Cheng Kung University. Group K.

We segment H&E-stained breast cancer pathology images. Every valid pixel gets one of four classes: 0 Other, 1 Invasive tumor, 2 Carcinoma in situ, 3 Normal gland. Pixels labelled 255 (outside the ROI or padding) are left out of the loss and the evaluation. Masks keep their integer values; do not divide them by 255.

**Final model: DualPFM-ISE**, a **Dual Pathology Foundation Model** ensemble with an **In Situ Expert** (internal name `ens_w7`). Pooled mIoU: **0.672 on Validation** and **0.601 on Test**. The B3 SegFormer baseline scores 0.464 and 0.486 (Test +0.115, 95% CI +0.013 to +0.206).

## Course deliverables

The course slides ([slide/Final_project_1124.pdf](slide/Final_project_1124.pdf), pages 9–13) ask for the following items:

| Requirement | Where |
|---|---|
| Code | [src/](src/) (data, models, losses, inference, metrics) and [scripts/](scripts/) (train, predict, ensemble, evaluate, stitch ROIs) |
| Model weights | One zip in a gated Hugging Face repository: [huggingface.co/ivyyyyyy222/dualpfm-ise-weights](https://huggingface.co/ivyyyyyy222/dualpfm-ise-weights). The TAs request access on that page, and we approve them by hand. Not in git. A [notice](results/final_w7/WEIGHTS_NOTICE.md) says they may not be redistributed. See [Weights](#weights) |
| Validation and Test results | One prediction per patch: a 512×512 single-channel PNG with values 0–3 and the patch's file name. [Validation](results/final_w7/out/pred_validation/) (764 files) and [Test](results/final_w7/out/pred_test/) (766 files). Scores: `results/final_w7/out/metrics_*.json`. Whole-ROI predictions: `results/final_w7/out/rois_*/` |
| Environment | [Setup](#setup) and [results/env/pip_freeze_5090.txt](results/env/pip_freeze_5090.txt) |
| Training and inference commands | [Reproduce the final model](#reproduce-the-final-model). Checked on a clean copy of the repository |
| Baseline + at least 2 modifications, compared on Validation | [Ablation study](#ablation-study) |
| Own metrics, with the reasons | [Evaluation protocol](#evaluation-protocol) and [docs/evaluation.md](docs/evaluation.md) |
| Whole ROIs: image, label, prediction | [scripts/stitch_rois.py](scripts/stitch_rois.py). Galleries: [Validation](docs/figures/ens_w7/04_gallery_validation.jpg), [Test](docs/figures/ens_w7/05_gallery_test.jpg) |
| Pretrained weights, code and tools disclosed | [References](#references) |
| Report and slides (PDF), with team roles | Not in this repository: they go in `Group_K.zip`. Figures for them: [docs/figures/ens_w7/](docs/figures/ens_w7/) |

## Final model: DualPFM-ISE

![Architecture of DualPFM-ISE](docs/figures/ens_w7/00_architecture.png)

| Part | Models | What it decides | Inference |
|---|---|---|---|
| **Dual PFM** (2 base models) | [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) + UPerNet and [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) + UPerNet. Probabilities are averaged | Other, Normal gland, and how much of each pixel is tumour | Overlapping 512 px windows over the whole ROI (stride 256, Gaussian weights) with 8-way flip/rotation TTA, averaged with the same pass at scale 0.75 |
| **In Situ Expert** (3 models) | UNI2-h + UPerNet (3 seeds), trained on 1024 px ROI crops with an extra In situ vs Invasive loss | Which share of the tumour is In situ | Each 512 px patch, with TTA |
| **In situ filter** | No model: post-processing of each stitched ROI | Relabels In situ areas smaller than 2000 px, or with a mean In situ share below 0.8 | |

All five models were trained on Train only, with the same recipe: 6 epochs, encoder LR 5e-5, flip/rotation augmentation, cross-entropy (plus the In situ vs Invasive term for the In Situ Expert), EMA. Spec: [results/final_w7/ensemble.json](results/final_w7/ensemble.json), applied by `scripts/ensemble.py`.

| | Validation | Test |
|---|--:|--:|
| **mIoU** (95% patient-bootstrap CI) | **0.672** (0.57–0.75) | **0.601** (0.48–0.71) |
| IoU Other / Invasive / In situ / Normal gland | 0.820 / 0.706 / 0.377 / 0.785 | 0.832 / 0.710 / 0.381 / 0.481 |
| Per-ROI / per-patient mIoU | 0.713 / 0.703 | 0.710 / 0.672 |
| In situ→Invasive rate (lower is better) | 0.361 | 0.297 |
| Baseline B3 (3 seeds) mIoU | 0.464 | 0.486 |
| **Δ mIoU vs the baseline** (paired patient bootstrap) | **+0.208** (+0.120 to +0.282) | **+0.115** (+0.013 to +0.206) |

![IoU per class on Validation and Test](docs/figures/ens_w7/01_iou_val_test.png)

![Confusion matrices on Validation and Test](docs/figures/ens_w7/02_confusion_matrix.png)

![Whole Test ROIs: image, ground truth, prediction, errors](docs/figures/ens_w7/05_gallery_test.jpg)

More figures are in [docs/figures/ens_w7/](docs/figures/ens_w7/), made by [results/final_w7/figures/](results/final_w7/figures/).

**Limitations**

- **Validation → Test drop (0.672 → 0.601).** Most of it is Normal gland on TCGA, where pale tissue is predicted as Normal gland: Normal gland IoU on TCGA is 0.06.
- **Few In situ patients.** In situ appears in few patients in each split, so In situ scores are noisy. The In situ filter removes all of JB's In situ on Test.
- **Optimistic Validation numbers.** The ensemble's seed pair is the best of 9 pairs on Validation. Averaged over all 9 pairs, `ens_w6` (step 4 below) scores 0.641 instead of 0.655.
- **Cost.** Inference runs 5 large ViTs; Validation takes 33 min on one RTX 5090.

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

![Δ mIoU of M1-M3 against each track's own baseline](docs/figures/ablation_m1_m3.png)

The gains are small (+0.010 to +0.049) and come from the rare classes. The best row, 0.484, is far below a pathology foundation model with no such change (0.592, step 2 below).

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
| Test | DualPFM-ISE, run once | 0.601 | +0.115 vs the baseline (+0.013 to +0.206) | |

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
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128   # skip on CPU or Apple MPS
pip install -r requirements.txt -r requirements-gpu.txt
```

`requirements.txt` is enough for the baselines. `requirements-gpu.txt` adds what the foundation models and the full metric panel need.

## Data

Download `Tiger.zip` from the course link. Extract both zip files inside it into `data/`, so they merge into `data/TIGER_4class_student/` (not tracked by git).

| Split | Patients | ROIs | Patches |
|-------|---------:|-----:|--------:|
| Train | 137 | 199 | 3,583 |
| Validation | 29 | 46 | 764 |
| Test | 29 | 43 | 766 |

We use the provided split lists, train on Train, choose on Validation, and use Test only for the final evaluation. In situ (3.3% of valid pixels) and Normal gland (0.8%) are rare. TCGA (73% of patches) is stained darker and has almost no Normal gland. Analysis: [docs/background.md](docs/background.md).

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
- **Test:** run once for each model chosen on Validation. It measured the pick and chose nothing: `ens_w4` and the baseline (12/16), `ens_w6` (12/18), `ens_w6` + filter (12/19), and DualPFM-ISE (12/20). `predict.py`, `ensemble.py` and `evaluate.py` refuse Test without `--final`.

Definitions and reasons: [docs/evaluation.md](docs/evaluation.md).

## Repository layout

```
src/          library code: datasets, models, losses, inference, metrics
scripts/      entry points: train, predict, ensemble, evaluate, stitch ROIs, analysis
configs/      experiment configs (baselines and tracks)
results/      result files behind the docs; final_w7/ = the final model (spec, predictions, figures, reproduction check)
docs/         write-ups and figures (see below)
experiments/  self-contained release of the exp/segnext-fusion track
report/       report draft (LaTeX)
slide/        course slides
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

## References

- Data: course release derived from the [TIGER challenge](https://tiger.grand-challenge.org/) (CC BY-NC 4.0; TCGA images keep their original terms).
- Pathology foundation models (Hugging Face; check each licence before sharing fine-tuned weights):
  - in the final model: [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) (CC-BY-NC-ND 4.0) and [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) (Apache 2.0);
  - compared: [Phikon-v2](https://huggingface.co/owkin/phikon-v2), [Virchow2](https://huggingface.co/paige-ai/Virchow2), [Hibou-L](https://huggingface.co/histai/hibou-L), [CONCH](https://huggingface.co/MahmoodLab/conch), [Midnight-12k](https://huggingface.co/kaiko-ai/midnight), [Prov-GigaPath](https://huggingface.co/prov-gigapath/prov-gigapath);
  - ablation E1 uses [DINOv2](https://arxiv.org/abs/2304.07193) ViT-g/14 (natural-image weights, through timm).
- Architectures: [U-Net](https://arxiv.org/abs/1505.04597), [DeepLabV3+](https://arxiv.org/abs/1802.02611), [SegFormer](https://arxiv.org/abs/2105.15203), [UPerNet](https://arxiv.org/abs/1807.10221), [ConvNeXt](https://arxiv.org/abs/2201.03545).
- Code and libraries: [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) 0.5.0, [timm](https://github.com/huggingface/pytorch-image-models) 1.0.30, [transformers](https://github.com/huggingface/transformers) 4.57, [PyTorch](https://pytorch.org/) 2.8, [OpenCV](https://opencv.org/), NumPy, pandas, Pillow, matplotlib. Exact versions: [results/env/pip_freeze_5090.txt](results/env/pip_freeze_5090.txt).
- Methods: HED stain augmentation ([Tellez et al. 2019](https://arxiv.org/abs/1902.06543)), Lovász-Softmax ([Berman et al. 2018](https://arxiv.org/abs/1705.08790)), multi-resolution context ([HookNet](https://arxiv.org/abs/2006.12230)). The overlapping-window inference at two scales follows the `exp/segnext-fusion` track ([docs/tracks/segnext_fusion.md](docs/tracks/segnext_fusion.md)).

## Team

Group K: 鄭愷, 辜勤翰, 江佩霖, 王宇成, 鍾博丞, 鄧力豪, 洪梓毓.
