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

Training dependencies (PyTorch and others) will be added later.

## Usage

Dataset analysis:

```bash
python scripts/analyze_dataset.py --data data/TIGER_4class_student --out docs
```

Build the report (A4, requires TeX Live with XeLaTeX):

```bash
cd report && make
```

To be added: training, inference, evaluation, and ROI stitching commands.

## Results

To be added: baseline and at least two modifications, with per-class Validation and Test scores.

## References

- Data: course release derived from the [TIGER challenge](https://tiger.grand-challenge.org/) (CC BY-NC 4.0; TCGA images keep their original terms).

To be added: pretrained weights, reference code, and tools used.

## Team

Group K: 鄭愷, 辜勤翰, 江佩霖, 王宇成, 鍾博丞, 鄧力豪, 洪梓毓.
