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

## Team (Group K)

| Name | Student ID |
|------|------------|
| 鄭愷 | N26150671 |
| 辜勤翰 | N26150639 |
| 江佩霖 | N26150728 |
| 王宇成 | P26141013 |
| 鍾博丞 | Q36151281 |
| 鄧力豪 | Q36151142 |
| 洪梓毓 | Q36151338 |

## Dataset

Download `Tiger.zip` from the course link. It contains two packages:

- **Patch package**: 5,113 patches of 512×512 for training and evaluation.
- **Full ROI package**: 288 full ROIs for reference and visualization.

Extract both packages into `data/` and merge folders that have the same name. The `data/` folder is not tracked by git.

| Split | Patients | ROIs | Patches |
|-------|---------:|-----:|--------:|
| Train | 137 | 199 | 3,583 |
| Validation | 29 | 46 | 764 |
| Test | 29 | 43 | 766 |

Rules:

- Use the provided split lists. Do not merge and re-split.
- Train on Train. Select models and settings on Validation.
- Use Test only for the final evaluation.

## Repository layout

```
.
├── configs/     # Experiment configs
├── scripts/     # Entry points: train, predict, evaluate, stitch ROIs
├── src/         # Library code: datasets, models, losses, metrics
├── notebooks/   # Data exploration and analysis
├── data/        # Dataset (not tracked)
├── outputs/     # Predictions, logs, figures (not tracked)
├── weights/     # Model checkpoints (not tracked)
└── slide/       # Course slides
```

## Setup

To be added: Python version, `requirements.txt`, and GPU notes.

## Usage

To be added: training, inference, evaluation, and ROI stitching commands.

## Results

To be added: baseline and at least two modifications, with per-class Validation and Test scores.

## References

To be added: pretrained weights, reference code, and tools used.
