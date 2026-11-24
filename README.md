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

Download `Tiger.zip` from the course link. It contains two packages:

- **Patch package**: 5,113 patches of 512×512 for training and evaluation.
- **Full ROI package**: 288 full ROIs for reference and visualization.

Extract both packages into `data/` and merge folders that have the same name. The `data/` folder is not tracked by git. After extraction the dataset is in `data/TIGER_4class_student/`.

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

Script: [scripts/analyze_dataset.py](scripts/analyze_dataset.py). Summary numbers: [docs/dataset_stats.json](docs/dataset_stats.json).

**Integrity.** All SHA256 checksums pass. Mask values are only {0, 1, 2, 3, 255}. The valid mask equals `mask != 255` at every pixel. No patient appears in more than one split.

**Class imbalance.** Pixel shares are almost identical across splits. Normal gland is 0.8% of valid pixels, which makes Other about 78 times more frequent than Normal gland.

| Split | Other | Invasive | In situ | Normal gland |
|-------|------:|---------:|--------:|-------------:|
| Train | 62.8% | 33.1% | 3.28% | 0.80% |
| Validation | 63.1% | 32.9% | 3.22% | 0.81% |
| Test | 63.0% | 32.9% | 3.30% | 0.79% |

![Class pixel share per split](docs/figures/class_pixel_share.png)

**Rare classes are concentrated.** Only 271 training patches contain In situ and 127 contain Normal gland. In the Test split, In situ comes from 5 patients, and one ROI holds 38% of its pixels. Per-class Test scores for the rare classes will have high variance.

![Patch class presence](docs/figures/patch_class_presence.png)

**Source shift.** The data comes from three sources. TCGA provides 73% of the patches, has the darkest staining, and has almost no Normal gland (0.1% of its pixels). RUMC and JB provide most Normal gland pixels. A model can learn "pale stain means normal gland" as a shortcut, so color augmentation and per-source evaluation are worth testing.

| Source | ROIs | Patches | Other | Invasive | In situ | Normal gland |
|--------|-----:|--------:|------:|---------:|--------:|-------------:|
| TCGA | 151 | 3,741 | 60.7% | 35.9% | 3.3% | 0.1% |
| RUMC | 81 | 702 | 69.5% | 22.5% | 5.7% | 2.3% |
| JB | 56 | 670 | 70.1% | 25.0% | 1.3% | 3.7% |

![Sources](docs/figures/sources.png)
![Stain by source](docs/figures/stain_by_source.png)

**Geometry.** ROIs are 835–6,268 px wide (median 1,369). Resolution is 0.46–0.66 µm/px (median 0.49, about 20×). Patches have 72% valid pixels on average. For 44 irregular ROIs, the 527 grid cells that are fully invalid are not shipped as patches. When stitching predictions back into ROIs, fill these cells with 255 and crop padding to the ROI size.

![ROI geometry](docs/figures/roi_geometry.png)

**Visual notes.** In situ and invasive tumor cells look alike inside a single patch. The difference is whether the cells stay inside a duct, so the model needs spatial context. Some ROIs are rotated rectangles: the ignored area (255) still contains real tissue, so mask it out in the loss rather than treating it as background.

![ROI examples](docs/figures/roi_examples.png)
![Patch examples](docs/figures/patch_examples.png)

## Repository layout

```
.
├── configs/     # Experiment configs
├── scripts/     # Entry points: train, predict, evaluate, stitch ROIs, analysis
├── src/         # Library code: datasets, models, losses, metrics
├── notebooks/   # Data exploration and analysis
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

Build the report (requires TeX Live with XeLaTeX):

```bash
cd report && make
```

To be added: training, inference, evaluation, and ROI stitching commands.

## Results

To be added: baseline and at least two modifications, with per-class Validation and Test scores.

## References

To be added: pretrained weights, reference code, and tools used.

## Team

Group K: 鄭愷, 辜勤翰, 江佩霖, 王宇成, 鍾博丞, 鄧力豪, 洪梓毓.
