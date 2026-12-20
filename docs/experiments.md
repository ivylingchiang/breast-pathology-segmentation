# Running the experiments

The commands to rebuild the final model are in the README ([Reproduce the final model](../README.md#reproduce-the-final-model)). This page lists the other scripts and the unattended experiment pipeline of weeks 1–5 that produced the numbers in [results.md](results.md). Run every command from the repository root.

## General commands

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

Full metric panel, with a paired comparison against the control ([docs/evaluation.md](evaluation.md)). Boundary and lesion metrics need `opencv-python-headless` from `requirements-gpu.txt`:

```bash
python scripts/check_metrics.py         # sanity checks on synthetic cases
python scripts/evaluate.py outputs/final w_pfm_e6_lr5e-05_base_sd42:tta \
    --baseline t1_sf2_r0_sd42:best t1_sf2_r0_sd43:best t1_sf2_r0_sd44:best
```

Run Test only for the final model chosen on Validation and the control. `predict.py`, `ensemble.py` and `evaluate.py` refuse Test unless `--final` is given.

## SOTA experiment pipeline (weeks 1–5)

Two more models: **CNX** (UPerNet + ConvNeXt-Small, [configs/base/cnx.yaml](../configs/base/cnx.yaml)) and **PFM** (Phikon-v2 ViT-L pathology foundation model + UPerNet, [configs/base/pfm.yaml](../configs/base/pfm.yaml), [src/pfm.py](../src/pfm.py)). [scripts/plan.py](../scripts/plan.py) defines the stages (LR sweep, single-change screening, full recipe with leave-one-out ablation, final seeds, TTA/ensemble, distillation); [scripts/runner.py](../scripts/runner.py) runs them in order and makes the between-stage choices on Validation only.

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
| [scripts/plan_w2.py](../scripts/plan_w2.py) (`PLAN=w2`) | 10–17 | Training length, recipe options and context, 3 seeds each |
| [scripts/plan_w3.py](../scripts/plan_w3.py) (`PLAN=w3`) | 20–22 | Lower input resolution (scale 0.5, 0.25) and fine-tuning on upscaled input |
| [scripts/plan_w4.py](../scripts/plan_w4.py) (`PLAN=w4`) | 30–35 | Four larger pathology foundation models in place of Phikon-v2 ([configs/base/pfm_*.yaml](../configs/base/)), then [scripts/decide_final.py](../scripts/decide_final.py) replaces the final model only if the new ensemble passes two checks |
| [scripts/plan_w5.py](../scripts/plan_w5.py) (`PLAN=w5`) | 43–48 | Four more pathology foundation models (CONCH, Midnight-12k, Prov-GigaPath, H-optimus-1; a model without access is left out), and the best week-4 encoder with 1024 px crops or a frozen encoder + CNN adapter. The final-model check runs as a report only (`--dry-run`), because Test was already used |

The week-4 encoders and three of the week-5 ones are gated on Hugging Face. Accept each model's terms with your account, then:

```bash
huggingface-cli login
python scripts/download_weights.py --fm hibou hopt0 uni2h vir2 --fm-only
PLAN=w4 W4_MODELS=hibou,hopt0,uni2h,vir2 DEADLINE="..." ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh
python scripts/download_weights.py --fm conch midnight gigapath hopt1 --fm-only
PLAN=w5 W5_MODELS=conch,midnight,gigapath,hopt1 W5_ORDER=cheap DEADLINE=none ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh
```

Stitch saved patch predictions back into full ROIs. This writes full-ROI prediction PNGs, figures (image | ground truth | each prediction | errors), per-ROI scores, and checks against the provided ROI masks. It reads saved PNGs only and runs no model ([docs/results.md](results.md), Section 9.1):

```bash
python scripts/stitch_rois.py --split validation \
    --pred ens_w6=outputs/final/pred_validation \
    --pred ens_w4=outputs/final_ens_w4/pred_validation \
    --pred control_sd42=outputs/t1_sf2_r0_sd42/pred_validation_plain \
    --out outputs/final/rois_validation
```
