#!/bin/bash
# Score the three baselines on Validation (full panel), digest, and draw prediction examples.
set -u
cd ~/baselines_1217
PY=~/ML2026-Pathology-Segmentation/.venv/bin/python
mkdir -p results logs
S=""
for m in unet dlv3; do for s in 42 43 44; do S="$S outputs/t1_${m}_r0_sd$s/pred_validation_plain"; done; done
for s in 42 43 44; do S="$S $HOME/evalcheck/pred_cpu/t1_sf2_r0_sd$s/pred_validation_plain"; done
echo "== evaluate $(date '+%F %T')"
$PY scripts/evaluate.py $S --out results/eval_baselines_validation.json > results/eval_baselines_validation.md 2> logs/eval.log || { echo "FAIL evaluate"; exit 1; }
echo "== digest $(date '+%F %T')"
$PY digest_baselines.py > results/digest.txt 2> logs/digest.log || { echo "FAIL digest"; exit 1; }
echo "== figure $(date '+%F %T')"
$PY make_fig.py > logs/fig.log 2>&1 || { echo "FAIL figure"; exit 1; }
echo "== score done $(date '+%F %T')"
