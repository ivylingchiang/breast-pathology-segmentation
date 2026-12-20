#!/usr/bin/env bash
# 12/8 evening: score week 3 and both candidate final ensembles with the evaluation panel (Validation only).
set -e
cd ~/evalcheck
PY=$HOME/ML2026-Pathology-Segmentation/.venv/bin/python
P=w_pfm_e6_lr5e-05; S=w_sf2_e25_lr0.0001_geo+hed+lovasz+ls+roicrop+samp
src="outputs_live/ens_w2b outputs_live/ens_w3"
for sd in 42 43 44; do
  src="$src ${P}_roicrop_sd$sd:tta ${P}_roicrop_s0.5_sd$sd:tta ${P}_roicrop_s0.25_sd$sd:tta_slide"
  src="$src ${P}_base_sd$sd:tta ${P}_base_ft3_sd$sd:tta ${P}_base_up1.5ft3_sd$sd:tta"
  src="$src ${S}_sd$sd:tta_slide ${S}_s0.5_sd$sd:tta_slide ${S}_s0.25_sd$sd:tta_slide"
done
echo "start $(date)"
$PY scripts/evaluate.py $src --out-root outputs_live --out results/w3_tol16.json \
  --baseline t1_sf2_r0_sd42:best t1_sf2_r0_sd43:best t1_sf2_r0_sd44:best > results/w3_tol16.md 2> results/w3_tol16.log
echo "panel done $(date)"
$PY scripts/evaluate.py outputs_live/ens_w3 --out-root outputs_live --out results/w3_vs_w2b.json \
  --baseline outputs_live/ens_w2b > results/w3_vs_w2b.md 2> results/w3_vs_w2b.log
echo "paired done $(date)"
