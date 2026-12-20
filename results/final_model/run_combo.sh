#!/usr/bin/env bash
# 12/8: weighted w2b + w3 combinations on Validation, then the evaluation panel on them.
set -e
PY=$HOME/ML2026-Pathology-Segmentation/.venv/bin/python
cd ~/ML2026-Pathology-Segmentation
$PY ~/evalcheck/combo_w2b_w3.py > ~/evalcheck/results/combo_w2b_w3.log 2>&1
cd ~/evalcheck
V=$(ls -d pred_combo/*/ | sed "s#/\$##" | tr "\n" " ")
$PY scripts/evaluate.py $V --out-root outputs_live --out results/combo_vs_control.json \
  --baseline t1_sf2_r0_sd42:best t1_sf2_r0_sd43:best t1_sf2_r0_sd44:best > results/combo_vs_control.md 2> results/combo_vs_control.log
$PY scripts/evaluate.py $V --out-root outputs_live --out results/combo_vs_w2b.json --no-regions \
  --baseline outputs_live/ens_w2b > results/combo_vs_w2b.md 2> results/combo_vs_w2b.log
echo "all done $(date)"
