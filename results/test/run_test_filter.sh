#!/bin/bash
# Test, once, for the Validation pick: ens_w6 with the In situ filter (outputs/final/ensemble.json).
# Nothing else new is scored on Test. ens_w6 without the filter and ens_w4 are re-scored from their saved 12/18 PNGs.
PY=~/ML2026-Pathology-Segmentation/.venv/bin/python
export HF_HUB_OFFLINE=1
set -o pipefail
cd ~/ML2026-Pathology-Segmentation
echo "== $(date +%T) apply test"
$PY scripts/ensemble.py apply --ensemble outputs/final/ensemble.json --split test --final --root ~/w6/test_outputs || { echo FAIL apply; exit 1; }
cd ~/eval_tmp
CTRL="outputs/t1_sf2_r0_sd42/pred_test_plain outputs/t1_sf2_r0_sd43/pred_test_plain outputs/t1_sf2_r0_sd44/pred_test_plain"
echo "== $(date +%T) evaluate test vs control"
$PY scripts/evaluate.py outputs/final outputs/final_ens_w6_nofilter outputs/final_ens_w4 --split test --final --baseline $CTRL --out ~/k123/eval_filter_test_vs_control.json > ~/k123/eval_filter_test_vs_control.md 2>&1 || echo FAIL eval1
echo "== $(date +%T) evaluate test vs ens_w6 without the filter"
$PY scripts/evaluate.py outputs/final --split test --final --baseline outputs/final_ens_w6_nofilter/pred_test --out ~/k123/eval_filter_test_vs_nofilter.json > ~/k123/eval_filter_test_vs_nofilter.md 2>&1 || echo FAIL eval2
cd ~/ML2026-Pathology-Segmentation
echo "== $(date +%T) stitch test"
$PY scripts/stitch_rois.py --split test --pred ens_w6=outputs/final/pred_test --pred ens_w6_nofilter=outputs/final_ens_w6_nofilter/pred_test --pred ens_w4=outputs/final_ens_w4/pred_test --pred control_sd42=outputs/t1_sf2_r0_sd42/pred_test_plain --out outputs/final/rois_test > ~/k123/stitch_test.log 2>&1 || echo FAIL stitch
echo "== $(date +%T) all done"
