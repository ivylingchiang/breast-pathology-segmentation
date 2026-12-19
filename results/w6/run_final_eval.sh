#!/bin/bash
# New final model (ens_w6): full metric panel and ROI stitching, Validation and Test. ens_w4 is kept in outputs/final_ens_w4.
PY=~/ML2026-Pathology-Segmentation/.venv/bin/python
export HF_HUB_OFFLINE=1
cd ~/eval_tmp
echo "== $(date +%T) evaluate validation"
$PY scripts/evaluate.py outputs/final outputs/final_ens_w4 --baseline t1_sf2_r0_sd42:best t1_sf2_r0_sd43:best t1_sf2_r0_sd44:best --out ~/w6/eval_final_validation.json > ~/w6/eval_final_validation.md 2>&1 || echo FAIL
echo "== $(date +%T) evaluate test"
$PY scripts/evaluate.py outputs/final outputs/final_ens_w4 --split test --final --baseline outputs/t1_sf2_r0_sd42/pred_test_plain outputs/t1_sf2_r0_sd43/pred_test_plain outputs/t1_sf2_r0_sd44/pred_test_plain --out ~/w6/eval_final_test.json > ~/w6/eval_final_test.md 2>&1 || echo FAIL
cd ~/ML2026-Pathology-Segmentation
echo "== $(date +%T) stitch validation"
$PY scripts/stitch_rois.py --split validation --pred ens_w6=outputs/final/pred_validation --pred ens_w4=outputs/final_ens_w4/pred_validation --pred control_sd42=/home/ivy/evalcheck/pred_cpu/t1_sf2_r0_sd42/pred_validation_plain --out outputs/final/rois_validation > ~/w6/stitch_validation.log 2>&1 || echo FAIL
echo "== $(date +%T) stitch test"
$PY scripts/stitch_rois.py --split test --pred ens_w6=outputs/final/pred_test --pred ens_w4=outputs/final_ens_w4/pred_test --pred control_sd42=outputs/t1_sf2_r0_sd42/pred_test_plain --out outputs/final/rois_test > ~/w6/stitch_test.log 2>&1 || echo FAIL
echo "== $(date +%T) all done"
