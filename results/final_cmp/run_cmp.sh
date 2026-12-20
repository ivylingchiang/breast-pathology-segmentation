#!/bin/bash
# Final comparison of the two tracks' final models: filtered ens_w6 (outputs/final) vs Kevin's v3 ensemble.
# Both were already measured on Test (2026-12-19); this only adds the full metric panel and paired CIs.
# Nothing is chosen here. Reads outputs/ and ~/k123/v3; writes ~/final_cmp only. CPU only.
PY=~/ML2026-Pathology-Segmentation/.venv/bin/python
F=~/final_cmp
set -o pipefail
cd ~/ML2026-Pathology-Segmentation
echo "== $(date +%T) v3 PNGs"
nice -n 10 $PY $F/make_v3_png.py || { echo FAIL png; exit 1; }
cd ~/eval_tmp
CV="t1_sf2_r0_sd42:best t1_sf2_r0_sd43:best t1_sf2_r0_sd44:best"
CT="outputs/t1_sf2_r0_sd42/pred_test_plain outputs/t1_sf2_r0_sd43/pred_test_plain outputs/t1_sf2_r0_sd44/pred_test_plain"
echo "== $(date +%T) validation: both vs control"
nice -n 10 $PY scripts/evaluate.py outputs/final $F/v3/pred_validation --baseline $CV --out $F/eval_val_vs_control.json > $F/eval_val_vs_control.md 2>&1 || echo FAIL e1
echo "== $(date +%T) validation: ens_w6 vs v3"
nice -n 10 $PY scripts/evaluate.py outputs/final --baseline $F/v3/pred_validation --out $F/eval_val_w6_vs_v3.json > $F/eval_val_w6_vs_v3.md 2>&1 || echo FAIL e2
echo "== $(date +%T) test: both vs control"
nice -n 10 $PY scripts/evaluate.py outputs/final $F/v3/pred_test --split test --final --baseline $CT --out $F/eval_test_vs_control.json > $F/eval_test_vs_control.md 2>&1 || echo FAIL e3
echo "== $(date +%T) test: ens_w6 vs v3"
nice -n 10 $PY scripts/evaluate.py outputs/final --split test --final --baseline $F/v3/pred_test --out $F/eval_test_w6_vs_v3.json > $F/eval_test_w6_vs_v3.md 2>&1 || echo FAIL e4
cd ~/ML2026-Pathology-Segmentation
for s in validation test; do
  if [ $s = validation ]; then C=~/evalcheck/pred_cpu/t1_sf2_r0_sd42/pred_validation_plain; else C=outputs/t1_sf2_r0_sd42/pred_test_plain; fi
  echo "== $(date +%T) stitch $s"
  nice -n 10 $PY scripts/stitch_rois.py --split $s --pred ens_w6=outputs/final/pred_$s --pred v3=$F/v3/pred_$s \
      --pred control_sd42=$C --out $F/rois_$s --workers 6 > $F/stitch_$s.log 2>&1 || echo FAIL stitch $s
done
echo "== $(date +%T) all done"
