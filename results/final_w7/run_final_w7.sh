#!/bin/bash
# ens_w7 = filtered ens_w6 with the base members U43 / H43 on slide512ms (Validation pick, ~/slide_ens/score.md).
# Validation: apply from the saved ~/slide_ens probabilities (must reproduce 0.672228).
# Test, once: predict U43 / H43 with slide512ms, apply, evaluate, stitch. outputs/final is not touched.
set -o pipefail
cd ~/ML2026-Pathology-Segmentation || exit 1
export HF_HUB_OFFLINE=1 ALLOW_ROI_CONTEXT=1
PY=~/ML2026-Pathology-Segmentation/.venv/bin/python
W=~/final_w7
U=w_uni2h_e6_lr5e-05_base_sd43
H=w_hopt0_e6_lr5e-05_base_sd43
C="w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd42 w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd43 w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd44"

# Probability roots for ensemble.py apply (symlinks only).
for r in $U $H; do
  mkdir -p $W/root_val/$r $W/root_test/$r
  ln -sfn ~/slide_ens/${r}_slide512ms.npy $W/root_val/$r/probs_validation_slide512ms.npy
  ln -sfn $W/test/${r}_slide512ms.npy $W/root_test/$r/probs_test_slide512ms.npy
done
for r in $C; do
  mkdir -p $W/root_val/$r $W/root_test/$r
  ln -sfn ~/ML2026-Pathology-Segmentation/outputs/$r/probs_validation_tta.npy $W/root_val/$r/probs_validation_tta.npy
  ln -sfn ~/w6/test_outputs/$r/probs_test_tta.npy $W/root_test/$r/probs_test_tta.npy
done

echo "== $(date '+%F %T') apply validation"
$PY scripts/ensemble.py apply --ensemble $W/out/ensemble.json --split validation --root $W/root_val || { echo FAIL apply val; exit 1; }
$PY - <<'EOF' || { echo "FAIL Validation does not reproduce ~/slide_ens"; exit 1; }
import json, pathlib, sys
h = pathlib.Path.home()
got = json.loads((h / "final_w7/out/metrics_validation.json").read_text())
want = json.loads((h / "slide_ens/score.json").read_text())["rows"]["base slide512ms/slide512ms, In situ tta"]
print("validation", got["mIoU"], "want", want["mIoU"], got["insitu_filter"], want["filter"])
sys.exit(0 if abs(got["mIoU"] - want["mIoU"]) < 1e-9 and got["insitu_filter"]["dropped"] == want["filter"]["dropped"] else 1)
EOF

echo "== $(date '+%F %T') check (first 2 Validation ROIs re-predicted)"
$PY $W/predict_test.py check 2>&1 | grep -v -i warning || { echo FAIL check; exit 1; }
[ -f $W/check.json ] && grep -q '"max_abs_diff"' $W/check.json || { echo FAIL check; exit 1; }

echo "== $(date '+%F %T') predict test"
$PY $W/predict_test.py test 2>&1 | grep -v -i warning
[ -f $W/test/${U}_slide512ms.npy ] && [ -f $W/test/${H}_slide512ms.npy ] || { echo FAIL predict test; exit 1; }

echo "== $(date '+%F %T') apply test"
$PY scripts/ensemble.py apply --ensemble $W/out/ensemble.json --split test --final --root $W/root_test || { echo FAIL apply test; exit 1; }

cd ~/eval_tmp
echo "== $(date '+%F %T') evaluate"
$PY scripts/evaluate.py $W/out outputs/final outputs/final_ens_w4 --baseline t1_sf2_r0_sd42:best t1_sf2_r0_sd43:best t1_sf2_r0_sd44:best --out $W/eval_validation_vs_control.json > $W/eval_validation_vs_control.md 2>&1 || echo FAIL eval val control
$PY scripts/evaluate.py $W/out --baseline outputs/final/pred_validation --out $W/eval_validation_vs_ens_w6.json > $W/eval_validation_vs_ens_w6.md 2>&1 || echo FAIL eval val w6
CTRL="outputs/t1_sf2_r0_sd42/pred_test_plain outputs/t1_sf2_r0_sd43/pred_test_plain outputs/t1_sf2_r0_sd44/pred_test_plain"
$PY scripts/evaluate.py $W/out outputs/final outputs/final_ens_w4 --split test --final --baseline $CTRL --out $W/eval_test_vs_control.json > $W/eval_test_vs_control.md 2>&1 || echo FAIL eval test control
$PY scripts/evaluate.py $W/out --split test --final --baseline outputs/final/pred_test --out $W/eval_test_vs_ens_w6.json > $W/eval_test_vs_ens_w6.md 2>&1 || echo FAIL eval test w6

cd ~/ML2026-Pathology-Segmentation
echo "== $(date '+%F %T') stitch"
$PY scripts/stitch_rois.py --split validation --pred ens_w7=$W/out/pred_validation --pred ens_w6=outputs/final/pred_validation --pred control_sd42=$HOME/evalcheck/pred_cpu/t1_sf2_r0_sd42/pred_validation_plain --out $W/out/rois_validation > $W/stitch_validation.log 2>&1 || echo FAIL stitch val
$PY scripts/stitch_rois.py --split test --pred ens_w7=$W/out/pred_test --pred ens_w6=outputs/final/pred_test --pred control_sd42=outputs/t1_sf2_r0_sd42/pred_test_plain --out $W/out/rois_test > $W/stitch_test.log 2>&1 || echo FAIL stitch test
echo "== $(date '+%F %T') all done"
