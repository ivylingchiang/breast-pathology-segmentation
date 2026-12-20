#!/bin/bash
# Retrain B1 (U-Net R34) and B2 (DeepLabV3+ R34) with the control's recipe
# (same as t1_sf2_r0: baseline config + seed, 10 epochs, best.pt on Validation),
# seeds 42-44, then predict Validation (plain) with PNGs. Never touches Test.
# Runs in ~/baselines_1217 (copied code, data symlinked), not in the live repo.
set -u
W=~/baselines_1217
LIVE=~/ML2026-Pathology-Segmentation
PY=$LIVE/.venv/bin/python
cd "$W"
mkdir -p cfg logs
for m in unet dlv3; do
  if [ "$m" = unet ]; then base=configs/b1_unet_r34.yaml; else base=configs/b2_deeplabv3plus_r34.yaml; fi
  for s in 42 43 44; do
    n=t1_${m}_r0_sd$s
    printf '_base_: %s\nname: %s\nstage: 1\npriority: P0\nseed: %s\n' "$base" "$n" "$s" > cfg/$n.yaml
    if [ -f outputs/$n/summary.json ]; then echo "== skip train $n (done)"; else
      echo "== train $n $(date '+%F %T')"
      $PY scripts/train.py --config cfg/$n.yaml > logs/$n.train.log 2>&1 || echo "FAIL train $n"
    fi
    if [ -d outputs/$n/pred_validation_plain ]; then echo "== skip predict $n (done)"; else
      echo "== predict $n $(date '+%F %T')"
      $PY scripts/predict.py --run $n --split validation --mode plain --save-png > logs/$n.pred.log 2>&1 || echo "FAIL predict $n"
    fi
  done
done
echo "== all done $(date '+%F %T')"
