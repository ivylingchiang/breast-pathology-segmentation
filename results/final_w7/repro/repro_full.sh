#!/bin/bash
# Reproduce ens_w7 on Validation from the five final.pt files with the README commands, in the clean copy ~/repro_w7/repo.
# No saved probabilities are used: ensemble.py predicts each member itself.
R=~/repro_w7/repo
PY=~/ML2026-Pathology-Segmentation/.venv/bin/python
export HF_HUB_OFFLINE=1 ALLOW_ROI_CONTEXT=1
cd $R
cp ~/repro_w7/ensemble_lf.py scripts/ensemble.py
echo "== start $(date)"
$PY scripts/ensemble.py apply --ensemble results/final_w7/ensemble.json --split validation --out outputs/final_w7 || { echo "== exit 1 apply"; exit 1; }
echo "== apply done $(date)"
$PY scripts/stitch_rois.py --split validation --pred ens_w7=outputs/final_w7/pred_validation --out outputs/final_w7/rois_validation || echo "== stitch failed"
$PY scripts/evaluate.py outputs/final_w7 --out outputs/final_w7/evaluation_validation.json > outputs/final_w7/evaluation_validation.md || echo "== evaluate failed"
$PY - <<'PY'
import json
from pathlib import Path
H = Path.home()
new = json.loads((H / "repro_w7/repo/outputs/final_w7/metrics_validation.json").read_text())
ref = json.loads((H / "final_w7/out/metrics_validation.json").read_text())
a = sorted((H / "repro_w7/repo/outputs/final_w7/pred_validation").glob("*.png"))
b = H / "final_w7/out/pred_validation"
same = sum((b / p.name).read_bytes() == p.read_bytes() for p in a)
res = {"mIoU_new": new["mIoU"], "mIoU_ref": ref["mIoU"], "mIoU_equal": new["mIoU"] == ref["mIoU"],
       "cm_equal": new.get("confusion_matrix") == ref.get("confusion_matrix"),
       "filter_new": new.get("insitu_filter"), "filter_ref": ref.get("insitu_filter"),
       "png_files": len(a), "png_identical": int(same)}
print(json.dumps(res, indent=1))
(H / "repro_w7/full_check.json").write_text(json.dumps(res, indent=1))
PY
echo "== exit 0 $(date)"
