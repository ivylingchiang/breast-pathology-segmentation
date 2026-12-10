#!/usr/bin/env bash
# 12/8: ens_w2b vs ens_w3 like for like (docs/evaluation.md 5.4 step 1), Validation only, CPU only.
# Reads the live outputs; writes only under ~/evalcheck2.
set -e
cd ~/evalcheck2
PY=$HOME/ML2026-Pathology-Segmentation/.venv/bin/python
L=$HOME/ML2026-Pathology-Segmentation/outputs
echo "start $(date)"
$PY - <<'EOF'
import json, pathlib
L = pathlib.Path.home() / "ML2026-Pathology-Segmentation/outputs"
E = pathlib.Path.home() / "evalcheck2/ens"
for name, src, bias in [("w2b_nobias", "ens_w2b", "zero"), ("w2b_bias", "ens_w2b", "kept"),
                        ("w3_nobias", "ens_w3", "kept"), ("w3_bias", "ens_w3", "fitted")]:
    s = json.loads((L / src / "ensemble.json").read_text())
    if bias == "zero":
        s["bias"] = [0.0] * 4
    elif bias == "fitted":
        s["bias"] = s["fitted_bias"]
    d = E / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "ensemble.json").write_text(json.dumps(s, indent=1))
    print(name, s["bias"], [m["run"] + ":" + m["mode"] for m in s["members"]])
EOF
for n in w2b_nobias w2b_bias w3_nobias w3_bias; do
  $PY scripts/ensemble.py apply --ensemble ens/$n/ensemble.json --split validation --out ens/$n --root $L
done
echo "applied $(date)"
$PY scripts/evaluate.py ens/w3_nobias --out-root $L --out results/w3_vs_w2b_nobias.json \
  --baseline ens/w2b_nobias > results/w3_vs_w2b_nobias.md 2> results/w3_vs_w2b_nobias.log
$PY scripts/evaluate.py ens/w3_bias --out-root $L --out results/w3_vs_w2b_bias.json \
  --baseline ens/w2b_bias > results/w3_vs_w2b_bias.md 2> results/w3_vs_w2b_bias.log
$PY scripts/evaluate.py ens/w2b_nobias ens/w3_nobias ens/w2b_bias ens/w3_bias --out-root $L --out results/vs_control.json \
  --baseline t1_sf2_r0_sd42:best t1_sf2_r0_sd43:best t1_sf2_r0_sd44:best > results/vs_control.md 2> results/vs_control.log
echo "evaluated $(date)"
$PY nested_select.py > results/nested_select.md 2> results/nested_select.log
echo "all done $(date)"
