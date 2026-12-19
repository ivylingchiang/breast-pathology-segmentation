"""Check scripts/ensemble.py's insitu_filter on Validation (2026-12-19). Run from a copy of the repo whose
scripts/ensemble.py is the new one and whose outputs/ links to the live outputs (read-only):

    cd ~/filter_check && ../ML2026-Pathology-Segmentation/.venv/bin/python check_filter.py

1. ens_w6 without the filter gives the saved confusion matrix and byte-identical PNGs (outputs/final).
2. With the filter (A = 2000 / 50000 px, t = 0.8) it gives exactly the pooled IoUs of results/abl2 (A6),
   which were computed on stitched ROIs by a separate implementation (abl2_analysis.py).
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "scripts")]
import ensemble as E  # noqa: E402

FINAL = HERE / "outputs" / "final"
OUT = HERE / "out"
ABL = json.loads((Path.home() / "abl2" / "abl2_results.json").read_text())["FP"]["detail"]
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f" ({info})" if info else ""), flush=True)


spec = json.loads((FINAL / "ensemble.json").read_text())
assert spec["name"] == "ens_w6" and "insitu_filter" not in spec

# 1. no filter: unchanged
(OUT / "nofilter").mkdir(parents=True, exist_ok=True)
(OUT / "nofilter" / "ensemble.json").write_text(json.dumps(spec, indent=2))
res = E.apply(OUT / "nofilter" / "ensemble.json", "validation", OUT / "nofilter", save_png=True)
ref = json.loads((FINAL / "metrics_validation.json").read_text())
check("no filter: confusion matrix", res["confusion_matrix"] == ref["confusion_matrix"])
check("no filter: mIoU", res["mIoU"] == ref["mIoU"], f"{res['mIoU']:.6f} vs {ref['mIoU']:.6f}")
md5 = lambda d: {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(Path(d).glob("*.png"))}
a, b = md5(OUT / "nofilter" / "pred_validation"), md5(FINAL / "pred_validation")
check("no filter: PNGs byte-identical", a == b and len(a) > 0, f"{len(a)} files")

# 2. filter: equals the analysis (a separate implementation on stitched ROIs)
for amin in (2000, 50000):
    d = OUT / f"filter_{amin}"
    d.mkdir(parents=True, exist_ok=True)
    s = dict(spec, insitu_filter={"min_area": amin, "min_share": 0.8})
    (d / "ensemble.json").write_text(json.dumps(s, indent=2))
    res = E.apply(d / "ensemble.json", "validation", d, save_png=False)
    want = ABL[f"In situ models tta, drop In situ components < {amin} px or mean share < 0.8"]
    got = [res[f"IoU_{c}"] for c in range(4)]
    check(f"filter A={amin}: IoUs equal the analysis", all(abs(x - y) < 1e-12 for x, y in zip(got, want["IoU"])),
          f"mIoU {res['mIoU']:.6f} vs {want['mIoU']:.6f}; {res['insitu_filter']}")
    # only pixels predicted In situ move: column 2 shrinks, the other columns grow, row totals stay
    cm, cr = res["confusion_matrix"], ref["confusion_matrix"]
    moved = all((cm[g][p] <= cr[g][p]) if p == 2 else (cm[g][p] >= cr[g][p]) for g in range(4) for p in range(4))
    rows = all(sum(cm[g]) == sum(cr[g]) for g in range(4))
    check(f"filter A={amin}: only In situ predictions change", moved and rows)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
