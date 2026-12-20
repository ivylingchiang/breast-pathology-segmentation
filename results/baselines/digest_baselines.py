"""Digest the Validation panel of the three baselines (3 seeds each).

Reads results/eval_baselines_validation.json (scripts/evaluate.py over the 9 prediction folders),
re-reads the predictions for pooled confusion matrices, and runs a paired patient bootstrap on
3-seed means. Writes results/baselines_digest.json and prints a summary. Validation only.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import evaluation as ev  # noqa: E402
import evaluate as E  # noqa: E402

SEEDS = (42, 43, 44)
HOME = str(Path.home())
MODELS = {
    "B1": [f"outputs/t1_unet_r0_sd{s}/pred_validation_plain" for s in SEEDS],
    "B2": [f"outputs/t1_dlv3_r0_sd{s}/pred_validation_plain" for s in SEEDS],
    "B3": [f"{HOME}/evalcheck/pred_cpu/t1_sf2_r0_sd{s}/pred_validation_plain" for s in SEEDS],
}
KEYS = ["mIoU", "mDice", "IoU_0", "IoU_1", "IoU_2", "IoU_3", "precision_0", "precision_1", "precision_2",
        "precision_3", "recall_0", "recall_1", "recall_2", "recall_3", "pixel_acc", "kappa", "balanced_acc",
        "tumour_Dice", "mIoU_3class", "insitu_as_invasive", "min_IoU", "roi_mIoU", "roi_mIoU_worst10",
        "patient_mIoU", "mBF", "lesion_recall_2", "lesion_precision_2", "lesion_F1_2", "lesion_recall_3",
        "lesion_precision_3", "lesion_F1_3"]
INT_KEYS = ["lesions_2", "found_2", "pred_lesions_2", "lesions_3", "found_3", "pred_lesions_3"]
D_KEYS = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3", "patient_mIoU"]


def stats(vals):
    v = np.array(vals, dtype=float)
    return {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1)), "seeds": [float(x) for x in v]}


def unit_miou(cms_units):
    return ev.nanmean([ev.nanmean(ev.class_scores(m)["iou"]) for m in cms_units])


def main():
    ej = json.loads((ROOT / "results/eval_baselines_validation.json").read_text())["sources"]
    ids = E.read_ids(E.DATA_ROOT, "validation")
    man = E.load_manifest(str(E.DATA_ROOT)).set_index("patch_id").loc[ids].reset_index()
    masks = E.load_masks("validation", ids)
    patients = man["patient_id"].to_numpy()
    plist = sorted(set(patients.tolist()))
    pidx = np.array([plist.index(p) for p in patients])

    out = {"models": {}, "deltas": {}, "notes": "Validation, plain inference, best.pt, 3 seeds (42-44)"}
    pcms = {}
    for m, srcs in MODELS.items():
        flats, ints, cms, pc_list, by_source = [], {k: [] for k in INT_KEYS}, [], [], {}
        for src in srcs:
            r = ej[src]
            flats.append(E.flat(r))
            for k in INT_KEYS:
                ints[k].append(r.get("regions", {}).get(k))
            for s, v in r["per_source"].items():
                by_source.setdefault(s, []).append(v["mIoU"])
            d = Path(src) if src.startswith("/") else ROOT / src
            pred = np.stack([np.asarray(Image.open(d / f"{i}.png")) for i in ids])
            pc = ev.per_patch_cm(pred, masks)
            cms.append(pc.sum(0))
            per_pat = np.zeros((len(plist), 4, 4), np.int64)
            np.add.at(per_pat, pidx, pc)
            pc_list.append(per_pat)
            print(f"read {src}", file=sys.stderr, flush=True)
        pcms[m] = pc_list
        norm = [c / c.sum(1, keepdims=True) for c in cms]
        out["models"][m] = {
            "metrics": {k: stats([f.get(k, float("nan")) for f in flats]) for k in KEYS},
            "counts": ints,
            "per_source_mIoU": {s: stats(v) for s, v in by_source.items()},
            "cm_counts_sum": np.sum(cms, 0).astype(int).tolist(),
            "cm_rownorm_mean": np.mean(norm, 0).round(4).tolist(),
        }

    rng = np.random.default_rng(0)
    n_boot = 2000

    def scores(m, idx=None):
        vals = {k: [] for k in D_KEYS}
        for per_pat in pcms[m]:
            sel = per_pat if idx is None else per_pat[idx]
            p = ev.panel_from_cm(sel.sum(0))
            for k in D_KEYS[:-1]:
                vals[k].append(p[k])
            vals["patient_mIoU"].append(unit_miou(sel))
        return {k: float(np.nanmean(v)) for k, v in vals.items()}

    point = {m: scores(m) for m in MODELS}
    boots = {m: {k: np.empty(n_boot) for k in D_KEYS} for m in MODELS}
    for b in range(n_boot):
        idx = rng.integers(0, len(plist), len(plist))
        for m in MODELS:
            s = scores(m, idx)
            for k in D_KEYS:
                boots[m][k][b] = s[k]
    for a, b_ in (("B2", "B1"), ("B3", "B2"), ("B3", "B1")):
        out["deltas"][f"{a}-{b_}"] = {}
        for k in D_KEYS:
            diff = boots[a][k] - boots[b_][k]
            out["deltas"][f"{a}-{b_}"][k] = {
                "delta": point[a][k] - point[b_][k],
                "ci95": [float(np.nanpercentile(diff, 2.5)), float(np.nanpercentile(diff, 97.5))],
                "frac_not_gain": float(np.mean(diff <= 0)),
            }

    (ROOT / "results/baselines_digest.json").write_text(json.dumps(out, indent=1))
    for m, v in out["models"].items():
        mt = v["metrics"]
        print(m, " ".join(f"{k}={mt[k]['mean']:.3f}±{mt[k]['sd']:.3f}" for k in KEYS))
        print("  counts", v["counts"], "per_source", {s: round(x["mean"], 3) for s, x in v["per_source_mIoU"].items()})
        print("  cm_rownorm", v["cm_rownorm_mean"])
    for pair, d in out["deltas"].items():
        print(pair, {k: (round(x["delta"], 4), [round(c, 4) for c in x["ci95"]]) for k, x in d.items()})


if __name__ == "__main__":
    main()
