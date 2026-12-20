"""Compare ens_w4 with the exp/segnext-fusion ensembles (docs/results.md, Section 9.3).

Re-scores both sides from their saved confusion matrices with the formulas of src/evaluation.py,
so every metric means the same thing on both sides. Standard library only (no numpy).

Inputs:
  ours:   results/ensembles/ens_w4/metrics_validation.json, results/evaluation/w4_final_panel.json,
          results/test/final_metrics_test.json, results/test/evaluation_test.json
  theirs: experiments/segnext_fusion_v3_20261214/results/records/ on branch exp/segnext-fusion,
          read with `git show` at commit SEG_COMMIT (fetch the branch first)

Run from the repository root:
  python results/branches/compare_branches.py > results/branches/compare_branches.txt
"""
import csv
import io
import json
import math
import random
import subprocess

SEG_COMMIT = "6263cd7"  # exp/segnext-fusion, 2026-12-14 ("v3")
SEG_DIR = "experiments/segnext_fusion_v3_20261214/results/records/"
SEG_RUNS = {  # label -> (validation record, test record)
    "v3 ens": ("N_final_v3_ensemble/evaluation/validation", "N_final_v3_ensemble/evaluation/test"),
    "v2 ens": ("N_final_family_ensemble/evaluation/validation", "N_final_family_ensemble/evaluation/test"),
    "N8 Midnight": ("N8_midnight_518_roicrop_hier/evaluation/validation_tta_slide_ms",
                    "N8_midnight_518_roicrop_hier/evaluation/test_tta_slide_ms"),
}
METRICS = ["mIoU", "mDice", "IoU_0", "IoU_1", "IoU_2", "IoU_3", "pixel_acc", "kappa", "balanced_acc",
           "mIoU_3class", "tumour_Dice", "insitu_as_invasive", "subtype_bacc"]


# --- src/evaluation.py formulas on plain lists ----------------------------------------------

def div(a, b):
    return a / b if b else float("nan")


def nanmean(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def merge(cm, groups):
    return [[sum(cm[i][j] for i in gi for j in gj) for gj in groups] for gi in groups]


def class_scores(cm):
    n = len(cm)
    tp = [cm[i][i] for i in range(n)]
    fp = [sum(cm[r][c] for r in range(n)) - tp[c] for c in range(n)]
    fn = [sum(cm[c]) - tp[c] for c in range(n)]
    iou = [div(tp[c], tp[c] + fp[c] + fn[c]) for c in range(n)]
    dice = [div(2 * tp[c], 2 * tp[c] + fp[c] + fn[c]) for c in range(n)]
    recall = [div(tp[c], tp[c] + fn[c]) for c in range(n)]
    return iou, dice, recall


def panel(cm):
    iou, dice, recall = class_scores(cm)
    total = sum(map(sum, cm))
    po = sum(cm[i][i] for i in range(4)) / total
    pe = sum(sum(cm[i]) * sum(cm[r][i] for r in range(4)) for i in range(4)) / total ** 2
    sub = [[cm[1][1], cm[1][2]], [cm[2][1], cm[2][2]]]
    out = {"mIoU": nanmean(iou), "mDice": nanmean(dice), "pixel_acc": po, "kappa": (po - pe) / (1 - pe),
           "balanced_acc": nanmean(recall),
           "mIoU_3class": nanmean(class_scores(merge(cm, [[0], [1, 2], [3]]))[0]),
           "tumour_Dice": class_scores(merge(cm, [[0, 3], [1, 2]]))[1][1],
           "insitu_as_invasive": div(cm[2][1], sum(cm[2])),
           "subtype_bacc": nanmean([div(sub[0][0], sum(sub[0])), div(sub[1][1], sum(sub[1]))])}
    out.update({f"IoU_{c}": iou[c] for c in range(4)})
    return out


def roi_summary(roi):
    v = sorted(roi.values())
    k = max(1, math.ceil(0.1 * len(v)))
    return sum(v) / len(v), sum(v[:k]) / k


def paired_roi_bootstrap(a, b, patient_of, n_boot=4000, seed=0):
    """Mean per-ROI mIoU difference a - b, resampling patients (all ROIs of a drawn patient)."""
    ids = sorted(set(a) & set(b))
    patients = sorted({patient_of[i] for i in ids})
    rois_of = {p: [i for i in ids if patient_of[i] == p] for p in patients}
    full = sum(a[i] - b[i] for i in ids) / len(ids)
    rng = random.Random(seed)
    ds = []
    for _ in range(n_boot):
        sel = [i for _ in patients for i in rois_of[rng.choice(patients)]]
        ds.append(sum(a[i] - b[i] for i in sel) / len(sel))
    ds.sort()
    return full, ds[int(0.025 * n_boot)], ds[int(0.975 * n_boot) - 1], sum(d <= 0 for d in ds) / n_boot, len(ids), len(patients)


# --- loading ----------------------------------------------------------------------------

def git_show(path):
    return subprocess.run(["git", "show", f"{SEG_COMMIT}:{SEG_DIR}{path}"], check=True,
                          capture_output=True, text=True, encoding="utf-8").stdout


def load_seg(record):
    d = json.loads(git_show(record + "/metrics.json"))
    out = panel(d["confusion_matrix"])
    out["gt_px"] = [sum(r) for r in d["confusion_matrix"]]
    out["by_source"] = {s: (v["miou"], v["per_class"]["in_situ_carcinoma"]["iou"], v["per_class"]["normal_glands"]["iou"])
                        for s, v in d["by_source"].items()}
    rows = list(csv.DictReader(io.StringIO(git_show(record + "/roi_metrics.csv"))))
    roi = {r["roi_id"]: float(r["miou"]) for r in rows if r["miou"] not in ("", "nan")}
    patient_of = {r["roi_id"]: r["patient_id"] for r in rows}
    return out, roi, patient_of


def load_ours(metrics_path, panel_path):
    d = json.load(open(metrics_path, encoding="utf-8"))
    out = panel(d["confusion_matrix"])
    out["gt_px"] = [sum(r) for r in d["confusion_matrix"]]
    out["by_source"] = {s: (v["mIoU"], v["IoU_2"], v["IoU_3"]) for s, v in d["per_source"].items()}
    per_roi = json.load(open(panel_path, encoding="utf-8"))["sources"]["outputs/final"]["per_roi"]["per_unit_mIoU"]
    return out, {k: v for k, v in per_roi.items() if v is not None}


OURS = {
    "validation": ("results/ensembles/ens_w4/metrics_validation.json", "results/evaluation/w4_final_panel.json"),
    "test": ("results/test/final_metrics_test.json", "results/test/evaluation_test.json"),
}


def main():
    for i, split in enumerate(("validation", "test")):
        ours, ours_roi = load_ours(*OURS[split])
        cols = [("ens_w4", ours, ours_roi)]
        patient_of = None
        for label, records in SEG_RUNS.items():
            m, roi, pats = load_seg(records[i])
            cols.append((label, m, roi))
            patient_of = patient_of or pats
        print(f"===== {split} =====")
        for label, m, _ in cols:
            same = "same as ens_w4" if m["gt_px"] == ours["gt_px"] else "DIFFERENT from ens_w4"
            print(f"GT pixels per class, {label:12s}: {m['gt_px']} = {sum(m['gt_px'])} ({same})")
        print(f"{'metric':20s}" + "".join(f"{c[0]:>14s}" for c in cols))
        for key in METRICS:
            print(f"{key:20s}" + "".join(f"{c[1][key]:14.4f}" for c in cols))
        for key, fn in (("roi_mIoU", lambda r: roi_summary(r)[0]), ("roi_mIoU_worst10", lambda r: roi_summary(r)[1])):
            print(f"{key:20s}" + "".join(f"{fn(c[2]):14.4f}" for c in cols))
        print("by source: mIoU / IoU In situ / IoU Normal gland")
        for s in ("TCGA", "RUMC", "JB"):
            print(f"  {s:18s}" + "".join(f"{'%.3f/%.3f/%.3f' % c[1]['by_source'][s]:>20s}" for c in cols))
        for label, _, roi in cols[1:]:
            d, lo, hi, p, n_roi, n_pat = paired_roi_bootstrap(ours_roi, roi, patient_of)
            print(f"per-ROI mIoU, ens_w4 - {label:12s}: {d:+.4f} ({lo:+.4f} to {hi:+.4f}), "
                  f"P(d <= 0) = {p:.3f}; {n_roi} ROIs, {n_pat} patients")
        print()


if __name__ == "__main__":
    main()
