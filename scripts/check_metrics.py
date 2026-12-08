"""Sanity checks for src/evaluation.py on small synthetic cases (CPU, a few seconds).

Usage:
    python scripts/check_metrics.py

Each check prints PASS or raises. The cases also show what each metric reacts to:
a missed small lesion barely moves IoU but halves lesion recall, and a 4-pixel shift of a
boundary is invisible to the boundary score at an 8-pixel tolerance.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import evaluation as ev  # noqa: E402


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol, f"{a} != {b}"


def check(name, fn):
    fn()
    print(f"PASS {name}")


def confusion_matrix():
    cm = np.array([[50, 5, 0, 5], [10, 30, 10, 0], [0, 6, 4, 0], [2, 0, 0, 8]])
    m = ev.panel_from_cm(cm)
    iou = [50 / (50 + 12 + 10), 30 / (30 + 11 + 20), 4 / (4 + 10 + 6), 8 / (8 + 5 + 2)]
    close(m["mIoU"], np.mean(iou))
    close(m["IoU_2"], iou[2])
    close(m["recall_1"], 30 / 50)
    close(m["precision_3"], 8 / 13)
    close(m["pixel_acc"], 92 / 130)
    close(m["insitu_as_invasive"], 6 / 10)
    # tumour = {1, 2}: TP 30+10+6+4 = 50, FN 10+0, FP 5+0+0+0
    close(m["tumour_Dice"], 2 * 50 / (2 * 50 + 10 + 5))
    # 3-class view: [[50, 5, 5], [10, 50, 0], [2, 0, 8]]
    close(m["mIoU_3class"], np.mean([50 / 72, 50 / 65, 8 / 15]))
    close(m["subtype_bacc"], np.mean([30 / 40, 4 / 10]))
    po, pe = 92 / 130, (62 * 60 + 41 * 50 + 14 * 10 + 13 * 10) / 130 ** 2
    close(m["kappa"], (po - pe) / (1 - pe))
    try:  # same mIoU as the training metric when every class is present
        from src.metrics import metrics_from_cm

        close(metrics_from_cm(cm)["mIoU"], m["mIoU"], 1e-6)
    except ImportError:
        pass


def absent_class():
    cm = np.array([[10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    m = ev.panel_from_cm(cm)
    assert np.isnan(m["IoU_2"]) and np.isnan(m["IoU_3"])
    close(m["mIoU"], 1.0)  # absent classes are left out, not scored 0


def per_patch_cm():
    g = np.full((2, 8, 8), 255, np.uint8)
    g[:, :4] = 1
    p = np.zeros((2, 8, 8), np.uint8)
    p[:, :4, :4] = 1
    cms = ev.per_patch_cm(p, g)
    assert cms.shape == (2, 4, 4) and cms[0, 1, 1] == 16 and cms[0, 1, 0] == 16 and cms.sum() == 64
    p[0, 0, 0] = 255
    try:
        ev.per_patch_cm(p, g)
    except ValueError:
        return
    raise AssertionError("an unlabelled scored pixel was accepted")


def units():
    a = np.zeros((4, 4), np.int64)
    a[0, 0], a[2, 2] = 100, 10  # ROI A: perfect
    b = np.zeros((4, 4), np.int64)
    b[0, 0], b[2, 0] = 1000, 1000  # ROI B: all In situ missed
    cms = np.stack([a, b])
    u = ev.unit_scores(cms, ["A", "B"])
    close(u["mIoU"], np.mean([1.0, np.mean([0.5, 0.0])]))
    close(u["IoU_2"], 0.5)  # 1.0 in A, 0.0 in B
    close(u["mIoU_worst10"], 0.25)
    pooled = ev.panel_from_cm(cms.sum(0))
    assert pooled["IoU_2"] < 0.01  # the big ROI dominates pooled pixels


def paired():
    rng = np.random.default_rng(0)
    cms = rng.integers(0, 50, (30, 4, 4))
    pats = np.repeat(np.arange(10), 3)
    d = ev.paired_bootstrap(cms, [cms], pats, ["mIoU"], n_boot=50)
    assert d["mIoU"]["delta"] == 0 and d["mIoU"]["ci95"] == [0.0, 0.0]
    better = cms.copy()
    better[:, [0, 1, 2, 3], [0, 1, 2, 3]] += 30
    d = ev.paired_bootstrap(better, [cms], pats, ["mIoU"], n_boot=200)
    assert d["mIoU"]["ci95"][0] > 0 and d["mIoU"]["frac_not_gain"] == 0


def resampler():
    rng = np.random.default_rng(1)
    cms = rng.integers(0, 40, (12, 4, 4))
    cms[:4, 2, :] = 0  # some ROIs without In situ in the truth
    man = {"patient_id": np.array(["p0"] * 6 + ["p1"] * 3 + ["p2"] * 3),
           "roi_id": np.array(["a"] * 3 + ["b"] * 3 + ["c"] * 3 + ["d"] * 3)}
    names = ["a", "b", "c", "d"]
    bnd = rng.integers(1, 50, (4, 4, 4))
    les = np.zeros((4, 4, 4), np.int64)
    les[:, 2] = [[2, 1, 2, 2], [1, 0, 0, 0], [3, 3, 4, 3], [1, 1, 1, 0]]
    rs = ev.Resampler(cms, man, (names, bnd, les))
    s = rs.score(np.arange(3))
    # On all patients it equals the full-split functions.
    pooled = ev.panel_from_cm(cms.sum(0))
    for k in ("mIoU", "IoU_2", "tumour_Dice", "insitu_as_invasive"):
        close(s[k], pooled[k])
    roi = ev.unit_scores(cms, man["roi_id"])
    close(s["roi_mIoU"], roi["mIoU"])
    close(s["roi_mIoU_worst10"], roi["mIoU_worst10"])
    close(s["patient_mIoU"], ev.unit_scores(cms, man["patient_id"])["mIoU"])
    regions = ev.summarize_regions(bnd.sum(0), les.sum(0))
    for k in ("mBF", "lesion_recall_2", "lesion_F1_2", "found_2"):
        close(s[k], regions[k])
    assert s["found_2"] == 5 and s["lesions_2"] == 7
    # A patient drawn twice counts twice.
    s2 = rs.score(np.array([1, 1]))
    assert s2["lesions_2"] == 6 and s2["found_2"] == 6
    close(s2["roi_mIoU"], rs.roi_miou[2])
    # Pooled intervals match bootstrap_ci; a model against itself differs by exactly 0.
    a = ev.bootstrap_ci(cms, man["patient_id"], ["mIoU"], n_boot=30)
    b = ev.bootstrap_ci_full(rs, ["mIoU", "lesion_recall_2"], n_boot=30)
    close(a["mIoU"][0], b["mIoU"][0])
    close(a["mIoU"][1], b["mIoU"][1])
    d = ev.paired_bootstrap_full(rs, [rs], ["mIoU", "patient_mIoU", "mBF", "found_2"], n_boot=30)
    for k, v in d.items():
        assert v["delta"] == 0 and v["ci95"] == [0.0, 0.0], k
    # Without predicted pixels the region keys are missing, so their difference is NaN.
    d = ev.paired_bootstrap_full(ev.Resampler(cms, man), [rs], ["mIoU", "mBF"], n_boot=10)
    assert d["mIoU"]["delta"] == 0 and np.isnan(d["mBF"]["delta"])
    bad = {"patient_id": man["patient_id"], "roi_id": np.array(["a"] * 12)}
    try:
        ev.Resampler(cms, bad)
    except ValueError:
        return
    raise AssertionError("an ROI spanning two patients was accepted")


def lesions_and_boundaries():
    gt = np.zeros((400, 400), np.uint8)
    gt[50:250, 50:250] = 2  # big lesion: 40,000 px
    gt[300:340, 300:340] = 2  # small lesion: 1,600 px
    gt[:, 380:] = 255  # unlabelled strip
    pred = np.zeros_like(gt)
    pred[54:254, 54:254] = 2  # big lesion found, shifted by 4 px
    m = ev.panel_from_cm(ev.per_patch_cm(pred[None], gt[None])[0])
    assert m["IoU_2"] > 0.85  # one of two lesions missed, IoU still high
    bnd, les = ev.region_counts(pred, gt, tol=8, min_area=1000)
    r = ev.summarize_regions(bnd, les)
    close(r["lesion_recall_2"], 0.5)
    close(r["lesion_precision_2"], 1.0)
    # The small lesion's edge is unmatched, so boundary F1 < 1 even at 8 px.
    assert 0.8 < r["BF_2"] < 1.0
    gt2 = gt.copy()
    gt2[300:340, 300:340] = 0
    bnd, les = ev.region_counts(pred, gt2, tol=8, min_area=1000)
    close(ev.summarize_regions(bnd, les)["BF_2"], 1.0)  # a 4 px shift is within tolerance
    bnd, les = ev.region_counts(pred, gt2, tol=2, min_area=1000)
    assert ev.summarize_regions(bnd, les)["BF_2"] < 0.5  # but not within 2 px


def valid_edge_is_not_boundary():
    gt = np.full((100, 100), 255, np.uint8)
    gt[:, :60] = 1  # class 1 fills the whole valid area
    valid = gt != 255
    assert not ev.edges(gt == 1, valid).any()


def stitching():
    tiles = [np.full((4, 4), v, np.uint8) for v in (0, 1, 2)]
    rows = [(0, 0, 4, 4), (0, 4, 4, 2), (4, 0, 2, 4)]  # right and bottom tiles are cropped
    canvas = ev.stitch(tiles, rows, 6, 6)
    assert canvas[0, 0] == 0 and canvas[0, 5] == 1 and canvas[5, 0] == 2 and canvas[5, 5] == 255


def kendall():
    close(ev.kendall_tau([1, 2, 3], [10, 20, 30]), 1.0)
    close(ev.kendall_tau([1, 2, 3], [30, 20, 10]), -1.0)


if __name__ == "__main__":
    for name, fn in [("confusion-matrix metrics", confusion_matrix), ("absent class", absent_class),
                     ("per-patch confusion", per_patch_cm), ("per-unit means", units),
                     ("paired bootstrap", paired), ("whole-panel resampling", resampler),
                     ("lesions and boundaries", lesions_and_boundaries),
                     ("valid-area edge", valid_edge_is_not_boundary), ("stitching", stitching),
                     ("kendall tau", kendall)]:
        check(name, fn)
    print("all checks passed")
