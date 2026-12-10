"""Extended evaluation: the metric panel defined in docs/evaluation.md.

Works on hard predictions, (N, 512, 512) uint8 class maps in a split's patch-id order, scored
against the masks. Pixels labelled 255 in the mask are excluded everywhere.

Metric groups:
    panel_from_cm()   per-class IoU, Dice, precision and recall, pixel and balanced accuracy,
                      kappa, and merged-class views. Needs only a confusion matrix, so it also
                      scores a training run's patch_cm_best.npz.
    unit_scores()     the same matrices summed per ROI or per patient, then averaged over units:
                      every ROI counts once, however many pixels it has.
    region_metrics()  boundary agreement within a tolerance and lesion-level detection, on
                      predictions stitched back into full ROIs.
    bootstrap_ci(), paired_bootstrap()   patient-level resampling for intervals and differences
                      of the confusion-matrix metrics.
    Resampler, bootstrap_ci_full(), paired_bootstrap_full()   the same for the whole panel:
                      per-ROI and per-patient means, boundary and lesion scores included.

Formulas, units and JSON keys of every metric: docs/evaluation.md, Section 8.

Unlike src/metrics.py (where a class missing from both truth and prediction scores 0), a class
with an empty union is NaN here and is left out of means. On a whole split every class is
present, so the main mIoU is identical; it matters for per-source, per-ROI and per-patient scores.
"""
import math

import numpy as np

C = 4
TUMOUR = (1, 2)
VIEW_3CLASS = [[0], [1, 2], [3]]  # In situ merged into tumour
VIEW_TUMOUR = [[0, 3], [1, 2]]  # tumour vs rest


# --- helpers -------------------------------------------------------------------------

def _div(a, b):
    """a / b, NaN where b == 0."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    out = np.full(np.broadcast(a, b).shape, np.nan)
    np.divide(a, b, out=out, where=b > 0)
    return out


def nanmean(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[~np.isnan(x)]
    return float(x.mean()) if x.size else float("nan")


def f1(prec, rec):
    """Harmonic mean; 0 when both are 0, NaN when either is undefined."""
    prec, rec = float(prec), float(rec)
    if math.isnan(prec) or math.isnan(rec):
        return float("nan")
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


# --- confusion-matrix metrics ----------------------------------------------------------

def per_patch_cm(pred, masks, chunk=64):
    """pred, masks: (N, H, W) uint8. Returns (N, C, C) int64, rows = truth, columns = prediction.

    A prediction outside 0..C-1 on a pixel the mask counts raises an error: every scored pixel
    must carry a class.
    """
    n = len(pred)
    out = np.zeros((n, C, C), dtype=np.int64)
    for s in range(0, n, chunk):
        p = np.asarray(pred[s:s + chunk]).astype(np.int64)
        g = np.asarray(masks[s:s + chunk]).astype(np.int64)
        valid = g != 255
        bad = valid & (p >= C)
        if bad.any():
            raise ValueError(f"{int(bad.sum())} scored pixels have no predicted class (patches {s}..)")
        k = np.arange(len(p)).reshape(-1, 1, 1) * C * C + g * C + p
        out[s:s + len(p)] = np.bincount(k[valid], minlength=len(p) * C * C).reshape(len(p), C, C)
    return out


def class_scores(cm):
    """Per-class IoU, Dice, precision, recall; NaN where the denominator is 0."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    return {"iou": _div(tp, tp + fp + fn), "dice": _div(2 * tp, 2 * tp + fp + fn),
            "precision": _div(tp, tp + fp), "recall": _div(tp, tp + fn)}


def merge_cm(cm, groups):
    """Confusion matrix of merged classes; groups = list of lists of class ids."""
    cm = np.asarray(cm)
    out = np.zeros((len(groups), len(groups)), dtype=cm.dtype)
    for i, gi in enumerate(groups):
        for j, gj in enumerate(groups):
            out[i, j] = cm[np.ix_(gi, gj)].sum()
    return out


def kappa(cm):
    """Cohen's kappa: agreement corrected for the agreement expected by chance."""
    cm = np.asarray(cm, dtype=np.float64)
    n = cm.sum()
    if n == 0:
        return float("nan")
    po = np.trace(cm) / n
    pe = float((cm.sum(0) * cm.sum(1)).sum()) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def panel_from_cm(cm):
    """Every confusion-matrix metric of the panel, as a flat dict of floats."""
    cm = np.asarray(cm, dtype=np.float64)
    s = class_scores(cm)
    total = cm.sum()
    out = {
        "mIoU": nanmean(s["iou"]),
        "mDice": nanmean(s["dice"]),
        "min_IoU": float(np.nanmin(s["iou"])) if not np.isnan(s["iou"]).all() else float("nan"),
        "pixel_acc": float(np.trace(cm) / total) if total else float("nan"),
        "balanced_acc": nanmean(s["recall"]),
        "kappa": kappa(cm),
    }
    for c in range(C):
        for name, key in (("IoU", "iou"), ("Dice", "dice"), ("precision", "precision"), ("recall", "recall")):
            out[f"{name}_{c}"] = float(s[key][c])
    out["mIoU_3class"] = nanmean(class_scores(merge_cm(cm, VIEW_3CLASS))["iou"])
    out["tumour_Dice"] = float(class_scores(merge_cm(cm, VIEW_TUMOUR))["dice"][1])
    # Of the true In situ pixels, the share labelled Invasive (lower is better).
    out["insitu_as_invasive"] = float(_div(cm[2, 1], cm[2].sum()))
    # Among true tumour pixels predicted as some tumour, how well the subtype is told apart.
    t = cm[np.ix_(TUMOUR, TUMOUR)]
    out["subtype_bacc"] = nanmean(_div(np.diag(t), t.sum(1)))
    return out


# --- unit-level metrics ----------------------------------------------------------------

def unit_scores(cms, units, worst=0.1):
    """Average over units (ROIs or patients) instead of pooling pixels.

    For each unit, a class counts when it appears in the truth or the prediction (its union is
    not empty), in the spirit of the per-image mIoU of Wang et al. (NeurIPS 2023). A unit without
    the class in its truth, but where some is predicted, scores 0 for that class (a false alarm).
        mIoU            mean over units of the unit's mean IoU
        mIoU_worstK     mean over the worst K% of units (at least one)
        IoU_c           mean IoU of class c over the units where c appears; n_c = how many
        mIoU_classwise  mean of IoU_c over classes
    """
    units = np.asarray(units)
    names = sorted(set(units.tolist()))
    per = np.stack([cms[units == u].sum(0) for u in names])
    ious = np.stack([class_scores(m)["iou"] for m in per])
    unit_miou = np.array([nanmean(r) for r in ious])
    keep = ~np.isnan(unit_miou)
    vals = np.sort(unit_miou[keep])
    k = max(1, math.ceil(worst * len(vals))) if len(vals) else 0
    out = {"mIoU": nanmean(vals), f"mIoU_worst{round(worst * 100)}": nanmean(vals[:k]) if k else float("nan"),
           "n": int(keep.sum())}
    for c in range(C):
        out[f"IoU_{c}"] = nanmean(ious[:, c])
        out[f"n_{c}"] = int((~np.isnan(ious[:, c])).sum())
    out["mIoU_classwise"] = nanmean([out[f"IoU_{c}"] for c in range(C)])
    out["per_unit_mIoU"] = {str(n): (None if np.isnan(v) else round(float(v), 4)) for n, v in zip(names, unit_miou)}
    return out


# --- bootstrap -------------------------------------------------------------------------

def _per_patient(cms, patients):
    patients = np.asarray(patients)
    uniq = sorted(set(patients.tolist()))
    return np.stack([cms[patients == p].sum(0) for p in uniq])


def bootstrap_ci(cms, patients, keys, n_boot=1000, seed=0):
    """95% percentile intervals of panel_from_cm keys, resampling patients with replacement."""
    per = _per_patient(cms, patients)
    rng = np.random.default_rng(seed)
    vals = np.empty((n_boot, len(keys)))
    for b in range(n_boot):
        m = panel_from_cm(per[rng.integers(0, len(per), len(per))].sum(0))
        vals[b] = [m[k] for k in keys]
    return {k: [float(np.nanpercentile(vals[:, i], 2.5)), float(np.nanpercentile(vals[:, i], 97.5))]
            for i, k in enumerate(keys)}


def paired_bootstrap(cms_a, cms_b_list, patients, keys, n_boot=2000, seed=0):
    """Difference A - B on the same resampled patients.

    cms_b_list: one or more (N, C, C) arrays (for example a baseline's seeds); B's score is
    their mean, recomputed on every resample. Returns per key:
        delta          A - B on all patients
        ci95           percentile interval of the resampled differences
        frac_not_gain  share of resamples with A - B <= 0 (a rough one-sided p-value; for
                       insitu_as_invasive lower is better, so read it the other way round)
    """
    per_a = _per_patient(cms_a, patients)
    per_b = [_per_patient(c, patients) for c in cms_b_list]

    def diff(idx):
        a = panel_from_cm(per_a[idx].sum(0))
        bs = [panel_from_cm(p[idx].sum(0)) for p in per_b]
        return np.array([a[k] - np.mean([b[k] for b in bs]) for k in keys])

    full = diff(np.arange(len(per_a)))
    rng = np.random.default_rng(seed)
    d = np.stack([diff(rng.integers(0, len(per_a), len(per_a))) for _ in range(n_boot)])
    return {k: {"delta": float(full[i]),
                "ci95": [float(np.nanpercentile(d[:, i], 2.5)), float(np.nanpercentile(d[:, i], 97.5))],
                "frac_not_gain": float(np.mean(d[:, i] <= 0))}
            for i, k in enumerate(keys)}


# --- region metrics on stitched ROIs ---------------------------------------------------

def stitch(patches, rows, height, width, fill=255):
    """Place patches into an ROI canvas. rows: (y, x, crop_height, crop_width) per patch.
    Cells without a patch and the padding past the ROI edge stay `fill`."""
    canvas = np.full((height, width), fill, dtype=np.uint8)
    for arr, (y, x, h, w) in zip(patches, rows):
        h, w = min(h, height - y), min(w, width - x)
        canvas[y:y + h, x:x + w] = np.asarray(arr)[:h, :w]
    return canvas


_K3 = np.ones((3, 3), np.uint8)


def edges(binary, valid):
    """Pixels of `binary` with an 8-neighbour outside it. The edge of the valid area and of the
    canvas is not a boundary, so ROI borders and unlabelled holes do not count."""
    import cv2

    grown = (binary | ~valid).astype(np.uint8)
    eroded = cv2.erode(grown, _K3, borderType=cv2.BORDER_REPLICATE).astype(bool)
    return binary & ~eroded


def _near(a, b, tol):
    """Number of pixels of edge map a within tol pixels of edge map b."""
    import cv2

    if not a.any() or not b.any():
        return 0
    dist = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return int((dist[a] <= tol).sum())


def _components(binary, min_area):
    import cv2

    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= min_area)
    return lab, keep[keep > 0], stats[:, cv2.CC_STAT_AREA]


def _hits(binary, other, min_area, cover):
    """Components of `binary` (area >= min_area) and how many are >= cover covered by `other`."""
    lab, keep, area = _components(binary, min_area)
    if not len(keep):
        return 0, 0
    overlap = np.bincount(lab[other], minlength=len(area))
    return len(keep), int((overlap[keep] >= cover * area[keep]).sum())


def region_counts(pred, gt, tol=16.0, min_area=1000, cover=0.5):
    """Raw counts for one ROI. pred, gt: (H, W) uint8 class maps; gt 255 = not scored.

    Returns (C, 4) boundary counts [pred edge near truth, pred edge, truth edge near pred,
    truth edge] and (C, 4) lesion counts [truth lesions, detected, predicted lesions, correct].
    """
    valid = gt != 255
    bnd = np.zeros((C, 4), dtype=np.int64)
    les = np.zeros((C, 4), dtype=np.int64)
    for c in range(C):
        p = (pred == c) & valid
        g = gt == c
        ep, eg = edges(p, valid), edges(g, valid)
        bnd[c] = [_near(ep, eg, tol), ep.sum(), _near(eg, ep, tol), eg.sum()]
        if c > 0:  # "Other" is background, not a lesion
            les[c, 0], les[c, 1] = _hits(g, p, min_area, cover)
            les[c, 2], les[c, 3] = _hits(p, g, min_area, cover)
    return bnd, les


def summarize_regions(bnd, les):
    """Dataset-level boundary and lesion scores from summed region_counts."""
    out = {}
    for c in range(C):
        out[f"BF_{c}"] = f1(_div(bnd[c, 0], bnd[c, 1]), _div(bnd[c, 2], bnd[c, 3]))
        out[f"NSD_{c}"] = float(_div(bnd[c, 0] + bnd[c, 2], bnd[c, 1] + bnd[c, 3]))
    out["mBF"] = nanmean([out[f"BF_{c}"] for c in range(C)])
    out["mNSD"] = nanmean([out[f"NSD_{c}"] for c in range(C)])
    for c in range(1, C):
        rec, prec = float(_div(les[c, 1], les[c, 0])), float(_div(les[c, 3], les[c, 2]))
        out[f"lesion_recall_{c}"] = rec
        out[f"lesion_precision_{c}"] = prec
        out[f"lesion_F1_{c}"] = f1(prec, rec)
        out[f"lesions_{c}"] = int(les[c, 0])
        out[f"found_{c}"] = int(les[c, 1])
        out[f"pred_lesions_{c}"] = int(les[c, 2])
    return out


def region_counts_by_roi(pred, masks, man, tol=16.0, min_area=1000, cover=0.5):
    """region_counts for every ROI of the split, on predictions stitched back into ROIs.

    pred, masks: (N, H, W) in the split's id order. man: the split's patch manifest rows in the
    same order, with roi_id, y, x, crop_height, crop_width, roi_height, roi_width.
    Returns (roi ids, (R, C, 4) boundary counts, (R, C, 4) lesion counts).
    """
    names, bnds, less = [], [], []
    man = man.reset_index(drop=True)
    for roi, rows in man.groupby("roi_id", sort=False):
        idx = rows.index.to_numpy()
        boxes = rows[["y", "x", "crop_height", "crop_width"]].to_numpy()
        h, w = int(rows["roi_height"].iloc[0]), int(rows["roi_width"].iloc[0])
        g = stitch([masks[i] for i in idx], boxes, h, w)
        p = stitch([pred[i] for i in idx], boxes, h, w)
        b, l_ = region_counts(p, g, tol, min_area, cover)
        names.append(roi)
        bnds.append(b)
        less.append(l_)
    return names, np.stack(bnds), np.stack(less)


def region_metrics(pred, masks, man, tol=16.0, min_area=1000, cover=0.5):
    """Stitch every ROI of the split and score boundaries and lesions (see region_counts_by_roi)."""
    _, bnd, les = region_counts_by_roi(pred, masks, man, tol, min_area, cover)
    out = summarize_regions(bnd.sum(0), les.sum(0))
    out.update({"tol_px": tol, "min_area_px": min_area, "cover": cover})
    return out


# --- the whole panel on resampled patients ------------------------------------------------

UNIT_KEYS = ["roi_mIoU", "roi_mIoU_worst10", "patient_mIoU"]
REGION_KEYS = ["mBF", "lesion_recall_2", "lesion_recall_3", "lesion_precision_2", "lesion_precision_3",
               "lesion_F1_2", "lesion_F1_3", "found_2", "found_3"]


class Resampler:
    """One model's scores on any multiset of patients, for the patient bootstrap.

    Built once from the per-patch confusion matrices and, when the predicted pixels exist, the
    per-ROI boundary and lesion counts (region_counts_by_roi). score(idx) recomputes on the
    patients idx (indices into self.patients, repeats allowed):
        - every pooled key of panel_from_cm;
        - roi_mIoU, roi_mIoU_worst10, patient_mIoU: means over the drawn ROIs and patients, a
          patient drawn twice counting twice (each ROI's own mIoU does not change);
        - with regions, every key of summarize_regions, from the drawn patients' summed counts.
    score(all patients) equals panel_from_cm, unit_scores and region_metrics on the full split.
    """

    def __init__(self, cms, man, regions=None, worst=0.1):
        pats = np.asarray(man["patient_id"])
        rois = np.asarray(man["roi_id"])
        self.patients = sorted(set(pats.tolist()))
        pos = {p: i for i, p in enumerate(self.patients)}
        self.per_patient = np.stack([cms[pats == p].sum(0) for p in self.patients])
        self.patient_miou = np.array([nanmean(class_scores(m)["iou"]) for m in self.per_patient])
        roi_names = sorted(set(rois.tolist()))
        owner = {}
        for r in roi_names:
            ps = set(pats[rois == r].tolist())
            if len(ps) != 1:
                raise ValueError(f"ROI {r} spans patients {sorted(ps)}")
            owner[r] = pos[ps.pop()]
        self.roi_miou = np.array([nanmean(class_scores(cms[rois == r].sum(0))["iou"]) for r in roi_names])
        self.rois_of = [np.array([j for j, r in enumerate(roi_names) if owner[r] == i], dtype=np.int64)
                        for i in range(len(self.patients))]
        self.worst = worst
        self.region = None
        if regions is not None:
            names, bnd, les = regions
            pb = np.zeros((len(self.patients), C, 4), dtype=np.int64)
            pl = np.zeros((len(self.patients), C, 4), dtype=np.int64)
            for r, b, l_ in zip(names, bnd, les):
                pb[owner[r]] += b
                pl[owner[r]] += l_
            self.region = (pb, pl)

    def score(self, idx):
        idx = np.asarray(idx)
        out = panel_from_cm(self.per_patient[idx].sum(0))
        r = self.roi_miou[np.concatenate([self.rois_of[i] for i in idx])]
        r = np.sort(r[~np.isnan(r)])
        k = max(1, math.ceil(self.worst * len(r))) if len(r) else 0
        out["roi_mIoU"] = nanmean(r)
        out[f"roi_mIoU_worst{round(self.worst * 100)}"] = nanmean(r[:k]) if k else float("nan")
        out["patient_mIoU"] = nanmean(self.patient_miou[idx])
        if self.region is not None:
            out.update(summarize_regions(self.region[0][idx].sum(0), self.region[1][idx].sum(0)))
        return out

    def keys(self):
        return list(self.score(np.arange(len(self.patients))))


def _percentile_ci(v):
    v = np.asarray(v, dtype=np.float64)
    v = v[~np.isnan(v)]
    if not v.size:
        return [float("nan"), float("nan")]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def bootstrap_ci_full(res, keys, n_boot=1000, seed=0):
    """95% percentile intervals of any Resampler keys, resampling patients with replacement.
    Same resamples as bootstrap_ci for the same seed, so pooled keys give the same intervals."""
    n = len(res.patients)
    rng = np.random.default_rng(seed)
    vals = np.full((n_boot, len(keys)), np.nan)
    for b in range(n_boot):
        s = res.score(rng.integers(0, n, n))
        vals[b] = [s.get(k, float("nan")) for k in keys]
    return {k: _percentile_ci(vals[:, i]) for i, k in enumerate(keys)}


def paired_bootstrap_full(res_a, res_b_list, keys, n_boot=2000, seed=0):
    """paired_bootstrap for any Resampler keys: A - mean(B) on the same resampled patients.

    All Resamplers must come from the same split (same patients in the same order). Keys that
    one side lacks (no predicted pixels, so no region scores) come out NaN.
    """
    if any(b.patients != res_a.patients for b in res_b_list):
        raise ValueError("paired bootstrap needs the same patients on both sides")

    def diff(idx):
        a = res_a.score(idx)
        bs = [b.score(idx) for b in res_b_list]
        return np.array([a.get(k, float("nan")) - np.mean([b.get(k, float("nan")) for b in bs]) for k in keys])

    n = len(res_a.patients)
    full = diff(np.arange(n))
    rng = np.random.default_rng(seed)
    d = np.stack([diff(rng.integers(0, n, n)) for _ in range(n_boot)])
    out = {}
    for i, k in enumerate(keys):
        col = d[:, i][~np.isnan(d[:, i])]
        out[k] = {"delta": float(full[i]), "ci95": _percentile_ci(d[:, i]),
                  "frac_not_gain": float(np.mean(col <= 0)) if col.size else float("nan")}
    return out


# --- rank agreement --------------------------------------------------------------------

def kendall_tau(a, b):
    """Kendall's tau-a between two score lists (pairs with a NaN or a tie are skipped)."""
    s = n = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            x, y = a[i] - a[j], b[i] - b[j]
            if np.isnan(x) or np.isnan(y) or x == 0 or y == 0:
                continue
            s += 1 if x * y > 0 else -1
            n += 1
    return s / n if n else float("nan")
