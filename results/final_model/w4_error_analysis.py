"""Build ens_w4 qualitative panels + confusion matrix from saved Validation predictions.

Read-only on the repo: reads data/ and outputs/final/pred_validation, writes to ~/deck_fig.
CPU only.
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path.home() / "ML2026-Pathology-Segmentation"
DATA = REPO / "data" / "TIGER_4class_student"
PRED = REPO / "outputs" / "final" / "pred_validation"
OUT = Path.home() / "deck_fig"
OUT.mkdir(exist_ok=True)

COLORS = {
    0: (166, 166, 160),
    1: (224, 72, 72),
    2: (42, 122, 216),
    3: (0, 128, 0),
    255: (38, 38, 38),
}


def read_csv(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


rois = [r for r in read_csv(DATA / "roi_manifest.csv") if r["split"] == "validation"]
patches = [p for p in read_csv(DATA / "patch_manifest.csv") if p["split"] == "validation"]
by_roi = {}
for p in patches:
    by_roi.setdefault(p["roi_id"], []).append(p)

cm = np.zeros((4, 4), np.int64)
cm_src = {}
stats = []
cache = {}
for r in rois:
    rid = r["roi_id"]
    w, h = int(r["width"]), int(r["height"])
    gt = np.array(Image.open(DATA / r["mask_path"]))
    assert gt.shape == (h, w), (rid, gt.shape)
    pred = np.full((h, w), 255, np.uint8)
    for p in by_roi[rid]:
        x, y = int(p["x"]), int(p["y"])
        cw, ch = int(p["crop_width"]), int(p["crop_height"])
        a = np.array(Image.open(PRED / f"{p['patch_id']}.png"))
        pred[y:y + ch, x:x + cw] = a[:ch, :cw]
    valid = gt != 255
    g = gt[valid].astype(np.int64)
    q = pred[valid].astype(np.int64)
    ok = q < 4
    m = np.bincount(g[ok] * 4 + q[ok], minlength=16).reshape(4, 4)
    cm += m
    cm_src.setdefault(r["source"], np.zeros((4, 4), np.int64))
    cm_src[r["source"]] += m
    iou = {}
    for c in range(4):
        inter = m[c, c]
        union = m[c, :].sum() + m[:, c].sum() - inter
        iou[c] = float(inter / union) if union else None
    stats.append({
        "roi": rid, "source": r["source"], "patient": r["patient_id"], "w": w, "h": h,
        "px": [int(m[c, :].sum()) for c in range(4)],
        "iou": iou,
        "insitu_as_invasive": float(m[2, 1] / m[2, :].sum()) if m[2, :].sum() else None,
    })
    cache[rid] = (r, gt, pred)


def iou_from(m, c):
    inter = m[c, c]
    union = m[c, :].sum() + m[:, c].sum() - inter
    return float(inter / union) if union else None


def colorize(lab):
    out = np.zeros(lab.shape + (3,), np.uint8)
    for k, col in COLORS.items():
        out[lab == k] = col
    return out


def crop_box(lab, cls, h, w, side):
    side = min(side, h, w)
    ys, xs = np.nonzero(lab == cls)
    cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (h // 2, w // 2)
    y0 = int(np.clip(cy - side // 2, 0, h - side))
    x0 = int(np.clip(cx - side // 2, 0, w - side))
    return y0, x0, side


def panel_row(rid, cls, side=1200, size=640, gap=16):
    r, gt, pred = cache[rid]
    h, w = gt.shape
    img = np.array(Image.open(DATA / r["image_path"]).convert("RGB"))
    y0, x0, s = crop_box(gt, cls, h, w, side)
    sl = (slice(y0, y0 + s), slice(x0, x0 + s))
    tiles = [img[sl], colorize(gt[sl]), colorize(pred[sl])]
    tiles = [Image.fromarray(t).resize((size, size), Image.NEAREST if i else Image.LANCZOS)
             for i, t in enumerate(tiles)]
    row = Image.new("RGB", (3 * size + 2 * gap, size), (251, 250, 247))
    for i, t in enumerate(tiles):
        row.paste(t, (i * (size + gap), 0))
    return row, {"roi": rid, "crop": [int(x0), int(y0), int(s)], "roi_size": [w, h]}


def stack(rows, gap=16):
    W = rows[0].width
    H = sum(r.height for r in rows) + gap * (len(rows) - 1)
    out = Image.new("RGB", (W, H), (251, 250, 247))
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height + gap
    return out


def pick(cands, key):
    cands = [s for s in cands if key(s) is not None]
    return max(cands, key=key) if cands else None


ins = [s for s in stats if s["px"][2] > 40000]
good_ins = pick([s for s in ins if s["source"] != "TCGA"], lambda s: s["iou"][2])
bad_tcga = sorted([s for s in ins if s["source"] == "TCGA"], key=lambda s: -s["px"][2])
normal = pick([s for s in stats if s["px"][3] > 30000], lambda s: s["iou"][3])

chosen = {}
rows = []
for name, s, cls in [("good_insitu", good_ins, 2), ("good_normal", normal, 3)]:
    row, info = panel_row(s["roi"], cls)
    rows.append(row)
    chosen[name] = {**s, **info}
stack(rows).save(OUT / "ex_good.jpg", quality=88)

rows = []
for i, s in enumerate(bad_tcga[:2]):
    row, info = panel_row(s["roi"], 2)
    rows.append(row)
    chosen[f"bad_tcga_{i}"] = {**s, **info}
stack(rows).save(OUT / "ex_bad.jpg", quality=88)

res = {
    "cm": cm.tolist(),
    "iou_global": [iou_from(cm, c) for c in range(4)],
    "miou_global": float(np.mean([iou_from(cm, c) for c in range(4)])),
    "by_source": {k: {"cm": v.tolist(), "iou": [iou_from(v, c) for c in range(4)]} for k, v in cm_src.items()},
    "chosen": chosen,
    "insitu_rois": sorted(ins, key=lambda s: (s["source"], -s["px"][2])),
}
(OUT / "stats.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("iou_global", "miou_global")}, indent=1))
for k, v in res["by_source"].items():
    print(k, [None if x is None else round(x, 3) for x in v["iou"]])
for k, v in chosen.items():
    print(k, v["roi"], v["source"], v["patient"], v["roi_size"], v["crop"], {c: (None if x is None else round(x, 3)) for c, x in v["iou"].items()}, v["px"], v["insitu_as_invasive"])
