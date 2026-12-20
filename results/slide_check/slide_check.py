"""Inference-only check on Validation: sliding windows of the training size for the ens_w4 members.

Writes only to ~/slide_check. Never reads Test; outputs/ and weights/ are read-only.

Modes (all with D4 TTA and Gaussian-weighted overlapping windows over the whole ROI):
  slide512    512 px windows, stride 256, scale 1.0           (exp/segnext-fusion's tta_slide)
  slide512ms  the same, averaged with a pass at scale 0.75     (exp/segnext-fusion's tta_slide_ms)
  slide1024   our current tta_slide: src.infer.predict_slide with 1024 px windows (UNI2-h only, diagnostic)

Usage (from anywhere; HF_HUB_OFFLINE=1 ALLOW_ROI_CONTEXT=1):
  python slide_check.py predict --smoke     # 2 ROIs, checks against the saved tta probs and predict_slide
  python slide_check.py predict             # all of Validation
  python slide_check.py score
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path.home() / "ML2026-Pathology-Segmentation"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.data import NUM_CLASSES, PATCH, crop_with_pad, load_manifest, normalize, read_ids, roi_paths  # noqa: E402
from src.infer import (_gauss_window, autocast_for, forward_probs, load_checkpoint, predict_patches,  # noqa: E402
                       predict_slide, to_uint8)

OUT = Path.home() / "slide_check"
DATA = ROOT / "data" / "TIGER_4class_student"
RUNS = {"U": "w_uni2h_e6_lr5e-05_base_sd43", "H": "w_hopt0_e6_lr5e-05_base_sd43"}
SPLIT = "validation"


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


@torch.no_grad()
def slide_canvas(model, canvas, crop, autocast, device, batch=4):
    """Probabilities (C, h, w) over a uint8 canvas, D4 TTA, Gaussian-weighted windows (as src.infer.predict_slide)."""
    h, w = canvas.shape[:2]
    stride = crop // 2
    win = _gauss_window(crop, device)

    def starts(extent):
        s = [-(stride // 2)]
        while s[-1] + crop < extent + stride // 2:
            s.append(s[-1] + stride)
        return s

    ys, xs = starts(h), starts(w)
    off = stride // 2
    H, W = ys[-1] + crop + off, xs[-1] + crop + off
    acc = torch.zeros((NUM_CLASSES, H, W), device=device)
    wsum = torch.zeros((H, W), device=device)
    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        imgs = torch.stack([normalize(crop_with_pad(canvas, y, x, crop, 255)) for y, x in chunk]).to(device)
        p = forward_probs(model, imgs, autocast, tta=True)
        for (y, x), pk in zip(chunk, p):
            acc[:, y + off:y + off + crop, x + off:x + off + crop] += pk * win
            wsum[y + off:y + off + crop, x + off:x + off + crop] += win
    return (acc / wsum.clamp(min=1e-6))[:, off:off + h, off:off + w]


def predict_member(run, device, smoke):
    model, cfg = load_checkpoint(ROOT / "weights" / run / "final.pt", device)
    autocast = autocast_for(device)
    ids = read_ids(DATA, SPLIT)
    pos = {pid: i for i, pid in enumerate(ids)}
    man = load_manifest(str(DATA)).set_index("patch_id").loc[ids]
    out = {k: np.zeros((len(ids), NUM_CLASSES, PATCH, PATCH), np.uint8) for k in ("slide512", "slide512ms")}
    groups = list(man.groupby("roi_id", sort=False))
    if smoke:
        groups = groups[:2]
    for r_i, (rid, rows) in enumerate(groups):
        img = np.load(roi_paths(DATA, SPLIT, rid)[0])
        eh = max(img.shape[0], int(rows["y"].max()) + PATCH)
        ew = max(img.shape[1], int(rows["x"].max()) + PATCH)
        canvas = np.full((eh, ew, 3), 255, np.uint8)
        canvas[:img.shape[0], :img.shape[1]] = img
        p1 = slide_canvas(model, canvas, 512, autocast, device)
        hs, ws = round(eh * 0.75), round(ew * 0.75)
        small = np.asarray(Image.fromarray(canvas).resize((ws, hs), Image.Resampling.BILINEAR))
        p75 = slide_canvas(model, small, 512, autocast, device)
        p75 = F.interpolate(p75[None], size=(eh, ew), mode="bilinear", align_corners=False)[0]
        pms = (p1 + p75) / 2
        for pid, r in rows.iterrows():
            y, x = int(r["y"]), int(r["x"])
            out["slide512"][pos[pid]] = to_uint8(p1[:, y:y + PATCH, x:x + PATCH]).cpu().numpy()
            out["slide512ms"][pos[pid]] = to_uint8(pms[:, y:y + PATCH, x:x + PATCH]).cpu().numpy()
        if r_i % 5 == 0 or smoke:
            log(f"{run}: ROI {r_i + 1}/{len(groups)} {rid} {eh}x{ew}")
    return model, out, [pos[pid] for _, rows in groups for pid in rows.index]


def cmd_predict(smoke):
    device = torch.device("cuda")
    OUT.mkdir(exist_ok=True)
    checks = {}
    for key, run in RUNS.items():
        model, out, done = predict_member(run, device, smoke)
        if smoke:
            # 1) the model loads as in the saved run: plain patch tta on the first 8 patches
            saved = np.load(ROOT / "outputs" / run / "probs_validation_tta.npy", mmap_mode="r")
            _, p = next(predict_patches(model, DATA, SPLIT, device, tta=True, batch_size=8))
            diff = np.abs(p.numpy().astype(int) - saved[:8].astype(int))
            log(f"{key} tta vs saved probs, first 8 patches: max |diff| {diff.max()}, mean {diff.mean():.4f}")
            # 2) slide_canvas equals src.infer.predict_slide on the same windows (crop 512, first 2 ROIs)
            _, ref = next(predict_slide(model, DATA, SPLIT, device, crop=512, tta=True, max_rois=2))
            d = np.abs(ref.numpy()[done].astype(int) - out["slide512"][done].astype(int))
            log(f"{key} slide512 vs predict_slide(crop=512), {len(done)} patches: max |diff| {d.max()}, mean {d.mean():.4f}")
            checks[key] = {"tta_vs_saved_mean": float(diff.mean()), "tta_vs_saved_max": int(diff.max()),
                           "slide_vs_predict_slide_mean": float(d.mean()), "slide_vs_predict_slide_max": int(d.max()),
                           "ok": bool(diff.mean() <= 1.0 and d.mean() <= 0.5)}
        else:
            for mode, arr in out.items():
                np.save(OUT / f"{run}_{mode}.npy", arr)
                log(f"saved {run}_{mode}.npy")
            if key == "U":
                _, arr = next(predict_slide(model, DATA, SPLIT, device, crop=1024, tta=True))
                np.save(OUT / f"{run}_slide1024.npy", arr.numpy())
                log(f"saved {run}_slide1024.npy")
        del model
        torch.cuda.empty_cache()
    if smoke:
        (OUT / "smoke.json").write_text(json.dumps(checks, indent=1))
        if not all(c["ok"] for c in checks.values()):
            log(f"SMOKE FAILED: {checks}")
            sys.exit(1)
        log("SMOKE OK")
    log("DONE")


def cmd_score():
    from src import evaluation as ev
    from src.infer import load_masks
    import ensemble as E

    masks, ds = load_masks(E.DATA_ROOT, SPLIT)
    patients, sources = np.asarray(ds.patients), np.asarray(ds.sources)
    probs = {}
    for key, run in RUNS.items():
        probs[(key, "tta")] = np.load(ROOT / "outputs" / run / "probs_validation_tta.npy", mmap_mode="r")
        for mode in ("slide512", "slide512ms", "slide1024"):
            f = OUT / f"{run}_{mode}.npy"
            if f.exists():
                probs[(key, mode)] = np.load(f, mmap_mode="r")

    def pred_of(keys):
        out = np.zeros((len(patients), PATCH, PATCH), np.uint8)
        for i in range(0, len(out), 32):
            acc = sum(probs[k][i:i + 32].astype(np.float32) for k in keys) / len(keys)
            out[i:i + 32] = np.round(acc).astype(np.uint8).argmax(1)
        return out

    def row(cms):
        cm = cms.sum(0)
        p = ev.panel_from_cm(cm)
        r = {"mIoU": p["mIoU"], "IoU": [p[f"IoU_{c}"] for c in range(4)],
             "insitu_as_invasive": float(cm[2, 1] / cm[2].sum())}
        for s in sorted(set(sources)):
            ps = ev.panel_from_cm(cms[sources == s].sum(0))
            r[s] = {"mIoU": ps["mIoU"], "insitu": ps["IoU_2"], "normal": ps["IoU_3"]}
        return r

    entries = {f"{k} {m}": [(k, m)] for (k, m) in probs}
    for m in ("tta", "slide512", "slide512ms"):
        entries[f"ens {m}"] = [("U", m), ("H", m)]
    cms = {name: ev.per_patch_cm(pred_of(keys), masks) for name, keys in entries.items()}
    keys = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3"]
    res = {}
    for name, c in cms.items():
        res[name] = row(c)
        ref_name = "ens tta" if name.startswith("ens") else f"{name.split()[0]} tta"
        if name != ref_name:
            d = ev.paired_bootstrap(c, [cms[ref_name]], patients, keys, n_boot=2000, seed=0)
            res[name]["delta_vs"] = ref_name
            res[name]["delta"] = {k: {"delta": d[k]["delta"], "ci95": d[k]["ci95"]} for k in keys}
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    lines = [f"{'entry':16s} {'mIoU':>7s} {'Oth':>6s} {'Inv':>6s} {'IS':>6s} {'Nor':>6s} {'IS->Inv':>8s}  "
             f"{'TCGA IS':>7s} {'RUMC IS':>7s} {'JB IS':>6s}  delta mIoU (95% CI) vs tta"]
    for name, r in res.items():
        d = r.get("delta", {}).get("mIoU")
        dtxt = f"{d['delta']:+.4f} ({d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f})" if d else ""
        dis = r.get("delta", {}).get("IoU_2")
        dtxt += f" | dIS {dis['delta']:+.3f} ({dis['ci95'][0]:+.3f} to {dis['ci95'][1]:+.3f})" if dis else ""
        dno = r.get("delta", {}).get("IoU_3")
        dtxt += f" | dNor {dno['delta']:+.3f} ({dno['ci95'][0]:+.3f} to {dno['ci95'][1]:+.3f})" if dno else ""
        lines.append(f"{name:16s} {r['mIoU']:7.4f} " + " ".join(f"{v:6.3f}" for v in r["IoU"])
                     + f" {r['insitu_as_invasive']:8.3f}  {r['TCGA']['insitu']:7.3f} {r['RUMC']['insitu']:7.3f}"
                     f" {r['JB']['insitu']:6.3f}  {dtxt}")
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["predict", "score"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cmd_predict(a.smoke) if a.cmd == "predict" else cmd_score()
