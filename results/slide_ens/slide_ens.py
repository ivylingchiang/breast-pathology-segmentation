"""Inference-only test on Validation: overlapping 512 px windows (+ a 0.75 scale pass) for the 5 ens_w6 members.

Reuses ~/slide_check/slide_check.py (slide_canvas / predict_member: D4 TTA, Gaussian-weighted 512 px windows,
stride 256; slide512ms = mean of scale 1.0 and 0.75, as exp/segnext-fusion's tta_slide_ms). Writes only to
~/slide_ens; outputs/ and weights/ are read-only; Test is not read.

Run from the live repo root on the 5090 (HF_HUB_OFFLINE=1 ALLOW_ROI_CONTEXT=1):
  .venv/bin/python ~/slide_ens/slide_ens.py predict --smoke  # 2 ROIs per member: tta vs saved probs, slide512 vs
                                                              # src.infer.predict_slide(crop=512)
  .venv/bin/python ~/slide_ens/slide_ens.py predict          # -> ~/slide_ens/<run>_{slide512,slide512ms}.npy
  .venv/bin/python ~/slide_ens/slide_ens.py score            # -> ~/slide_ens/score.{md,json}

score: ens_w6 = mean(U43, H43) for Other / Normal gland / tumour amount, In situ share from mean(C42, C43, C44)
(a = 1), then the A6 In situ filter on that share, exactly as outputs/final, with each member's inference mode
varied: base U/H in {tta/tta, slide512/slide512, slide512ms/slide512ms, slide512ms/tta} x In situ models in
{tta, slide512, slide512ms}. Paired patient bootstrap against ens_w6 (all tta); split-half check of choosing
among the 12 options (14 patients choose, the other 15 score, the same 20 halves as K1-K3). Nothing uses the
source of a patch. The filter thresholds were set on tta shares, so every option is also scored without it.
"""
import json
import sys
from pathlib import Path

import numpy as np

HOME = Path.home()
OUT = HOME / "slide_ens"
RUNS = {"U43": "w_uni2h_e6_lr5e-05_base_sd43", "H43": "w_hopt0_e6_lr5e-05_base_sd43",
        "C42": "w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd42", "C43": "w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd43",
        "C44": "w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd44"}
BASE = {"tta/tta": ("tta", "tta"), "slide512/slide512": ("slide512", "slide512"),
        "slide512ms/slide512ms": ("slide512ms", "slide512ms"), "slide512ms/tta": ("slide512ms", "tta")}
INSITU = ("tta", "slide512", "slide512ms")


def predict(smoke):
    sys.path.insert(0, str(HOME / "slide_check"))
    import slide_check as SC
    SC.RUNS, SC.OUT = RUNS, OUT  # keys are not "U", so no slide1024 pass
    OUT.mkdir(exist_ok=True)
    SC.cmd_predict(smoke)


def score():
    sys.path.insert(0, str(HOME / "k123"))
    import k_combo as KC
    import k_combo2 as KC2
    from k_combo import E, ev, log, mio
    from src.infer import load_masks

    masks, ds = load_masks(E.DATA_ROOT, "validation")
    d = type("D", (), {})()
    d.ids, d.n = list(ds.ids), len(ds.ids)
    d.patients, d.sources = np.asarray(ds.patients), np.asarray(ds.sources)
    d.rois = np.array(["_".join(p.split("_")[:2]) for p in d.ids])
    P = {}
    for k, run in RUNS.items():
        P[(k, "tta")] = np.load(KC.ROOT / "outputs" / run / "probs_validation_tta.npy", mmap_mode="r")
        for m in ("slide512", "slide512ms"):
            P[(k, m)] = np.load(OUT / f"{run}_{m}.npy", mmap_mode="r")
    H, W = masks.shape[1:]

    def run_opt(bu, bh, cm_, filt):
        pred = np.empty((d.n, H, W), np.uint8)
        probs = np.empty((d.n, 4, H, W), np.uint8) if filt else None
        shr = np.empty((d.n, H, W), np.uint8) if filt else None
        for i in range(0, d.n, KC.CHUNK):
            s = slice(i, i + KC.CHUNK)
            B = (P[("U43", bu)][s].astype(np.float32) + P[("H43", bh)][s]) / 2
            Ct = sum(P[(c, cm_)][s, 1:3].astype(np.float32) for c in ("C42", "C43", "C44")) / 3
            p = KC.fuse(B, Ct[:, 0], Ct[:, 1])
            pu = np.round(p).astype(np.uint8)
            pred[s] = pu.argmax(1)
            if filt:
                probs[s] = pu
                shr[s] = np.round(np.clip(Ct[:, 1] / np.maximum(Ct[:, 0] + Ct[:, 1], 1e-6), 0, 1) * 255).astype(np.uint8)
        info = None
        if filt:
            pred, info = E.insitu_filter(pred, probs, shr, KC2.ZERO, d.ids, KC2.FILTER)
        return ev.per_patch_cm(pred, masks), info

    CM, INFO = {}, {}
    for bname, (bu, bh) in BASE.items():
        for cmode in INSITU:
            for filt in (True, False):
                nm = f"base {bname}, In situ {cmode}" + ("" if filt else ", no filter")
                CM[nm], INFO[nm] = run_opt(bu, bh, cmode, filt)
                log(f"{nm}: {mio(CM[nm].sum(0)):.4f} {INFO[nm] or ''}")
    REF = "base tta/tta, In situ tta"
    want = json.loads((KC.ROOT / "outputs" / "final" / "metrics_validation.json").read_text())
    assert abs(mio(CM[REF].sum(0)) - want["mIoU"]) < 1e-6 and INFO[REF]["dropped"] == want["insitu_filter"]["dropped"]
    assert abs(mio(CM[REF + ", no filter"].sum(0)) - 0.6549) < 6e-5
    res = {"notes": [f"Reproduced: ens_w6 filtered {mio(CM[REF].sum(0)):.6f} (= outputs/final), unfiltered "
                     f"{mio(CM[REF + ', no filter'].sum(0)):.6f}."], "rows": {}, "split_half": {}}
    for nm, cm in CM.items():
        row = KC.summary(d, cm)
        row["filter"] = INFO[nm]
        if nm != REF:
            row["vs_ens_w6"] = KC.paired(d, cm, CM[REF])
        res["rows"][nm] = row
    log("bootstrap done")
    fam = [n for n in CM if not n.endswith("no filter")]
    gains, picks = [], []
    for a, b in KC.halves(d):
        pk = max(fam, key=lambda n: mio(CM[n][a].sum(0)))
        picks.append(pk)
        gains.append(mio(CM[pk][b].sum(0)) - mio(CM[REF][b].sum(0)))
    res["split_half"] = {"mean": float(np.mean(gains)), "sd": float(np.std(gains, ddof=1)),
                         "ahead": int(np.sum(np.array(gains) > 0)), "n": len(gains), "picks": picks}
    (OUT / "score.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez_compressed(OUT / "score_cms.npz", **{n.replace(" ", "_").replace("/", "-").replace(",", ""): c
                                                   for n, c in CM.items()})
    L = ["# ens_w6 with overlapping 512 px windows (+ 0.75 scale): Validation only", ""] + [f"- {n}" for n in res["notes"]]
    L += ["", "| Option | mIoU | Other | Invasive | In situ | Normal | IS→Inv | per-ROI mIoU | TCGA mIoU (IS / N) | "
          "RUMC mIoU (IS / N) | JB mIoU (IS / N) | Δ mIoU vs ens_w6 (95% CI) | Δ In situ | Δ Normal | filter dropped |",
          "|" + "---|" * 15]
    for nm, r in res["rows"].items():
        v = r.get("vs_ens_w6")
        L.append(f"| {nm} | {r['mIoU']:.4f} | " + " | ".join(f"{x:.3f}" for x in r["IoU"])
                 + f" | {r['insitu_as_invasive']:.3f} | {r['roi_mIoU']:.3f} | "
                 + " | ".join(f"{r[f'{s}_mIoU']:.3f} ({r[f'{s}_insitu']:.3f} / {r[f'{s}_normal']:.3f})"
                              for s in ("TCGA", "RUMC", "JB"))
                 + (f" | {KC.fmt_d(v['mIoU'])} | {v['IoU_2']['delta']:+.3f} | {v['IoU_3']['delta']:+.3f}" if v else " | – | – | –")
                 + f" | {r['filter']['dropped'] if r['filter'] else '–'} |")
    s = res["split_half"]
    L += ["", f"Split-half (choose among the {len(fam)} filtered options on 14 patients, score on the other 15, "
          f"20 halves): gain over ens_w6 {s['mean']:+.4f} ± {s['sd']:.4f}, ahead {s['ahead']}/{s['n']}.", "",
          f"Picks: {s['picks']}", ""]
    (OUT / "score.md").write_text("\n".join(L) + "\n")
    log("done")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "predict":
        predict("--smoke" in sys.argv)
    elif cmd == "score":
        score()
    else:
        sys.exit(f"unknown command {cmd}")
