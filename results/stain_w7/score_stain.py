"""Score the wide stain augmentation runs on Validation (CPU; Test is not read).

Run from the live repo root on the 5090:  .venv/bin/python ~/stain_w7/score_stain.py -> ~/stain_w7/score.{md,json}

Single models (tta, final.pt), 3-seed means with a patient bootstrap of the seed-mean difference:
  UNI2-h wide (w7_..._stainw_sd42-44) vs base (w_uni2h_..._base_sd42-44) and vs b1's hed (b1d_..._hed_sd42-44,
  hed_sigma 0.05; per-patch confusion matrices from ~/b1_check/cms); H-optimus-0 wide sd43 vs base sd43.
Inside ens_w6 (U/H average for Other / Normal / tumour amount, In situ share from the 3 In situ models, a = 1,
A6 filter, as outputs/final), base members swapped:
  ens_w6 | U43 -> wide U43 | H43 -> wide H43 | both | U43 -> mean(wide U42-44) | mean(wide U42-44) + wide H43
  and the matched control for the 3-seed rows: mean(base U42-44) (+ H43 / wide H43).
Paired patient bootstrap against ens_w6; split-half check of choosing among the options (the same 20 halves).
Nothing uses the source of a patch.
"""
import json
import sys
from pathlib import Path

import numpy as np

HOME = Path.home()
sys.path.insert(0, str(HOME / "k123"))
import k_combo as KC  # noqa: E402
import k_combo2 as KC2  # noqa: E402
from k_combo import E, ev, log, mio  # noqa: E402
from src.infer import load_masks  # noqa: E402

W = HOME / "stain_w7"
OUT = KC.ROOT / "outputs"
U = {s: f"w_uni2h_e6_lr5e-05_base_sd{s}" for s in (42, 43, 44)}
UW = {s: f"w7_uni2h_e6_lr5e-05_stainw_sd{s}" for s in (42, 43, 44)}
UH = {s: f"b1d_uni2h_e6_lr5e-05_hed_sd{s}" for s in (42, 43, 44)}
H, HW = "w_hopt0_e6_lr5e-05_base_sd43", "w7_hopt0_e6_lr5e-05_stainw_sd43"
N_BOOT = 2000

masks, ds = load_masks(E.DATA_ROOT, "validation")
d = type("D", (), {})()
d.ids, d.n = list(ds.ids), len(ds.ids)
d.patients, d.sources = np.asarray(ds.patients), np.asarray(ds.sources)
d.rois = np.array(["_".join(p.split("_")[:2]) for p in d.ids])
PRB = {}


def probs(run):
    if run not in PRB:
        PRB[run] = np.load(OUT / run / "probs_validation_tta.npy", mmap_mode="r")
    return PRB[run]


def single_cms(run):
    f = HOME / "b1_check" / "cms" / f"{run}.npz"
    if f.exists():  # b1's hed runs and the base UNI2-h seeds, extracted from their tta probs on 12/18
        z = np.load(f)
        assert list(z["ids"]) == d.ids
        return z["cm"]
    p = probs(run)
    pred = np.empty(masks.shape, np.uint8)
    for i in range(0, d.n, KC.CHUNK):
        pred[i:i + KC.CHUNK] = np.asarray(p[i:i + KC.CHUNK]).argmax(1)
    return ev.per_patch_cm(pred, masks)


def per_patient(cms):
    pts = sorted(set(d.patients.tolist()))
    return np.stack([cms[d.patients == p].sum(0) for p in pts])


def seed_mean_delta(A, B):
    """Mean over seeds of A minus mean over seeds of B, patients resampled together (A, B: lists of cms)."""
    pa, pb = [per_patient(c) for c in A], [per_patient(c) for c in B]

    def stat(idx):
        f = lambda pp: np.mean([[ev.panel_from_cm(x[idx].sum(0))[k] for k in ("mIoU", "IoU_2", "IoU_3")] for x in pp], 0)
        return f(pa) - f(pb)

    full = stat(np.arange(len(pa[0])))
    rng = np.random.default_rng(0)
    bs = np.stack([stat(rng.integers(0, len(pa[0]), len(pa[0]))) for _ in range(N_BOOT)])
    return {"delta_mIoU": float(full[0]), "ci95": [float(np.percentile(bs[:, 0], 2.5)), float(np.percentile(bs[:, 0], 97.5))],
            "delta_insitu": float(full[1]), "delta_normal": float(full[2]), "frac_not_gain": float(np.mean(bs[:, 0] <= 0))}


def ens(u_runs, h_runs):
    """ens_w6 with the base U part = mean of u_runs, H part = mean of h_runs (each half), filtered."""
    Hh, Ww = masks.shape[1:]
    pred = np.empty((d.n, Hh, Ww), np.uint8)
    pr = np.empty((d.n, 4, Hh, Ww), np.uint8)
    shr = np.empty((d.n, Hh, Ww), np.uint8)
    for i in range(0, d.n, KC.CHUNK):
        s = slice(i, i + KC.CHUNK)
        Up = sum(probs(r)[s].astype(np.float32) for r in u_runs) / len(u_runs)
        Hp = sum(probs(r)[s].astype(np.float32) for r in h_runs) / len(h_runs)
        B = (Up + Hp) / 2
        Ct = sum(probs(c)[s, 1:3].astype(np.float32) for c in KC.C) / 3
        p = KC.fuse(B, Ct[:, 0], Ct[:, 1])
        pu = np.round(p).astype(np.uint8)
        pred[s], pr[s] = pu.argmax(1), pu
        shr[s] = np.round(np.clip(Ct[:, 1] / np.maximum(Ct[:, 0] + Ct[:, 1], 1e-6), 0, 1) * 255).astype(np.uint8)
    pred, info = E.insitu_filter(pred, pr, shr, KC2.ZERO, d.ids, KC2.FILTER)
    return ev.per_patch_cm(pred, masks), info


def main():
    res = {"single": {}, "single_delta": {}, "ensemble": {}, "split_half": {}, "notes": []}
    S = {}
    for grp in (U, UW, UH):
        for s, r in grp.items():
            S[r] = single_cms(r)
            log(f"{r}: {mio(S[r].sum(0)):.4f}")
    for r in (H, HW):
        S[r] = single_cms(r)
        log(f"{r}: {mio(S[r].sum(0)):.4f}")
    for r, cm in S.items():
        res["single"][r] = KC.summary(d, cm)
    seeds = (42, 43, 44)
    res["single_delta"]["UNI2-h wide - base (3 seeds)"] = seed_mean_delta([S[UW[s]] for s in seeds], [S[U[s]] for s in seeds])
    res["single_delta"]["UNI2-h wide - hed (3 seeds)"] = seed_mean_delta([S[UW[s]] for s in seeds], [S[UH[s]] for s in seeds])
    res["single_delta"]["UNI2-h hed - base (3 seeds)"] = seed_mean_delta([S[UH[s]] for s in seeds], [S[U[s]] for s in seeds])
    for s in seeds:
        res["single_delta"][f"UNI2-h wide - base sd{s}"] = seed_mean_delta([S[UW[s]]], [S[U[s]]])
    res["single_delta"]["H-optimus-0 wide - base sd43"] = seed_mean_delta([S[HW]], [S[H]])
    log("single models done")

    opts = {"ens_w6": ([U[43]], [H]),
            "U43 -> wide U43": ([UW[43]], [H]),
            "H43 -> wide H43": ([U[43]], [HW]),
            "both wide (sd43)": ([UW[43]], [HW]),
            "U -> mean(wide U42-44)": ([UW[s] for s in seeds], [H]),
            "U -> mean(base U42-44) [control]": ([U[s] for s in seeds], [H]),
            "mean(wide U42-44) + wide H43": ([UW[s] for s in seeds], [HW]),
            "mean(base U42-44) + H43 -> wide H43 [control]": ([U[s] for s in seeds], [HW])}
    CM, INFO = {}, {}
    for k, (ur, hr) in opts.items():
        CM[k], INFO[k] = ens(ur, hr)
        log(f"{k}: {mio(CM[k].sum(0)):.4f} {INFO[k]}")
    want = json.loads((OUT / "final" / "metrics_validation.json").read_text())
    assert abs(mio(CM["ens_w6"].sum(0)) - want["mIoU"]) < 1e-6, "ens_w6 not reproduced"
    res["notes"].append(f"Reproduced: ens_w6 {mio(CM['ens_w6'].sum(0)):.6f} (= outputs/final).")
    for k, cm in CM.items():
        row = KC.summary(d, cm)
        row["filter"] = INFO[k]
        if k != "ens_w6":
            row["vs_ens_w6"] = KC.paired(d, cm, CM["ens_w6"])
        res["ensemble"][k] = row
    res["ensemble"]["U -> mean(wide U42-44)"]["vs_control"] = KC.paired(
        d, CM["U -> mean(wide U42-44)"], CM["U -> mean(base U42-44) [control]"])
    res["ensemble"]["mean(wide U42-44) + wide H43"]["vs_control"] = KC.paired(
        d, CM["mean(wide U42-44) + wide H43"], CM["mean(base U42-44) + H43 -> wide H43 [control]"])
    fam = [k for k in opts if "[control]" not in k]
    gains, picks = [], []
    for a, b in KC.halves(d):
        pk = max(fam, key=lambda k: mio(CM[k][a].sum(0)))
        picks.append(pk)
        gains.append(mio(CM[pk][b].sum(0)) - mio(CM["ens_w6"][b].sum(0)))
    res["split_half"] = {"mean": float(np.mean(gains)), "sd": float(np.std(gains, ddof=1)),
                         "ahead": int(np.sum(np.array(gains) > 0)), "n": len(gains), "picks": picks}
    (W / "score.json").write_text(json.dumps(res, indent=1, default=float))
    write_md(res)
    log("done")


def write_md(res):
    L = ["# Wide stain augmentation (v3 width) on the ens_w6 base members: Validation only", ""]
    L += [f"- {n}" for n in res["notes"]] + ["", "## Single models (tta, final.pt)", "",
          "| Run | mIoU | Other | Invasive | In situ | Normal | IS→Inv | TCGA mIoU (IS / N) | RUMC mIoU (IS / N) | JB mIoU (IS / N) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r, x in res["single"].items():
        L.append(f"| {r} | {x['mIoU']:.4f} | " + " | ".join(f"{v:.3f}" for v in x["IoU"]) + f" | {x['insitu_as_invasive']:.3f} | "
                 + " | ".join(f"{x[f'{s}_mIoU']:.3f} ({x[f'{s}_insitu']:.3f} / {x[f'{s}_normal']:.3f})" for s in ("TCGA", "RUMC", "JB")) + " |")
    L += ["", "| Comparison | Δ mIoU (95% CI) | Δ In situ | Δ Normal |", "|---|---|---|---|"]
    for k, v in res["single_delta"].items():
        L.append(f"| {k} | {v['delta_mIoU']:+.4f} ({v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f}) | {v['delta_insitu']:+.3f} | "
                 f"{v['delta_normal']:+.3f} |")
    L += ["", "## Inside ens_w6 (filtered)", "",
          "| Option | mIoU | Other | Invasive | In situ | Normal | IS→Inv | per-ROI mIoU | TCGA mIoU (IS / N) | RUMC mIoU (IS / N) | "
          "JB mIoU (IS / N) | Δ mIoU vs ens_w6 (95% CI) | Δ vs matched control (95% CI) |", "|" + "---|" * 13]
    for k, x in res["ensemble"].items():
        v, c = x.get("vs_ens_w6"), x.get("vs_control")
        L.append(f"| {k} | {x['mIoU']:.4f} | " + " | ".join(f"{t:.3f}" for t in x["IoU"]) + f" | {x['insitu_as_invasive']:.3f} | "
                 f"{x['roi_mIoU']:.3f} | " + " | ".join(f"{x[f'{s}_mIoU']:.3f} ({x[f'{s}_insitu']:.3f} / {x[f'{s}_normal']:.3f})"
                                                     for s in ("TCGA", "RUMC", "JB"))
                 + f" | {KC.fmt_d(v['mIoU']) if v else '–'} | {KC.fmt_d(c['mIoU']) if c else '–'} |")
    s = res["split_half"]
    L += ["", f"Split-half (choose among ens_w6 and the 5 swaps on 14 patients, score on the other 15, 20 halves): "
          f"gain over ens_w6 {s['mean']:+.4f} ± {s['sd']:.4f}, ahead {s['ahead']}/{s['n']}.", "", f"Picks: {s['picks']}", ""]
    (W / "score.md").write_text("\n".join(L) + "\n")


def check():
    """Before the runs exist: ens_w6 reproduced, and b1's hed - base (3 seeds) as reported on 12/18 (+0.0170)."""
    cm, info = ens([U[43]], [H])
    want = json.loads((OUT / "final" / "metrics_validation.json").read_text())
    log(f"ens_w6 {mio(cm.sum(0)):.6f} vs outputs/final {want['mIoU']:.6f} {info}")
    assert abs(mio(cm.sum(0)) - want["mIoU"]) < 1e-6
    S = {r: single_cms(r) for g in (U, UH) for r in g.values()}
    x = seed_mean_delta([S[UH[s]] for s in (42, 43, 44)], [S[U[s]] for s in (42, 43, 44)])
    log(f"hed - base, 3 seeds: {x}")
    log("CHECK OK")


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main()
