"""Follow-up H (issue #3; docs/results.md Section 14.8): v3's hierarchical loss on our In situ models.
Validation only (Test is not read).

Run from the live repo root on the 5090:
    .venv/bin/python ~/hier/score_hier.py check   # before the runs exist: ens_w7 reproduced, plain-member rule
    .venv/bin/python ~/hier/score_hier.py         # -> ~/hier/score.{md,json}, score_cms.npz

In situ model groups (UNI2-h, 1024 px ROI crops, week-6 recipe, 3 seeds, final.pt, tta probabilities):
  C   loss.subtype 0.5, In situ x2 (the In situ models of ens_w6 / ens_w7)
  H1  loss.hier 0.25, all three terms of v3's hierarchical loss (exp/segnext-fusion N10 setting), no subtype loss
  H2  loss.hier 0.25, the In situ vs Invasive term only (as K4's DCIS-only control), no subtype loss
1. Single models: 4-class scores of each run, and 3-seed mean differences with a patient bootstrap
   (H1 - C, H2 - C, H1 - H2). Question: does H1 keep the In situ gain of C without its Normal gland loss?
2. Inside ens_w7: base = mean(U43, H43) with slide512ms (as ens_w7), In situ share inside the tumour from the
   mean of the chosen group(s) (a = 1), then the A6 In situ filter (2000 px, 0.8). Options: C (= ens_w7), H1,
   H2, C + H1, C + H2 (6 runs averaged). Paired patient bootstrap against ens_w7; split-half check of choosing
   among the 5 filtered options (the same 20 halves as K1-K3, S1, S2). The filter thresholds were set on C's
   share, so every option is also scored without it.
3. As plain members (no In situ fusion, no filter): mean(U43, H43, mean(group)), as A1's "In situ models as
   plain members" (0.6163 with the tta base and C, checked by `check`). Reported, not part of the choice.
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

W = HOME / "hier"
OUT = KC.ROOT / "outputs"
SL = HOME / "slide_ens"  # slide512ms probabilities of the ens_w7 base members (results/slide_ens/slide_ens.py)
SEEDS = (42, 43, 44)
G = {"C": [f"w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd{s}" for s in SEEDS],
     "H1": [f"h1_uni2h_e6_lr5e-05_c1024_hier0.25_sd{s}" for s in SEEDS],
     "H2": [f"h2_uni2h_e6_lr5e-05_c1024_hierdcis0.25_sd{s}" for s in SEEDS]}
U43, H43 = KC.U43, KC.H43
REF_W7, REF_W7_NOF = 0.6722281649895201, 0.6619133490501032  # ~/slide_ens/score.json (ens_w7, with / without filter)
REF_PLAIN = 0.6163  # results/abl2/prior/abl_1219: U43 + H43 + C mean3, no fusion (tta base)
N_BOOT = 2000
OPTS = {"C (= ens_w7)": ["C"], "H1": ["H1"], "H2": ["H2"], "C + H1": ["C", "H1"], "C + H2": ["C", "H2"]}
REF = "C (= ens_w7)"

masks, ds = load_masks(E.DATA_ROOT, "validation")
d = type("D", (), {})()
d.ids, d.n = list(ds.ids), len(ds.ids)
d.patients, d.sources = np.asarray(ds.patients), np.asarray(ds.sources)
d.rois = np.array(["_".join(p.split("_")[:2]) for p in d.ids])
PRB = {}


def probs(run, mode="tta"):
    if (run, mode) not in PRB:
        f = OUT / run / "probs_validation_tta.npy" if mode == "tta" else SL / f"{run}_{mode}.npy"
        PRB[(run, mode)] = np.load(f, mmap_mode="r")
        assert PRB[(run, mode)].shape[0] == d.n, f
    return PRB[(run, mode)]


def single_cms(run):
    f = W / "cms" / f"{run}.npz"
    if f.exists():
        z = np.load(f)
        assert list(z["ids"]) == d.ids
        return z["cm"]
    p = probs(run)
    pred = np.empty(masks.shape, np.uint8)
    for i in range(0, d.n, KC.CHUNK):
        pred[i:i + KC.CHUNK] = np.asarray(p[i:i + KC.CHUNK]).argmax(1)
    cm = ev.per_patch_cm(pred, masks)
    f.parent.mkdir(exist_ok=True)
    np.savez_compressed(f, cm=cm, ids=np.array(d.ids))
    return cm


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


def ens(groups, filt=True, base="slide512ms"):
    """ens_w7 base (U43 + H43, `base` mode) with the In situ share from the mean of the runs of `groups`."""
    runs = [r for g in groups for r in G[g]]
    Hh, Ww = masks.shape[1:]
    pred = np.empty((d.n, Hh, Ww), np.uint8)
    pr = np.empty((d.n, 4, Hh, Ww), np.uint8) if filt else None
    shr = np.empty((d.n, Hh, Ww), np.uint8) if filt else None
    for i in range(0, d.n, KC.CHUNK):
        s = slice(i, i + KC.CHUNK)
        B = (probs(U43, base)[s].astype(np.float32) + probs(H43, base)[s]) / 2
        Ct = sum(probs(r)[s, 1:3].astype(np.float32) for r in runs) / len(runs)
        pu = np.round(KC.fuse(B, Ct[:, 0], Ct[:, 1])).astype(np.uint8)
        pred[s] = pu.argmax(1)
        if filt:
            pr[s] = pu
            shr[s] = np.round(np.clip(Ct[:, 1] / np.maximum(Ct[:, 0] + Ct[:, 1], 1e-6), 0, 1) * 255).astype(np.uint8)
    info = None
    if filt:
        pred, info = E.insitu_filter(pred, pr, shr, KC2.ZERO, d.ids, KC2.FILTER)
    return ev.per_patch_cm(pred, masks), info


def plain(group, base="slide512ms"):
    """mean(U43, H43, mean(group)): the In situ models as a third plain member, no fusion, no filter."""
    Hh, Ww = masks.shape[1:]
    pred = np.empty((d.n, Hh, Ww), np.uint8)
    for i in range(0, d.n, KC.CHUNK):
        s = slice(i, i + KC.CHUNK)
        Cm = sum(probs(r)[s].astype(np.float32) for r in G[group]) / 3
        p = (probs(U43, base)[s].astype(np.float32) + probs(H43, base)[s] + Cm) / 3
        pred[s] = np.round(p).astype(np.uint8).argmax(1)
    return ev.per_patch_cm(pred, masks)


def check():
    cm, info = ens(["C"])
    log(f"ens_w7 {mio(cm.sum(0)):.6f} (want {REF_W7:.6f}) {info}")
    assert abs(mio(cm.sum(0)) - REF_W7) < 1e-9
    cm, _ = ens(["C"], filt=False)
    log(f"ens_w7 no filter {mio(cm.sum(0)):.6f} (want {REF_W7_NOF:.6f})")
    assert abs(mio(cm.sum(0)) - REF_W7_NOF) < 1e-9
    x = mio(plain("C", base="tta").sum(0))
    log(f"plain members, tta base: {x:.4f} (want {REF_PLAIN})")
    assert abs(x - REF_PLAIN) < 6e-5
    for r in G["C"]:
        log(f"{r}: {mio(single_cms(r).sum(0)):.4f}")
    log("CHECK OK")


def main():
    missing = [r for g in G.values() for r in g if not (OUT / r / "probs_validation_tta.npy").exists()]
    if missing:
        sys.exit(f"missing probabilities: {missing}")
    res = {"notes": [], "single": {}, "single_delta": {}, "ensemble": {}, "plain": {}, "split_half": {}}
    S = {r: single_cms(r) for g in G.values() for r in g}
    for r, cm in S.items():
        res["single"][r] = KC.summary(d, cm)
        log(f"{r}: {mio(cm.sum(0)):.4f}")
    for a, b in (("H1", "C"), ("H2", "C"), ("H1", "H2")):
        res["single_delta"][f"{a} - {b} (3 seeds)"] = seed_mean_delta([S[r] for r in G[a]], [S[r] for r in G[b]])
    log("single models done")

    CM, INFO = {}, {}
    for k, groups in OPTS.items():
        for filt in (True, False):
            nm = k + ("" if filt else ", no filter")
            CM[nm], INFO[nm] = ens(groups, filt)
            log(f"{nm}: {mio(CM[nm].sum(0)):.4f} {INFO[nm] or ''}")
    assert abs(mio(CM[REF].sum(0)) - REF_W7) < 1e-9 and abs(mio(CM[REF + ", no filter"].sum(0)) - REF_W7_NOF) < 1e-9
    res["notes"].append(f"Reproduced: ens_w7 {mio(CM[REF].sum(0)):.6f} with the filter, "
                        f"{mio(CM[REF + ', no filter'].sum(0)):.6f} without (= ~/slide_ens/score.json).")
    for nm, cm in CM.items():
        row = KC.summary(d, cm)
        row["filter"] = INFO[nm]
        ref = REF if INFO[nm] else REF + ", no filter"
        if nm != ref:
            row["vs_ens_w7"] = KC.paired(d, cm, CM[ref])
        res["ensemble"][nm] = row
    for g in G:
        cm = plain(g)
        row = KC.summary(d, cm)
        row["vs_ens_w7"] = KC.paired(d, cm, CM[REF])
        res["plain"][g] = row
        CM[f"plain {g}"] = cm
        log(f"plain {g}: {mio(cm.sum(0)):.4f}")
    log("bootstrap done")

    fam = list(OPTS)
    gains, picks = [], []
    for a, b in KC.halves(d):
        pk = max(fam, key=lambda n: mio(CM[n][a].sum(0)))
        picks.append(pk)
        gains.append(mio(CM[pk][b].sum(0)) - mio(CM[REF][b].sum(0)))
    res["split_half"] = {"mean": float(np.mean(gains)), "sd": float(np.std(gains, ddof=1)),
                         "ahead": int(np.sum(np.array(gains) > 0)), "n": len(gains), "picks": picks}
    (W / "score.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez_compressed(W / "score_cms.npz", **{n.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
                                                .replace(",", "").replace("+", "and"): c for n, c in CM.items()})
    write_md(res)
    log("done")


def row_md(nm, x, v):
    return (f"| {nm} | {x['mIoU']:.4f} | " + " | ".join(f"{t:.3f}" for t in x["IoU"]) + f" | {x['insitu_as_invasive']:.3f} | "
            f"{x['roi_mIoU']:.3f} | " + " | ".join(f"{x[f'{s}_mIoU']:.3f} ({x[f'{s}_insitu']:.3f} / {x[f'{s}_normal']:.3f})"
                                                 for s in ("TCGA", "RUMC", "JB"))
            + (f" | {KC.fmt_d(v['mIoU'])} | {v['IoU_2']['delta']:+.3f} | {v['IoU_3']['delta']:+.3f}" if v else " | – | – | –"))


def write_md(res):
    hdr = ("| {} | mIoU | Other | Invasive | In situ | Normal | IS→Inv | per-ROI mIoU | TCGA mIoU (IS / N) | RUMC mIoU (IS / N) | "
           "JB mIoU (IS / N) | Δ mIoU vs ens_w7 (95% CI) | Δ In situ | Δ Normal |")
    L = ["# Follow-up H: v3's hierarchical loss on our In situ models (Validation only)", ""]
    L += [f"- {n}" for n in res["notes"]]
    L += ["", "C = subtype loss 0.5, In situ x2 (ens_w7's In situ models); H1 = hierarchical loss 0.25, all three terms; "
          "H2 = hierarchical loss 0.25, In situ vs Invasive term only. UNI2-h, 1024 px ROI crops, 3 seeds, final.pt, tta.",
          "", "## 1. Single models", "", hdr.format("Run").replace(" Δ mIoU vs ens_w7 (95% CI) | Δ In situ | Δ Normal |", ""),
          "|" + "---|" * 11]
    for r, x in res["single"].items():
        L.append(row_md(r, x, None).rsplit(" | – | – | –", 1)[0] + " |")
    L += ["", "| Comparison | Δ mIoU (95% CI) | Δ In situ | Δ Normal |", "|---|---|---|---|"]
    for k, v in res["single_delta"].items():
        L.append(f"| {k} | {v['delta_mIoU']:+.4f} ({v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f}) | {v['delta_insitu']:+.3f} | "
                 f"{v['delta_normal']:+.3f} |")
    L += ["", "## 2. As the In situ source of ens_w7 (base U43 + H43 slide512ms)", "",
          "Rows without the filter are compared with ens_w7 without the filter.", "",
          hdr.format("In situ share from") + " filter dropped |", "|" + "---|" * 15]
    for nm, x in res["ensemble"].items():
        L.append(row_md(nm, x, x.get("vs_ens_w7")) + f" | {x['filter']['dropped'] if x['filter'] else '–'} |")
    s = res["split_half"]
    L += ["", f"Split-half (choose among the {len(OPTS)} filtered options on 14 patients, score on the other 15, 20 halves): "
          f"gain over ens_w7 {s['mean']:+.4f} ± {s['sd']:.4f}, ahead {s['ahead']}/{s['n']}.", "", f"Picks: {s['picks']}", "",
          "## 3. As plain members (mean of U43, H43 and the group; no In situ fusion, no filter)", "",
          hdr.format("Third member"), "|" + "---|" * 14]
    for g, x in res["plain"].items():
        L.append(row_md(g, x, x["vs_ens_w7"]))
    L.append("")
    (W / "score.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main()
