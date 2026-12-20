"""K1-K2 of issue #3 again, now that ens_w6 includes the In situ filter (2026-12-19 ~18:20, A6).

Run from the live repo root on the 5090:
    .venv/bin/python ~/k123/k_combo2.py      -> ~/k123/k_results_filter.{json,md}, k_cms_filter.npz

Same inputs and options as k_combo.py (which scored ens_w6 without the filter). The filter is the one in
scripts/ensemble.py (insitu_filter, {"min_area": 2000, "min_share": 0.8}): after the class decision, every
In situ component of a stitched ROI smaller than 2000 px, or whose mean In situ share is below 0.8, is
relabelled to the best class other than In situ. For ens_w6 the share is the fused share from our In situ
models. For a combination with v3 the primary choice is the combination's own In situ share inside the
tumour, p2 / (p1 + p2); for ens_w6 alone this is exactly the fused share. A variant uses our In situ models'
share instead. v3 alone is scored as delivered (no filter). Nothing uses the source of a patch.
K1  ens_w6 (filtered), v3, equal average, one weight for v3 (grid 0..1 step 0.05), one weight per class
    (searched without the filter on 1/16 of the pixels, then scored with the filter at full resolution);
    split-half check for the fitted options (fit on 14 of 29 patients, score on the other 15, 20 halves).
K2  inside the combination (w = 0.5 and the one-weight optimum): without the filter, filter share from our
    In situ models, without the In situ fusion (ens_w4 + v3; no filter, as the filter needs the fusion),
    In situ share from our In situ models / from v3 / from our models averaged with v3 (filtered).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "k123"))
import k_combo as KC  # noqa: E402  (data loading, option definitions, scoring helpers)
from k_combo import E, K, ev, log, mio  # noqa: E402

FILTER = {"min_area": 2000, "min_share": 0.8}
ZERO = np.zeros(4, dtype=np.float32)


def share_comb(B, Ct, V, p):
    return p[:, 2] / np.maximum(p[:, 1] + p[:, 2], 1e-6)


def share_ours(B, Ct, V, p):
    return Ct[:, 1] / np.maximum(Ct[:, 0] + Ct[:, 1], 1e-6)


class Data(KC.Data):
    def run(self, fn, share=None, raw=False):
        """Per-patch confusion matrices of option fn; with share (a function), the In situ filter is applied."""
        H, W = self.masks.shape[1:]
        pred = np.empty((self.n, H, W), dtype=np.uint8)
        probs = np.empty((self.n, 4, H, W), dtype=np.uint8) if share else None
        shr = np.empty((self.n, H, W), dtype=np.uint8) if share else None
        for i in range(0, self.n, KC.CHUNK):
            B, Ct, V = self.chunk(i)
            p = fn(B, Ct, V)
            pu = np.round(p).astype(np.uint8)
            s = slice(i, i + KC.CHUNK)
            pred[s] = (p if raw else pu).argmax(1)
            if share:
                probs[s] = pu
                shr[s] = np.round(np.clip(share(B, Ct, V, p), 0, 1) * 255).astype(np.uint8)
        info = None
        if share:
            pred, info = E.insitu_filter(pred, probs, shr, ZERO, self.ids, FILTER)
        return ev.per_patch_cm(pred, self.masks), info


def main():
    d = Data("validation", KC.ROOT / "outputs")
    CM, INFO, res = {}, {}, {"K1": {}, "K2": {}, "split_half": {}, "notes": []}

    def get(name, fn, share=None, raw=False):
        if name not in CM:
            CM[name], INFO[name] = d.run(fn, share, raw)
            log(f"{name}: {mio(CM[name].sum(0)):.4f} {INFO[name] or ''}")
        return CM[name]

    REF, V3 = "ens_w6 alone (filtered)", "v3 alone"
    get(REF, KC.w6, share_ours)  # the fused share = our In situ models' share (a = 1), as ensemble.py
    get(V3, lambda B, Ct, V: V, raw=True)
    want = json.loads((KC.ROOT / "outputs" / "final" / "metrics_validation.json").read_text())
    got = mio(CM[REF].sum(0))
    assert abs(got - want["mIoU"]) < 1e-6, f"filtered ens_w6 {got:.6f} != outputs/final {want['mIoU']:.6f}"
    assert INFO[REF]["dropped"] == want["insitu_filter"]["dropped"]
    res["notes"].append(f"Reproduced: filtered ens_w6 {got:.6f} (outputs/final {want['mIoU']:.6f}, "
                        f"{INFO[REF]['dropped']} of {INFO[REF]['components']} components dropped); "
                        f"v3 {mio(CM[V3].sum(0)):.6f}.")

    grid = [round(float(w), 2) for w in np.arange(0, 1.0001, 0.05)]
    wname = lambda w: f"weight v3 {w:.2f} (filtered)"
    for w in grid:
        get(wname(w), KC.mix(w), share_comb)
    assert (CM[wname(0.0)] == CM[REF]).all(), "w = 0 must equal filtered ens_w6"
    curve = {w: mio(CM[wname(w)].sum(0)) for w in grid}
    w_best = max(curve, key=curve.get)
    EQ = wname(0.5)
    res["K1"]["weight_curve"] = curve
    res["K1"]["w_best_full_validation"] = w_best

    Ws, Vs, Ms = KC.sub_arrays(d)
    cache, full = {}, {}

    def per_class_full(wv):
        key = tuple(np.round(wv, 3))
        if key not in full:
            nm = f"per-class weights {[float(x) for x in key]} (filtered)"
            full[key] = nm
            get(nm, KC.mix_cls(np.array(key)), share_comb)
        return full[key]

    wv_all, _ = KC.fit_cls(Ws, Vs, Ms, np.ones(d.n, bool), cache)
    PC = per_class_full(wv_all)
    res["K1"]["per_class_weights_full_validation"] = wv_all.tolist()

    for name in [REF, V3, EQ, wname(w_best), PC]:
        row = KC.summary(d, CM[name])
        row["filter"] = INFO.get(name)
        if name != REF:
            row["vs_ens_w6"] = KC.paired(d, CM[name], CM[REF])
        if name not in (V3, REF):
            row["vs_v3"] = KC.paired(d, CM[name], CM[V3])
        res["K1"][name] = row

    sh = {"one_weight": [], "per_class": [], "equal": [], "pick": [], "w_fit": [], "wv_fit": [], "picked": []}
    for a, b in KC.halves(d):
        ref_b, eq_b = mio(CM[REF][b].sum(0)), mio(CM[EQ][b].sum(0))
        wa = max(grid, key=lambda w: mio(CM[wname(w)][a].sum(0)))
        sh["w_fit"].append(wa)
        s = mio(CM[wname(wa)][b].sum(0))
        sh["one_weight"].append([s - ref_b, s - eq_b])
        sh["equal"].append(eq_b - ref_b)
        wv, _ = KC.fit_cls(Ws, Vs, Ms, a, cache)
        sh["wv_fit"].append(wv.tolist())
        s = mio(CM[per_class_full(wv)][b].sum(0))
        sh["per_class"].append([s - ref_b, s - eq_b])
        opts = {REF: CM[REF], V3: CM[V3], EQ: CM[EQ], wname(wa): CM[wname(wa)]}
        pk = max(opts, key=lambda k: mio(opts[k][a].sum(0)))
        sh["picked"].append(pk)
        sh["pick"].append(mio(opts[pk][b].sum(0)) - ref_b)
    agg = lambda x: {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)),
                     "ahead": int(np.sum(np.array(x) > 0)), "n": len(x)}
    res["split_half"] = {
        "equal_minus_ens_w6": agg(sh["equal"]),
        "one_weight_minus_ens_w6": agg([x[0] for x in sh["one_weight"]]),
        "one_weight_minus_equal": agg([x[1] for x in sh["one_weight"]]),
        "per_class_minus_ens_w6": agg([x[0] for x in sh["per_class"]]),
        "per_class_minus_equal": agg([x[1] for x in sh["per_class"]]),
        "pick_among_K1_minus_ens_w6": agg(sh["pick"]),
        "w_fit": sh["w_fit"], "wv_fit": sh["wv_fit"], "picked": sh["picked"]}
    log("split-half done")

    for w in sorted({0.5, w_best}):
        comb = wname(w)
        rows = {f"combination, filtered (share from the averaged probabilities) w={w:.2f}": comb}
        variants = (
            ("combination without the filter", KC.mix(w), None),
            ("combination, filter on our In situ models' share", KC.mix(w), share_ours),
            ("without the In situ fusion (ens_w4 + v3, no filter)", KC.k2(w, "none"), None),
            ("In situ share from our In situ models (filtered)", KC.k2(w, "ours"), share_comb),
            ("In situ share from v3 (filtered)", KC.k2(w, "v3"), share_comb),
            ("In situ share from our In situ models averaged with v3 (filtered)", KC.k2(w, "ours+v3"), share_comb))
        for lab, fn, shf in variants:
            nm = f"{lab} w={w:.2f}"
            get(nm, fn, shf)
            rows[nm] = nm
        for lab, nm in rows.items():
            row = KC.summary(d, CM[nm])
            row["filter"] = INFO.get(nm)
            row["vs_ens_w6"] = KC.paired(d, CM[nm], CM[REF])
            if nm != comb:
                row["vs_combination"] = KC.paired(d, CM[nm], CM[comb])
            res["K2"][lab] = row
    res["K2"]["without v3"] = "= ens_w6 alone (filtered, K1)"
    res["K2"]["without ens_w6"] = "= v3 alone (K1)"
    res["notes"].append("K3 not run: v3's per-member probabilities were requested on #2 (comment 2026-12-19).")

    (K / "k_results_filter.json").write_text(json.dumps(res, indent=2, default=float))
    np.savez_compressed(K / "k_cms_filter.npz", ids=np.array(d.ids),
                        **{n.replace(" ", "_").replace("/", "-"): c for n, c in CM.items()})
    write_md(res)
    log("done")


def write_md(res):
    L = ["# K1-K2 with the In situ filter: ens_w6 (filtered) + v3 (Validation only, no source used)", ""]
    L += [f"- {n}" for n in res["notes"]] + [""]
    head = ("| Option | mIoU | Other | Invasive | In situ | Normal | IS→Inv | per-ROI mIoU | TCGA mIoU (IS) | "
            "RUMC mIoU (IS) | JB mIoU (IS) | Δ mIoU vs ens_w6 (95% CI) | Δ In situ | Δ Normal |")
    sep = "|" + "---|" * 14

    def line(name, r):
        v = r.get("vs_ens_w6")
        return (f"| {name} | {r['mIoU']:.4f} | " + " | ".join(f"{x:.3f}" for x in r["IoU"]) +
                f" | {r['insitu_as_invasive']:.3f} | {r['roi_mIoU']:.3f} | "
                + " | ".join(f"{r[f'{s}_mIoU']:.3f} ({r[f'{s}_insitu']:.3f})" for s in ("TCGA", "RUMC", "JB"))
                + (f" | {KC.fmt_d(v['mIoU'])} | {v['IoU_2']['delta']:+.3f} | {v['IoU_3']['delta']:+.3f} |"
                   if v else " | – | – | – |"))

    L += ["## K1: how to combine", "", head, sep]
    L += [line(n, r) for n, r in res["K1"].items() if isinstance(r, dict) and "mIoU" in r]
    c = res["K1"]["weight_curve"]
    L += ["", "One weight for v3 (0 = filtered ens_w6, 1 = v3 rounded, filtered):", "",
          "| w | " + " | ".join(f"{w:.2f}" for w in c) + " |", "|---|" + "---|" * len(c),
          "| mIoU | " + " | ".join(f"{v:.4f}" for v in c.values()) + " |", ""]
    sh = res["split_half"]
    L += ["## Split-half check (fit on 14 patients, score on the other 15, 20 halves)", "",
          "| Option | mean gain | sd | ahead |", "|---|---|---|---|"]
    L += [f"| {k} | {v['mean']:+.4f} | {v['sd']:.4f} | {v['ahead']}/{v['n']} |" for k, v in sh.items()
          if isinstance(v, dict)]
    L += ["", f"Weights fitted per half: {sh['w_fit']}", "", f"Picks per half: {sh['picked']}", ""]
    L += ["## K2: does each part still help inside the combination", "", head, sep]
    L += [line(n, r) for n, r in res["K2"].items() if isinstance(r, dict)]
    L += [f"| {n} | {r} |" + " |" * 12 for n, r in res["K2"].items() if isinstance(r, str)]
    L += ["", "Δ against the filtered combination at the same weight:", "",
          "| Option | Δ mIoU (95% CI) | Δ In situ | Δ Normal | Δ per-ROI mIoU |", "|---|---|---|---|---|"]
    combos = {n.split(" w=")[1]: r for n, r in res["K2"].items() if isinstance(r, dict) and n.startswith("combination, filtered")}
    for n, r in res["K2"].items():
        if isinstance(r, dict) and "vs_combination" in r:
            v, base = r["vs_combination"], combos[n.split(" w=")[1]]
            L.append(f"| {n} | {KC.fmt_d(v['mIoU'])} | {v['IoU_2']['delta']:+.3f} | {v['IoU_3']['delta']:+.3f} | "
                     f"{r['roi_mIoU'] - base['roi_mIoU']:+.3f} |")
    (K / "k_results_filter.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
