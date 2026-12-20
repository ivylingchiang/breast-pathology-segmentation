"""Where filtered ens_w6 (ours) and Kevin's v3 differ, and why ours leads on Validation but not on Test.

Run from the live repo root on the 5090 (CPU, read-only):
    .venv/bin/python ~/k123/diag_v3.py   -> ~/k123/diag_v3.{md,json}

Validation is the split the diagnosis is drawn from. Test is only described: both models' Test numbers were
already measured on 2026-12-19, and nothing here chooses a model, weight or threshold.
ours = filtered ens_w6 exactly as outputs/final (fusion a = 1 + A6 In situ filter); v3 = argmax of
v3-ensemble-probs. Per source, per GT class: what each model predicts on the same pixels (both right / only one
right / neither), the In situ share each model gives where ours calls true In situ Invasive, per-patient and
per-ROI differences.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "k123"))
import k_combo as KC  # noqa: E402
import k_combo2 as KC2  # noqa: E402
from k_combo import E, K, ev, log, mio  # noqa: E402

CLS = ["Other", "Invasive", "In situ", "Normal"]
ROOTS = {"validation": KC.ROOT / "outputs", "test": Path.home() / "w6" / "test_outputs"}
WANT = {"validation": (0.665153, 0.628398), "test": (0.594815, 0.595529)}


def predict(split):
    d = KC.Data(split, ROOTS[split])
    H, W = d.masks.shape[1:]
    po = np.empty((d.n, H, W), np.uint8)
    pv, so, sv = np.empty_like(po), np.empty_like(po), np.empty_like(po)
    probs = np.empty((d.n, 4, H, W), np.uint8)
    for i in range(0, d.n, KC.CHUNK):
        s = slice(i, i + KC.CHUNK)
        B, Ct, V = d.chunk(i)
        p = KC.w6(B, Ct, V)
        pu = np.round(p).astype(np.uint8)
        po[s], probs[s] = pu.argmax(1), pu
        so[s] = np.round(np.clip(KC2.share_ours(B, Ct, V, p), 0, 1) * 255).astype(np.uint8)
        pv[s] = V.argmax(1)
        sv[s] = np.round(np.clip(V[:, 2] / np.maximum(V[:, 1] + V[:, 2], 1e-6), 0, 1) * 255).astype(np.uint8)
    po, info = E.insitu_filter(po, probs, so, KC2.ZERO, d.ids, KC2.FILTER)
    del probs, d.B, d.Ct, d.V
    return d, po, pv, so, sv, info


def panel(cm):
    p = ev.panel_from_cm(cm)
    return {"mIoU": p["mIoU"], "IoU": [p[f"IoU_{c}"] for c in range(4)], "IS_to_Inv": p["insitu_as_invasive"],
            "gt_px": cm.sum(1).tolist(), "gt_to_pred": (cm / np.maximum(cm.sum(1, keepdims=True), 1)).tolist()}


def analyse(split):
    d, po, pv, so, sv, info = predict(split)
    M = d.masks
    co, cv = ev.per_patch_cm(po, M), ev.per_patch_cm(pv, M)
    mo, mv = mio(co.sum(0)), mio(cv.sum(0))
    log(f"{split}: ours {mo:.6f}, v3 {mv:.6f}")
    assert abs(mo - WANT[split][0]) < 6e-5 and abs(mv - WANT[split][1]) < 6e-5, (mo, mv)
    srcs = sorted(set(d.sources.tolist()))
    R = {"ours_mIoU": mo, "v3_mIoU": mv, "filter": info, "by_source": {}, "pairs": {}, "is_as_inv": {},
         "patients": [], "rois_insitu": []}
    for s in srcs + ["all"]:
        sel = np.ones(d.n, bool) if s == "all" else d.sources == s
        R["by_source"][s] = {"patches": int(sel.sum()), "patients": len(set(d.patients[sel].tolist())),
                             "ours": panel(co[sel].sum(0)), "v3": panel(cv[sel].sum(0))}
    # P[gt, ours, v3] pixel counts per source; In situ GT that ours calls Invasive: share histograms
    bins = np.linspace(0, 256, 11)
    for s in srcs:
        idx = np.where(d.sources == s)[0]
        P = np.zeros(64, np.int64)
        h_o, h_v, v_pred = np.zeros(10, np.int64), np.zeros(10, np.int64), np.zeros(4, np.int64)
        for i in range(0, len(idx), KC.CHUNK):
            j = idx[i:i + KC.CHUNK]
            g, o, v = M[j], po[j], pv[j]
            keep = g != 255
            P += np.bincount((g[keep].astype(np.int64) * 16 + o[keep] * 4 + v[keep]), minlength=64)
            m = (g == 2) & (o == 1)
            h_o += np.histogram(so[j][m], bins)[0]
            h_v += np.histogram(sv[j][m], bins)[0]
            v_pred += np.bincount(v[m], minlength=4)
        R["pairs"][s] = P.reshape(4, 4, 4).tolist()
        R["is_as_inv"][s] = {"px": int(h_o.sum()), "our_share_hist": h_o.tolist(), "v3_share_hist": h_v.tolist(),
                             "v3_pred": v_pred.tolist()}
    for p in sorted(set(d.patients.tolist())):
        sel = d.patients == p
        a, b = co[sel].sum(0), cv[sel].sum(0)
        R["patients"].append({"patient": p, "source": d.sources[sel][0], "gt_px": a.sum(1).tolist(),
                              "ours": panel(a), "v3": panel(b)})
    for r in sorted(set(d.rois.tolist())):
        sel = d.rois == r
        a, b = co[sel].sum(0), cv[sel].sum(0)
        if a[2].sum() == 0:
            continue
        iou = lambda c: c[2, 2] / max(c[2].sum() + c[:, 2].sum() - c[2, 2], 1)
        R["rois_insitu"].append({"roi": r, "source": d.sources[sel][0], "patient": d.patients[sel][0],
                                 "is_px": int(a[2].sum()), "ours_is_iou": float(iou(a)), "v3_is_iou": float(iou(b)),
                                 "ours_to_inv": float(a[2, 1] / a[2].sum()), "v3_to_inv": float(b[2, 1] / b[2].sum()),
                                 "ours_mIoU": panel(a)["mIoU"], "v3_mIoU": panel(b)["mIoU"]})
    return R


def write_md(res):
    L = ["# Filtered ens_w6 (ours) vs v3: where they differ", "",
         "Validation is what the diagnosis uses; Test is only described (both Test numbers were measured on "
         "2026-12-19). Nothing here chooses anything.", ""]
    for split, R in res.items():
        L += [f"## {split}: ours {R['ours_mIoU']:.4f}, v3 {R['v3_mIoU']:.4f}", "",
              "| Source | patients | model | mIoU | Other | Invasive | In situ | Normal | IS→Inv | GT px share (O/Inv/IS/N) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        tot = np.array(R["by_source"]["all"]["ours"]["gt_px"], float)
        for s, b in R["by_source"].items():
            for m in ("ours", "v3"):
                x = b[m]
                share = "/".join(f"{g / t:.2f}" for g, t in zip(x["gt_px"], tot))
                L.append(f"| {s} | {b['patients']} | {m} | {x['mIoU']:.3f} | " + " | ".join(f"{v:.3f}" for v in x["IoU"])
                         + f" | {x['IS_to_Inv']:.3f} | {share if m == 'ours' else ''} |")
        L += ["", "Where the GT pixels go (row = GT class, share predicted as Other / Invasive / In situ / Normal):", "",
              "| Source | GT | ours | v3 |", "|---|---|---|---|"]
        for s, b in R["by_source"].items():
            for c in (1, 2, 3, 0):
                f = lambda m: " / ".join(f"{v:.2f}" for v in b[m]["gt_to_pred"][c])
                L.append(f"| {s} | {CLS[c]} | {f('ours')} | {f('v3')} |")
        L += ["", "Same pixels, per GT class: both right / only ours right / only v3 right / neither (share of GT px):", "",
              "| Source | GT | both | only ours | only v3 | neither |", "|---|---|---|---|---|---|"]
        for s, P in R["pairs"].items():
            P = np.array(P)
            for c in range(4):
                n = P[c].sum()
                if n == 0:
                    continue
                both, oo = P[c, c, c], P[c, c].sum() - P[c, c, c]
                vo = P[c, :, c].sum() - P[c, c, c]
                L.append(f"| {s} | {CLS[c]} | {both / n:.3f} | {oo / n:.3f} | {vo / n:.3f} | {(n - both - oo - vo) / n:.3f} |")
        L += ["", "True In situ that ours calls Invasive: our In situ share and v3's share on those pixels "
              "(deciles 0-0.1 … 0.9-1), and v3's call there:", "",
              "| Source | px | our share ≤0.1 | our share 0.1-0.5 | our share >0.5 (removed by the filter) | "
              "v3 share >0.5 | v3 calls In situ | v3 calls Invasive |", "|---|---|---|---|---|---|---|---|"]
        for s, x in R["is_as_inv"].items():
            n = max(x["px"], 1)
            ho, hv, vp = np.array(x["our_share_hist"]), np.array(x["v3_share_hist"]), np.array(x["v3_pred"])
            L.append(f"| {s} | {x['px']} | {ho[0] / n:.2f} | {ho[1:5].sum() / n:.2f} | {ho[5:].sum() / n:.2f} | "
                     f"{hv[5:].sum() / n:.2f} | {vp[2] / n:.2f} | {vp[1] / n:.2f} |")
        pts = sorted(R["patients"], key=lambda r: r["ours"]["mIoU"] - r["v3"]["mIoU"])
        L += ["", "Patients, ours − v3 (mIoU over the patient's pixels; IoU per class ours / v3):", "",
              "| Patient | Source | Δ mIoU | ours | v3 | Other | Invasive | In situ | Normal | GT px (O/Inv/IS/N, k) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in pts:
            o, v = r["ours"], r["v3"]
            cells = [f"{o['IoU'][c]:.2f} / {v['IoU'][c]:.2f}" if r["gt_px"][c] else "–" for c in range(4)]
            L.append(f"| {r['patient']} | {r['source']} | {o['mIoU'] - v['mIoU']:+.3f} | {o['mIoU']:.3f} | {v['mIoU']:.3f} | "
                     + " | ".join(cells) + " | " + "/".join(f"{g / 1000:.0f}" for g in r["gt_px"]) + " |")
        rois = sorted(R["rois_insitu"], key=lambda r: -r["is_px"])
        L += ["", "ROIs with In situ (largest first):", "",
              "| ROI | Source | Patient | IS px (k) | IS IoU ours | IS IoU v3 | IS→Inv ours | IS→Inv v3 | ROI mIoU ours | ROI mIoU v3 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rois:
            L.append(f"| {r['roi']} | {r['source']} | {r['patient']} | {r['is_px'] / 1000:.0f} | {r['ours_is_iou']:.3f} | "
                     f"{r['v3_is_iou']:.3f} | {r['ours_to_inv']:.2f} | {r['v3_to_inv']:.2f} | {r['ours_mIoU']:.3f} | "
                     f"{r['v3_mIoU']:.3f} |")
        L.append("")
    (K / "diag_v3.md").write_text("\n".join(L) + "\n")


def main():
    res = {}
    for split in ("validation", "test"):
        res[split] = analyse(split)
        log(f"{split} done")
    (K / "diag_v3.json").write_text(json.dumps(res, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    write_md(res)
    log("done")


if __name__ == "__main__":
    main()
