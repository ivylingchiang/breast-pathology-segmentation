"""K1-K2 of issue #3: combining ens_w6 with Kevin's v3 ensemble (exp/segnext-fusion, N_final_v3_ensemble).

Run from the live repo root on the 5090:
    .venv/bin/python ~/k123/k_combo.py val          # K1 + K2 on Validation -> ~/k123/k_results.{json,md}, k_cms.npz
    .venv/bin/python ~/k123/k_combo.py check-test   # alignment check only: ens_w6 alone and v3 alone on Test
                                                    # (both already known); no combination is scored on Test

Nothing uses the source of a patch (decided 2026-12-19). Inputs:
  ens_w6  = mean(U43, H43) for Other / Normal gland / tumour amount, In situ share inside the tumour from
            mean(C42, C43, C44) (a = 1), as in results/ensembles/ens_w6/ensemble.json; uint8 tta probabilities.
  v3      = Kevin's per-patch float16 softmax (equal 1/7 average of 7 members), Release v3-ensemble-probs,
            re-ordered to our patch id order by patch_id. Same class order (Other, Invasive, In situ, Normal).
K1  ens_w6 alone, v3 alone, equal average, one weight for v3 (grid 0..1 step 0.05), one weight per class.
    Fitted options are checked by split-half: fit on 14 of 29 patients, score on the other 15, 20 halves.
K2  inside the combination (equal weights, and the one-weight optimum): without the In situ fusion
    (ens_w4 + v3), and where the In situ share comes from: the averaged probabilities (= K1 average),
    our In situ models, v3, or our In situ models averaged with v3.
K3 needs per-member probabilities of v3, which were not provided, so it is not run.
Probabilities are mixed on the 0-255 scale and rounded to uint8 before argmax, as in scripts/ensemble.py.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path.home() / "ML2026-Pathology-Segmentation"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src import evaluation as ev  # noqa: E402
from src.infer import load_masks  # noqa: E402
import ensemble as E  # noqa: E402

K = Path.home() / "k123"
CHUNK, N_BOOT, N_HALVES, SUB = 32, 2000, 20, 4
KEYS = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3", "insitu_as_invasive"]
U43, H43 = "w_uni2h_e6_lr5e-05_base_sd43", "w_hopt0_e6_lr5e-05_base_sd43"
C = [f"w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd{s}" for s in (42, 43, 44)]
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def load_v3(split, ids):
    meta = json.loads((K / "v3" / f"N_final_v3_ensemble_{split}_patch_ids.json").read_text())
    pos = {p: i for i, p in enumerate(meta["patch_ids"])}
    assert set(pos) == set(ids) and len(pos) == len(ids), "v3 patch ids differ from ours"
    assert meta["class_order"] == ["other", "invasive_tumor", "in_situ_carcinoma", "normal_glands"]
    v = np.load(K / "v3" / meta["npy_file"], mmap_mode="r")
    order = np.array([pos[p] for p in ids])
    out = np.empty((len(ids),) + v.shape[1:], dtype=np.float16)
    for i in range(0, len(ids), CHUNK):  # sorted reads per chunk keep the mmap access cheap
        idx = order[i:i + CHUNK]
        srt = np.argsort(idx)
        out[i:i + CHUNK][srt] = v[idx[srt]]
    return out, meta


def load_ours(split, root):
    """B = mean(U43, H43) float32 (N, 4, H, W); Ct = mean of the 3 In situ models, tumour channels (N, 2, H, W)."""
    f = lambda run: np.load(Path(root) / run / f"probs_{split}_tta.npy", mmap_mode="r")
    u, h, cs = f(U43), f(H43), [f(r) for r in C]
    n = u.shape[0]
    B = np.empty(u.shape, dtype=np.float32)
    Ct = np.empty((n, 2) + u.shape[2:], dtype=np.float32)
    for i in range(0, n, CHUNK):
        B[i:i + CHUNK] = (u[i:i + CHUNK].astype(np.float32) + h[i:i + CHUNK]) / 2
        Ct[i:i + CHUNK] = sum(c[i:i + CHUNK, 1:3].astype(np.float32) for c in cs) / 3
    return B, Ct


def fuse(p, t1, t2):
    """In situ share inside the tumour of p replaced by t2 / (t1 + t2) (a = 1, as ensemble.fuse_subtype)."""
    p = p.copy()
    tum = p[:, 1] + p[:, 2]
    r = t2 / np.maximum(t1 + t2, 1e-6)
    p[:, 1], p[:, 2] = tum * (1 - r), tum * r
    return p


class Data:
    def __init__(self, split, root):
        self.masks, ds = load_masks(E.DATA_ROOT, split)
        self.ids = list(ds.ids)
        self.patients, self.sources = np.asarray(ds.patients), np.asarray(ds.sources)
        self.rois = np.array(["_".join(p.split("_")[:2]) for p in self.ids])
        self.n = len(self.ids)
        self.V, self.vmeta = load_v3(split, self.ids)
        log(f"{split}: v3 loaded and re-ordered ({self.n} patches)")
        self.B, self.Ct = load_ours(split, root)
        log(f"{split}: ens_w6 parts loaded")

    def chunk(self, i):
        s = slice(i, i + CHUNK)
        return self.B[s], self.Ct[s], self.V[s].astype(np.float32) * 255.0

    def cms(self, fn, raw=False):
        """fn(B, Ct, V) -> probabilities (0-255) of one chunk; per-patch 4x4 confusion matrices."""
        pred = np.empty((self.n,) + self.masks.shape[1:], dtype=np.uint8)
        for i in range(0, self.n, CHUNK):
            p = fn(*self.chunk(i))
            pred[i:i + CHUNK] = (p if raw else np.round(p).astype(np.uint8)).argmax(1)
        return ev.per_patch_cm(pred, self.masks)


# ---- option definitions ----------------------------------------------------------------------------------
def w6(B, Ct, V):
    return fuse(B, Ct[:, 0], Ct[:, 1])


def mix(w):
    return lambda B, Ct, V: (1 - w) * w6(B, Ct, V) + w * V


def mix_cls(wv):
    wv = np.asarray(wv, dtype=np.float32)[None, :, None, None]
    return lambda B, Ct, V: (1 - wv) * w6(B, Ct, V) + wv * V


def k2(w, share):
    def fn(B, Ct, V):
        base = (1 - w) * B + w * V  # ens_w4 + v3
        if share == "none":
            return base
        if share == "ours":
            return fuse(base, Ct[:, 0], Ct[:, 1])
        if share == "v3":
            return fuse(base, V[:, 1], V[:, 2])
        if share == "ours+v3":
            return fuse(base, (Ct[:, 0] + V[:, 1]) / 2, (Ct[:, 1] + V[:, 2]) / 2)
        raise ValueError(share)
    return fn


# ---- scoring ---------------------------------------------------------------------------------------------
def mio(cm):
    return ev.panel_from_cm(cm)["mIoU"]


def summary(d, cms):
    cm = cms.sum(0)
    p = ev.panel_from_cm(cm)
    row = {"mIoU": p["mIoU"], "IoU": [p[f"IoU_{c}"] for c in range(4)], "insitu_as_invasive": p["insitu_as_invasive"],
           "mIoU_3class": p["mIoU_3class"], "roi_mIoU": ev.unit_scores(cms, d.rois)["mIoU"],
           "patient_mIoU": ev.unit_scores(cms, d.patients)["mIoU"]}
    for s in sorted(set(d.sources.tolist())):
        ps = ev.panel_from_cm(cms[d.sources == s].sum(0))
        row[f"{s}_mIoU"], row[f"{s}_insitu"], row[f"{s}_normal"] = ps["mIoU"], ps["IoU_2"], ps["IoU_3"]
    return row


def paired(d, a, b):
    r = ev.paired_bootstrap(a, [b], d.patients, KEYS, n_boot=N_BOOT, seed=0)
    return {k: {"delta": r[k]["delta"], "ci95": r[k]["ci95"], "frac_not_gain": r[k]["frac_not_gain"]} for k in KEYS}


def halves(d):
    uniq = np.array(sorted(set(d.patients.tolist())))
    rng = np.random.default_rng(0)
    out = []
    for _ in range(N_HALVES):
        half = rng.permutation(uniq)[: len(uniq) // 2]
        a = np.isin(d.patients, half)
        out.append((a, ~a))
    return out


def sub_arrays(d):
    """Subsampled ens_w6 and v3 (0-255) and masks, for the per-class weight search."""
    W = np.concatenate([w6(*[x[:, :, ::SUB, ::SUB] for x in d.chunk(i)]) for i in range(0, d.n, CHUNK)])
    V = np.concatenate([d.V[i:i + CHUNK, :, ::SUB, ::SUB].astype(np.float32) * 255.0 for i in range(0, d.n, CHUNK)])
    M = np.ascontiguousarray(d.masks[:, ::SUB, ::SUB])
    return W, V, M


def sub_cms(W, V, M, wv, cache):
    key = tuple(np.round(wv, 3))
    if key not in cache:
        w = np.asarray(wv, dtype=np.float32)[None, :, None, None]
        pred = np.round((1 - w) * W + w * V).astype(np.uint8).argmax(1)
        keep = M != 255
        pid = np.broadcast_to(np.arange(len(M))[:, None, None], M.shape)
        idx = (pid[keep].astype(np.int64) * 16 + M[keep].astype(np.int64) * 4 + pred[keep])
        cache[key] = np.bincount(idx, minlength=len(M) * 16).reshape(len(M), 4, 4)
    return cache[key]


def fit_cls(W, V, M, sel, cache, grid=np.round(np.arange(0, 1.0001, 0.1), 2), rounds=2):
    wv = np.full(4, 0.5)
    best = mio(sub_cms(W, V, M, wv, cache)[sel].sum(0))
    for _ in range(rounds):
        for c in range(4):
            for g in grid:
                t = wv.copy()
                t[c] = g
                s = mio(sub_cms(W, V, M, t, cache)[sel].sum(0))
                if s > best + 1e-6:
                    best, wv = s, t
    return wv, best


# ---- Validation ------------------------------------------------------------------------------------------
def run_val():
    d = Data("validation", ROOT / "outputs")
    CM, res = {}, {"K1": {}, "K2": {}, "split_half": {}, "notes": []}

    def get(name, fn, raw=False):
        if name not in CM:
            CM[name] = d.cms(fn, raw)
            log(f"{name}: {mio(CM[name].sum(0)):.4f}")
        return CM[name]

    REF, V3 = "ens_w6 alone", "v3 alone"
    get(REF, w6)
    get(V3, lambda B, Ct, V: V, raw=True)  # argmax of v3's own probabilities, no rounding
    get("ens_w4 alone", lambda B, Ct, V: B)
    got_w6, got_v3, got_w4 = (mio(CM[k].sum(0)) for k in (REF, V3, "ens_w4 alone"))
    assert abs(got_w6 - 0.6549) < 6e-5, f"ens_w6 {got_w6:.5f} != 0.6549"
    assert abs(got_w4 - 0.6254) < 6e-5, f"ens_w4 {got_w4:.5f} != 0.6254"
    assert abs(got_v3 - d.vmeta["verified_miou"]) < 1e-4, f"v3 {got_v3:.6f} != Kevin's {d.vmeta['verified_miou']:.6f}"
    res["notes"].append(f"Reproduced: ens_w6 {got_w6:.4f}, ens_w4 {got_w4:.4f}, v3 {got_v3:.6f} "
                        f"(Kevin's {d.vmeta['verified_miou']:.6f}).")

    # K1: one weight for v3, w = 0 is ens_w6 (rounded the same way), w = 1 is v3 rounded to uint8
    grid = [round(float(w), 2) for w in np.arange(0, 1.0001, 0.05)]
    wname = lambda w: f"weight v3 {w:.2f}"
    for w in grid:
        get(wname(w), mix(w))
    assert (CM[wname(0.0)] == CM[REF]).all()
    curve = {w: mio(CM[wname(w)].sum(0)) for w in grid}
    w_best = max(curve, key=curve.get)
    EQ = wname(0.5)
    res["K1"]["weight_curve"] = curve
    res["K1"]["w_best_full_validation"] = w_best

    # K1: one weight per class (searched on 1/16 of the pixels, scored at full resolution)
    W, Vs, M = sub_arrays(d)
    cache = {}
    allp = np.ones(d.n, bool)
    wv_all, _ = fit_cls(W, Vs, M, allp, cache)
    PC = f"per-class weights {wv_all.tolist()}"
    get(PC, mix_cls(wv_all))
    res["K1"]["per_class_weights_full_validation"] = wv_all.tolist()

    k1 = [REF, V3, EQ, wname(w_best), PC]
    for name in k1:
        row = summary(d, CM[name])
        if name != REF:
            row["vs_ens_w6"] = paired(d, CM[name], CM[REF])
        if name not in (V3, REF):
            row["vs_v3"] = paired(d, CM[name], CM[V3])
        res["K1"][name] = row

    # Split-half: fit on half A, score on half B (gain over ens_w6 and over the equal average on B)
    sh = {"one_weight": [], "per_class": [], "equal": [], "pick": [], "w_fit": [], "wv_fit": [], "picked": []}
    sub_ref = sub_cms(W, Vs, M, np.zeros(4), cache)
    sub_eq = sub_cms(W, Vs, M, np.full(4, 0.5), cache)
    for a, b in halves(d):
        ref_b, eq_b = mio(CM[REF][b].sum(0)), mio(CM[EQ][b].sum(0))
        wa = max(grid, key=lambda w: mio(CM[wname(w)][a].sum(0)))
        sh["w_fit"].append(wa)
        sh["one_weight"].append([mio(CM[wname(wa)][b].sum(0)) - ref_b, mio(CM[wname(wa)][b].sum(0)) - eq_b])
        sh["equal"].append(eq_b - ref_b)
        wv, _ = fit_cls(W, Vs, M, a, cache)
        sh["wv_fit"].append(wv.tolist())
        s_b = mio(sub_cms(W, Vs, M, wv, cache)[b].sum(0))
        sh["per_class"].append([s_b - mio(sub_ref[b].sum(0)), s_b - mio(sub_eq[b].sum(0))])
        opts = {REF: CM[REF], V3: CM[V3], EQ: CM[EQ], wname(wa): CM[wname(wa)]}
        pk = max(opts, key=lambda k: mio(opts[k][a].sum(0)))
        sh["picked"].append(pk)
        sh["pick"].append(mio(opts[pk][b].sum(0)) - ref_b)
    agg = lambda x: {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)), "ahead": int(np.sum(np.array(x) > 0)),
                     "n": len(x)}
    res["split_half"] = {
        "equal_minus_ens_w6": agg(sh["equal"]),
        "one_weight_minus_ens_w6": agg([x[0] for x in sh["one_weight"]]),
        "one_weight_minus_equal": agg([x[1] for x in sh["one_weight"]]),
        "per_class_minus_ens_w6 (1/16 px)": agg([x[0] for x in sh["per_class"]]),
        "per_class_minus_equal (1/16 px)": agg([x[1] for x in sh["per_class"]]),
        "pick_among_K1_minus_ens_w6": agg(sh["pick"]),
        "w_fit": sh["w_fit"], "wv_fit": sh["wv_fit"], "picked": sh["picked"]}
    log("split-half done")

    # K2: inside the combination, at w = 0.5 and at the one-weight optimum
    for w in sorted({0.5, w_best}):
        comb = wname(w)
        rows = {f"combination (share from the averaged probabilities) w={w:.2f}": comb}
        for share, lab in (("none", "without the In situ fusion (ens_w4 + v3)"),
                           ("ours", "In situ share from our In situ models"),
                           ("v3", "In situ share from v3"),
                           ("ours+v3", "In situ share from our In situ models averaged with v3")):
            nm = f"{lab} w={w:.2f}"
            get(nm, k2(w, share))
            rows[nm] = nm
        for lab, nm in rows.items():
            row = summary(d, CM[nm])
            row["vs_ens_w6"] = paired(d, CM[nm], CM[REF])
            if nm != comb:
                row["vs_combination"] = paired(d, CM[nm], CM[comb])
            res["K2"][lab] = row
    res["K2"]["without v3"] = "= ens_w6 alone (K1)"
    res["K2"]["without ens_w6"] = "= v3 alone (K1)"
    res["notes"].append("K3 not run: v3's per-member probabilities were not provided (only the 1/7 average).")

    (K / "k_results.json").write_text(json.dumps(res, indent=2, default=float))
    np.savez_compressed(K / "k_cms.npz", ids=np.array(d.ids), **{n.replace(" ", "_"): c for n, c in CM.items()})
    write_md(res)
    log("done")


def fmt_d(x):
    return f"{x['delta']:+.4f} ({x['ci95'][0]:+.3f} to {x['ci95'][1]:+.3f})"


def write_md(res):
    L = ["# K1-K2: ens_w6 + v3 (Validation only, no source used)", ""] + [f"- {n}" for n in res["notes"]] + [""]
    head = ("| Option | mIoU | Other | Invasive | In situ | Normal | IS→Inv | per-ROI mIoU | TCGA mIoU (IS) | "
            "RUMC mIoU (IS) | JB mIoU (IS) | Δ mIoU vs ens_w6 (95% CI) | Δ In situ | Δ Normal |")
    sep = "|" + "---|" * 14

    def line(name, r):
        v = r.get("vs_ens_w6")
        return (f"| {name} | {r['mIoU']:.4f} | " + " | ".join(f"{x:.3f}" for x in r["IoU"]) +
                f" | {r['insitu_as_invasive']:.3f} | {r['roi_mIoU']:.3f} | "
                + " | ".join(f"{r[f'{s}_mIoU']:.3f} ({r[f'{s}_insitu']:.3f})" for s in ("TCGA", "RUMC", "JB"))
                + (f" | {fmt_d(v['mIoU'])} | {v['IoU_2']['delta']:+.3f} | {v['IoU_3']['delta']:+.3f} |" if v else " | – | – | – |"))

    L += ["## K1: how to combine", "", head, sep]
    L += [line(n, r) for n, r in res["K1"].items() if isinstance(r, dict) and "mIoU" in r]
    L += ["", "One weight for v3 (0 = ens_w6, 1 = v3):", "",
          "| w | " + " | ".join(f"{w:.2f}" for w in res["K1"]["weight_curve"]) + " |",
          "|---|" + "---|" * len(res["K1"]["weight_curve"]),
          "| mIoU | " + " | ".join(f"{v:.4f}" for v in res["K1"]["weight_curve"].values()) + " |", ""]
    sh = res["split_half"]
    L += ["## Split-half check (fit on 14 patients, score on the other 15, 20 halves)", "",
          "| Option | mean gain | sd | ahead |", "|---|---|---|---|"]
    for k, v in sh.items():
        if isinstance(v, dict):
            L.append(f"| {k} | {v['mean']:+.4f} | {v['sd']:.4f} | {v['ahead']}/{v['n']} |")
    L += ["", f"Weights fitted per half: {sh['w_fit']}", "", f"Picks per half: {sh['picked']}", ""]
    L += ["## K2: does each part still help inside the combination", "", head, sep]
    L += [line(n, r) for n, r in res["K2"].items() if isinstance(r, dict)]
    L += [f"| {n} | {r} |" + " |" * 12 for n, r in res["K2"].items() if isinstance(r, str)]
    L += ["", "Δ against the combination at the same weight:", "", "| Option | Δ mIoU (95% CI) | Δ In situ | Δ Normal |",
          "|---|---|---|---|"]
    for n, r in res["K2"].items():
        if isinstance(r, dict) and "vs_combination" in r:
            v = r["vs_combination"]
            L.append(f"| {n} | {fmt_d(v['mIoU'])} | {v['IoU_2']['delta']:+.3f} | {v['IoU_3']['delta']:+.3f} |")
    (K / "k_results.md").write_text("\n".join(L) + "\n")


# ---- Test: alignment check only ---------------------------------------------------------------------------
def check_test():
    d = Data("test", Path.home() / "w6" / "test_outputs")
    w = mio(d.cms(w6).sum(0))
    v = mio(d.cms(lambda B, Ct, V: V, raw=True).sum(0))
    ref = json.loads((Path.home() / "w6" / "test_results.json").read_text())["test"]["fusion"]["mIoU"]
    log(f"Test alignment: ens_w6 {w:.5f} (~/w6/test_results.json {ref:.5f}), v3 {v:.6f} "
        f"(Kevin's {d.vmeta['verified_miou']:.6f})")
    assert abs(w - ref) < 1e-4 and abs(v - d.vmeta["verified_miou"]) < 1e-4
    (K / "test_alignment.txt").write_text(f"ens_w6 {w:.6f} vs ~/w6/test_results.json {ref:.6f}\n"
                                         f"v3 {v:.6f} vs Kevin {d.vmeta['verified_miou']:.6f}\n")


if __name__ == "__main__":
    {"val": run_val, "check-test": check_test}[sys.argv[1]]()
