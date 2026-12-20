"""K3 of issue #3: which of v3's 7 members matter, alone and inside the combination with ens_w6.

Run from the live repo root on the 5090 (Validation only; nothing uses the source of a patch):
    .venv/bin/python ~/k123/k3.py check   # sha256 against Kevin's manifest, patch ids, mean of 7 == v3 file
    .venv/bin/python ~/k123/k3.py run     # -> ~/k123/k3_results.{json,md}, k3_cms.npz

Inputs: as k_combo.py / k_combo2.py (ens_w6 parts, v3-ensemble-probs), plus Release v3-member-probs: each
member's per-patch float16 softmax after its own scale average and before the 1/7 average, re-ordered here to
our patch order by patch_id. The mean of a subset of members is taken in float32 and cast to float16. This does
not give v3-ensemble-probs bit for bit (`check`: 0.38% of the values differ by one float16 step, at most
0.00049; float64, pairwise and float16 averaging all differ the same way, so v3's file was presumably averaged
before the members were cast to float16). Every subset, all 7 included, is therefore made from the member files,
so the comparisons inside K3 use one method; all 7 is compared with v3's file and with the K1-K2 rows and must
agree within 0.001 mIoU.

Options
  alone        argmax of the subset mean, no filter (all 7 = v3 alone)
  combination  (1 - w) ens_w6 + w subset mean, on the 0-255 scale rounded to uint8, then the A6 In situ filter
               with our In situ models' share (K1-K2: the combination's own share breaks the filter at w >= 0.3);
               w in {0.2, 0.3, 0.5}. All 7 at w = 0.2 and 0.5 are compared with the K2 rows in k_cms_filter.npz.
  subsets      all 7; leave one member out (7); one member only (7); the 3 members with the hierarchical loss
               (N11, N8, N12); the other 4 (N1, N5, N4, N6)
Split-half: on the same 20 halves as K1, pick the best of ens_w6 alone and every combination on 14 patients and
score it on the other 15 (gain over ens_w6); the same with the choice limited to all 7 at the three weights.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "k123"))
import k_combo as KC  # noqa: E402
import k_combo2 as KC2  # noqa: E402
from k_combo import E, K, ev, log, mio  # noqa: E402

MD = K / "members"
SPLIT = "validation"
WS = (0.2, 0.3, 0.5)
REF = "ens_w6 alone (filtered)"


def manifest():
    return json.loads((MD / f"v3_member_probs_{SPLIT}_manifest.json").read_text())


def short(name):
    return name.split("_")[0]


def subset_mean(arrs, idx, s):
    m = arrs[idx[0]][s].astype(np.float32)
    for j in idx[1:]:
        m += arrs[j][s]
    return (m / len(idx)).astype(np.float16)


# ---- check -----------------------------------------------------------------------------------------------
def check():
    man = manifest()
    ok = True
    for m in man["members"]:
        h = hashlib.sha256()
        with open(MD / m["file"], "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        good = h.hexdigest() == m["sha256"]
        ok &= good
        log(f"sha256 {short(m['member'])}: {'OK' if good else 'MISMATCH'}")
    ids_m = json.loads((MD / man["patch_ids_file"]).read_text())["patch_ids"]
    ids_v = json.loads((K / "v3" / f"N_final_v3_ensemble_{SPLIT}_patch_ids.json").read_text())["patch_ids"]
    log(f"patch ids identical to v3-ensemble-probs: {ids_m == ids_v} ({len(ids_m)})")
    ok &= ids_m == ids_v
    arrs = [np.load(MD / m["file"], mmap_mode="r") for m in man["members"]]
    v = np.load(K / "v3" / f"N_final_v3_ensemble_{SPLIT}_probs_fp16.npy", mmap_mode="r")
    ok &= all(a.shape == v.shape and a.dtype == np.float16 for a in arrs)
    nd, mx = 0, 0.0
    for i in range(0, len(v), KC.CHUNK):
        s = slice(i, i + KC.CHUNK)
        d = np.abs(subset_mean(arrs, list(range(len(arrs))), s).astype(np.float32) - v[s].astype(np.float32))
        nd, mx = nd + int((d > 0).sum()), max(mx, float(d.max()))
    log(f"mean of 7 (float32 -> float16) vs v3-ensemble-probs: {nd} values differ, max |diff| {mx}")
    (K / "k3_check.txt").write_text(f"sha256 and patch ids ok: {ok}\nmean of 7 vs v3 file: {nd} values differ, "
                                    f"max |diff| {mx}\n")
    if not ok:
        sys.exit("check FAILED")


# ---- data ------------------------------------------------------------------------------------------------
class Data(KC.Data):
    def __init__(self):
        super().__init__(SPLIT, KC.ROOT / "outputs")
        man = manifest()
        self.names = [m["member"] for m in man["members"]]
        self.short = [short(n) for n in self.names]
        self.kevin = {short(m["member"]): m for m in man["members"]}
        meta = json.loads((MD / man["patch_ids_file"]).read_text())
        pos = {p: i for i, p in enumerate(meta["patch_ids"])}
        order = np.array([pos[p] for p in self.ids])
        H, W = self.masks.shape[1:]
        self.M = []
        for m in man["members"]:
            a = np.load(MD / m["file"], mmap_mode="r")
            out = np.empty((self.n, 4, H, W), np.float16)
            for i in range(0, self.n, KC.CHUNK):
                idx = order[i:i + KC.CHUNK]
                srt = np.argsort(idx)
                out[i:i + KC.CHUNK][srt] = a[idx[srt]]
            self.M.append(out)
            log(f"member {short(m['member'])} loaded")
        # ens_w6 (fused, 0-255) and our In situ models' share, once; the parts are not needed after that
        self.W6 = np.empty_like(self.B)
        self.shr = np.empty((self.n, H, W), np.uint8)
        for i in range(0, self.n, KC.CHUNK):
            s = slice(i, i + KC.CHUNK)
            self.W6[s] = KC.w6(self.B[s], self.Ct[s], None)
            self.shr[s] = np.round(np.clip(KC2.share_ours(None, self.Ct[s], None, None), 0, 1) * 255).astype(np.uint8)
        del self.B, self.Ct

    def run(self, idx, w):
        """idx None: ens_w6 alone (filtered). w None: subset alone (argmax, no filter). Else the combination."""
        H, W = self.masks.shape[1:]
        pred = np.empty((self.n, H, W), np.uint8)
        probs = None if w is None else np.empty((self.n, 4, H, W), np.uint8)
        for i in range(0, self.n, KC.CHUNK):
            s = slice(i, i + KC.CHUNK)
            if idx is None:
                p = self.W6[s]
            else:
                v = subset_mean(self.M, idx, s)
                if w is None:
                    pred[s] = v.argmax(1)
                    continue
                p = (1 - w) * self.W6[s] + w * (v.astype(np.float32) * 255.0)
            pu = np.round(p).astype(np.uint8)
            pred[s], probs[s] = pu.argmax(1), pu
        info = None
        if probs is not None:
            pred, info = E.insitu_filter(pred, probs, self.shr, KC2.ZERO, self.ids, KC2.FILTER)
        return ev.per_patch_cm(pred, self.masks), info


# ---- run -------------------------------------------------------------------------------------------------
def run():
    d = Data()
    sh = d.short
    allm = tuple(range(len(sh)))
    hier = tuple(j for j, n in enumerate(d.names) if "_hier" in n)
    other = tuple(j for j in allm if j not in hier)
    HIER, OTHER = f"hierarchical loss ({', '.join(sh[j] for j in hier)})", f"the other {len(other)} ({', '.join(sh[j] for j in other)})"
    subsets = {"all 7": allm}
    subsets.update({f"without {sh[j]}": tuple(k for k in allm if k != j) for j in allm})
    subsets.update({f"only {sh[j]}": (j,) for j in allm})
    subsets.update({HIER: hier, OTHER: other})
    name = lambda sub, w: f"{sub} alone" if w is None else f"{sub} w={w:.2f}"

    CM, INFO = {}, {}

    def get(nm, idx, w):
        if nm not in CM:
            CM[nm], INFO[nm] = d.run(idx, w)
            log(f"{nm}: {mio(CM[nm].sum(0)):.4f} {INFO[nm] or ''}")
        return CM[nm]

    res = {"notes": [], "members": {}, "alone": {}, "combination": {}, "hier_vs_other": {}, "split_half": {}}
    get(REF, None, 0.0)
    want = json.loads((KC.ROOT / "outputs" / "final" / "metrics_validation.json").read_text())
    assert abs(mio(CM[REF].sum(0)) - want["mIoU"]) < 1e-6 and INFO[REF]["dropped"] == want["insitu_filter"]["dropped"]
    for sub, idx in subsets.items():
        get(name(sub, None), idx, None)
    old = np.load(K / "k_cms_filter.npz")

    def against(nm, key):
        a, b = CM[nm], old[key]
        diff_px = int(np.abs(a.sum(0) - b.sum(0)).sum() // 2)
        dm = mio(a.sum(0)) - mio(b.sum(0))
        assert abs(dm) < 1e-3, f"{nm}: {dm:+.6f} mIoU against {key}"
        return f"{nm} {mio(a.sum(0)):.6f} vs {mio(b.sum(0)):.6f} ({dm:+.6f}; confusion-matrix cells moved {diff_px} px)"

    chk = [against(name("all 7", None), "v3_alone")]
    for w in WS:
        for sub, idx in subsets.items():
            get(name(sub, w), idx, w)
    chk += [against(name("all 7", w), f"combination,_filter_on_our_In_situ_models'_share_w={w:.2f}") for w in (0.2, 0.5)]
    res["notes"].append(f"Reproduced: filtered ens_w6 {mio(CM[REF].sum(0)):.6f} = outputs/final (identical). All 7 "
                        "from the member files against v3's file (K1) and the K2 rows: " + "; ".join(chk) + ".")
    for j, s in enumerate(sh):
        k = d.kevin[s]
        got = mio(CM[name(f"only {s}", None)].sum(0))
        res["members"][s] = {"member": d.names[j], "scales": k["scales"], "hier": j in hier, "mIoU": got,
                             "kevin_verified_mIoU": k["verified_miou"]}
    log("all options scored")

    ref = CM[REF]
    for sub in subsets:
        nm = name(sub, None)
        row = KC.summary(d, CM[nm])
        row["vs_ens_w6"] = KC.paired(d, CM[nm], ref)
        if sub != "all 7":
            row["vs_all7"] = KC.paired(d, CM[nm], CM[name("all 7", None)])
        res["alone"][nm] = row
    res["alone"][REF] = KC.summary(d, ref)
    res["alone"][REF]["filter"] = INFO[REF]
    log("alone rows done")
    for w in WS:
        for sub in subsets:
            nm = name(sub, w)
            row = KC.summary(d, CM[nm])
            row["filter"] = INFO[nm]
            row["vs_ens_w6"] = KC.paired(d, CM[nm], ref)
            if sub != "all 7":
                row["vs_all7"] = KC.paired(d, CM[nm], CM[name("all 7", w)])
            res["combination"][nm] = row
        log(f"combination rows w={w:.2f} done")
    for w in (None,) + WS:
        res["hier_vs_other"][name("hier - other", w)] = KC.paired(d, CM[name(HIER, w)], CM[name(OTHER, w)])

    fam = [REF] + [name(sub, w) for w in WS for sub in subsets]
    fam7 = [REF] + [name("all 7", w) for w in WS]
    out = {"all": [], "all7": [], "picked": [], "picked7": []}
    for a, b in KC.halves(d):
        rb = mio(ref[b].sum(0))
        for key, f in (("all", fam), ("all7", fam7)):
            pk = max(f, key=lambda n: mio(CM[n][a].sum(0)))
            out[f"picked{'' if key == 'all' else '7'}"].append(pk)
            out[key].append(mio(CM[pk][b].sum(0)) - rb)
    agg = lambda x: {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)), "ahead": int(np.sum(np.array(x) > 0)),
                     "n": len(x)}
    res["split_half"] = {"pick_among_all_K3_options_minus_ens_w6": agg(out["all"]),
                         "pick_among_all7_weights_minus_ens_w6": agg(out["all7"]),
                         "picked": out["picked"], "picked_all7": out["picked7"], "n_options": len(fam)}
    best = max(fam, key=lambda n: mio(CM[n].sum(0)))
    res["best_on_full_validation"] = {"name": best, "mIoU": mio(CM[best].sum(0))}
    res["notes"].append(f"Best of the {len(fam)} options on all of Validation (in-sample): {best} "
                        f"{mio(CM[best].sum(0)):.4f}.")
    log("split-half done")

    (K / "k3_results.json").write_text(json.dumps(res, indent=2, default=float))
    np.savez_compressed(K / "k3_cms.npz", ids=np.array(d.ids),
                        **{n.replace(" ", "_").replace("/", "-"): c for n, c in CM.items()})
    write_md(res, sh, HIER, OTHER)
    log("done")


def write_md(res, sh, HIER, OTHER):
    L = ["# K3: which v3 members matter (Validation only, no source used)", ""] + [f"- {n}" for n in res["notes"]]
    L += ["", "## Members alone", "",
          "| Member | Scales | Hierarchical loss | mIoU (ours) | mIoU (Kevin's manifest) |", "|---|---|---|---|---|"]
    for s, m in res["members"].items():
        L.append(f"| {m['member']} | {' + '.join(str(x) for x in m['scales'])} | {'yes' if m['hier'] else 'no'} | "
                 f"{m['mIoU']:.4f} | {m['kevin_verified_mIoU']:.4f} |")
    head = ("| Option | mIoU | Other | Invasive | In situ | Normal | IS→Inv | per-ROI mIoU | TCGA mIoU (IS) | "
            "RUMC mIoU (IS) | JB mIoU (IS) | Δ mIoU vs ens_w6 (95% CI) | Δ mIoU vs all 7 (95% CI) | Δ In situ vs all 7 | "
            "Δ Normal vs all 7 |")
    sep = "|" + "---|" * 16

    def line(nm, r):
        v, a = r.get("vs_ens_w6"), r.get("vs_all7")
        return (f"| {nm} | {r['mIoU']:.4f} | " + " | ".join(f"{x:.3f}" for x in r["IoU"]) +
                f" | {r['insitu_as_invasive']:.3f} | {r['roi_mIoU']:.3f} | "
                + " | ".join(f"{r[f'{s}_mIoU']:.3f} ({r[f'{s}_insitu']:.3f})" for s in ("TCGA", "RUMC", "JB"))
                + f" | {KC.fmt_d(v['mIoU']) if v else '–'} | {KC.fmt_d(a['mIoU']) if a else '–'} | "
                + (f"{a['IoU_2']['delta']:+.3f} | {a['IoU_3']['delta']:+.3f} |" if a else "– | – |"))

    L += ["", "## v3 subsets alone (no ens_w6, no filter)", "", head, sep]
    L += [line(n, r) for n, r in res["alone"].items()]
    for w in WS:
        L += ["", f"## Inside the combination, w = {w:.2f} for v3 (filter on our In situ models' share)", "", head, sep]
        L += [line(n, r) for n, r in res["combination"].items() if n.endswith(f"w={w:.2f}")]
    L += ["", "## Leaving one member out: Δ mIoU against all 7 (95% CI)", "",
          "| Left out | Alone | w = 0.20 | w = 0.30 | w = 0.50 |", "|---|---|---|---|---|"]
    for s in sh:
        cells = [KC.fmt_d(res["alone"][f"without {s} alone"]["vs_all7"]["mIoU"])]
        cells += [KC.fmt_d(res["combination"][f"without {s} w={w:.2f}"]["vs_all7"]["mIoU"]) for w in WS]
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    L += ["", f"## {HIER} against {OTHER}", "", "| Setting | Δ mIoU (95% CI) | Δ In situ | Δ Normal | Δ IS→Inv |",
          "|---|---|---|---|---|"]
    for n, v in res["hier_vs_other"].items():
        L.append(f"| {n} | {KC.fmt_d(v['mIoU'])} | {v['IoU_2']['delta']:+.3f} | {v['IoU_3']['delta']:+.3f} | "
                 f"{v['insitu_as_invasive']['delta']:+.3f} |")
    s = res["split_half"]
    L += ["", "## Split-half check (choose on 14 patients, score on the other 15, 20 halves)", "",
          "| Choice | mean gain over ens_w6 | sd | ahead |", "|---|---|---|---|"]
    for k in ("pick_among_all_K3_options_minus_ens_w6", "pick_among_all7_weights_minus_ens_w6"):
        L.append(f"| {k} | {s[k]['mean']:+.4f} | {s[k]['sd']:.4f} | {s[k]['ahead']}/{s[k]['n']} |")
    L += ["", f"Picks per half ({s['n_options']} options): {s['picked']}", "", f"Picks among all 7: {s['picked_all7']}", ""]
    (K / "k3_results.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]]()
