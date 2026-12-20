"""b1's data-side changes on UNI2-h: Validation only, CPU, reads outputs/ (writes only ~/b1_check).

Run from the live repo root:
    .venv/bin/python ~/b1_check/compare_b1.py extract RUN   per-patch confusion matrices of RUN's saved
                                                             tta probs -> ~/b1_check/cms/RUN.npz
    .venv/bin/python ~/b1_check/compare_b1.py report        -> ~/b1_check/b1_results.{md,json}

Same comparison as ~/w6/compare_w6.py part 1: single models, tta, no bias, 3 seeds per recipe,
each recipe against the same recipe without the change (w_uni2h_e6_lr5e-05_base, seeds 42-44):
difference of 3-seed means with a patient bootstrap of that difference (both sides recomputed on
the same resampled patients). Rule for calling a change better (week 2): mean gain > 0.0134.
Per-source deltas are added because b1's reason for HED/colour is the TCGA stain shift.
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

OUT, B1 = ROOT / "outputs", Path.home() / "b1_check"
CMS = B1 / "cms"
CHUNK, N_BOOT, THRESH = 32, 2000, 0.0134
SEEDS = (42, 43, 44)
CONTROL = "UNI2-h 512 base (control = ens_w4 recipe)"
GROUPS = {
    CONTROL: "w_uni2h_e6_lr5e-05_base_sd{}",
    "+ HED + colour (b1 ud4 augs)": "b1d_uni2h_e6_lr5e-05_hed_sd{}",
    "+ sampler 6/12 (b1 ud2)": "b1d_uni2h_e6_lr5e-05_samp612_sd{}",
    "+ sampler 6/12 + HED + colour (b1 ud4)": "b1d_uni2h_e6_lr5e-05_samp612+hed_sd{}",
    "+ geo (b1 ud5's addition)": "b1d_uni2h_e6_lr5e-05_geo_sd{}",
}
SRC_KEYS = ("mIoU", "IoU_2", "IoU_3")
t0 = time.time()
masks, ds = load_masks(E.DATA_ROOT, "validation")
patients, sources = np.asarray(ds.patients), np.asarray(ds.sources)
ids = np.asarray([str(i) for i in ds.ids])
uniq = np.array(sorted(set(patients.tolist())))
srcs = sorted(set(sources.tolist()))
pat_src = []
for p in uniq:
    s = set(sources[patients == p].tolist())
    assert len(s) == 1, f"patient {p} spans sources {s}"
    pat_src.append(s.pop())
pat_src = np.array(pat_src)


def extract(run):
    probs = np.load(OUT / run / "probs_validation_tta.npy", mmap_mode="r")
    assert len(probs) == len(masks), (len(probs), len(masks))
    pred = np.empty((len(probs), *probs.shape[2:]), dtype=np.uint8)
    for i in range(0, len(probs), CHUNK):
        pred[i:i + CHUNK] = np.asarray(probs[i:i + CHUNK]).argmax(1)
    cms = ev.per_patch_cm(pred, masks)
    miou = ev.panel_from_cm(cms.sum(0))["mIoU"]
    ref = json.loads((OUT / run / "metrics_validation_tta.json").read_text()).get("mIoU")
    if ref is not None and abs(miou - ref) > 1e-4:
        sys.exit(f"{run}: CM mIoU {miou:.5f} != metrics_validation_tta.json {ref:.5f}")
    CMS.mkdir(exist_ok=True)
    np.savez_compressed(CMS / f"{run}.npz", cm=cms, ids=ids)
    print(f"{run}: mIoU {miou:.4f} (matches saved metrics) | {time.time() - t0:.0f}s")


def load_cms(run):
    f = CMS / f"{run}.npz"
    if not f.exists() and (OUT / run / "probs_validation_tta.npy").exists():
        extract(run)  # controls: their probs stay where they are
    if not f.exists():
        return None
    z = np.load(f)
    assert (z["ids"] == ids).all(), f"{run}: patch order differs"
    return z["cm"]


def scores_idx(per, idx, psrc):
    """per: per-patient CMs (P, 4, 4); idx: resampled patient indices (with repeats)."""
    cm = per[idx].sum(0)
    m = ev.panel_from_cm(cm)
    out = {k: m[k] for k in ("mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3")}
    out["insitu_as_invasive"] = cm[2, 1] / max(cm[2].sum(), 1)
    for s in srcs:
        sel = idx[psrc[idx] == s]
        ms = ev.panel_from_cm(per[sel].sum(0)) if len(sel) else {k: np.nan for k in SRC_KEYS}
        for k in SRC_KEYS:
            out[f"{s}_{k}"] = ms[k]
    return out


def per_patient(cms):
    return np.stack([cms[patients == p].sum(0) for p in uniq])


def report():
    runs, single = {}, {}
    for g, pat in GROUPS.items():
        got = {}
        for s in SEEDS:
            c = load_cms(pat.format(s))
            if c is not None:
                got[pat.format(s)] = per_patient(c)
        if got:
            runs[g] = got
    allidx = np.arange(len(uniq))
    for g, got in runs.items():
        rows = {r: scores_idx(p, allidx, pat_src) for r, p in got.items()}
        keys = list(next(iter(rows.values())))
        mean = {k: float(np.nanmean([x[k] for x in rows.values()])) for k in keys}
        sd = float(np.std([x["mIoU"] for x in rows.values()], ddof=1)) if len(rows) > 1 else None
        single[g] = {"n": len(rows), "mean": mean, "mIoU_sd": sd,
                     "runs": {r: {k: float(v) for k, v in x.items()} for r, x in rows.items()}}
        print(f"{g}: {mean['mIoU']:.4f} over {len(rows)} | {time.time() - t0:.0f}s", flush=True)
    deltas = {}
    if CONTROL in runs:
        pb = list(runs[CONTROL].values())
        rng_seed = 0
        for g, got in runs.items():
            if g == CONTROL:
                continue
            pa = list(got.values())
            keys = list(single[g]["mean"])

            def diff(idx):
                a = [scores_idx(p, idx, pat_src) for p in pa]
                b = [scores_idx(p, idx, pat_src) for p in pb]
                return np.array([np.nanmean([x[k] for x in a]) - np.nanmean([x[k] for x in b]) for k in keys])

            full = diff(allidx)
            rng = np.random.default_rng(rng_seed)
            boot = np.stack([diff(rng.integers(0, len(uniq), len(uniq))) for _ in range(N_BOOT)])
            deltas[g] = {"seeds": [len(pa), len(pb)], **{
                k: {"delta": float(full[i]), "ci95": [float(np.nanpercentile(boot[:, i], 2.5)),
                                                      float(np.nanpercentile(boot[:, i], 97.5))]}
                for i, k in enumerate(keys)}}
            print(f"delta {g}: {full[0]:+.4f} | {time.time() - t0:.0f}s", flush=True)
    (B1 / "b1_results.json").write_text(json.dumps({"single": single, "deltas": deltas}, indent=1, default=float))

    L = ["# b1 data-side changes on UNI2-h (Validation, tta, final.pt, no bias)", "",
         "Each recipe changes only `data.*` against the ens_w4 UNI2-h recipe (`w_uni2h_e6_lr5e-05_base`, same seeds).",
         f"Rule for calling a change better (week 2): 3-seed mean mIoU gain > {THRESH}.", "",
         "## Single models (mean of seeds)", "",
         "| Recipe | seeds | mIoU (sd) | Other | Invasive | In situ | Normal | IS→Inv | "
         + " | ".join(f"{s} mIoU / IS / Normal" for s in srcs) + " |",
         "|---|--:|--:|--:|--:|--:|--:|--:|" + "--:|" * len(srcs)]
    for g, s in single.items():
        m = s["mean"]
        sd = f" ({s['mIoU_sd']:.4f})" if s["mIoU_sd"] is not None else ""
        L.append(f"| {g} | {s['n']} | {m['mIoU']:.4f}{sd} | "
                 + " | ".join(f"{m[f'IoU_{c}']:.3f}" for c in range(4)) + f" | {m['insitu_as_invasive']:.3f} | "
                 + " | ".join(f"{m[f'{x}_mIoU']:.3f} / {m[f'{x}_IoU_2']:.3f} / {m[f'{x}_IoU_3']:.3f}" for x in srcs) + " |")
    L += ["", "Per seed: " + "; ".join(f"{r}: {x['mIoU']:.4f} (IS {x['IoU_2']:.3f}, N {x['IoU_3']:.3f})"
                                        for s in single.values() for r, x in s["runs"].items()), "",
          "## Difference of seed means vs control (patient bootstrap 95% CI)", "",
          "| Recipe | seeds | mIoU | verdict | In situ | Normal | IS→Inv | " + " | ".join(f"{s} mIoU" for s in srcs)
          + " | TCGA Normal | TCGA In situ |",
          "|---|--:|--:|---|--:|--:|--:|" + "--:|" * len(srcs) + "--:|--:|"]
    f = lambda d: f"{d['delta']:+.4f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})"
    for g, d in deltas.items():
        verdict = ("better" if d["mIoU"]["delta"] > THRESH else "within noise") if d["seeds"][0] == 3 else "incomplete"
        L.append(f"| {g} | {d['seeds'][0]} vs {d['seeds'][1]} | {f(d['mIoU'])} | {verdict} | {f(d['IoU_2'])} | "
                 f"{f(d['IoU_3'])} | {f(d['insitu_as_invasive'])} | "
                 + " | ".join(f(d[f"{s}_mIoU"]) for s in srcs)
                 + f" | {f(d['TCGA_IoU_3'])} | {f(d['TCGA_IoU_2'])} |")
    (B1 / "b1_results.md").write_text("\n".join(L) + "\n")
    print("written", B1 / "b1_results.md", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    if sys.argv[1:2] == ["extract"]:
        extract(sys.argv[2])
    elif sys.argv[1:2] == ["report"]:
        report()
    else:
        sys.exit(__doc__)
