"""Score predictions with the full metric panel (docs/evaluation.md).

Usage:
    python scripts/evaluate.py outputs/final w_pfm_e6_lr5e-05_base_sd42:tta \
        --baseline t1_sf2_r0_sd42:best t1_sf2_r0_sd43:best t1_sf2_r0_sd44:best
    python scripts/evaluate.py outputs/final --split test --final --baseline ...

A source is one of:
    DIR        a folder of <patch_id>.png predictions, or a folder that holds pred_<split>/
    RUN:MODE   outputs/RUN/probs_<split>_<MODE>.npy (predict.py --save-probs); MODE is
               plain, tta, slide or tta_slide
    RUN:best   outputs/RUN/patch_cm_best.npz, the per-patch confusion matrices of the best
               training epoch. Confusion-matrix and per-unit metrics only (no boundary or lesion
               metrics, which need the predicted pixels). Validation only.

--baseline sources are averaged (for example a baseline's three seeds); each source is compared
with that average by a paired patient bootstrap.

Prints Markdown tables and writes --out (default outputs/evaluation_<split>.json).
Test is protected: --split test needs --final.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import evaluation as ev  # noqa: E402
from src.data import cache_dir, load_manifest, read_ids  # noqa: E402

DATA_ROOT = ROOT / "data" / "TIGER_4class_student"
CLS = ["Other", "Invasive", "In situ", "Normal"]
CI_KEYS = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3", "tumour_Dice", "mIoU_3class"]
DELTA_KEYS = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3", "tumour_Dice", "mIoU_3class", "insitu_as_invasive"]
SOURCE_KEYS = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3", "tumour_Dice"]


def guard_test(split, final):
    if split == "test" and not final:
        sys.exit("Refusing to touch Test without --final. Test is for the single final evaluation only.")


def load_masks(split, ids):
    cached = cache_dir(DATA_ROOT) / f"{split}_masks.npy"
    if cached.exists():
        return np.load(cached, mmap_mode="r")
    from PIL import Image

    d = DATA_ROOT / "patches" / split / "masks"
    return np.stack([np.asarray(Image.open(d / f"{i}.png")) for i in ids])


def load_source(src, split, ids, out_root):
    """Returns (pred or None, per-patch confusion matrices or None)."""
    p = Path(src)
    if p.is_dir():
        from PIL import Image

        d = p / f"pred_{split}" if (p / f"pred_{split}").is_dir() else p
        return np.stack([np.asarray(Image.open(d / f"{i}.png")) for i in ids]), None
    if ":" not in src:
        sys.exit(f"source {src!r} is neither a folder nor RUN:MODE")
    run, mode = src.rsplit(":", 1)
    if mode == "best":
        if split != "validation":
            sys.exit(f"{src}: patch_cm_best.npz exists for Validation only")
        z = np.load(Path(out_root) / run / "patch_cm_best.npz")
        pos = {pid: i for i, pid in enumerate(z["ids"].tolist())}
        missing = [i for i in ids if i not in pos]
        if missing:
            sys.exit(f"{src}: {len(missing)} patches missing from patch_cm_best.npz (smoke run?)")
        return None, z["cm"][[pos[i] for i in ids]].astype(np.int64)
    path = Path(out_root) / run / f"probs_{split}_{mode}.npy"
    if not path.exists():
        sys.exit(f"{src}: {path} not found (run predict.py --save-probs)")
    probs = np.load(path, mmap_mode="r")
    pred = np.empty((len(probs),) + probs.shape[2:], dtype=np.uint8)
    for s in range(0, len(probs), 32):
        pred[s:s + 32] = np.asarray(probs[s:s + 32]).argmax(1)
    return pred, None


def score(pred, cms, masks, man, args):
    """The panel of one source, and its Resampler for the bootstrap."""
    if cms is None:
        cms = ev.per_patch_cm(pred, masks)
    res = ev.panel_from_cm(cms.sum(0))
    regions = None
    if pred is not None and not args.no_regions:
        regions = ev.region_counts_by_roi(pred, masks, man, args.tol, args.min_area, args.cover)
        res["regions"] = ev.summarize_regions(regions[1].sum(0), regions[2].sum(0))
        res["regions"].update({"tol_px": args.tol, "min_area_px": args.min_area, "cover": args.cover})
    rs = ev.Resampler(cms, man, regions)
    keys = CI_KEYS + ev.UNIT_KEYS + (ev.REGION_KEYS if regions is not None else [])
    res["ci95"] = ev.bootstrap_ci_full(rs, keys, n_boot=args.n_boot)
    res["per_roi"] = ev.unit_scores(cms, man["roi_id"])
    res["per_patient"] = ev.unit_scores(cms, man["patient_id"])
    src = man["source"].to_numpy()
    res["per_source"] = {}
    for s in sorted(set(src)):
        m = ev.panel_from_cm(cms[src == s].sum(0))
        res["per_source"][s] = {k: m[k] for k in SOURCE_KEYS}
    return res, rs


def f(v, d=3):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["--:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def flat(res):
    """The scores used for rank agreement, one level deep."""
    out = {k: v for k, v in res.items() if isinstance(v, float)}
    out.update({f"roi_{k}": v for k, v in res["per_roi"].items() if isinstance(v, float)})
    out.update({f"patient_{k}": v for k, v in res["per_patient"].items() if isinstance(v, float)})
    out.update({k: v for k, v in res.get("regions", {}).items() if isinstance(v, float)})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--baseline", nargs="*", default=[])
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--final", action="store_true", help="required for --split test")
    parser.add_argument("--out-root", default=str(ROOT / "outputs"))
    parser.add_argument("--out")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=16.0, help="boundary tolerance in pixels (0.49 um/px)")
    parser.add_argument("--min-area", type=int, default=1000, help="smallest lesion, in pixels")
    parser.add_argument("--cover", type=float, default=0.5, help="share of a lesion that must be hit")
    parser.add_argument("--no-regions", action="store_true", help="skip boundary and lesion metrics")
    args = parser.parse_args()
    guard_test(args.split, args.final)

    ids = read_ids(DATA_ROOT, args.split)
    man = load_manifest(str(DATA_ROOT)).set_index("patch_id").loc[ids].reset_index()
    masks = load_masks(args.split, ids)

    results, rs_of = {}, {}
    for src in dict.fromkeys(args.sources + args.baseline):
        pred, cms = load_source(src, args.split, ids, args.out_root)
        results[src], rs_of[src] = score(pred, cms, masks, man, args)
        print(f"scored {src}", file=sys.stderr, flush=True)

    out = {"split": args.split, "baseline": args.baseline,
           "settings": {"n_boot": args.n_boot, "tol_px": args.tol, "min_area_px": args.min_area,
                        "cover": args.cover},
           "sources": results}

    rows = []
    for s in args.sources + [b for b in args.baseline if b not in args.sources]:
        r = results[s]
        ci = r["ci95"]["mIoU"]
        rows.append([s, f"{f(r['mIoU'])} ({f(ci[0], 2)}–{f(ci[1], 2)})"] + [f(r[f"IoU_{c}"]) for c in range(4)] +
                    [f(r["tumour_Dice"]), f(r["mIoU_3class"]), f(r["insitu_as_invasive"]), f(r["pixel_acc"]),
                     f(r["kappa"])])
    print(f"\n## Pooled pixel metrics ({args.split})\n")
    print(table(["Source", "mIoU (95% CI)"] + [f"IoU {c}" for c in CLS] +
                ["Tumour Dice", "3-class mIoU", "In situ→Inv", "Pixel acc", "Kappa"], rows))

    rows = []
    for s in args.sources + [b for b in args.baseline if b not in args.sources]:
        r = results[s]
        g = r.get("regions", {})
        rows.append([s, f(r["per_roi"]["mIoU"]), f(r["per_roi"]["mIoU_worst10"]), f(r["per_patient"]["mIoU"]),
                     f(r["per_roi"]["IoU_2"]), f(r["per_roi"]["IoU_3"]), f(g.get("mBF")),
                     f(g.get("lesion_F1_2")), f(g.get("lesion_F1_3")), f(r["min_IoU"])])
    print(f"\n## Complementary metrics ({args.split})\n")
    print(table(["Source", "ROI mIoU", "ROI worst 10%", "Patient mIoU", "ROI IoU In situ", "ROI IoU Normal",
                 f"Boundary F1 ({args.tol:g}px)", "Lesion F1 In situ", "Lesion F1 Normal", "Worst class IoU"], rows))

    if args.baseline:
        base = [rs_of[b] for b in args.baseline]
        out["deltas"] = {}
        rows, rows2 = [], []
        for s in args.sources:
            if s in args.baseline:
                continue
            d = ev.paired_bootstrap_full(rs_of[s], base, DELTA_KEYS + ev.UNIT_KEYS + ev.REGION_KEYS,
                                         n_boot=2 * args.n_boot)
            out["deltas"][s] = d

            def cell(k, nd=3):
                if np.isnan(d[k]["delta"]):
                    return "—"
                return f"{d[k]['delta']:+.{nd}f} ({d[k]['ci95'][0]:+.{nd}f} to {d[k]['ci95'][1]:+.{nd}f})"

            rows.append([s, cell("mIoU"), f"{d['mIoU']['frac_not_gain']:.3f}", cell("IoU_2"), cell("IoU_3"),
                         cell("tumour_Dice"), cell("insitu_as_invasive")])
            rows2.append([s, cell("roi_mIoU"), cell("roi_mIoU_worst10"), cell("patient_mIoU"), cell("mBF"),
                          cell("lesion_recall_2"), cell("lesion_recall_3"), cell("found_2", 1), cell("found_3", 1)])
        if rows:
            print(f"\n## Difference from the baseline ({', '.join(args.baseline)}), paired patient bootstrap\n")
            print(table(["Source", "Δ mIoU (95% CI)", "P(Δ≤0)", "Δ IoU In situ", "Δ IoU Normal", "Δ Tumour Dice",
                         "Δ In situ→Inv (lower is better)"], rows))
            print("\n## Complementary metrics: difference from the baseline, paired patient bootstrap\n")
            print(table(["Source", "Δ ROI mIoU", "Δ ROI worst 10%", "Δ Patient mIoU", "Δ Boundary F1",
                         "Δ Lesion recall In situ", "Δ Lesion recall Normal", "Δ In situ regions found",
                         "Δ Normal regions found"], rows2))

    names = list(results)
    if len(names) >= 3:
        fl = [flat(results[n]) for n in names]
        base_rank = [x["mIoU"] for x in fl]
        keys = ["pixel_acc", "kappa", "balanced_acc", "tumour_Dice", "mIoU_3class", "roi_mIoU", "roi_mIoU_worst10",
                "patient_mIoU", "mBF", "lesion_F1_2", "lesion_F1_3", "min_IoU"]
        agree = {k: ev.kendall_tau(base_rank, [x.get(k, float("nan")) for x in fl]) for k in keys}
        out["rank_agreement_with_mIoU"] = agree
        print(f"\n## Rank agreement with mIoU over {len(names)} sources (Kendall tau; 1 = same order)\n")
        print(table(["Metric", "tau"], [[k, f(v, 2)] for k, v in agree.items()]))

    path = Path(args.out) if args.out else Path(args.out_root) / f"evaluation_{args.split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
