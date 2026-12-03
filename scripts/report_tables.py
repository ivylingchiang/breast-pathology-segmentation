"""Markdown tables for the report (dev/EXPERIMENT_PLAN.md §4), from finished runs.

Usage:
    python scripts/report_tables.py [--root outputs] [--out outputs/final/report_tables.md]

T1 architectures under the baseline recipe; T2 single-change screening;
T3 leave-one-out ablation; T4 final model build-up; T5 per-source scores.
Scores are Validation. "Stable" = mean mIoU over the last 20% of evaluations.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLS = ["Other", "Invasive", "In situ", "Normal"]


def load(root, name, fname="summary.json"):
    p = Path(root) / name / fname
    return json.loads(p.read_text()) if p.exists() else None


def fmt(v, d=4):
    return "—" if v is None else f"{v:.{d}f}"


def row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def header(cols, align=None):
    align = align or ["---"] + ["--:"] * (len(cols) - 1)
    return [row(cols), "|" + "|".join(align) + "|"]


def t1(root):
    lines = ["## T1 Architectures (baseline recipe: 10 epochs, CE, flips/rot90; best epoch)", ""]
    lines += header(["Model", "mIoU"] + [f"IoU {c}" for c in CLS])
    entries = [("B1 U-Net R34", "b1_unet_r34", "best_metrics.json"),
               ("B2 DeepLabV3+ R34", "b2_deeplabv3plus_r34", "best_metrics.json"),
               ("B3 SegFormer MiT-B2", "b3_segformer_mitb2", "best_metrics.json"),
               ("CNX UPerNet ConvNeXt-S", "t1_cnx_r0_sd42", "best_metrics.json"),
               ("PFM Phikon-v2 + UPerNet", "t1_pfm_r0_sd42", "best_metrics.json")]
    for label, run, f in entries:
        m = load(root, run, f)
        lines.append(row([label, fmt(m and m["mIoU"])] + [fmt(m and m[f"IoU_{c}"], 3) for c in range(4)]))
    seeds = [load(root, f"t1_sf2_r0_sd{s}") for s in (42, 43, 44)]
    vals = [s["stable_mIoU"] for s in seeds if s]
    if len(vals) >= 2:
        lines += ["", f"Seed noise (B3 recipe, {len(vals)} seeds): stable mIoU {np.mean(vals):.4f} ± "
                      f"{np.std(vals, ddof=1):.4f}."]
    return lines


def t2(root):
    lines = ["## T2 Single changes on top of the long recipe (stable mIoU, Δ vs base)", ""]
    lines += header(["Change", "CNX", "Δ", "PFM", "Δ"])
    comps = ["base", "samp", "lovasz", "dice", "wce", "hed", "geo", "roicrop", "ls", "adapter"]
    base = {m: (load(root, f"t2_{m}_base_sd42") or {}).get("stable_mIoU") for m in ("cnx", "pfm")}
    for c in comps:
        cells = [c]
        for m in ("cnx", "pfm"):
            s = load(root, f"t2_{m}_{c}_sd42")
            v = s and s["stable_mIoU"]
            d = None if (v is None or base[m] is None or c == "base") else v - base[m]
            cells += [fmt(v), "" if d is None else f"{d:+.4f}"]
        lines.append(row(cells))
    return lines


def t3(root):
    out = []
    for m in ("cnx", "pfm"):
        full = [load(root, f"t3_{m}_full_sd{s}") for s in (42, 43)]
        fv = [f["stable_mIoU"] for f in full if f]
        if not fv:
            continue
        ref = float(np.mean(fv))
        out += [f"## T3 Leave-one-out, {m.upper()} (FULL = {ref:.4f}, mean of {len(fv)} seeds)", ""]
        out += header(["Removed", "Stable mIoU", "Δ vs FULL"] + [f"IoU {c}" for c in CLS])
        comps = ["roicrop", "samp", "lovasz", "hed", "geo", "ls", "ema"] + (["adapter"] if m == "pfm" else [])
        for c in comps:
            runs = [load(root, f"t3_{m}_full-{c}_sd{s}") for s in (42, 43)]
            runs = [r for r in runs if r]
            if not runs:
                continue
            v = float(np.mean([r["stable_mIoU"] for r in runs]))
            per = [float(np.mean([r[f"stable_IoU_{k}"] for r in runs])) for k in range(4)]
            out.append(row([f"− {c} ({len(runs)} seed{'s' if len(runs) > 1 else ''})", fmt(v), f"{v - ref:+.4f}"]
                           + [fmt(p, 3) for p in per]))
        out.append("")
    return out


def t4(root):
    lines = ["## T4 Final model build-up (Validation)", ""]
    lines += header(["Step", "mIoU"] + [f"IoU {c}" for c in CLS])
    for m in ("cnx", "pfm"):
        finals = [load(root, f"t5_{m}_final_sd{s}") for s in (42, 43, 44)]
        finals = [f for f in finals if f]
        if not finals:
            continue
        best = max(finals, key=lambda f: f["stable_mIoU"])
        b = load(root, best["name"], "best_metrics.json")
        lines.append(row([f"{best['name']} (single, plain)", fmt(b["mIoU"])] +
                         [fmt(b[f"IoU_{c}"], 3) for c in range(4)]))
        for mode in ("tta", "tta_slide"):
            mm = load(root, best["name"], f"metrics_validation_{mode}.json")
            if mm:
                lines.append(row([f"  + {mode}", fmt(mm["mIoU"])] + [fmt(mm[f"IoU_{c}"], 3) for c in range(4)]))
    for tag in ("a", "b"):
        e = load(root, f"ens_{tag}", "ensemble.json")
        if e:
            v = e["validation"]
            lines.append(row([f"ensemble {tag} ({len(e['members'])} members, bias "
                              f"{'kept' if e.get('bias_kept') else 'dropped'})", fmt(v["mIoU"])] +
                             [fmt(v[f"IoU_{c}"], 3) for c in range(4)]))
    for s in (42, 43):
        k = load(root, f"t7_cnx_kd_sd{s}", "best_metrics.json")
        if k:
            lines.append(row([f"t7_cnx_kd_sd{s} (distilled, single)", fmt(k["mIoU"])] +
                             [fmt(k[f"IoU_{c}"], 3) for c in range(4)]))
    return lines


def t5(root):
    m = load(root, "final", "metrics_validation.json")
    if not m:
        return []
    lines = ["## T5 Final ensemble per source (Validation)", ""]
    lines += header(["Source", "mIoU"] + [f"IoU {c}" for c in CLS])
    for s, v in m["per_source"].items():
        lines.append(row([s, fmt(v["mIoU"])] + [fmt(v[f"IoU_{c}"], 3) for c in range(4)]))
    ci = m.get("bootstrap_95ci", {})
    if ci:
        lines += ["", "Patient bootstrap 95% CI: " + ", ".join(
            f"{k} {v[0]:.3f}–{v[1]:.3f}" for k, v in ci.items())]
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT / "outputs"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out = Path(args.out) if args.out else Path(args.root) / "final" / "report_tables.md"
    parts = []
    for f in (t1, t2, t3, t4, t5):
        parts += f(args.root) + [""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
