"""One table of the baseline modifications M1-M3 across the U-Net, DeepLabV3+ and SegFormer tracks (Validation).

The course asks for one baseline and at least two modifications, compared on Validation (slides p.9 and p.12).
Each track scored its runs with scripts/evaluate.py under the same protocol (issue #5): best.pt, plain inference,
pooled 4-class mIoU over Validation, 3 seeds, each modification against its own baseline trained the same way.
This script only reads those JSON files and runs no model:

    docs/tracks/b1_tables/evaluation_validation.json   B1 U-Net R34 (b1-experiments), baseline u0
    docs/tracks/b2_tables/evaluation_validation.json   B2 DeepLabV3+ R34 (b2-experiments), baseline b2_base
    docs/tracks/b3_tables/evaluation_validation.json   B3 SegFormer MiT-B2 (exp/b3-mods-v2), baseline v2_b3

Per modification: 3-seed mean (sd) of pooled mIoU and per-class IoU; delta = mean over seeds of evaluate.py's paired
patient-bootstrap delta against the mean of the 3 baseline seeds; how many seeds have a 95% CI above 0; and whether
the delta reaches 0.0134, the threshold for 3-seed means (docs/evaluation.md, Section 5.4).

    python scripts/ablation_table.py      # writes results/ablation/ablation_m1_m3.{md,json}, docs/figures/ablation_m1_m3.png
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ablation"
FIG = ROOT / "docs" / "figures" / "ablation_m1_m3.png"
THRESHOLD = 0.0134

TRACKS = [
    {"track": "B1 U-Net R34", "branch": "b1-experiments", "json": "docs/tracks/b1_tables/evaluation_validation.json",
     "baseline": "u0 (30 epochs, CE)",
     "configs": {"uc2": "M1 + M2 + M3 (sampling, CE + Dice, HED + colour)"}},
    {"track": "B2 DeepLabV3+ R34", "branch": "b2-experiments", "json": "docs/tracks/b2_tables/evaluation_validation.json",
     "baseline": "b2_base",
     "configs": {"b2_m1_samp": "M1 class-aware sampling", "b2_m2_dice": "M2 CE + Dice",
                 "b2_m3_hed": "M3 HED + colour augmentation", "b2_m13_samp_hed": "M1 + M3",
                 "b2_m13_dice": "M1 + M2 + M3"}},
    {"track": "B3 SegFormer MiT-B2", "branch": "exp/b3-mods-v2", "json": "docs/tracks/b3_tables/evaluation_validation.json",
     "baseline": "v2_b3",
     "configs": {"v2_b3_m1_sampling": "M1 class-aware sampling", "v2_b3_m2_ce_dice": "M2 CE + Dice",
                 "v2_b3_m3_hed": "M3 HED augmentation", "v2_b3_m2m3_ce_dice_hed": "M2 + M3",
                 "v2_b3_m1m3_sampling_hed": "M1 + M3",
                 "v2_b3_m1m3_b2recipe": "M1 + M3, B2 settings"}},
]


def run_name(path):
    m = re.search(r"([^/\\]+)[/\\]pred_validation_plain", path)
    return m.group(1) if m else Path(path).name


def config_of(run):
    return re.sub(r"_sd\d+$", "", run)


def summarise(track):
    d = json.loads((ROOT / track["json"]).read_text(encoding="utf-8"))
    by_cfg = {}
    for src, met in d["sources"].items():
        by_cfg.setdefault(config_of(run_name(src)), []).append((src, met))
    base_runs = [run_name(p) for p in d["baseline"]]
    # The baseline value evaluate.py compares with: every source's mIoU minus its delta.
    base = [met["mIoU"] - d["deltas"][src]["mIoU"]["delta"] for src, met in d["sources"].items() if src in d["deltas"]]
    rows = []
    for cfg, label in track["configs"].items():
        seeds = by_cfg.get(cfg, [])
        if not seeds:
            continue
        miou = [m["mIoU"] for _, m in seeds]
        deltas = [d["deltas"][s]["mIoU"] for s, _ in seeds]
        rows.append({
            "config": cfg, "modification": label, "seeds": [run_name(s) for s, _ in seeds],
            "mIoU": float(np.mean(miou)), "mIoU_sd": float(np.std(miou, ddof=1)) if len(miou) > 1 else 0.0,
            **{f"IoU_{c}": float(np.mean([m[f"IoU_{c}"] for _, m in seeds])) for c in range(4)},
            "delta": float(np.mean([x["delta"] for x in deltas])),
            "delta_per_seed": [float(x["delta"]) for x in deltas],
            "seeds_ci_above_0": int(sum(x["ci95"][0] > 0 for x in deltas)),
            "passes_threshold": bool(np.mean([x["delta"] for x in deltas]) >= THRESHOLD),
        })
    base_src = [(s, m) for s, m in d["sources"].items() if run_name(s) in base_runs]
    return {"track": track["track"], "branch": track["branch"], "json": track["json"], "baseline": track["baseline"],
            "baseline_runs": base_runs, "baseline_mIoU": float(np.mean(base)),
            "baseline_IoU": {f"IoU_{c}": float(np.mean([m[f"IoU_{c}"] for _, m in base_src])) for c in range(4)}
            if base_src else None,
            "rows": rows}


def markdown(tracks):
    lines = ["| Track (branch) | Change against its own baseline | Seeds | mIoU (sd) | Δ mIoU vs baseline | Seeds with CI > 0 "
             "| ≥ 0.0134? | Other | Invasive | In situ | Normal gland |",
             "|---|---|--:|--:|--:|--:|:-:|--:|--:|--:|--:|"]
    for t in tracks:
        b = t["baseline_IoU"]
        biou = " | ".join(f"{b[f'IoU_{c}']:.3f}" for c in range(4)) if b else "– | – | – | –"
        lines.append(f"| **{t['track']}** (`{t['branch']}`) | baseline `{t['baseline']}` | {len(t['baseline_runs'])} "
                     f"| {t['baseline_mIoU']:.3f} | | | | {biou} |")
        for r in t["rows"]:
            iou = " | ".join(f"{r[f'IoU_{c}']:.3f}" for c in range(4))
            lines.append(f"| | {r['modification']} (`{r['config']}`) | {len(r['seeds'])} | {r['mIoU']:.3f} ({r['mIoU_sd']:.3f}) "
                         f"| {r['delta']:+.3f} | {r['seeds_ci_above_0']} of {len(r['seeds'])} "
                         f"| {'yes' if r['passes_threshold'] else 'no'} | {iou} |")
    return "\n".join(lines)


def figure(tracks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [(t["track"].split()[0], r) for t in tracks for r in t["rows"]]
    fig, ax = plt.subplots(figsize=(8.4, 0.42 * len(rows) + 1.3), dpi=150)
    colours = {"B1": "#2a78b5", "B2": "#7a5195", "B3": "#d1495b"}
    for i, (tr, r) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, r["delta"], color=colours.get(tr, "#888"), alpha=0.85, height=0.62)
        ax.scatter(r["delta_per_seed"], [y] * len(r["delta_per_seed"]), color="#222", s=10, zorder=3)
    ax.axvline(0, color="#555", lw=0.8)
    ax.axvline(THRESHOLD, color="#555", lw=0.8, ls="--")
    ax.text(THRESHOLD, len(rows) - 0.35, " 0.0134 (3-seed threshold)", fontsize=7.5, color="#444", va="bottom")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{tr}: {r['modification']}" for tr, r in rows][::-1], fontsize=8)
    ax.set_xlabel("Δ pooled mIoU vs the track's own baseline\n(Validation, best.pt, plain; bar = 3-seed mean, dots = seeds)",
                  fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG)


def main():
    tracks = [summarise(t) for t in TRACKS]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ablation_m1_m3.json").write_text(json.dumps(tracks, indent=1), encoding="utf-8")
    md = markdown(tracks)
    (OUT / "ablation_m1_m3.md").write_text(
        "# M1-M3 on the three baselines (Validation, best.pt, plain, 3 seeds)\n\n"
        "Written by `scripts/ablation_table.py` from each track's `evaluate.py` JSON.\n\n" + md + "\n", encoding="utf-8")
    figure(tracks)
    print(md)


if __name__ == "__main__":
    main()
