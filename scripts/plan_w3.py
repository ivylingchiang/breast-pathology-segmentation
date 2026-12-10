"""Week 3 plan (PLAN=w3): lower-resolution models for In situ, and fine-tuning on upscaled input.

Why (Validation, 12/8): ens_w2a scores In situ IoU 0.19. Half of the In situ pixels are predicted
Invasive and 23% Other, and whole regions are wrong: giving every predicted tumour region a single
label gains only +0.004. HookNet (van Rijthoven et al. 2021) reports DCIS F1 0.47 for a U-Net at
0.5 um/px and 0.79-0.86 at 2-8 um/px. Our ROIs are small (median 1368 x 1223 px, about 0.7 mm), so
the lowest useful resolution is 0.25x (about 2 um/px), which shows most of a ROI in one window.
In HW2 (UAV segmentation), fine-tuning on upscaled input gained +0.02-0.04 (x1.5, then x2).

Stages (the runner does all P0 stages, then END):
    20  L    P0   Phikon-v2 and SegFormer at data.scale 0.5 and 0.25, 3 seeds; phase 1 predicts them
    21  U    P0   the week-2 Phikon-v2 D runs (seeds 42-44) fine-tuned FT_EPOCHS more epochs on x1.5
                  input (768 px crops of 512 native px), and at x1 as the control; phase 1 predicts them
    22  END       ensemble w3 over the week-2 D members, every week-3 run and the 10 best other
                  week-2 runs -> outputs/final, unless its Validation mIoU is below outputs/final's

Matched references, logged to decisions.md (keys w3_*). Nothing is dropped on them: the
ensemble's greedy selection decides which runs are used.
    pfm s0.5 / s0.25   vs week-2 C "roicrop512" (the same ROI crops at 1x) and the D recipe
    sf2 s0.5 / s0.25   vs the week-2 SegFormer D runs (the same recipe at 1x, seeds 42-44)
    pfm up1.5ft3       vs pfm ft3 (the same extra epochs at 1x) and the parent D runs

Run names extend week 2's: w_<model>_e<epochs>_lr<lr>_<components>_<s0.5|s0.25|up1.5ft3|ft3>_sd<seed>.
For the fine-tune runs e/lr name the parent's setting; they train FT_EPOCHS more epochs at half its LR.
Week-3 runs keep final.pt and are predicted from it, like week 2's.

Note on "roicrop" without "samp": plan.compose sets roi_crop_mix {"uniform": 1.0}, but config merging
keeps the default insitu/normal keys, so since week 1 these runs centre crops on uniform : In situ :
Normal gland points at 1 : 0.25 : 0.25 (2/3, 1/6, 1/6), not uniformly. Week 3 keeps that, so its
Phikon-v2 runs stay matched with week 2's roicrop512.

Print a stage:  PLAN=w3 python scripts/plan.py --stage 20 --allow-context
(that writes decisions to outputs/decisions.md, like the runner does).
"""
import copy
import json

import numpy as np

import plan_w2 as w2
from plan import deep_update, ensemble_cmd, infer_modes, predict_cmd
from plan_w2 import SEEDS, Spec, infer_score

MAIN_STAGES = [20, 21]
END_STAGES = [22]

CKPT = "final"
# L: data overrides per tag; crop is in model pixels.
LOWRES = {
    "s0.5": {"scale": 0.5},                  # 512 px show 1024 native px (about 0.5 mm)
    "s0.25": {"scale": 0.25, "crop": 384},   # 384 px show 1536 native px, about a median ROI
}
LOWRES_MODELS = ("pfm", "sf2")
# U: fine-tuning from the week-2 D runs.
FT_EPOCHS = 3
UP = 1.5
UP_EXTRA = {"data": {"scale": UP, "crop": 768}, "train": {"batch_size": 8, "grad_accum": 2}}
POOL_OTHERS = 10  # stage 22: this many of the best other week-2 runs join the pool


# --- specs ---------------------------------------------------------------------------------

def lowres_specs(ctx):
    """{(model, tag): Spec}: each model's week-2 recipe with ROI crops, at a lower resolution."""
    out = {}
    for model in LOWRES_MODELS:
        recipe = w2.pfm_recipe(ctx) if model == "pfm" else w2.BASE[model]
        comps = sorted(set(recipe) | {"roicrop"})  # a 512 px patch has no wider view to shrink
        for tag, data in LOWRES.items():
            out[(model, tag)] = Spec(model, comps, xtag=tag, extra={"data": dict(data)})
    return out


def ft_spec(ctx, up):
    """(parent Spec, its setting, fine-tune Spec) for Phikon-v2; None if the parent cannot be upscaled."""
    parent, st = w2.final_choice(ctx, "pfm"), w2.setting(ctx, "pfm")
    if up != 1 and parent.ctx1024:
        ctx.log("w3_upscale", "the Phikon-v2 D runs train on 1024 px crops; x1.5 fine-tuning skipped")
        return None
    tag = (f"up{up:g}" if up != 1 else "") + f"ft{FT_EPOCHS}"
    extra = copy.deepcopy(parent.extra)
    deep_update(extra, {"train": {"lr": st[0] * 0.5, "epochs": FT_EPOCHS, "warmup_epochs": 0.5}})
    if up != 1:
        deep_update(extra, copy.deepcopy(UP_EXTRA))
    xtag = "_".join(t for t in (parent.xtag, tag) if t)
    return parent, st, Spec("pfm", parent.comps, ctx1024=parent.ctx1024, xtag=xtag, extra=extra)


def ft_run(ctx, up, seed):
    got = ft_spec(ctx, up)
    if got is None:
        return None
    parent, st, spec = got
    pname = parent.name(st, seed)
    r = spec.run(ctx, 21, "P0", st, seed)
    r["raw"]["init_from"] = str(ctx.weights_root / pname / "final.pt")
    r["needs"] = [pname]
    return r


def week3_names(ctx):
    names = []
    for (model, _), spec in lowres_specs(ctx).items():
        names += spec.names(w2.setting(ctx, model))
    for up in (UP, 1):
        got = ft_spec(ctx, up)
        if got:
            names += got[2].names(got[1])
    return names


# --- report --------------------------------------------------------------------------------

def best_metrics(ctx, run):
    """Validation metrics of the run's best inference mode, or None."""
    best = None
    for mode in infer_modes(ctx):
        p = ctx.out_root / run / f"metrics_validation_{mode}.json"
        if p.exists():
            m = json.loads(p.read_text())
            if best is None or m["mIoU"] > best["mIoU"]:
                best = m
    return best


def _group(ctx, names):
    got = [m for m in (best_metrics(ctx, n) for n in names) if m]
    if not got:
        return "no results"
    return (f"mIoU {np.mean([m['mIoU'] for m in got]):.4f}, In situ IoU {np.mean([m['IoU_2'] for m in got]):.4f} "
            f"(n={len(got)})")


def report(ctx):
    """Log 3-seed means (best inference mode) of every week-3 option next to its references."""
    thr = w2.threshold(ctx)
    lows = lowres_specs(ctx)
    for model in LOWRES_MODELS:
        st = w2.setting(ctx, model)
        groups = {"D recipe": w2.final_choice(ctx, model).names(st)}
        if model == "pfm" and "roicrop512" in w2.c_options(ctx, "pfm"):
            groups["roicrop512"] = w2.c_options(ctx, "pfm")["roicrop512"].names(st)
        for tag in LOWRES:
            groups[tag] = lows[(model, tag)].names(st)
        ctx.log(f"w3_lowres_{model}", f"threshold {thr:.4f}; " +
                "; ".join(f"{k}: {_group(ctx, v)}" for k, v in groups.items()))
    got = {up: ft_spec(ctx, up) for up in (UP, 1)}
    if got[1]:
        parent, st, _ = got[1]
        groups = {"parent D": parent.names(st)}
        groups.update({s.label(): s.names(st) for _, _, s in (g for g in got.values() if g)})
        ctx.log("w3_upscale_pfm", f"threshold {thr:.4f}; " +
                "; ".join(f"{k}: {_group(ctx, v)}" for k, v in groups.items()))


# --- run builders ----------------------------------------------------------------------------

def predict(run, mode, stage, ctx):
    return predict_cmd(run["name"], mode, stage, run["priority"], ctx, run["family"], phase=1, ckpt=CKPT)


def stage_runs(stage, ctx):
    runs = []
    modes = infer_modes(ctx)
    if stage == 20:  # L
        lows = lowres_specs(ctx)
        trains = [lows[(m, t)].run(ctx, 20, "P0", w2.setting(ctx, m), s)
                  for s in SEEDS for m in LOWRES_MODELS for t in LOWRES]
        runs += trains + [predict(r, mode, 20, ctx) for r in trains for mode in modes]
    elif stage == 21:  # U
        trains = [r for s in SEEDS for up in (UP, 1) for r in [ft_run(ctx, up, s)] if r]
        runs += trains + [predict(r, mode, 21, ctx) for r in trains for mode in modes]
    elif stage == 22:  # END
        report(ctx)
        scored = {p.parent.name: infer_score(ctx, p.parent.name) or 0.0
                  for p in ctx.out_root.glob("w_*/probs_validation_*.npy")}
        d = [n for n in w2.d_members(ctx) if n in scored]
        new = [n for n in week3_names(ctx) if n in scored and n not in d]
        rest = sorted((n for n in scored if n not in d and n not in new), key=scored.get, reverse=True)
        pool = d + new + rest[:POOL_OTHERS]
        if new:
            r = ensemble_cmd("w3", pool, modes, 22, "END", ctx)
            r["publish_unless_below"] = str(ctx.out_root / "final")  # keep week 2's if it scored higher
            runs.append(r)
        else:
            ctx.log("w3_ensemble", "no week-3 run has Validation probabilities; ensemble w3 skipped")
    return w2._dedupe(runs)
