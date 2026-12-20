"""Week 4 plan (PLAN=w4): other pathology foundation models in place of Phikon-v2.

Why (12/10): Phikon-v2 + UPerNet is our strongest single model (week-2 D recipe, 3-seed mean
Validation mIoU 0.515; the SegFormer control 0.464), yet no single run beats the control with a
patient-bootstrap CI that excludes 0, and its In situ IoU stays near 0.06. Weeks 1-3 changed the
recipe, the crops and the resolution, never the encoder. This plan swaps the encoder and keeps
everything else.

Backbones (configs/base/pfm_<key>.yaml), chosen with W4_MODELS (comma-separated, default hibou,hopt0):
    hibou   Hibou-L       ViT-L/14, register tokens, 0.3B params   Apache-2.0
    hopt0   H-optimus-0   ViT-g/14, 1.1B params                    Apache-2.0
    uni2h   UNI2-h        ViT-H/14, 8 register tokens              CC-BY-NC-ND 4.0
    vir2    Virchow2      ViT-H/14, 4 register tokens              CC-BY-NC-ND 4.0
All four are gated on Hugging Face. Accept each model's terms with the account whose token is on
the GPU machine, then run `python scripts/download_weights.py --fm <keys>` once with network
access: the runner works offline (HF_HUB_OFFLINE=1).

Stages (the runner does all P0 stages, then P1, then END):
    30, 34, 35  S  P0   each backbone with Phikon-v2's week-2 D configuration (EMA, 512 px,
                  encoder LR 5e-5, 6 epochs; layer decay matched to depth in the yaml), one seed per
                  stage (42, 43, 44); each stage's phase 1 predicts its runs     -> best_fm()
    31  I    P1   the best backbone of S (3-seed mean inference mIoU) with Phikon-v2's two best
                  week-2 C options, roicrop512 and is50, seeds 42-44; phase 1 predicts them
Why one seed per stage (12/12): the GPU came free at 05:56, 6 h before the deadline. With all
12 trainings in one stage, the predictions come after every training, and most trained runs
would have none when the deadline stops the queue. Week-4 runs are predicted with tta only
(W4_MODES): Phikon-v2's D runs score 0.507-0.534 with tta and 0.456-0.479 with tta_slide.
    32  END       ensemble w4 over the week-2 D members, every week-4 run and the 10 best other
                  runs, written to outputs/ens_w4
    33  END       scripts/decide_final.py: ens_w4 replaces outputs/final (the user's ens_w2b) only
                  if it is clearly better: without class bias, the paired patient bootstrap CI of
                  Δ mIoU excludes 0, and its pool also wins when members are re-selected on half
                  the patients and scored on the other half. The user asked on 12/10 to use the
                  week-4 model if it performs better; this is the 5.4 rule for "better".

Matched references, logged to decisions.md (keys w4_*). Nothing is dropped on them.
    S   each backbone vs Phikon-v2's D runs with the same seeds (42-44)
    I   each option vs the same backbone's S runs, and Phikon-v2 with the same option (week 2 C)
A difference counts when it is at least the threshold, the noise of a difference between two
3-seed means (plan_w2.threshold).

Run names follow week 2: w_<key>_e<epochs>_lr<lr>_<components>[_<tag>]_sd<seed>.
Week-4 runs keep final.pt and are predicted from it, like weeks 2 and 3.

Print a stage:  PLAN=w4 python scripts/plan.py --stage 30 --allow-context
(that writes decisions to outputs/decisions.md, like the runner does).
"""
import copy
import json
import os
import sys

import numpy as np

import plan_w2 as w2
from plan import ensemble_cmd, infer_modes, predict_cmd
from plan_w2 import SEEDS, Spec

SCREEN_STAGES = {30: 42, 34: 43, 35: 44}  # stage -> seed of S
MAIN_STAGES = [30, 34, 35, 31]
END_STAGES = [32, 33]
W4_MODES = ["tta"]  # inference modes of week-4 runs; the ensemble skips their missing tta_slide

CKPT = "final"
FMS = ("hibou", "hopt0", "uni2h", "vir2")
DEFAULT_FMS = "hibou,hopt0"
IMPROVE = ("roicrop512", "is50")  # Phikon-v2's two best week-2 C options (0.518, 0.515 vs 0.515)
POOL_OTHERS = 10  # stage 32: this many of the best other runs join the pool


def models():
    """Backbone keys from W4_MODELS."""
    keys = [k.strip() for k in os.environ.get("W4_MODELS", DEFAULT_FMS).split(",") if k.strip()]
    bad = [k for k in keys if k not in FMS]
    if bad:
        raise ValueError(f"W4_MODELS: unknown {bad}; choose from {list(FMS)}")
    return keys


# --- specs ---------------------------------------------------------------------------------

def reference(ctx):
    """Phikon-v2's week-2 D Spec and its (LR, epochs)."""
    return w2.final_choice(ctx, "pfm"), w2.setting(ctx, "pfm")


def _swap(spec, model):
    """The same configuration with another backbone."""
    return Spec(model, spec.comps, ctx1024=spec.ctx1024, xtag=spec.xtag, extra=copy.deepcopy(spec.extra))


def screen_spec(ctx, model):
    return _swap(reference(ctx)[0], model)


def improve_specs(ctx, model):
    """{option: Spec} of the I options on `model`, next to Phikon-v2's {option: Spec}."""
    pfm = w2.c_options(ctx, "pfm")
    opts = {k: pfm[k] for k in IMPROVE if k in pfm}
    return {k: _swap(s, model) for k, s in opts.items()}, opts


def week4_names(ctx):
    _, st = reference(ctx)
    names = []
    for m in models():
        names += screen_spec(ctx, m).names(st)
    best = best_fm(ctx, log=False)
    if best:
        for spec in improve_specs(ctx, best)[0].values():
            names += spec.names(st)
    return names


# --- scores and report ---------------------------------------------------------------------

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


def _mean(ctx, names, key):
    got = [m[key] for m in (best_metrics(ctx, n) for n in names) if m]
    return (float(np.mean(got)), len(got)) if got else (None, 0)


def best_fm(ctx, log=True):
    """S: the backbone with the best 3-seed mean inference mIoU, or None before any result."""
    _, st = reference(ctx)
    scores = {m: _mean(ctx, screen_spec(ctx, m).names(st), "mIoU")[0] for m in models()}
    got = {m: v for m, v in scores.items() if v is not None}
    if not got:
        return None
    best = max(got, key=got.get)
    if log:
        ctx.log("w4_best", f"best new backbone = {best}; 3-seed mean inference mIoU {w2._fmt(scores)}")
    return best


def compare(ctx, key, groups, ref_label):
    """Log each group's 3-seed means (best inference mode) and its difference to the reference."""
    thr = w2.threshold(ctx)
    ref, _ = _mean(ctx, groups[ref_label], "mIoU")
    parts = []
    for label, names in groups.items():
        miou, n = _mean(ctx, names, "mIoU")
        if miou is None:
            parts.append(f"{label}: no results")
            continue
        insitu, _ = _mean(ctx, names, "IoU_2")
        txt = f"{label}: mIoU {miou:.4f}, In situ IoU {insitu:.4f} (n={n})"
        if label != ref_label and ref is not None:
            d = miou - ref
            verdict = "better" if d >= thr else ("worse" if d <= -thr else "within noise")
            txt += f", Δ {d:+.4f} {verdict}"
        parts.append(txt)
    ctx.log(key, f"threshold {thr:.4f}, reference {ref_label}; " + "; ".join(parts))


def report(ctx):
    ref, st = reference(ctx)
    groups = {"phikon-v2": ref.names(st)}
    groups.update({m: screen_spec(ctx, m).names(st) for m in models()})
    compare(ctx, "w4_screen", groups, "phikon-v2")
    best = best_fm(ctx)
    if best:
        mine, pfm = improve_specs(ctx, best)
        for k, spec in mine.items():
            compare(ctx, f"w4_improve_{k}", {f"{best} S": screen_spec(ctx, best).names(st),
                                             f"{best} {k}": spec.names(st),
                                             f"phikon-v2 {k}": pfm[k].names(st)}, f"{best} S")


# --- run builders ----------------------------------------------------------------------------

def predict(run, mode, stage, ctx):
    return predict_cmd(run["name"], mode, stage, run["priority"], ctx, run["family"], phase=1, ckpt=CKPT)


def stage_runs(stage, ctx):
    runs = []
    modes = infer_modes(ctx)
    _, st = reference(ctx)
    if stage in SCREEN_STAGES:  # S, one seed
        trains = [screen_spec(ctx, m).run(ctx, stage, "P0", st, SCREEN_STAGES[stage]) for m in models()]
        runs += trains + [predict(r, mode, stage, ctx) for r in trains for mode in W4_MODES]
    elif stage == 31:  # I
        best = best_fm(ctx)
        if best is None:
            ctx.log("w4_improve", "no stage-30 inference results yet; stage 31 has no runs")
        else:
            trains = [spec.run(ctx, 31, "P1", st, s) for s in SEEDS for spec in improve_specs(ctx, best)[0].values()]
            runs += trains + [predict(r, mode, 31, ctx) for r in trains for mode in W4_MODES]
    elif stage == 32:  # END
        report(ctx)
        scored = {p.parent.name: w2.infer_score(ctx, p.parent.name) or 0.0
                  for p in ctx.out_root.glob("w_*/probs_validation_*.npy")}
        d = [n for n in w2.d_members(ctx) if n in scored]
        new = [n for n in week4_names(ctx) if n in scored and n not in d]
        rest = sorted((n for n in scored if n not in d and n not in new), key=scored.get, reverse=True)
        if new:
            r = ensemble_cmd("w4", d + new + rest[:POOL_OTHERS], modes, 32, "END", ctx)
            del r["publish"]  # stage 33 decides whether it replaces outputs/final
            runs.append(r)
        else:
            ctx.log("w4_ensemble", "no week-4 run has Validation probabilities; ensemble w4 skipped")
    elif stage == 33:  # END: replace outputs/final only if ens_w4 is clearly better
        ens = ctx.out_root / "ens_w4"
        if (ens / "ensemble.json").exists() and not ctx.smoke:
            out = ctx.out_root / "decide_w4"
            runs.append({"name": "decide_final_w4", "stage": 33, "priority": "END", "kind": "cmd",
                         "argv": [sys.executable, "scripts/decide_final.py", "--candidate", str(ens),
                                  "--tag", "w4", "--out-dir", str(out)],
                         "marker": str(out / "decision.json"), "family": "decide", "phase": 0,
                         "needs_file": str(ens / "ensemble.json")})
    return w2._dedupe(runs)
