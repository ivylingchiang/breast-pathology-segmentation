"""Week 5 plan (PLAN=w5): more pathology foundation models, and the best one with a bigger view.

Why (12/12): week 4 swapped Phikon-v2 for other pathology foundation models (FMs) on the same
UPerNet and recipe. H-optimus-0 and UNI2-h both reach a 3-seed mean inference mIoU of 0.592
(Phikon-v2 0.515 on the same seeds), mostly from In situ and Normal gland. The user asked to plan
the remaining candidates of the SOTA summary and a bigger field of view for the best FM.

Backbones (configs/base/pfm_<key>.yaml), chosen with W5_MODELS (comma-separated, default all four):
    conch     CONCH          ViT-B/16 image tower of a vision-language model, 90M   CC-BY-NC-ND 4.0, gated
    midnight  Midnight-12k   ViT-g/14 (DINOv2 giant), 1.1B, TCGA slides only        MIT, not gated
    gigapath  Prov-GigaPath  ViT-g tile encoder, 1.1B                               Apache-2.0, gated
    hopt1     H-optimus-1    ViT-g/14, 1.1B                                         CC-BY-NC-ND 4.0, gated (manual)
A backbone whose weights are not in the local Hugging Face cache (access not granted yet) is left
out and logged (key w5_missing). Once `python scripts/download_weights.py --fm-only --fm <key>`
works, restart the runner (finished runs are skipped) and its runs join every stage.
The 1.1B models use H-optimus-0's memory settings (EMA in CPU memory, 2 x 8 images per step).

Stages:
    40, 41, 42  S-small  conch with Phikon-v2's week-2 D configuration, as week 4 (EMA, 512 px,
                         encoder LR 5e-5, 6 epochs; layers and layer decay matched to depth in the
                         yaml), one seed per stage (42, 43, 44); phase 1 predicts with tta
    46, 47, 48  S-large  the same for midnight, gigapath, hopt1 (about 1 h per training)
    43  V        the best FM (below) with a bigger view, seeds 42-44; phase 1 predicts with tta and
                 tta_slide (a 1024 px model needs the 1024 px window):
                   roicrop512  512 px ROI crops: the matched reference for c1024 (week 4's stage 31
                               already trained it for H-optimus-0 under the same names)
                   c1024       1024 px ROI crops at native resolution, batch 8 (week 2's ctx1024).
                               PFM-DenseBench: 1024 px input beats 512 px; In situ needs the duct
                               around the tumour cells, often wider than 512 px (about 250 um).
                   frzad       the whole encoder frozen + the CNN adapter, on the D recipe
                               (DenseBench: the CNN adapter is often the best fine-tuning method,
                               a frozen encoder a good start). Its reference is the S runs.
    44  END      report, then ensemble w5 over the week-2 D members, every week-4 and week-5 run and
                 the 10 best other runs, written to outputs/ens_w5 (not published)
    45  END      scripts/decide_final.py --dry-run: the same two tests as week 4's stage 33, report only;
                 outputs/final is never replaced (Test was run on 12/16; evaluation.md 5.5)

Order (W5_ORDER):
    cheap (default)  S-small, V, then S-large: the costly 1.1B trainings come last, so a full disk
                     or a stop costs the least. V picks among the week-4 FMs and CONCH.
    fm               S-small and S-large first, then V, which can then pick a week-5 FM too.

Best FM for V: the highest 3-seed mean inference mIoU among backbones with all 3 seeds; backbones
within the noise threshold of it (plan_w2.threshold) count as tied, and the smallest encoder of
the tied ones is taken (5.4: no clear difference -> the simpler). On 12/12, H-optimus-0 0.5921 and
UNI2-h 0.5916 tie, so V uses UNI2-h (681M, half H-optimus-0's training time).

Matched references, logged to decisions.md (keys w5_*). Nothing is dropped on them.
    S   each backbone (weeks 4 and 5) vs Phikon-v2's D runs with the same seeds
    V   c1024 vs roicrop512, frzad vs the backbone's S runs

Run names follow week 2: w_<key>_e<epochs>_lr<lr>_<components>[_c1024][_<tag>]_sd<seed>.
Week-5 runs keep final.pt and are predicted from it.

Print a stage:  PLAN=w5 python scripts/plan.py --stage 40 --allow-context
(that writes decisions to outputs/decisions.md, like the runner does).
"""
import copy
import os
import sys

import plan_w2 as w2
import plan_w4 as w4
from plan import MODELS, deep_update, ensemble_cmd, infer_modes, predict_cmd
from plan_w2 import SEEDS, Spec

SMALL = ("conch",)
LARGE = ("midnight", "gigapath", "hopt1")
FMS = SMALL + LARGE
DEFAULT_FMS = ",".join(FMS)
SCREEN_STAGES = {40: (42, SMALL), 41: (43, SMALL), 42: (44, SMALL),
                 46: (42, LARGE), 47: (43, LARGE), 48: (44, LARGE)}  # stage -> (seed, backbones)
VIEW_STAGE = 43
ORDER = os.environ.get("W5_ORDER", "cheap")
if ORDER == "cheap":
    MAIN_STAGES = [40, 41, 42, 43, 46, 47, 48]
    PRIO = {40: "P0", 41: "P0", 42: "P0", 43: "P0", 46: "P1", 47: "P1", 48: "P1"}
elif ORDER == "fm":
    MAIN_STAGES = [40, 41, 42, 46, 47, 48, 43]
    PRIO = {40: "P0", 41: "P0", 42: "P0", 46: "P0", 47: "P0", 48: "P0", 43: "P1"}
else:
    raise ValueError(f"W5_ORDER must be cheap or fm, got {ORDER!r}")
END_STAGES = [44, 45]
S_MODES = ["tta"]  # as week 4: Phikon-v2's D runs score lower with tta_slide

CKPT = "final"
POOL_OTHERS = 10  # stage 44: this many of the best other runs join the pool
FREEZE_ALL = 10_000  # model.freeze_blocks above the depth: patch embedding, every block, final norm
# Encoder size (millions of parameters), for the tie rule of best_fm.
ENCODER_M = {"hibou": 300, "hopt0": 1100, "uni2h": 681, "vir2": 632,
             "conch": 90, "midnight": 1100, "gigapath": 1100, "hopt1": 1100}

# The weight file each backbone loads (repo as the backbone string spells it); any one cached = available.
WEIGHT_FILES = {
    "conch": ("MahmoodLab/conch", ["pytorch_model.bin"]),
    "midnight": ("kaiko-ai/midnight", ["model.safetensors", "pytorch_model.bin"]),
    "gigapath": ("prov-gigapath/prov-gigapath", ["model.safetensors", "pytorch_model.bin"]),
    "hopt1": ("bioptimus/H-optimus-1", ["model.safetensors", "pytorch_model.bin"]),
}


def requested():
    keys = [k.strip() for k in os.environ.get("W5_MODELS", DEFAULT_FMS).split(",") if k.strip()]
    bad = [k for k in keys if k not in FMS]
    if bad:
        raise ValueError(f"W5_MODELS: unknown {bad}; choose from {list(FMS)}")
    return [k for k in FMS if k in keys]


def cached(key):
    """True when the backbone's weights are in the local Hugging Face cache."""
    from huggingface_hub import try_to_load_from_cache

    repo, files = WEIGHT_FILES[key]
    return any(isinstance(try_to_load_from_cache(repo, f), str) for f in files)


def models(ctx, log=True):
    """Requested week-5 backbones whose weights are cached (the others are logged)."""
    keys = requested()
    got = [k for k in keys if cached(k)]
    missing = [k for k in keys if k not in got]
    if missing and log:
        ctx.log("w5_missing", f"not in the Hugging Face cache, left out for now: {missing} "
                              f"(accept the terms, then scripts/download_weights.py --fm-only --fm {' '.join(missing)})")
    return got


# --- specs ---------------------------------------------------------------------------------

def screen_spec(ctx, model):
    """Phikon-v2's week-2 D configuration on another backbone (the same as week 4's S)."""
    return w4.screen_spec(ctx, model)


def view_specs(ctx, model):
    """{option: Spec} of stage V on `model`."""
    d = screen_spec(ctx, model)
    pfm = w2.c_options(ctx, "pfm")
    opts = {"roicrop512": w4._swap(pfm["roicrop512"], model)}
    if "ctx1024" in pfm:  # needs ALLOW_ROI_CONTEXT=1
        opts["c1024"] = w4._swap(pfm["ctx1024"], model)
    # Nothing in the encoder needs gradients, so checkpointing would only recompute.
    frz = {"model": {"freeze_blocks": FREEZE_ALL, "grad_checkpointing": False}}
    opts["frzad"] = Spec(model, sorted(set(d.comps) | {"adapter"}), xtag="frz",
                         extra=deep_update(copy.deepcopy(d.extra), frz))
    return opts


# --- scores and report ---------------------------------------------------------------------

def screen_scores(ctx, log_missing=False):
    """{backbone: (3-seed mean inference mIoU, n seeds)} over weeks 4 and 5."""
    _, st = w4.reference(ctx)
    keys = list(w4.FMS) + models(ctx, log=log_missing)
    return {m: w4._mean(ctx, screen_spec(ctx, m).names(st), "mIoU") for m in keys}


def best_fm(ctx, log=True):
    """Best backbone for V: highest 3-seed mean; ties (within the threshold) go to the smallest encoder."""
    scores = {m: v for m, v in screen_scores(ctx).items() if v[0] is not None}
    if not scores:
        return None
    full = {m: v for m, v in scores.items() if v[1] >= len(SEEDS)}
    pool = full or scores
    top = max(v[0] for v in pool.values())
    thr = w2.threshold(ctx)
    tied = [m for m, v in pool.items() if v[0] >= top - thr]
    best = min(tied, key=lambda m: (ENCODER_M.get(m, 1e9), -pool[m][0]))
    if log:
        ctx.log("w5_best", f"backbone for V = {best} (tied within {thr:.4f}: {tied}; smallest encoder; "
                           f"{'3 seeds' if full else 'fewer than 3 seeds'}); "
                           + ", ".join(f"{m} {v[0]:.4f} (n={v[1]})" for m, v in scores.items()))
    return best


def week5_names(ctx):
    _, st = w4.reference(ctx)
    names = []
    for m in models(ctx, log=False):
        names += screen_spec(ctx, m).names(st)
    best = best_fm(ctx, log=False)
    if best:
        for spec in view_specs(ctx, best).values():
            names += spec.names(st)
    return names


def report(ctx):
    ref, st = w4.reference(ctx)
    groups = {"phikon-v2": ref.names(st)}
    groups.update({m: screen_spec(ctx, m).names(st) for m in list(w4.FMS) + models(ctx, log=False)})
    w4.compare(ctx, "w5_screen", groups, "phikon-v2")
    best = best_fm(ctx)
    if best:
        v = view_specs(ctx, best)
        s_names = screen_spec(ctx, best).names(st)
        if "c1024" in v:
            w4.compare(ctx, "w5_view_c1024", {f"{best} roicrop512": v["roicrop512"].names(st),
                                              f"{best} c1024": v["c1024"].names(st)}, f"{best} roicrop512")
        w4.compare(ctx, "w5_view_frzad", {f"{best} S": s_names, f"{best} frzad": v["frzad"].names(st)},
                   f"{best} S")


# --- run builders ----------------------------------------------------------------------------

def predict(run, mode, stage, ctx):
    # Inference speed per pixel does not depend on the training crop; the adapter adds under 2%.
    fam = run["family"].replace("_1024", "").replace("_adapter", "")
    return predict_cmd(run["name"], mode, stage, run["priority"], ctx, fam, phase=1, ckpt=CKPT)


def stage_runs(stage, ctx):
    runs = []
    _, st = w4.reference(ctx)
    if stage in SCREEN_STAGES:  # S, one seed
        seed, group = SCREEN_STAGES[stage]
        keys = [m for m in models(ctx) if m in group]
        trains = [screen_spec(ctx, m).run(ctx, stage, PRIO[stage], st, seed) for m in keys]
        runs += trains + [predict(r, mode, stage, ctx) for r in trains for mode in S_MODES]
    elif stage == VIEW_STAGE:  # V
        best = best_fm(ctx)
        if best is None:
            ctx.log("w5_view", "no inference results of any week-4/5 backbone yet; stage 43 has no runs")
        else:
            trains = [spec.run(ctx, stage, PRIO[stage], st, s) for s in SEEDS
                      for spec in view_specs(ctx, best).values()]
            runs += trains + [predict(r, mode, stage, ctx) for r in trains for mode in infer_modes(ctx)]
    elif stage == 44:  # END
        report(ctx)
        scored = {p.parent.name: w2.infer_score(ctx, p.parent.name) or 0.0
                  for p in ctx.out_root.glob("w_*/probs_validation_*.npy")}
        d = [n for n in w2.d_members(ctx) if n in scored]
        new = [n for n in w4.week4_names(ctx) + week5_names(ctx) if n in scored and n not in d]
        new = list(dict.fromkeys(new))
        rest = sorted((n for n in scored if n not in d and n not in new), key=scored.get, reverse=True)
        if new:
            r = ensemble_cmd("w5", d + new + rest[:POOL_OTHERS], infer_modes(ctx), 44, "END", ctx)
            del r["publish"]  # never published; stage 45 only compares (--dry-run)
            runs.append(r)
        else:
            ctx.log("w5_ensemble", "no week-4/5 run has Validation probabilities; ensemble w5 skipped")
    elif stage == 45:  # END: replace outputs/final only if ens_w5 is clearly better
        ens = ctx.out_root / "ens_w5"
        if (ens / "ensemble.json").exists() and not ctx.smoke:
            out = ctx.out_root / "decide_w5"
            runs.append({"name": "decide_final_w5", "stage": 45, "priority": "END", "kind": "cmd",
                         "argv": [sys.executable, "scripts/decide_final.py", "--candidate", str(ens),
                                  "--tag", "w5", "--out-dir", str(out), "--dry-run"],
                         "marker": str(out / "decision.json"), "family": "decide", "phase": 0,
                         "needs_file": str(ens / "ensemble.json")})
    assert all(m in MODELS for m in FMS)
    return w2._dedupe(runs)
