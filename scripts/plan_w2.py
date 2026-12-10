"""Week 2 plan (PLAN=w2): short training, re-screening on it, ROI context and In situ, final models.

Why: in week 1 (stages 1-9) every model peaked early (Phikon-v2 at epoch 2-8 of 30-45) and then
dropped, so stable mIoU (mean of the last 20% of evaluations) measured how much survived overfitting.
Week 2 first finds a training length per model (A), re-screens the Phikon-v2 components on it (B),
tests 1024 px context and two In situ fixes against matched 512 px runs (C), then trains and
ensembles the final models (D). Every comparison uses the mean of 3 seeds.

Stages (the runner does all P0 stages, then P1, then P2, then END):
    10  A    P0   (encoder LR, epochs) per model                     -> setting()
    11  B    P0   Phikon-v2 components on A's length; phase 1: auto  -> pfm_recipe()
    12  C    P0   context and In situ options; phase 1 predicts them -> final_choice()
    13  D    P0   final models (5 Phikon-v2 seeds, 3 others); phase 1 predicts every member
    14  D    P0   ensemble w2a -> outputs/final
    15  B2   P1   ConvNeXt-S components on A's length (for the report)
    16  E    P2   Phikon-v2 regularisation: drop path, layer decay, frozen blocks
    17  END       ensemble w2b over the top 20 week-2 runs plus the D members -> outputs/final,
                  unless its Validation mIoU is below w2a's

Run names: w_<model>_e<epochs>_lr<lr>_<components>[_c1024][_<extra>]_sd<seed>. A configuration that
two stages need gets the same name, so it trains once.

Week-2 runs keep their last epoch as weights/<run>/final.pt (train.save_final) and are predicted and
ensembled from it: the decisions use end-of-training scores, so the deployed weights match them.
Set CKPT = "best" to use the best Validation epoch instead.

Print a stage:  PLAN=w2 python scripts/plan.py --stage 11 --allow-context
(that writes decisions to outputs/decisions.md, like the runner does).
"""
import copy
import json
import math

import numpy as np

import plan
from plan import FULL_FIXED, deep_update, ensemble_cmd, infer_modes, predict_cmd, train_run

MAIN_STAGES = [10, 11, 12, 13, 14, 15, 16]
END_STAGES = [17]

CKPT = "final"
SEEDS = (42, 43, 44)
D_SEEDS = {"pfm": (42, 43, 44, 45, 46), "cnx": SEEDS, "sf2": SEEDS}
TIE = 0.005  # A: lengths within this of the best count as equal; the shorter one wins

# A: (encoder LR, epochs) options; the first one is used until results exist.
LENGTHS = {
    "pfm": [(5e-5, 10), (5e-5, 6), (5e-5, 15), (1e-4, 10)],
    "cnx": [(5e-5, 25), (5e-5, 15)],
    "sf2": [(1e-4, 25)],
}
# Week-1 final recipes, the starting point of week 2.
BASE = {"pfm": ["ema"], "cnx": ["ema", "lovasz"], "sf2": list(FULL_FIXED)}

# B: components added to the Phikon-v2 base. "full" is week 1's FULL-fixed without geo.
PFM_SCREEN = [["samp"], ["roicrop"], ["roicrop", "samp"], ["lovasz"], ["hed"], ["adapter"],
              ["roicrop", "samp", "lovasz", "hed", "ls", "adapter"]]
# B2: components added to the ConvNeXt-S base (EMA only). ["lovasz"] is A's ConvNeXt run.
CNX_BASE = ["ema"]
CNX_SCREEN = [["samp"], ["roicrop"], ["hed"], ["dice"], ["wce"], ["lovasz"]]

CTX1024 = {"data": {"crop": 1024, "epoch_len": 1792}, "train": {"batch_size": 8}}
INSITU = {
    "is50": {"data": {"roi_crop_mix": {"uniform": 0.25, "insitu": 0.5, "normal": 0.25}}},  # with roicrop
    "isw3": {"loss": {"class_weights": [1.0, 1.0, 3.0, 1.0]}},
}
REG = {
    "dp0.2": {"model": {"drop_path": 0.2}},
    "ld0.75": {"train": {"layer_decay": 0.75}},
    "frz12": {"model": {"freeze_blocks": 12}},
}


class Spec:
    """One training configuration, before the length and seed are chosen."""

    def __init__(self, model, comps, ctx1024=False, xtag="", extra=None):
        self.model, self.comps = model, sorted(set(comps))
        self.ctx1024, self.xtag, self.extra = ctx1024, xtag, extra or {}

    def name(self, setting, seed):
        lr, ep = setting
        rest = [c for c in self.comps if c != "ema"]
        tag = "+".join(rest) or "base"
        if "ema" not in self.comps:
            tag += "+noema"
        parts = [f"w_{self.model}", f"e{ep}", f"lr{lr:g}", tag]
        if self.ctx1024:
            parts.append("c1024")
        if self.xtag:
            parts.append(self.xtag)
        return "_".join(parts) + f"_sd{seed}"

    def names(self, setting, seeds=SEEDS):
        return [self.name(setting, s) for s in seeds]

    def run(self, ctx, stage, prio, setting, seed, phase=0):
        lr, ep = setting
        extra = {"train": {"lr": lr, "epochs": ep, "save_final": True}}
        if self.ctx1024:
            deep_update(extra, copy.deepcopy(CTX1024))
        deep_update(extra, copy.deepcopy(self.extra))
        r = train_run(self.name(setting, seed), stage, prio, self.model, self.comps, ctx, seed=seed,
                      extra=extra)
        r["phase"] = phase
        return r

    def label(self):
        return self.name((0, 0), 0)[len(f"w_{self.model}_e0_lr0_"):-len("_sd0")]


# --- scores and decisions --------------------------------------------------------------

def threshold(ctx):
    """Smallest gain that counts: the noise of a difference between two 3-seed means."""
    return max(0.01, ctx.sigma() * math.sqrt(2 / 3))


def infer_score(ctx, run):
    """Best Validation mIoU over the inference modes predicted for this run (stage C, D)."""
    vals = []
    for mode in infer_modes(ctx):
        p = ctx.out_root / run / f"metrics_validation_{mode}.json"
        if p.exists():
            vals.append(json.loads(p.read_text())["mIoU"])
    return max(vals) if vals else None


def mean_infer(ctx, names):
    vals = [v for v in (infer_score(ctx, n) for n in names) if v is not None]
    return float(np.mean(vals)) if vals else None


def _fmt(scores):
    return {k: (round(v, 4) if v is not None else None) for k, v in scores.items()}


def setting(ctx, model):
    """A: the (LR, epochs) with the best 3-seed mean stable mIoU; the shortest within TIE."""
    opts = LENGTHS[model]
    base = Spec(model, BASE[model])
    scores = {o: ctx.mean_stable(base.names(o)) for o in opts}
    got = {o: v for o, v in scores.items() if v is not None}
    if not got:
        return opts[0]
    top = max(got.values())
    best = min((o for o in got if got[o] >= top - TIE), key=lambda o: (o[1], -got[o]))
    ctx.log(f"w2_length_{model}", f"{model} (LR, epochs) = ({best[0]:g}, {best[1]}); 3-seed mean stable mIoU "
                                  f"{_fmt({f'{o[0]:g}/{o[1]}ep': v for o, v in scores.items()})}")
    return best


def _pick(ctx, key, scores, base_key, what):
    """The highest-scoring option that beats the base option by the threshold, else the base."""
    thr = threshold(ctx)
    base = scores.get(base_key)
    ok = {k: v for k, v in scores.items()
          if k != base_key and v is not None and base is not None and v - base >= thr}
    pick = max(ok, key=ok.get) if ok else base_key
    ctx.log(key, f"{what} = {pick}; threshold {thr:.4f} over {base_key}; {_fmt(scores)}")
    return pick


def pfm_auto(ctx):
    """B phase 1: the base plus every single component that beat it, if that is a new combination."""
    st = setting(ctx, "pfm")
    base = ctx.mean_stable(Spec("pfm", BASE["pfm"]).names(st))
    if base is None:
        return None
    thr = threshold(ctx)
    win = set()
    for add in PFM_SCREEN[:6]:  # single components (and roicrop+samp)
        v = ctx.mean_stable(Spec("pfm", BASE["pfm"] + add).names(st))
        if v is not None and v - base >= thr:
            win |= set(add)
    comps = sorted(set(BASE["pfm"]) | win)
    tested = [sorted(set(BASE["pfm"]) | set(a)) for a in [[]] + PFM_SCREEN]
    return None if comps in tested else Spec("pfm", comps)


def pfm_recipe(ctx):
    """B: the Phikon-v2 components (at A's length), 512 px."""
    st = setting(ctx, "pfm")
    specs = {"base": Spec("pfm", BASE["pfm"])}
    for add in PFM_SCREEN:
        s = Spec("pfm", BASE["pfm"] + add)
        specs[s.label()] = s
    auto = pfm_auto(ctx)
    if auto is not None:
        specs["auto:" + auto.label()] = auto
    scores = {k: ctx.mean_stable(s.names(st)) for k, s in specs.items()}
    return specs[_pick(ctx, "w2_recipe_pfm", scores, "base", "pfm recipe")].comps


def c_options(ctx, model):
    """C: the options compared for each model, keyed by label; "recipe" is the reference."""
    recipe = pfm_recipe(ctx) if model == "pfm" else BASE[model]
    rc = sorted(set(recipe) | {"roicrop"})
    opts = {"recipe": Spec(model, recipe)}
    if model == "sf2":
        return opts
    if "roicrop" not in recipe:
        opts["roicrop512"] = Spec(model, rc)
    if ctx.allow_context:
        opts["ctx1024"] = Spec(model, rc, ctx1024=True)
    if model == "pfm":
        opts["is50"] = Spec(model, rc, xtag="is50", extra=INSITU["is50"])
        opts["isw3"] = Spec(model, recipe, xtag="isw3", extra=INSITU["isw3"])
    return opts


def final_choice(ctx, model):
    """D: the C option with the best 3-seed mean inference mIoU, if it beats the recipe."""
    opts = c_options(ctx, model)
    if len(opts) == 1:
        return opts["recipe"]
    st = setting(ctx, model)
    scores = {k: mean_infer(ctx, s.names(st)) for k, s in opts.items()}
    return opts[_pick(ctx, f"w2_final_{model}", scores, "recipe", f"{model} final")]


def d_members(ctx):
    out = []
    for model in ("pfm", "cnx", "sf2"):
        out += final_choice(ctx, model).names(setting(ctx, model), D_SEEDS[model])
    return out


# --- run builders ----------------------------------------------------------------------

def predict(run, mode, stage, prio, ctx, phase=1):
    fam = run["family"].replace("_1024", "")  # inference runs on 512 px patches either way
    return predict_cmd(run["name"], mode, stage, prio, ctx, fam, phase=phase, ckpt=CKPT)


def _dedupe(runs):
    seen, out = set(), []
    for r in runs:
        if r["name"] not in seen:
            seen.add(r["name"])
            out.append(r)
    return out


def stage_runs(stage, ctx):
    runs = []
    modes = infer_modes(ctx)
    if stage == 10:  # A
        for model in ("pfm", "cnx", "sf2"):
            for o in LENGTHS[model]:
                for s in SEEDS:
                    runs.append(Spec(model, BASE[model]).run(ctx, 10, "P0", o, s))
    elif stage == 11:  # B
        st = setting(ctx, "pfm")
        for add in PFM_SCREEN:
            for s in SEEDS:
                runs.append(Spec("pfm", BASE["pfm"] + add).run(ctx, 11, "P0", st, s))
        auto = pfm_auto(ctx)
        if auto is not None:
            for s in SEEDS:
                runs.append(auto.run(ctx, 11, "P0", st, s, phase=1))
    elif stage == 12:  # C
        for model in ("pfm", "cnx"):
            st = setting(ctx, model)
            for label, spec in c_options(ctx, model).items():
                for s in SEEDS:
                    r = spec.run(ctx, 12, "P0", st, s)
                    if label != "recipe":  # the recipe runs are A's or B's
                        runs.append(r)
                    for mode in modes:
                        runs.append(predict(r, mode, 12, "P0", ctx))
    elif stage == 13:  # D
        for model in ("pfm", "cnx", "sf2"):
            spec, st = final_choice(ctx, model), setting(ctx, model)
            for s in D_SEEDS[model]:
                r = spec.run(ctx, 13, "P0", st, s)
                runs.append(r)
                for mode in modes:
                    runs.append(predict(r, mode, 13, "P0", ctx))
    elif stage == 14:  # D ensemble
        runs.append(ensemble_cmd("w2a", d_members(ctx), modes, 14, "P0", ctx))
    elif stage == 15:  # B2
        st = setting(ctx, "cnx")
        for add in [[]] + CNX_SCREEN:
            for s in SEEDS:
                runs.append(Spec("cnx", CNX_BASE + add).run(ctx, 15, "P1", st, s))
    elif stage == 16:  # E, on B's 512 px recipe
        st, recipe = setting(ctx, "pfm"), pfm_recipe(ctx)
        for tag, extra in REG.items():
            for s in SEEDS:
                runs.append(Spec("pfm", recipe, xtag=tag, extra=extra).run(ctx, 16, "P2", st, s))
    elif stage == 17:  # END
        scored = {}
        for p in ctx.out_root.glob("w_*/probs_validation_*.npy"):
            scored[p.parent.name] = infer_score(ctx, p.parent.name) or 0.0
        pool = sorted(scored, key=scored.get, reverse=True)[:20]
        # The top 20 can be all Phikon-v2: week 1's ens_b drew on Phikon-v2 alone and scored
        # below ens_a, which mixed models. Keep every D member (all three models) in the pool.
        pool += [n for n in d_members(ctx) if n in scored and n not in pool]
        if pool:
            r = ensemble_cmd("w2b", pool, modes, 17, "END", ctx)
            r["publish_unless_below"] = str(ctx.out_root / "ens_w2a")  # outputs/final keeps w2a then
            runs.append(r)
    return _dedupe(runs)
