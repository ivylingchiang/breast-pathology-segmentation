"""Experiment plan: which runs each stage contains, and the automatic decisions
between stages (see dev/EXPERIMENT_PLAN.md §3 and dev/IMPLEMENTATION.md §4).

`stage_runs(stage, ctx)` returns a list of run specs. It reads finished
results from ctx.out_root and logs every decision to <out_root>/decisions.md.

Run spec (dict):
    name      unique run name
    stage     1..9
    priority  P0 | P1 | P2
    kind      "train" (raw config dict in "raw") or "cmd" (argv list in "argv",
              done when the file "marker" exists)
    family    speed class used for time estimates (see benchmark.py)

Print the plan:
    python scripts/plan.py                # what stage 1 would run now
    python scripts/plan.py --stage 3
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS = {
    "cnx": "configs/base/cnx.yaml",
    "pfm": "configs/base/pfm.yaml",
    "sf2": "configs/base/sf2.yaml",
    # Week 4 (scripts/plan_w4.py): other pathology foundation models on the PFM segmenter.
    "hibou": "configs/base/pfm_hibou.yaml",
    "hopt0": "configs/base/pfm_hopt0.yaml",
    "uni2h": "configs/base/pfm_uni2h.yaml",
    "vir2": "configs/base/pfm_vir2.yaml",
    # Week 5 (scripts/plan_w5.py): more pathology foundation models.
    "conch": "configs/base/pfm_conch.yaml",
    "midnight": "configs/base/pfm_midnight.yaml",
    "gigapath": "configs/base/pfm_gigapath.yaml",
    "hopt1": "configs/base/pfm_hopt1.yaml",
}
DEFAULT_LR = {"cnx": 1e-4, "pfm": 2e-5, "sf2": 1e-4, "hibou": 2e-5, "hopt0": 2e-5, "uni2h": 2e-5, "vir2": 2e-5,
              "conch": 2e-5, "midnight": 2e-5, "gigapath": 2e-5, "hopt1": 2e-5}
LR_SWEEP = {"cnx": ([5e-5, 1e-4, 2e-4], 20), "pfm": ([1e-5, 2e-5, 5e-5], 15)}
DEFAULT_SIGMA = 0.015
SEEDS = (42, 43, 44)

# Components of a recipe. compose() turns a set of them into config overrides.
FULL_FIXED = ["roicrop", "samp", "lovasz", "hed", "geo", "ls", "ema"]
SCREEN = {
    "cnx": ["samp", "lovasz", "dice", "wce", "hed", "geo", "roicrop", "ls"],
    "pfm": ["samp", "lovasz", "hed", "roicrop", "adapter"],
}
LOSS_FAMILY = ["lovasz", "dice", "wce"]
RARE_MIX = {"uniform": 0.5, "insitu": 0.25, "normal": 0.25}


def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = v
    return d


def compose(model, comps, extra=None):
    """Config overrides (raw dict) for `model` with recipe components `comps`."""
    comps = set(comps)
    raw = {"_base_": MODELS[model], "data": {"aug": {}}, "loss": {}, "train": {}, "model": {}}
    if "roicrop" in comps:
        raw["data"]["source"] = "roi_crop"
        raw["data"]["roi_crop_mix"] = dict(RARE_MIX) if "samp" in comps else {"uniform": 1.0}
    elif "samp" in comps:
        raw["data"]["sampler"] = "class_aware"
    if "lovasz" in comps:
        raw["loss"]["lovasz"] = 1.0
    if "dice" in comps:
        raw["loss"]["dice"] = 1.0
    if "wce" in comps:
        raw["loss"]["class_weights"] = "sqrt_inv"
    if "focal" in comps:
        raw["loss"]["ce"] = 0.0
        raw["loss"]["focal"] = 1.0
    if "hed" in comps:
        raw["data"]["aug"].update({"hed": True, "color": True})
    if "geo" in comps:
        raw["data"]["aug"]["geo"] = True
    if "blur" in comps:
        raw["data"]["aug"]["blur"] = True
    if "ls" in comps:
        raw["loss"]["label_smoothing"] = 0.05
    raw["train"]["ema"] = 0.999 if "ema" in comps else None
    if "adapter" in comps:
        raw["model"]["adapter"] = True
    if "cnx_b" in comps:
        raw["model"]["encoder"] = "tu-convnext_base.fb_in22k_ft_in1k"
    return deep_update(raw, extra or {})


def family_of(model, comps=(), crop=512):
    fam = model
    if "adapter" in comps:
        fam += "_adapter"
    if "cnx_b" in comps:
        fam = "cnx_b"
    if crop > 512:
        fam += f"_{crop}"
    return fam


class Ctx:
    def __init__(self, out_root=ROOT / "outputs", weights_root=ROOT / "weights", allow_context=False,
                 smoke=False):
        self.out_root = Path(out_root)
        self.weights_root = Path(weights_root)
        self.allow_context = allow_context
        self.smoke = smoke

    def summary(self, name):
        p = self.out_root / name / "summary.json"
        return json.loads(p.read_text()) if p.exists() else None

    def stable(self, name):
        s = self.summary(name)
        return s.get("stable_mIoU") if s else None

    def mean_stable(self, names):
        vals = [v for v in (self.stable(n) for n in names) if v is not None]
        return float(np.mean(vals)) if vals else None

    def log(self, key, text):
        """Append a decision to decisions.md when it is new or has changed."""
        state_path = self.out_root / "decisions.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        if state.get(key) == text:
            return
        state[key] = text
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=1))
        path = self.out_root / "decisions.md"
        first = not path.exists()
        with open(path, "a") as f:
            if first:
                f.write("# Automatic decisions\n\n")
            f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} **{key}**: {text}\n")

    # --- decisions ---------------------------------------------------------------

    def sigma(self):
        vals = [self.stable(f"t1_sf2_r0_sd{s}") for s in SEEDS]
        vals = [v for v in vals if v is not None]
        sig = float(np.std(vals, ddof=1)) if len(vals) >= 2 else DEFAULT_SIGMA
        self.log("sigma", f"seed noise σ = {sig:.4f} from {len(vals)} seeds of t1_sf2_r0 "
                          f"{'(default)' if len(vals) < 2 else ''}")
        return sig

    def lr(self, model):
        if model not in LR_SWEEP:
            return DEFAULT_LR[model]
        lrs, _ = LR_SWEEP[model]
        scores = {lr: self.stable(f"t1_{model}_lr{lr:g}") for lr in lrs}
        got = {k: v for k, v in scores.items() if v is not None}
        best = max(got, key=got.get) if got else DEFAULT_LR[model]
        self.log(f"lr_{model}", f"{model} encoder LR = {best:g}; sweep stable mIoU "
                                f"{ {f'{k:g}': (round(v, 4) if v else None) for k, v in scores.items()} }")
        return best

    def winners(self, model):
        base = self.stable(f"t2_{model}_base_sd42")
        thr = max(0.01, self.sigma())
        if base is None:
            self.log(f"winners_{model}", "t2 base missing; FULL-auto = FULL-fixed")
            return None
        deltas = {c: (self.stable(f"t2_{model}_{c}_sd42") or -1) - base for c in SCREEN[model]}
        win = [c for c, d in deltas.items() if d >= thr]
        losses = [c for c in win if c in LOSS_FAMILY]
        if len(losses) > 1:
            keep = max(losses, key=lambda c: deltas[c])
            win = [c for c in win if c not in LOSS_FAMILY or c == keep]
        self.log(f"winners_{model}", f"threshold {thr:.4f}; Δ vs base "
                                     f"{ {k: round(v, 4) for k, v in deltas.items()} } -> {win}")
        return win

    def auto_comps(self, model):
        win = self.winners(model)
        if win is None:
            return None
        return sorted(set(win) | {"ema"})

    def fixed_comps(self, model):
        comps = list(FULL_FIXED)
        if model == "pfm":
            comps.append("adapter")
        return comps

    def final_comps(self, model):
        fixed = self.mean_stable([f"t3_{model}_full_sd{s}" for s in (42, 43)])
        auto = self.stable(f"t3_{model}_auto_sd42")
        comps, which = self.fixed_comps(model), "FULL-fixed"
        if auto is not None and (fixed is None or auto > fixed):
            comps, which = self.auto_comps(model), "FULL-auto"
        self.log(f"final_{model}", f"{model} final recipe = {which} {comps} "
                                   f"(fixed {fixed}, auto {auto})")
        return comps

    def best_final_run(self, model):
        runs = [f"t5_{model}_final_sd{s}" for s in SEEDS]
        got = {r: self.stable(r) for r in runs if self.stable(r) is not None}
        return max(got, key=got.get) if got else None

    def candidates(self, top=10, min_stage=3, max_stage=9):
        """Finished train runs from stages min_stage..max_stage (week 1), best stable mIoU first."""
        rows = []
        for p in self.out_root.glob("*/summary.json"):
            s = json.loads(p.read_text())
            if min_stage <= (s.get("stage") or 0) <= max_stage and s.get("stable_mIoU") is not None:
                rows.append((s["stable_mIoU"], s["name"]))
        return [n for _, n in sorted(rows, reverse=True)[:top]]


# --- run builders ------------------------------------------------------------------

def train_run(name, stage, priority, model, comps, ctx, seed=42, extra=None):
    raw = compose(model, comps, extra)
    raw.update({"name": name, "stage": stage, "priority": priority, "seed": seed})
    deep_update(raw, {"train": {"lr": ctx.lr(model)}} if "lr" not in (extra or {}).get("train", {}) else {})
    crop = raw.get("data", {}).get("crop", 512)
    return {"name": name, "stage": stage, "priority": priority, "kind": "train", "raw": raw,
            "family": family_of(model, comps, crop)}


def predict_cmd(run, mode, stage, priority, ctx, family, phase=0, ckpt="best"):
    marker = ctx.out_root / run / f"probs_validation_{mode}.npy"
    argv = [sys.executable, "scripts/predict.py", "--weights", str(ctx.weights_root / run / f"{ckpt}.pt"),
            "--split", "validation", "--mode", mode, "--save-probs", "--out-root", str(ctx.out_root)]
    if ctx.smoke:
        argv += ["--limit", "16"]
    return {"name": f"pred_{run}_{mode}", "stage": stage, "priority": priority, "kind": "cmd", "argv": argv,
            "marker": str(marker), "family": f"{family}_infer_{mode}", "needs": [run], "phase": phase}


def ensemble_cmd(tag, cands, modes, stage, priority, ctx):
    out = ctx.out_root / f"ens_{tag}"
    argv = [sys.executable, "scripts/ensemble.py", "build", "--out", str(out), "--root", str(ctx.out_root),
            "--weights-root", str(ctx.weights_root), "--candidates"] + [f"{c}:{m}" for c in cands for m in modes]
    if ctx.smoke:
        argv += ["--honest-repeats", "2", "--no-png"]
    return {"name": f"ensemble_{tag}", "stage": stage, "priority": priority, "kind": "cmd", "argv": argv,
            "marker": str(out / "ensemble.json"), "family": "ensemble", "publish": str(out), "phase": 1}


def infer_modes(ctx):
    return ["tta", "tta_slide"] if ctx.allow_context else ["tta"]


def _family_from_summary(ctx, run):
    cfg_path = ctx.out_root / run / "config.yaml"
    if not cfg_path.exists():
        return "cnx"
    import yaml

    cfg = yaml.safe_load(cfg_path.read_text())
    m = cfg["model"]
    if m["arch"] == "PFM":
        return "pfm_adapter" if m.get("adapter") else "pfm"
    if m["arch"] == "Segformer":
        return "sf2"
    return "cnx_b" if "base" in m.get("encoder", "") else "cnx"


def stage_runs(stage, ctx):
    if stage >= 40:  # week 5
        import plan_w5

        return plan_w5.stage_runs(stage, ctx)
    if stage >= 30:  # week 4
        import plan_w4

        return plan_w4.stage_runs(stage, ctx)
    if stage >= 20:  # week 3
        import plan_w3

        return plan_w3.stage_runs(stage, ctx)
    if stage >= 10:  # week 2
        import plan_w2

        return plan_w2.stage_runs(stage, ctx)
    runs = []
    if stage == 1:
        for s in SEEDS:
            runs.append({"name": f"t1_sf2_r0_sd{s}", "stage": 1, "priority": "P0", "kind": "train",
                         "family": "sf2_r0",
                         "raw": {"_base_": "configs/b3_segformer_mitb2.yaml", "name": f"t1_sf2_r0_sd{s}",
                                 "stage": 1, "priority": "P0", "seed": s}})
        r0 = {"train": {"epochs": 10, "batch_size": 8, "warmup_epochs": None, "warmup_steps": 200}}
        for m in ("cnx", "pfm"):
            r = train_run(f"t1_{m}_r0_sd42", 1, "P0", m, [], ctx,
                          extra=deep_update({"train": {"lr": DEFAULT_LR[m]}}, r0))
            runs.append(r)
            lrs, ep = LR_SWEEP[m]
            for lr in lrs:
                runs.append(train_run(f"t1_{m}_lr{lr:g}", 1, "P0", m, ["ema"], ctx,
                                      extra={"train": {"lr": lr, "epochs": ep}}))
        runs.append(train_run("t1_sf2_long_sd42", 1, "P0", "sf2", ["ema"], ctx))
    elif stage == 2:
        for m in ("cnx", "pfm"):
            runs.append(train_run(f"t2_{m}_base_sd42", 2, "P0", m, ["ema"], ctx))
            for c in SCREEN[m]:
                runs.append(train_run(f"t2_{m}_{c}_sd42", 2, "P0", m, ["ema", c], ctx))
    elif stage == 3:
        for m in ("cnx", "pfm"):
            full = ctx.fixed_comps(m)
            for s in (42, 43):
                runs.append(train_run(f"t3_{m}_full_sd{s}", 3, "P0", m, full, ctx, seed=s))
            auto = ctx.auto_comps(m)
            if auto is not None and set(auto) != set(full):
                runs.append(train_run(f"t3_{m}_auto_sd42", 3, "P0", m, auto, ctx))
            prio = "P0" if m == "cnx" else "P2"
            for c in full:
                runs.append(train_run(f"t3_{m}_full-{c}_sd42", 3, prio, m, [x for x in full if x != c], ctx))
        runs.append(train_run("t3_sf2_full_sd42", 3, "P0", "sf2", ctx.fixed_comps("sf2"), ctx))
        for c in ctx.fixed_comps("cnx"):
            runs.append(train_run(f"t3_cnx_full-{c}_sd43", 3, "P2", "cnx",
                                  [x for x in ctx.fixed_comps("cnx") if x != c], ctx, seed=43))
    elif stage == 4:
        if not ctx.allow_context:
            ctx.log("context", "ALLOW_ROI_CONTEXT is off; stage 4 skipped")
            return []
        for m, prio in (("cnx", "P1"), ("pfm", "P1")):
            comps = sorted(set(ctx.final_comps(m)) | {"roicrop"})
            extra = {"data": {"crop": 1024, "epoch_len": 1792}, "train": {"batch_size": 8}}
            r = train_run(f"t4_{m}_ctx1024_sd42", 4, prio, m, comps, ctx, extra=extra)
            runs.append(r)
            runs.append(predict_cmd(r["name"], "tta_slide", 4, prio, ctx, r["family"], phase=1))
    elif stage == 5:
        for m, seeds in (("cnx", SEEDS), ("pfm", (42, 43))):
            comps = ctx.final_comps(m)
            base_epochs = 30 if m == "pfm" else 50
            for s in seeds:
                runs.append(train_run(f"t5_{m}_final_sd{s}", 5, "P0", m, comps, ctx, seed=s,
                                      extra={"train": {"epochs": int(base_epochs * 1.5)}}))
    elif stage == 6:
        cands = ctx.candidates(top=10, min_stage=3)
        for c in cands:
            for mode in infer_modes(ctx):
                runs.append(predict_cmd(c, mode, 6, "P0", ctx, _family_from_summary(ctx, c)))
        if cands:
            runs.append(ensemble_cmd("a", cands, infer_modes(ctx), 6, "P0", ctx))
    elif stage == 7:
        ens = ctx.out_root / "ens_a" / "ensemble.json"
        soft_dir = ctx.out_root / "t7_softlabels"
        argv = [sys.executable, "scripts/make_soft_labels.py", "--ensemble", str(ens), "--out", str(soft_dir),
                "--weights-root", str(ctx.weights_root)]
        if ctx.smoke:
            argv += ["--max-patches", "16"]
        runs.append({"name": "t7_softlabels", "stage": 7, "priority": "P0", "kind": "cmd", "argv": argv,
                     "marker": str(soft_dir / "train_probs.npy"), "family": "softlabels", "needs_file": str(ens)})
        kd = {"kd": {"soft_labels": str(soft_dir / "train_probs.npy"), "alpha": 0.5, "T": 2.0,
                     "on_ignored_tissue": True}}
        for m, seeds, prio in (("cnx", (42, 43), "P0"), ("sf2", (42,), "P1"), ("pfm", (42,), "P2")):
            # KD needs grid patches: swap ROI crops for class-aware sampling.
            comps = [c for c in ctx.final_comps(m) if c != "roicrop"] + ["samp"]
            epochs = {"cnx": 75, "pfm": 45, "sf2": 50}[m]
            for s in seeds:
                r = train_run(f"t7_{m}_kd_sd{s}", 7, prio, m, comps, ctx, seed=s,
                              extra=deep_update({"train": {"epochs": epochs}}, kd))
                r["needs_file"] = str(soft_dir / "train_probs.npy")
                r["phase"] = 1
                runs.append(r)
        for m in ("cnx", "pfm"):
            best = ctx.best_final_run(m)
            if best is None:
                continue
            comps = [c for c in ctx.final_comps(m) if c not in LOSS_FAMILY] + ["lovasz"]
            r = train_run(f"t7_{m}_ft_sd42", 7, "P1", m, comps, ctx,
                          extra={"init_from": str(ctx.weights_root / best / "best.pt"),
                                 "train": {"epochs": 10, "lr": ctx.lr(m) * 0.1, "warmup_epochs": 0.5}})
            runs.append(r)
    elif stage == 8:
        comps = ctx.final_comps("cnx")
        for x in ("focal", "blur", "cnx_b"):
            c = [y for y in comps if not (x == "focal" and y in LOSS_FAMILY)] + [x]
            runs.append(train_run(f"t8_cnx_{x}_sd42", 8, "P2", "cnx", c, ctx))
    elif stage == 9:
        cands = ctx.candidates(top=10, min_stage=3)
        for c in cands:
            for mode in infer_modes(ctx):
                runs.append(predict_cmd(c, mode, 9, "END", ctx, _family_from_summary(ctx, c)))
        if cands:
            runs.append(ensemble_cmd("b", cands, infer_modes(ctx), 9, "END", ctx))
    return runs


STAGES = list(range(1, 10))
# Which plan the runner follows: w1 = stages 1-9 above, w2 = scripts/plan_w2.py (stages 10-17),
# w3 = scripts/plan_w3.py (stages 20-22), w4 = scripts/plan_w4.py (stages 30-35),
# w5 = scripts/plan_w5.py (stages 40-48).
PLAN = os.environ.get("PLAN", "w1")


def stage_order():
    """(stages run for P0, P1 and P2, stages run at the end)."""
    if PLAN == "w5":
        import plan_w5

        return plan_w5.MAIN_STAGES, plan_w5.END_STAGES
    if PLAN == "w4":
        import plan_w4

        return plan_w4.MAIN_STAGES, plan_w4.END_STAGES
    if PLAN == "w3":
        import plan_w3

        return plan_w3.MAIN_STAGES, plan_w3.END_STAGES
    if PLAN == "w2":
        import plan_w2

        return plan_w2.MAIN_STAGES, plan_w2.END_STAGES
    return list(range(1, 9)), [9]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--allow-context", action="store_true")
    args = parser.parse_args()
    ctx = Ctx(allow_context=args.allow_context)
    for r in stage_runs(args.stage, ctx):
        extra = r["argv"][1:3] if r["kind"] == "cmd" else ""
        print(f"{r['priority']:4} {r['name']:32} {r['kind']:5} {r['family']:16} {extra}")


if __name__ == "__main__":
    main()
