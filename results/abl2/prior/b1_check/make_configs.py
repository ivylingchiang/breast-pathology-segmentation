"""Write and check the configs for b1's data-side changes on UNI2-h (week-4 D recipe).

Each recipe changes only data.* against w_uni2h_e6_lr5e-05_base (the ens_w4 UNI2-h recipe),
so the existing base seeds 42-44 are the control. Run from the live repo root:
    .venv/bin/python ~/b1_check/make_configs.py
Writes ~/b1_check/configs/<run>.yaml, then loads each through src.config.load_config and checks
that every intended setting arrived and nothing else in data/loss/train/model differs from the
control's resolved config (b1's plan warns that a mistyped key is silently ignored).
"""
import copy
import sys
from pathlib import Path

import yaml

ROOT = Path.home() / "ML2026-Pathology-Segmentation"
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402

B1 = Path.home() / "b1_check"
CFG_DIR = B1 / "configs"
CFG_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = (42, 43, 44)

# b1 run it mirrors -> data overrides
RECIPES = {
    "hed": ("ud4 augs (HED + colour jitter; our week-1/2 `hed`)", {"aug": {"hed": True, "color": True}}),
    "samp612": ("ud2 (class-aware sampler, In situ x6, Normal gland x12)",
                {"sampler": "class_aware", "sampler_weights": {"insitu": 6.0, "normal": 12.0}}),
    "samp612+hed": ("ud4 (sampler 6/12 + HED + colour; b1's best data recipe)",
                    {"sampler": "class_aware", "sampler_weights": {"insitu": 6.0, "normal": 12.0},
                     "aug": {"hed": True, "color": True}}),
    "geo": ("ud5's addition (random scale 0.8-1.25 + any-angle rotation)", {"aug": {"geo": True}}),
}


def run_name(recipe, seed):
    return f"b1d_uni2h_e6_lr5e-05_{recipe}_sd{seed}"


control = load_config(ROOT / "outputs/w_uni2h_e6_lr5e-05_base_sd42/config.yaml")


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


ok = True
for recipe, (desc, data) in RECIPES.items():
    for seed in SEEDS:
        name = run_name(recipe, seed)
        raw = {"_base_": "configs/base/pfm_uni2h.yaml", "name": name, "stage": 70, "seed": seed,
               "data": copy.deepcopy(data),
               "train": {"ema": 0.999, "lr": 5.0e-05, "epochs": 6, "save_final": True}}
        path = CFG_DIR / f"{name}.yaml"
        header = (f"# b1 data-side change on UNI2-h: {desc}.\n"
                  f"# Control: w_uni2h_e6_lr5e-05_base_sd{seed} (same recipe without this change).\n")
        path.write_text(header + yaml.safe_dump(raw, sort_keys=False))
        cfg = load_config(path)
        want = {**control, "name": name, "seed": seed, "stage": 70}
        want = copy.deepcopy(want)
        want.pop("priority", None)
        for k, v in data.items():
            if isinstance(v, dict):
                want["data"][k] = {**want["data"][k], **v}
            else:
                want["data"][k] = v
        got_f, want_f = flat({k: cfg[k] for k in ("data", "loss", "train", "model")}), \
            flat({k: want[k] for k in ("data", "loss", "train", "model")})
        diff = {k: (want_f.get(k), got_f.get(k)) for k in set(got_f) | set(want_f) if got_f.get(k) != want_f.get(k)}
        status = "OK" if not diff and cfg["seed"] == seed else f"MISMATCH {diff}"
        ok &= status == "OK"
        changed = {k: got_f[k] for k in got_f if got_f[k] != flat({k2: control[k2] for k2 in ("data", "loss", "train", "model")}).get(k)}
        print(f"{name}: {status}; differs from control in {changed}")
print("ALL OK" if ok else "SOME CONFIGS DIFFER")
sys.exit(0 if ok else 1)
