"""Write and check the configs for the wide stain augmentation test on the ens_w6 base members.

Wide stain augmentation = our HED jitter (src/transforms.py hed_jitter) at the width exp/segnext-fusion v3
uses (stain_scale_range [0.65, 1.40], stain_shift_range [-0.05, 0.05]): hed_sigma 0.35 -> scale U(0.65, 1.35),
hed_beta_sigma 0.05 -> shift U(-0.05, 0.05), plus the colour jitter of our `hed` recipe. So against b1's
`hed` runs (hed_sigma 0.05) only the width differs, and against the base runs only data.aug differs.
Runs: UNI2-h seeds 42-44 (controls w_uni2h_e6_lr5e-05_base_sd42-44 and b1d_uni2h_e6_lr5e-05_hed_sd42-44) and
H-optimus-0 seed 43 (control w_hopt0_e6_lr5e-05_base_sd43), so both ens_w6 base members can be swapped at the
same seed. Run from the live repo root:  .venv/bin/python ~/stain_w7/make_configs.py
Each config is loaded through src.config.load_config and must differ from its control's resolved config only in
name / seed / stage / priority and the intended data.aug keys (a mistyped key would be ignored silently).
"""
import sys
from pathlib import Path

import yaml

ROOT = Path.home() / "ML2026-Pathology-Segmentation"
sys.path.insert(0, str(ROOT))
from src.config import load_config  # noqa: E402

W7 = Path.home() / "stain_w7"
CFG = W7 / "configs"
CFG.mkdir(parents=True, exist_ok=True)
AUG = {"hed": True, "color": True, "hed_sigma": 0.35, "hed_beta_sigma": 0.05}
RUNS = [("uni2h", "configs/base/pfm_uni2h.yaml", s, f"w_uni2h_e6_lr5e-05_base_sd{s}") for s in (42, 43, 44)]
RUNS.append(("hopt0", "configs/base/pfm_hopt0.yaml", 43, "w_hopt0_e6_lr5e-05_base_sd43"))
FREE = {"name", "seed", "stage", "priority"}


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def as_dict(cfg):
    return cfg if isinstance(cfg, dict) else yaml.safe_load(yaml.safe_dump(cfg.__dict__ if hasattr(cfg, "__dict__") else cfg))


ok = True
for fm, base, seed, control in RUNS:
    name = f"w7_{fm}_e6_lr5e-05_stainw_sd{seed}"
    raw = {"_base_": base, "name": name, "stage": 71, "seed": seed, "data": {"aug": dict(AUG)},
           "train": {"ema": 0.999, "lr": 5.0e-05, "epochs": 6, "save_final": True}}
    path = CFG / f"{name}.yaml"
    path.write_text(f"# Wide stain augmentation (v3 width) on the ens_w6 base recipe. Control: {control}.\n"
                    + yaml.safe_dump(raw, sort_keys=False))
    got = flat(as_dict(load_config(path)))
    ref = flat(as_dict(load_config(ROOT / "outputs" / control / "config.yaml")))
    diff = {k for k in set(got) | set(ref) if got.get(k) != ref.get(k)} - FREE
    want = {f"data.aug.{k}" for k in AUG}
    for k in want:
        if got.get(k) != AUG[k.split(".")[-1]]:
            print(f"FAIL {name}: {k} = {got.get(k)!r}, wanted {AUG[k.split('.')[-1]]!r}")
            ok = False
    extra = diff - want
    if extra:
        print(f"FAIL {name}: also differs from {control} in " + ", ".join(f"{k} ({ref.get(k)!r} -> {got.get(k)!r})" for k in sorted(extra)))
        ok = False
    print(f"{'ok ' if not extra else 'BAD'} {name}: differs from {control} in {sorted(diff)}")
sys.exit(0 if ok else 1)
