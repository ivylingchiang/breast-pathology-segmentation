"""Measure training/inference speed and memory per model family.

Usage:
    python scripts/benchmark.py [--quick] [--no-pretrained] [--families cnx pfm ...]
    python scripts/benchmark.py --families hibou hopt0      # week-4 backbones (scripts/plan_w4.py)

Writes outputs/benchmark.json:
    {family: {"batch_size", "train_img_s", "infer_img_s", "peak_mem_gb", "oom"}, "loader": {...}}
The runner uses these numbers for time estimates and the deadline check.
GPU numbers use random inputs; the data loader is measured separately with
full augmentation, so the slower of the two limits training.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from plan import compose  # noqa: E402
from src.config import deep_merge, from_dict, load_raw  # noqa: E402
from src.data import PatchDataset, RoiCropDataset  # noqa: E402
from src.models import build_model, param_groups  # noqa: E402
from train import amp_context, pick_device  # noqa: E402

FAMILIES = {
    # family: (model, comps, extra overrides)
    "sf2_r0": ("sf2", [], {"train": {"batch_size": 8, "amp": "off", "lr": 3e-4}}),
    "sf2": ("sf2", ["ema"], {}),
    "cnx": ("cnx", ["ema"], {}),
    "cnx_b": ("cnx", ["ema", "cnx_b"], {}),
    "pfm": ("pfm", ["ema"], {}),
    "pfm_adapter": ("pfm", ["ema", "adapter"], {}),
    "cnx_1024": ("cnx", ["ema"], {"data": {"crop": 1024}, "train": {"batch_size": 8}}),
    "pfm_adapter_1024": ("pfm", ["ema", "adapter"], {"data": {"crop": 1024}, "train": {"batch_size": 8}}),
    # Week 4 backbones (gated: run scripts/download_weights.py --fm first); not in the default list.
    "hibou": ("hibou", ["ema"], {}),
    "hopt0": ("hopt0", ["ema"], {}),
    "uni2h": ("uni2h", ["ema"], {}),
    "vir2": ("vir2", ["ema"], {}),
    # Week 5 backbones (scripts/plan_w5.py); CONCH, Prov-GigaPath and H-optimus-1 are gated.
    "conch": ("conch", ["ema"], {}),
    "midnight": ("midnight", ["ema"], {}),
    "gigapath": ("gigapath", ["ema"], {}),
    "hopt1": ("hopt1", ["ema"], {}),
}
WEEK4 = ("hibou", "hopt0", "uni2h", "vir2", "conch", "midnight", "gigapath", "hopt1")  # not in the default list


def bench_family(name, spec, device, steps, pretrained):
    model_key, comps, extra = spec
    raw = compose(model_key, comps, extra)
    raw["name"] = f"bench_{name}"
    base = load_raw(raw.pop("_base_"))
    cfg = from_dict(deep_merge(base, raw))
    if not pretrained:
        cfg["model"]["pretrained"] = False
    t = cfg["train"]
    bs, crop = t["batch_size"], cfg["data"]["crop"]
    autocast, _ = amp_context(device, t["amp"])
    result = {"batch_size": bs, "crop": crop, "oom": False}
    while bs >= 1:
        try:
            model = build_model(cfg, pretrained=pretrained).to(device)
            if t["channels_last"] and device.type == "cuda":
                model.to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(param_groups(model, cfg), lr=1e-5)
            x = torch.randn(bs, 3, crop, crop, device=device)
            y = torch.randint(0, 4, (bs, crop, crop), device=device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            model.train()

            def step():
                with autocast():
                    out = model(x)
                loss = torch.nn.functional.cross_entropy(out.float(), y)
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)

            for _ in range(3):
                step()
            sync(device)
            t0 = time.time()
            for _ in range(steps):
                step()
            sync(device)
            result["train_img_s"] = bs * steps / (time.time() - t0)
            model.eval()
            with torch.no_grad():
                for _ in range(2):
                    with autocast():
                        model(x)
                sync(device)
                t0 = time.time()
                for _ in range(steps):
                    with autocast():
                        model(x)
                sync(device)
            result["infer_img_s"] = bs * steps / (time.time() - t0)
            result["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None
            result["batch_size"] = bs
            del model, opt, x, y
            empty(device)
            return result
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e).lower() and not isinstance(e, torch.OutOfMemoryError):
                raise
            result["oom"] = True
            print(f"  {name}: OOM at batch {bs}, retrying with {bs // 2}")
            bs //= 2
            empty(device)
    return result


def bench_loader(num_workers, batches):
    data_root = ROOT / "data" / "TIGER_4class_student"
    aug = {"d4": True, "hed": True, "color": True, "geo": True}
    out = {}
    for name, ds in [("patches", PatchDataset(data_root, "train", augment=True, aug_cfg=aug)),
                     ("roi_crop", RoiCropDataset(data_root, "train", crop=512,
                                                 mix={"uniform": 0.5, "insitu": 0.25, "normal": 0.25},
                                                 aug_cfg=aug))]:
        loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=num_workers, drop_last=True)
        it = iter(loader)
        # Drain the batches the workers prefetched before timing (2 per worker).
        for _ in range(2 * max(1, num_workers) + 1):
            next(it)
        t0 = time.time()
        n = 0
        for _ in range(batches):
            n += next(it)["image"].shape[0]
        out[name] = n / (time.time() - t0)
    return out


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def empty(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", nargs="+", default=[f for f in FAMILIES if f not in WEEK4],
                        choices=list(FAMILIES))
    parser.add_argument("--quick", action="store_true", help="fewer steps")
    parser.add_argument("--no-pretrained", action="store_true", help="skip weight downloads")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--out", default=str(ROOT / "outputs" / "benchmark.json"))
    args = parser.parse_args()
    device = pick_device()
    steps = 3 if args.quick else 20
    out_path = Path(args.out)
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    res["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    for fam in args.families:
        r = bench_family(fam, FAMILIES[fam], device, steps, not args.no_pretrained)
        res[fam] = r
        print(f"{fam:18} bs {r['batch_size']:3} train {r.get('train_img_s', 0):7.1f} img/s  "
              f"infer {r.get('infer_img_s', 0):7.1f} img/s  mem {r.get('peak_mem_gb')} GB"
              f"{'  (OOM at config batch size)' if r['oom'] else ''}", flush=True)
    res["loader"] = bench_loader(args.num_workers, 20 if args.quick else 60)
    print("loader img/s:", {k: round(v, 1) for k, v in res["loader"].items()})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
