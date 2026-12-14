"""Train only the small gate on patient-held-out OOF predictions; never Test."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from .common import amp_dtype, project_path, runtime_device, seed_everything, write_json
from .fusion_gate import ExpertGate
from .objectives import segmentation_loss
from .prediction_cache import CachedPredictions, WEIGHTS, evaluate_cache, probabilities
from .refinement_sampling import file_hash
from .train import atomic_save, autocast, make_loader


def cache_signature(root):
    root = project_path(root)
    receipts = {}
    for name in ["R", "S0", "S2", "P1"]:
        expected = json.loads((root / f"{name}.done.json").read_text())["sha256"]
        if file_hash(root / f"{name}.npy") != expected:
            raise RuntimeError("Gate input cache bytes changed")
        receipts[name] = expected
    return {"metadata": file_hash(root / "metadata.json"), "arrays": receipts}


def fit_gate(train_cache, val_cache, run, kind, seed=42, device=None, epochs=50, patience=8):
    device = device or runtime_device("cuda")
    run = project_path(run)
    config = {"kind": kind, "seed": seed, "epochs": epochs, "patience": patience,
              "train_cache": str(project_path(train_cache)), "validation_cache": str(project_path(val_cache)),
              "cache_signatures": {"train": cache_signature(train_cache), "validation": cache_signature(val_cache)},
              "batch_size": 4, "workers": 0, "sampling_strategy": "patient_mixed", "sampling_balanced_fraction": .35,
              "sampling_patient_cap_multiplier": 2., "learning_rate": .0003, "weight_decay": .0001,
              "prior_weight": .01, "test_evaluated": False}
    if (run / "config.json").exists() and json.loads((run / "config.json").read_text()) != config:
        raise RuntimeError("Gate run/cache configuration changed")
    if (run / "status.json").exists() and json.loads((run / "status.json").read_text()).get("state") == "complete":
        return run / "best.pt"
    train = CachedPredictions(train_cache, augment=True)
    val = CachedPredictions(val_cache)
    if not train.meta.get("require_oof") or train.meta["split"] != "train" or val.meta["split"] != "validation":
        raise ValueError("Gate needs independent OOF Train and official Validation")
    seed_everything(seed)
    model = ExpertGate(WEIGHTS, kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    dtype = amp_dtype(device, "bf16")
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    rng = torch.Generator().manual_seed(seed)
    loader = make_loader(train, config, True, rng)
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / "config.json", config)
    start, stale, records = 0, 0, []
    def save(epoch, best):
        atomic_save(run / "last.pt", {"model": model.state_dict(), "config": config, "epoch": epoch,
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "best": best, "stale": stale, "records": records, "loader_rng": rng.get_state(),
                    "python_rng": random.getstate(), "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []})
    if (run / "last.pt").exists():
        old = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(old["model"]); optimizer.load_state_dict(old["optimizer"])
        scheduler.load_state_dict(old["scheduler"]); scaler.load_state_dict(old["scaler"])
        start, stale, best, records = old["epoch"], old["stale"], old["best"], old["records"]
        rng.set_state(old["loader_rng"])
        random.setstate(old["python_rng"]); np.random.set_state(old["numpy_rng"]); torch.set_rng_state(old["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(old["cuda_rng"])
        del old
    else:
        baseline, _ = evaluate_cache(val_cache, device, gate=model)
        best = baseline["miou"]
        atomic_save(run / "best.pt", {"model": model.state_dict(), "kind": kind, "epoch": 0, "metrics": baseline, "config": config})
        save(0, best)
    write_json(run / "status.json", {"state": "training_gate", "epoch": start, "test_evaluated": False})
    for epoch in range(start + 1, epochs + 1):
        if stale >= patience:
            break
        model.train()
        total, pixels = 0., 0
        for logp, target, _ in loader:
            p, target = probabilities(logp.to(device)), target.to(device)
            valid = target != 255
            n = int(valid.sum())
            if not n:
                continue
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, dtype):
                logq, prior = model(p, return_prior_loss=True)
                loss = segmentation_loss(logq, target, "ce_dice") + config["prior_weight"] * prior[valid].mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite gate training loss")
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer); scaler.update()
            total += float(loss.detach()) * n; pixels += n
        if not pixels:
            raise ValueError("Empty gate training targets")
        metrics, _ = evaluate_cache(val_cache, device, gate=model)
        scheduler.step()
        if metrics["miou"] > best:
            best, stale = metrics["miou"], 0
            atomic_save(run / "best.pt", {"model": model.state_dict(), "kind": kind, "epoch": epoch, "metrics": metrics, "config": config})
        else:
            stale += 1
        records.append({"epoch": epoch, "loss": total / pixels, "validation_miou": metrics["miou"]})
        save(epoch, best)
        write_json(run / "history.json", records)
        write_json(run / "status.json", {"state": "training_gate", "epoch": epoch, "best_miou": best, "test_evaluated": False})
        print(json.dumps(records[-1]), flush=True)
    write_json(run / "status.json", {"state": "complete", "best_miou": best, "test_evaluated": False})
    return run / "best.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cache", required=True)
    parser.add_argument("--validation-cache", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--kind", choices=["pointwise", "unet"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(4)
    fit_gate(args.train_cache, args.validation_cache, args.run, args.kind, args.seed)


if __name__ == "__main__":
    main()
