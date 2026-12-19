"""Manual training entry point; importing this module never starts training."""
import argparse
import csv
import json
import os
import platform
import random
import re
import time
from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from .common import (amp_dtype, manifest_hashes, project_path, read_config,
                     runtime_device, seed_everything, seed_worker, write_json)
from .data import make_dataset, overfit_rows
from .metrics import confusion_matrix, summarize
from .models import build_model
from .objectives import segmentation_loss, primary_logits
from .strategies import patch_weights, balanced_patch_weights, set_training_phase, calibrate_encoder_bn
from .refinement_sampling import (mixed_patch_weights, load_hard_negatives,
                                  sampling_artifacts, sampling_report, load_hard_positives)
from .train_scope import scope_rows, verify_initialization


def autocast(device, dtype):
    return torch.autocast(device_type=device.type, dtype=dtype) if dtype else nullcontext()


def make_loader(dataset, config, training, generator):
    sampler = None
    strategy = config.get("sampling_strategy")
    if strategy not in {None, "balanced_presence", "patient_mixed"}:
        raise ValueError(f"Unknown sampling strategy: {strategy}")
    if training and (config.get("sampling_class_weights") or strategy):
        if config.get("sampling_class_weights") and strategy:
            raise ValueError("Choose class weights or a sampling_strategy, not both")
        if strategy == "patient_mixed":
            scores = load_hard_negatives(config) if config.get("sampling_hard_fraction", 0) else None
            positives = load_hard_positives(config) if config.get("sampling_positive_fraction", 0) else None
            weights = mixed_patch_weights(dataset.rows, config, scores, positives)
        else:
            weights = (balanced_patch_weights(dataset.rows) if strategy == "balanced_presence"
                       else patch_weights(dataset.rows, config["sampling_class_weights"]))
        sampler = WeightedRandomSampler(weights,
                                        len(dataset), replacement=True, generator=generator)
    return DataLoader(
        dataset, batch_size=min(config["batch_size"], len(dataset)),
        shuffle=training and sampler is None, sampler=sampler, drop_last=training, num_workers=config["workers"],
        pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker,
        generator=generator,
    )


@torch.inference_mode()
def validate(model, loader, config, device, dtype):
    model.eval()
    confusion = torch.zeros((4, 4), dtype=torch.int64, device=device)
    loss_total, pixels = 0.0, 0
    for image, target, _ in tqdm(loader, desc="validation", leave=False):
        image, target = image.to(device, non_blocking=True), target.to(device, non_blocking=True)
        with autocast(device, dtype):
            logits = model(image)
            loss = configured_loss(logits, target, config)
        if not torch.isfinite(loss) or not torch.isfinite(primary_logits(logits)).all():
            raise RuntimeError("Non-finite Validation loss/logits; model selection aborted")
        n = int((target != 255).sum())
        loss_total += loss.item() * n
        pixels += n
        confusion += confusion_matrix(primary_logits(logits).argmax(1), target)
    if not pixels:
        raise RuntimeError("Validation contains no valid pixels")
    metrics = summarize(confusion.cpu().numpy())
    metrics["loss"] = loss_total / pixels
    return metrics


def configured_loss(logits, target, config):
    return segmentation_loss(
        logits, target, config["loss"], config["dice_weight"],
        config.get("label_smoothing", 0.0), config.get("aux_weight", 0.4),
        lovasz_weight=config.get("lovasz_weight", 0.3),
        focal_gamma=config.get("focal_gamma", 2.0),
        class_weights=config.get("loss_class_weights"),
        hier_weight=config.get("hier_weight", 0.0),
        boundary_weight=config.get("boundary_weight", 0.0),
        dcis_pos_weight=config.get("dcis_pos_weight", 2.0),
        hier_mode=config.get("hier_mode", "all"),
    )


def _no_decay_param(name, param):
    return (param.ndim <= 1 or name.endswith(".bias")
            or "pos_embed" in name or "position_embeddings" in name
            or "cls_token" in name or "reg_token" in name or "mask_token" in name
            or ".gamma" in name)


def make_optimizer(model, config):
    kind = config.get("optimizer", "adamw")
    lr = config["learning_rate"]
    wd = config["weight_decay"]
    head_mult = config.get("head_lr_multiplier", 1.0)
    layer_decay = config.get("layer_decay")
    no_wd_norm_bias = config.get("no_wd_norm_bias", False)

    if layer_decay is not None and hasattr(model, "layer_id") and hasattr(model, "depth"):
        buckets = {}
        depth = model.depth
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            lid = model.layer_id(name)
            if lid is None:
                param_lr = lr * head_mult
            else:
                param_lr = lr * (layer_decay ** (depth + 1 - lid))
            param_wd = 0.0 if (no_wd_norm_bias and _no_decay_param(name, param)) else wd
            key = (param_lr, param_wd)
            buckets.setdefault(key, []).append(param)
        parameters = [{"params": params, "lr": p_lr, "weight_decay": p_wd} for (p_lr, p_wd), params in buckets.items()]
    elif head_mult != 1.0 or no_wd_norm_bias:
        backbone_ids = {id(value) for value in model.encoder.parameters()}
        buckets = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            param_lr = lr if id(param) in backbone_ids else lr * head_mult
            param_wd = 0.0 if (no_wd_norm_bias and _no_decay_param(name, param)) else wd
            key = (param_lr, param_wd)
            buckets.setdefault(key, []).append(param)
        parameters = [{"params": params, "lr": p_lr, "weight_decay": p_wd} for (p_lr, p_wd), params in buckets.items()]
    else:
        parameters = model.parameters()

    if kind == "sgd":
        return torch.optim.SGD(parameters, lr=lr, weight_decay=wd, momentum=config.get("momentum", 0.99),
                               nesterov=config.get("nesterov", True))
    return {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}[kind](parameters, lr=lr, weight_decay=wd)


def atomic_save(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def training_state(model, config, epoch, metrics, optimizer, scheduler, scaler,
                   best, stale, train_rng, validation_rng, device, sampling_snapshot=None):
    return {
        "model": model.state_dict(), "config": config, "epoch": epoch, "metrics": metrics,
        "manifest_hashes": manifest_hashes(config["data_root"]),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(), "best_miou": best, "stale": stale,
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "train_loader_rng": train_rng.get_state(), "validation_loader_rng": validation_rng.get_state(),
        "sampling_artifacts": sampling_snapshot or {},
    }


def plot_history(run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (run_dir / "history.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    epochs = [int(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key in ["train_loss", "validation_loss"]:
        axes[0].plot(epochs, [float(r[key]) for r in rows], label=key)
    axes[0].set(xlabel="Epoch", ylabel="Loss"); axes[0].legend()
    axes[1].plot(epochs, [float(r["miou"]) for r in rows])
    axes[1].set(xlabel="Epoch", ylabel="Validation mIoU", ylim=(0, 1))
    fig.tight_layout(); fig.savefig(run_dir / "learning_curves.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/A_unet_ce.yaml")
    parser.add_argument("--run-name")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--seed", type=int, help="Independent seed; use a separate run name for each member")
    parser.add_argument("--overfit", type=int, default=0, help="Use N Train patches for both fitting and diagnostic scoring")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--resume", help="Resume the original run from its last.pt, including optimizer and RNG states")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    checkpoint = None
    if args.resume:
        if any(getattr(args, key) is not None for key in ["run_name", "epochs", "batch_size", "workers", "patience", "seed"]) or args.overfit or args.no_augment:
            parser.error("Resume uses the checkpoint's original settings. Do not combine with overrides.")
        checkpoint = torch.load(project_path(args.resume), map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        if config.get("architecture") == "class_probability_fusion":
            parser.error("Fusion checkpoints are frozen inference models; use tigerseg.run_fusion or tigerseg.evaluate")
        run_dir = project_path(args.resume).parent
    else:
        config = read_config(args.config)
        if (config.get("schema_version") == 1 and "experts" in config) or config.get("architecture") == "class_probability_fusion":
            parser.error("Fusion policies are inference-only; use python -m tigerseg.run_fusion --suite " + args.config)
        for key in ["run_name", "epochs", "batch_size", "workers", "patience", "seed"]:
            value = getattr(args, key)
            if value is not None:
                config[key] = value
        config["overfit"] = args.overfit
        if args.no_augment or args.overfit:
            config["augment"] = False
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", config["run_name"]) or config["run_name"] in {".", ".."}:
            parser.error("run-name must be a simple directory name")
        run_dir = project_path(config["output_root"]) / config["run_name"]
        if run_dir.exists():
            parser.error(f"Run already exists: {run_dir}. Use --resume or choose another --run-name.")
    if config["batch_size"] < 2 or config["epochs"] < 1 or config["workers"] < 0:
        parser.error("batch-size >= 2, epochs >= 1, workers >= 0 are required")
    if checkpoint and checkpoint["manifest_hashes"] != manifest_hashes(config["data_root"]):
        raise RuntimeError("Dataset manifests changed since checkpoint creation")
    sampling_snapshot = sampling_artifacts(config)
    if checkpoint and checkpoint.get("sampling_artifacts", {}) != sampling_snapshot:
        raise RuntimeError("Hard-negative sampling artifact changed since checkpoint creation")
    device = runtime_device(args.device)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    seed_everything(config["seed"])
    dtype = amp_dtype(device, config["amp"])
    rows = overfit_rows(config["data_root"], config["overfit"]) if config["overfit"] else (scope_rows(config) if config.get("train_scope") else None)
    fixed_epoch = config.get("validation_mode") == "fixed_epoch"
    if config.get("train_scope") and not fixed_epoch:
        raise ValueError("Scoped OOF training must use fixed epochs, without Validation selection")
    stop_epoch = config.get("stop_after_epoch", config["epochs"])
    if not 1 <= stop_epoch <= config["epochs"]:
        raise ValueError("stop_after_epoch must lie inside the scheduler horizon")
    train_data = make_dataset(config, "train", rows=rows, augment=config["augment"])
    validation_data = None if fixed_epoch else make_dataset(config, "train" if config["overfit"] else "validation", rows=rows if config["overfit"] else None, augment=False)
    train_rng = torch.Generator().manual_seed(config["seed"])
    validation_rng = torch.Generator().manual_seed(config["seed"] + 1)
    train_loader = make_loader(train_data, config, True, train_rng)
    validation_loader = None if fixed_epoch else make_loader(validation_data, config, False, validation_rng)
    model = build_model(config, pretrained=not bool(checkpoint) and not bool(config.get("init_checkpoint"))).to(device)
    if config.get("init_checkpoint") and not checkpoint:
        initial = torch.load(project_path(config["init_checkpoint"]), map_location="cpu", weights_only=False)
        verify_initialization(config, initial)
        model.load_state_dict(initial["model"], strict=True)
        del initial
    if config.get("calibrate_encoder_bn") and not checkpoint and not config.get("init_checkpoint"):
        calibrate_encoder_bn(model, config, device, dtype)
    optimizer = make_optimizer(model, config)
    schedule = config.get("scheduler", "cosine")
    warmup_epochs = int(config.get("warmup_epochs", 0))
    main_epochs = max(1, config["epochs"] - warmup_epochs)
    if schedule == "cosine":
        main_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=main_epochs)
    elif schedule == "constant":
        main_sched = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=main_epochs)
    elif schedule == "poly":
        main_sched = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=main_epochs, power=config.get("poly_power", 1.0))
    else:
        raise ValueError(f"Unknown scheduler {schedule}")
    if warmup_epochs > 0:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=float(config.get("warmup_start_factor", 0.1)), total_iters=warmup_epochs)
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, main_sched], milestones=[warmup_epochs])
    else:
        scheduler = main_sched
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
    start_epoch, best, stale = 0, -1.0, 0
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch, best, stale = checkpoint["epoch"], checkpoint["best_miou"], checkpoint["stale"]
        random.setstate(checkpoint["python_rng"]); np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        train_rng.set_state(checkpoint["train_loader_rng"])
        validation_rng.set_state(checkpoint["validation_loader_rng"])
        # A crash after logging but before checkpoint replacement may leave one extra row.
        history_path = run_dir / "history.csv"
        if history_path.exists():
            with history_path.open() as stream:
                history_reader = csv.DictReader(stream)
                fields = history_reader.fieldnames
                retained = [r for r in history_reader if int(r["epoch"]) <= start_epoch]
            with history_path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(retained)
        elif start_epoch:
            raise RuntimeError("Checkpoint has completed epochs but history.csv is missing")
    else:
        run_dir.mkdir(parents=True)
        write_json(run_dir / "config.json", config)
        write_json(run_dir / "provenance.json", {
            "python": platform.python_version(), "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "device": str(device),
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
            "amp_dtype": str(dtype), "manifest_hashes": manifest_hashes(config["data_root"]),
            "validation_split": "none_fixed_epoch" if fixed_epoch else "train_debug" if config["overfit"] else "validation",
            "train_patch_ids": [r["patch_id"] for r in rows] if rows else "official Train list",
            "pretraining": config.get("pretraining_description", "ImageNet encoder; randomly initialized four-class decoder"),
            "sampling_artifacts": sampling_snapshot,
        })
        if config.get("sampling_strategy") == "patient_mixed":
            write_json(run_dir / "sampling.json", sampling_report(train_data.rows, train_loader.sampler.weights))
        # Preserve initialized weights and RNGs before the first batch can fail.
        atomic_save(run_dir / "last.pt", training_state(
            model, config, 0, None, optimizer, scheduler, scaler,
            best, stale, train_rng, validation_rng, device, sampling_snapshot))
    print(json.dumps({"run_dir": str(run_dir), "train": len(train_data), "validation": len(validation_data) if validation_data is not None else 0, "config": config}, indent=2), flush=True)
    write_json(run_dir / "status.json", {"state": "training", "last_completed_epoch": start_epoch})
    fields = ["epoch", "train_loss", "validation_loss", "miou", "macro_dice", "learning_rate", "train_seconds", "epoch_seconds", "peak_gpu_gib"]
    history_path = run_dir / "history.csv"
    for epoch in range(start_epoch + 1, stop_epoch + 1):
        if config["patience"] and stale >= config["patience"]:
            break
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        set_training_phase(model, optimizer, config, epoch)
        loss_sum, valid_pixels = 0.0, 0
        learning_rate = optimizer.param_groups[0]["lr"]
        accum_steps = max(1, int(config.get("gradient_accumulation_steps", 1)))
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        for step_idx, (image, target, _) in enumerate(tqdm(train_loader, desc=f"epoch {epoch}/{config['epochs']}")):
            image, target = image.to(device, non_blocking=True), target.to(device, non_blocking=True)
            n = int((target != 255).sum())
            if not n:
                continue
            with autocast(device, dtype):
                logits = model(image)
                loss = configured_loss(logits, target, config)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            scaler.scale(loss / accum_steps).backward()
            pending += 1
            loss_sum += loss.item() * n; valid_pixels += n
            if pending == accum_steps or step_idx + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.get("gradient_clip_norm", 1.0))
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
        if pending > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.get("gradient_clip_norm", 1.0))
            scaler.step(optimizer); scaler.update()
            optimizer.zero_grad(set_to_none=True)
        if not valid_pixels:
            raise RuntimeError("No valid training pixels")
        train_seconds = time.perf_counter() - started
        metrics = None if fixed_epoch else validate(model, validation_loader, config, device, dtype)
        scheduler.step()
        improved = fixed_epoch or metrics["miou"] > best
        if improved:
            best, stale = (best if fixed_epoch else metrics["miou"]), 0
        else:
            stale += 1
        record = dict(epoch=epoch, train_loss=loss_sum / valid_pixels, validation_loss=metrics["loss"] if metrics else None, miou=metrics["miou"] if metrics else None, macro_dice=metrics["macro_dice"] if metrics else None, learning_rate=learning_rate, train_seconds=train_seconds, epoch_seconds=time.perf_counter() - started, peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0)
        with history_path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(record)
        # Best checkpoint is small and sufficient for inference; last includes training state.
        payload = {"model": model.state_dict(), "config": config, "epoch": epoch, "metrics": metrics,
                   "manifest_hashes": manifest_hashes(config["data_root"]), "sampling_artifacts": sampling_snapshot}
        if improved:
            atomic_save(run_dir / "best.pt", payload)
            if metrics:
                write_json(run_dir / "best_validation.json", metrics)
        payload = training_state(model, config, epoch, metrics, optimizer, scheduler, scaler,
                                 best, stale, train_rng, validation_rng, device, sampling_snapshot)
        atomic_save(run_dir / "last.pt", payload)
        write_json(run_dir / "status.json", {"state": "training", "last_completed_epoch": epoch, "best_miou": best})
        print(json.dumps(record), flush=True)
    if not fixed_epoch:
        plot_history(run_dir)
    write_json(run_dir / "status.json", {"state": "complete", "best_miou": None if fixed_epoch else best, "reason": "fixed_epoch_no_validation" if fixed_epoch else "early_stopping" if config["patience"] and stale >= config["patience"] else "epoch_limit"})
    print(f"Finished fixed epoch {stop_epoch}; no Validation selection" if fixed_epoch else f"Finished. Best validation mIoU={best:.4f}; checkpoint={run_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
