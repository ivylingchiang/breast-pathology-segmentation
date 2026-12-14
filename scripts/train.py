"""Train one segmentation model and select the best epoch on Validation.

Usage:
    python scripts/train.py --config configs/b3_segformer_mitb2.yaml
    python scripts/train.py --config configs/exp/t2_cnx_lovasz_sd42.yaml --set train.batch_size=8
    python scripts/train.py --config ... --smoke        # 1 epoch, 3 train / 2 val batches

Outputs (outputs/<name>/, or outputs/_smoke/<name>/ with --smoke):
    config.yaml        the fully expanded config
    history.csv        per-epoch losses and Validation metrics
    best_metrics.json  Validation metrics of the best epoch (by mIoU)
    patch_cm_best.npz  per-patch confusion matrices at the best epoch
    summary.json       written last; its presence marks the run as finished
Weights: weights/<name>/best.pt (EMA weights if EMA is on, fp16). With
train.save_final, weights/<name>/final.pt holds the last epoch's weights in the
same format. While the run is in progress, weights/<name>/last.pt holds the
full training state, and restarting the same command resumes from it.

Exit codes: 0 ok, 3 out of memory, 4 loss NaN/inf for 20 steps in a row, 1 other.

Test is never touched here.
"""
import argparse
import copy
import csv
import json
import math
import os
import random
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import dump_config, from_dict, load_raw  # noqa: E402
from src.data import (IGNORE_INDEX, PatchDataset, RoiCropDataset, class_aware_weights,  # noqa: E402
                      class_freq)
from src.losses import build_loss  # noqa: E402
from src.metrics import batch_confusion, format_metrics, metrics_from_cm  # noqa: E402
from src.models import build_model, param_groups, with_scale  # noqa: E402

EXIT_OOM, EXIT_NAN = 3, 4


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(worker_id):
    # Give every DataLoader worker its own NumPy seed for augmentation.
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def apply_overrides(cfg, items):
    """--set a.b.c=value (value parsed as YAML)."""
    for item in items or []:
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            if node.get(p) is None:
                node[p] = {}
            node = node[p]
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def amp_context(device, amp):
    if device.type != "cuda" or amp == "off":
        return nullcontext, None
    dtype = torch.bfloat16 if amp == "bf16" and torch.cuda.is_bf16_supported() else torch.float16
    return (lambda: torch.autocast("cuda", dtype=dtype)), dtype


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


class EMA:
    """Exponential moving average of weights, with the usual early-step warm-up.

    device="cpu" keeps the average in CPU memory (train.ema_device): the same update, for a model
    whose weights, gradients, AdamW state and a GPU copy of the average do not fit together
    (H-optimus-0, 1.1B params). Each update copies the weights through pinned buffers; evaluation
    moves the average to the GPU and back (to_eval / from_eval)."""

    def __init__(self, model, decay, device=None):
        self.module = copy.deepcopy(model).eval()
        if device is not None:
            self.module.to(device)
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0
        self.device = torch.device(device) if device is not None else None
        self._bufs = None

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        params = [p.detach() for p in model.parameters()]
        ema_params = list(self.module.parameters())
        if params and params[0].device != ema_params[0].device:
            if self._bufs is None:
                self._bufs = [torch.empty_like(e, pin_memory=params[0].is_cuda) for e in ema_params]
            for b, p in zip(self._bufs, params):
                b.copy_(p, non_blocking=True)
            if params[0].is_cuda:
                torch.cuda.synchronize(params[0].device)
            params = self._bufs
        for e, p in zip(ema_params, params):
            e.lerp_(p, 1 - d)
        for e, b in zip(self.module.buffers(), model.buffers()):
            e.copy_(b)

    def to_eval(self, device):
        if self.device is not None:
            self.module.to(device)
        return self.module

    def from_eval(self):
        if self.device is not None:
            self.module.to(self.device)


@torch.no_grad()
def evaluate(model, loader, device, autocast, channels_last=False, max_batches=None):
    """Returns (dataset metrics, per-patch confusion (N, C, C) numpy, patch ids)."""
    model.eval()
    per_patch, ids = [], []
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        images = batch["image"].to(device, non_blocking=True)
        if channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        with autocast():
            logits = model(images)
        pred = logits.argmax(1)
        per_patch.append(batch_confusion(pred, batch["mask"].to(device)).cpu())
        ids.extend(batch["id"])
    cms = torch.cat(per_patch).numpy()
    return metrics_from_cm(cms.sum(0)), cms, ids


def half_state_dict(model):
    return {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}


def atomic_save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build_train_set(cfg, data_root):
    d = cfg["data"]
    kd = cfg.get("kd")
    if d["source"] == "roi_crop":
        if kd:
            raise ValueError("kd works with data.source=patches only")
        return RoiCropDataset(data_root, "train", crop=d["crop"], mix=d["roi_crop_mix"],
                              epoch_len=d["epoch_len"], aug_cfg=d["aug"], scale=d["scale"])
    if d["scale"] < 1:
        raise ValueError("data.scale < 1 needs data.source=roi_crop (a 512 px patch has no wider view)")
    soft = (ROOT / kd["soft_labels"]) if kd else None
    return PatchDataset(data_root, "train", augment=True, aug_cfg=d["aug"], soft_labels=soft, scale=d["scale"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", help="override, e.g. train.batch_size=8")
    parser.add_argument("--epochs", type=int, help="override config epochs")
    parser.add_argument("--smoke", action="store_true", help="1 epoch, 3 train and 2 val batches, outputs/_smoke")
    parser.add_argument("--max-train-batches", type=int, help="cap batches per epoch")
    parser.add_argument("--max-val-batches", type=int, help="cap Validation batches")
    parser.add_argument("--force", action="store_true", help="retrain even if summary.json exists")
    args = parser.parse_args()

    cfg = from_dict(apply_overrides(load_raw(args.config), args.set))
    t = cfg["train"]
    if args.epochs:
        t["epochs"] = args.epochs
    if args.smoke:
        t["epochs"] = 1
        args.max_train_batches = args.max_train_batches or 3
        args.max_val_batches = args.max_val_batches or 2
        t["num_workers"] = min(t["num_workers"], 2)

    name = cfg["name"]
    sub = Path("_smoke") / name if args.smoke else Path(name)
    out_dir, w_dir = ROOT / "outputs" / sub, ROOT / "weights" / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    w_dir.mkdir(parents=True, exist_ok=True)
    summary_path, last_path = out_dir / "summary.json", w_dir / "last.pt"
    if summary_path.exists() and not args.force and not args.smoke:
        print(f"[{name}] already finished ({summary_path}); use --force to retrain")
        return
    if args.smoke and last_path.exists():
        last_path.unlink()
    dump_config(cfg, out_dir / "config.yaml")

    seed = cfg.get("seed", 42)
    set_seed(seed)
    device = pick_device()
    autocast, amp_dtype = amp_context(device, t["amp"])
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_root = ROOT / cfg["data_root"]
    train_ds = build_train_set(cfg, data_root)
    val_ds = PatchDataset(data_root, "validation", augment=False)
    g = torch.Generator()
    sampler = None
    if cfg["data"]["sampler"] == "class_aware":
        if not isinstance(train_ds, PatchDataset):
            raise ValueError("class_aware sampler needs data.source=patches")
        sw = cfg["data"]["sampler_weights"]
        weights = class_aware_weights(data_root, train_ds.ids, sw["insitu"], sw["normal"], sw["min_frac"])
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True, generator=g)
    nw = t["num_workers"]
    train_loader = DataLoader(
        train_ds, batch_size=t["batch_size"], shuffle=sampler is None and isinstance(train_ds, PatchDataset),
        sampler=sampler, drop_last=True, num_workers=nw, worker_init_fn=seed_worker, generator=g,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(val_ds, batch_size=t["batch_size"], shuffle=False, num_workers=nw,
                            persistent_workers=nw > 0, pin_memory=device.type == "cuda")

    model = build_model(cfg)
    if cfg.get("init_from"):
        ckpt = torch.load(ROOT / cfg["init_from"], map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"[{name}] initialised from {cfg['init_from']}")
    channels_last = bool(t["channels_last"]) and device.type == "cuda"
    model.to(device)
    if channels_last:
        model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{name}] device={device} amp={amp_dtype} params={n_params:.1f}M "
          f"train={len(train_ds)} val={len(val_ds)} commit={git_commit()}", flush=True)

    loss_fn = build_loss(cfg, class_freq(data_root), device)
    groups = param_groups(model, cfg)
    optimizer = torch.optim.AdamW(groups, lr=t["lr"], weight_decay=t["weight_decay"])
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None
    ema = EMA(model, t["ema"], t.get("ema_device")) if t.get("ema") else None

    accum = max(1, t["grad_accum"])
    batches = min(len(train_loader), args.max_train_batches or len(train_loader))
    steps_per_epoch = max(1, batches // accum)
    total_steps = t["epochs"] * steps_per_epoch
    if t.get("warmup_epochs") is not None:
        warmup = int(t["warmup_epochs"] * steps_per_epoch)
    else:
        warmup = min(t.get("warmup_steps", 0), total_steps // 10)

    def lr_lambda(step):
        # Linear warmup, then cosine decay to 0.
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    state = {"epoch": 0, "best_miou": -1.0, "best_epoch": -1, "history": [], "nan_streak": 0}
    if last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        if ema is not None and ck.get("ema"):
            ema.module.load_state_dict(ck["ema"])
            ema.updates = ck.get("ema_updates", 0)
        state.update(ck["state"])
        print(f"[{name}] resumed after epoch {state['epoch']}", flush=True)

    eval_every = max(1, t.get("eval_every", 1))
    start = time.time()
    for epoch in range(state["epoch"] + 1, t["epochs"] + 1):
        g.manual_seed(seed * 1000 + epoch)  # same shuffle on resume
        np.random.seed(seed * 1000 + epoch)
        model.train()
        sums, n = {}, 0
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_loader):
            if i >= batches:
                break
            images = batch["image"].to(device, non_blocking=True)
            if channels_last:
                images = images.contiguous(memory_format=torch.channels_last)
            masks = batch["mask"].to(device, non_blocking=True)
            soft = batch["soft"].to(device, non_blocking=True) if "soft" in batch else None
            kd_mask = None
            if soft is not None:
                kd_mask = masks != IGNORE_INDEX
                if cfg["kd"].get("on_ignored_tissue", True):
                    kd_mask = kd_mask | (batch["tissue"].to(device) == 1)
            with autocast():
                logits = model(images)
            loss, parts = loss_fn(logits, masks, epoch, soft=soft, kd_mask=kd_mask)
            if not torch.isfinite(loss):
                state["nan_streak"] += 1
                optimizer.zero_grad(set_to_none=True)
                if state["nan_streak"] >= 20:
                    print(f"[{name}] loss not finite for 20 steps, stopping", flush=True)
                    sys.exit(EXIT_NAN)
                continue
            state["nan_streak"] = 0
            loss = loss / accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if (i + 1) % accum == 0:
                if t.get("grad_clip"):
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema is not None:
                    ema.update(model)
            sums["loss"] = sums.get("loss", 0.0) + float(loss.detach()) * accum
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            n += 1
        train_time = time.time() - t0
        row = {"epoch": epoch, "lr": scheduler.get_last_lr()[0], "train_sec": round(train_time, 1)}
        row.update({f"train_{k}": v / max(1, n) for k, v in sums.items()})

        tag = ""
        if epoch % eval_every == 0 or epoch == t["epochs"]:
            eval_model = ema.to_eval(device) if ema is not None else model
            t1 = time.time()
            # Validation patches stay at 512 native px; with data.scale != 1 the model input is resized.
            metrics, cms, ids = evaluate(with_scale(eval_model, cfg), val_loader, device, autocast, channels_last,
                                         args.max_val_batches)
            row["eval_sec"] = round(time.time() - t1, 1)
            row.update({k: v for k, v in metrics.items() if k != "confusion_matrix"})
            if metrics["mIoU"] > state["best_miou"]:
                state["best_miou"], state["best_epoch"] = metrics["mIoU"], epoch
                atomic_save({"model": half_state_dict(eval_model), "config": cfg, "epoch": epoch,
                             "ema": ema is not None}, w_dir / "best.pt")
                (out_dir / "best_metrics.json").write_text(json.dumps(
                    {"epoch": epoch, "split": "validation", **metrics}, indent=2))
                np.savez_compressed(out_dir / "patch_cm_best.npz", cm=cms, ids=np.array(ids))
                tag = " *best*"
            if ema is not None:
                ema.from_eval()
            print(f"[{name}] epoch {epoch:02d}/{t['epochs']} loss {row.get('train_loss', float('nan')):.4f} "
                  f"({train_time:.0f}s) | val {format_metrics(metrics)}{tag}", flush=True)
        else:
            print(f"[{name}] epoch {epoch:02d}/{t['epochs']} loss {row.get('train_loss', float('nan')):.4f} "
                  f"({train_time:.0f}s)", flush=True)
        state["history"].append(row)
        state["epoch"] = epoch

        keys = []
        for r in state["history"]:
            keys += [k for k in r if k not in keys]
        with open(out_dir / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(state["history"])

        atomic_save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict() if scaler else None,
            "ema": ema.module.state_dict() if ema else None, "ema_updates": ema.updates if ema else 0,
            "state": state, "config": cfg,
        }, last_path)

    if t.get("save_final"):
        # Last epoch's weights; also right after a resume that found every epoch done.
        final_model = ema.module if ema is not None else model
        atomic_save({"model": half_state_dict(final_model), "config": cfg, "epoch": state["epoch"],
                     "ema": ema is not None}, w_dir / "final.pt")

    evals = [r for r in state["history"] if "mIoU" in r]
    k = max(1, math.ceil(0.2 * len(evals)))
    tail = evals[-k:]
    summary = {
        "name": name, "stage": cfg.get("stage"), "priority": cfg.get("priority"), "status": "done",
        "best_mIoU": state["best_miou"], "best_epoch": state["best_epoch"],
        "last_mIoU": evals[-1]["mIoU"] if evals else None,
        "stable_mIoU": float(np.mean([r["mIoU"] for r in tail])) if tail else None,
        **{f"stable_IoU_{c}": float(np.mean([r[f"IoU_{c}"] for r in tail])) for c in range(4) if tail},
        "final_weights": bool(t.get("save_final")),
        "epochs": t["epochs"], "sec_per_epoch": float(np.mean([r["train_sec"] for r in state["history"]])),
        "train_minutes": round((time.time() - start) / 60, 1),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
        "device": str(torch.cuda.get_device_name(0) if device.type == "cuda" else device),
        "git_commit": git_commit(), "smoke": bool(args.smoke),
    }
    best = json.loads((out_dir / "best_metrics.json").read_text()) if (out_dir / "best_metrics.json").exists() else {}
    summary.update({f"best_IoU_{c}": best.get(f"IoU_{c}") for c in range(4)})
    summary_path.write_text(json.dumps(summary, indent=2))
    if last_path.exists():
        last_path.unlink()
    print(f"[{name}] done in {(time.time() - start) / 60:.1f} min. Best Validation mIoU "
          f"{state['best_miou']:.4f} at epoch {state['best_epoch']}; stable mIoU {summary['stable_mIoU']:.4f}",
          flush=True)


if __name__ == "__main__":
    try:
        main()
    except torch.OutOfMemoryError as e:
        print(f"OUT OF MEMORY: {e}", flush=True)
        sys.exit(EXIT_OOM)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"OUT OF MEMORY: {e}", flush=True)
            sys.exit(EXIT_OOM)
        raise
