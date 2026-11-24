"""Train one segmentation model and select the best epoch on Validation.

Usage:
    python scripts/train.py --config configs/b1_unet_r34.yaml

Outputs (in outputs/<name>/):
    config.yaml        the config used
    history.csv        per-epoch train loss and Validation metrics
    best_metrics.json  Validation metrics of the best epoch (by mIoU)
Weights go to weights/<name>/best.pt.

Test is never touched here.
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import IGNORE_INDEX, PatchDataset  # noqa: E402
from src.metrics import ConfusionMatrix, format_metrics  # noqa: E402
from src.models import build_model  # noqa: E402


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


@torch.no_grad()
def evaluate(model, loader, device, max_batches=None):
    model.eval()
    cm = ConfusionMatrix()
    for i, (images, masks, _) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        logits = model(images.to(device))
        cm.update(logits.argmax(1), masks)
    return cm.compute()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, help="override config epochs")
    parser.add_argument("--max-train-batches", type=int, help="smoke test: cap batches per epoch")
    parser.add_argument("--max-val-batches", type=int, help="smoke test: cap Validation batches")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    t = cfg["train"]
    if args.epochs:
        t["epochs"] = args.epochs

    set_seed(cfg.get("seed", 42))
    device = pick_device()
    name = cfg["name"]
    out_dir = ROOT / "outputs" / name
    w_dir = ROOT / "weights" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    w_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))

    data_root = ROOT / cfg["data_root"]
    train_ds = PatchDataset(data_root, "train", augment=True)
    val_ds = PatchDataset(data_root, "validation", augment=False)
    g = torch.Generator().manual_seed(cfg.get("seed", 42))
    train_loader = DataLoader(
        train_ds, batch_size=t["batch_size"], shuffle=True, drop_last=True,
        num_workers=t["num_workers"], persistent_workers=t["num_workers"] > 0,
        worker_init_fn=seed_worker, generator=g,
    )
    val_loader = DataLoader(
        val_ds, batch_size=t["batch_size"], shuffle=False,
        num_workers=t["num_workers"], persistent_workers=t["num_workers"] > 0,
    )

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{name}] device={device} params={n_params:.1f}M train={len(train_ds)} val={len(val_ds)}")

    criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    steps_per_epoch = min(len(train_loader), args.max_train_batches or len(train_loader))
    total_steps = t["epochs"] * steps_per_epoch
    warmup = min(t.get("warmup_steps", 0), total_steps // 10)

    def lr_lambda(step):
        # Linear warmup, then cosine decay to 0.
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_miou, best_epoch = -1.0, -1
    history = []
    start = time.time()
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        running, n = 0.0, 0
        t0 = time.time()
        for i, (images, masks, _) in enumerate(train_loader):
            if args.max_train_batches and i >= args.max_train_batches:
                break
            images, masks = images.to(device), masks.to(device)
            loss = criterion(model(images), masks)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item()
            n += 1
        train_loss = running / max(1, n)
        train_time = time.time() - t0

        metrics = evaluate(model, val_loader, device, args.max_val_batches)
        row = {"epoch": epoch, "train_loss": train_loss, "lr": scheduler.get_last_lr()[0],
               "train_sec": round(train_time, 1)}
        row.update({k: v for k, v in metrics.items() if k != "confusion_matrix"})
        history.append(row)

        tag = ""
        if metrics["mIoU"] > best_miou:
            best_miou, best_epoch = metrics["mIoU"], epoch
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch}, w_dir / "best.pt")
            (out_dir / "best_metrics.json").write_text(json.dumps(
                {"epoch": epoch, "split": "validation", **metrics}, indent=2))
            tag = " *best*"
        print(f"[{name}] epoch {epoch:02d}/{t['epochs']} loss {train_loss:.4f} "
              f"({train_time:.0f}s) | val {format_metrics(metrics)}{tag}", flush=True)

        with open(out_dir / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    print(f"[{name}] done in {(time.time() - start) / 60:.1f} min. "
          f"Best Validation mIoU {best_miou:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
