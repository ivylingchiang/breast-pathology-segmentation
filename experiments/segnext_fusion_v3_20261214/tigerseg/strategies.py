"""Train-only sampling, stain perturbation, and TIAger's encoder warmup."""
import numpy as np
import torch


def patch_weights(rows, class_weights):
    counts = torch.tensor([[int(row[f"class_{c}_pixels"]) for c in range(4)] for row in rows], dtype=torch.float64)
    if any(row["split"] != "train" for row in rows):
        raise ValueError("Weighted sampling is restricted to the official Train split")
    weights = torch.tensor(class_weights, dtype=torch.float64)
    if weights.shape != (4,) or not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Need four finite positive class sampling weights")
    return ((counts * weights).sum(1) / counts.sum(1).clamp_min(1)).clamp_min(1e-8)


def balanced_patch_weights(rows):
    """Uniformly choose a present class, then uniformly choose a patch containing it.

    This is a fixed-patch approximation of pathology class-balanced region sampling.
    It does not guarantee balanced pixels or four classes in every batch.
    """
    if any(row["split"] != "train" for row in rows):
        raise ValueError("Balanced sampling is restricted to the official Train split")
    present = torch.tensor([[int(row[f"class_{c}_pixels"]) > 0 for c in range(4)] for row in rows], dtype=torch.float64)
    count = present.sum(0)
    supported = count > 0
    if not supported.any():
        raise ValueError("No valid labelled Train pixels")
    return (present[:, supported] / count[supported]).sum(1) / supported.sum()


# Fixed H&E optical-density basis. No fitting to Validation/Test statistics.
STAIN_MATRIX = np.array([[0.650, 0.072], [0.704, 0.990], [0.286, 0.105]], dtype=np.float32)
STAIN_INVERSE = np.linalg.pinv(STAIN_MATRIX)


def stain_augment(image, valid, scale_range=(0.8, 1.2), shift_range=(-0.02, 0.02)):
    """Perturb H&E optical-density concentrations while preserving valid mask and white slides."""
    source = image.astype(np.float32)
    optical_density = -np.log((source + 1.0) / 256.0)
    concentrations = optical_density @ STAIN_INVERSE.T
    scale = np.random.uniform(scale_range[0], scale_range[1], size=(2,)).astype(np.float32)
    shift = np.random.uniform(shift_range[0], shift_range[1], size=(2,)).astype(np.float32)
    # Apply only the concentration delta, preserving the residual outside the H&E subspace.
    delta = (concentrations * (scale - 1.0) + shift) @ STAIN_MATRIX.T
    altered = np.clip(256.0 * np.exp(-(optical_density + delta)) - 1.0, 0, 255).astype(np.uint8)
    tissue = valid & (source.min(-1) < 240)
    return np.where(tissue[:, :, None], altered, image).astype(np.uint8)


def set_training_phase(model, optimizer, config, epoch):
    warmup = config.get("freeze_encoder_epochs", 0)
    if not warmup:
        return
    frozen = epoch <= warmup
    model.encoder.requires_grad_(not frozen)
    if frozen:
        model.encoder.eval()  # Frozen ImageNet BatchNorm statistics must also stay fixed.
    lr = config["learning_rate"] if frozen else config["finetune_learning_rate"]
    for group in optimizer.param_groups:
        group["lr"] = lr


@torch.no_grad()
def calibrate_encoder_bn(model, config, device, dtype):
    """Initialize running statistics on unaugmented official Train only, without gradients.

    VAN's high-order LKA can overflow on pathology with ImageNet BN statistics.
    Keep pretrained weights/architecture; estimate all BN moments in one Train pass.
    DropPath/dropout stay disabled so stochastic layers do not distort calibration.
    """
    from torch.utils.data import DataLoader
    from .data import make_dataset
    norms = [m for m in model.encoder.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    momenta = [m.momentum for m in norms]
    was_training = model.training
    model.encoder.eval()
    for norm in norms:
        norm.reset_running_stats(); norm.momentum = None; norm.train()
    from .train_scope import scope_rows
    dataset = (make_dataset(config, "train", rows=scope_rows(config), augment=False) if config.get("train_scope")
               else make_dataset(config, "train", augment=False))
    loader = DataLoader(dataset, batch_size=config["batch_size"], num_workers=config["workers"],
                        shuffle=False, pin_memory=device.type == "cuda",
                        generator=torch.Generator().manual_seed(config["seed"] + 2))
    print(f"Calibrating {len(norms)} encoder BatchNorm layers on {len(dataset)} official Train patches", flush=True)
    for image, _, _ in loader:
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            image = image.to(device, non_blocking=True)
            features = (model.calibration_features(image) if hasattr(model, "calibration_features")
                        else model.encoder(image))
        if any(not torch.isfinite(value).all() for value in features):
            raise RuntimeError("Non-finite features during Train-only BatchNorm calibration")
    for norm, momentum in zip(norms, momenta):
        norm.momentum = momentum
    model.train(was_training)
    print("Train-only BatchNorm calibration complete", flush=True)
