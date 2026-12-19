"""Model factory and optimizer parameter groups.

arch "PFM" builds the foundation-model segmenter in src/pfm.py. Any other
arch name goes to segmentation_models_pytorch (smp), e.g. Unet, DeepLabV3Plus,
Segformer, UPerNet. timm encoders use the "tu-" prefix and may carry a
pretrained tag, e.g. "tu-convnext_small.fb_in22k_ft_in1k".
"""
import segmentation_models_pytorch as smp
import torch.nn as nn
import torch.nn.functional as F

from .data import NUM_CLASSES, scaled_size


class ScaledModel(nn.Module):
    """For a model trained at data.scale != 1: resize the native-resolution input by `scale`,
    run the model, and resize the logits back to the input size. Used for evaluation and
    inference only; checkpoints hold the inner model."""

    def __init__(self, model, scale):
        super().__init__()
        self.model, self.scale = model, scale

    def forward(self, x):
        h, w = x.shape[-2:]
        size = (scaled_size(h, self.scale), scaled_size(w, self.scale))
        y = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=self.scale < 1)
        return F.interpolate(self.model(y), size=(h, w), mode="bilinear", align_corners=False)


def with_scale(model, cfg):
    """The model as evaluation and inference should call it (wrapped when data.scale != 1)."""
    scale = cfg["data"].get("scale", 1.0)
    return ScaledModel(model, scale) if scale != 1 else model


class _MpsSafeAdaptiveAvgPool2d(nn.AdaptiveAvgPool2d):
    """Apple MPS cannot adaptive-pool when the input size is not divisible by
    the output size (UPerNet's PSP pools a 16x16 map to 3x3 and 6x6). Run that
    case on the CPU. No effect on CUDA or CPU."""

    def forward(self, x):
        out = self.output_size if isinstance(self.output_size, tuple) else (self.output_size,) * 2
        if x.device.type == "mps" and any(o and s % o for s, o in zip(x.shape[-2:], out)):
            return F.adaptive_avg_pool2d(x.cpu(), self.output_size).to(x.device)
        return super().forward(x)


def _mps_safe_pools(module):
    for name, child in module.named_children():
        if type(child) is nn.AdaptiveAvgPool2d:
            setattr(module, name, _MpsSafeAdaptiveAvgPool2d(child.output_size))
        else:
            _mps_safe_pools(child)
    return module


def _contiguous_on_mps(module, inputs):
    # BatchNorm's backward pass on Apple MPS fails on non-contiguous input
    # ("view size is not compatible ..."), which smp's SegFormer and UPerNet
    # decoders produce. Making the input contiguous changes memory layout only,
    # not the computation. Skipped on CUDA so channels_last stays intact.
    if inputs and inputs[0].device.type == "mps":
        return tuple(x.contiguous() for x in inputs)
    return None


def _mps_fixes(model):
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.register_forward_pre_hook(_contiguous_on_mps)
    return _mps_safe_pools(model)


def build_model(cfg, pretrained=True):
    """pretrained=False skips downloading weights (use when a checkpoint is loaded next)."""
    m = cfg["model"]
    if m["arch"] == "PFM":
        from .pfm import PFMSegmenter

        return _mps_fixes(PFMSegmenter(
            backbone=m["backbone"], layers=m["layers"], num_classes=NUM_CLASSES,
            pretrained=pretrained and m.get("pretrained", True), adapter=m["adapter"],
            grad_checkpointing=m["grad_checkpointing"], drop_path=m.get("drop_path", 0.0),
            freeze_blocks=m.get("freeze_blocks", 0), input_norm=m.get("input_norm", "none"),
            decoder=m.get("decoder", "upernet")))
    model = smp.create_model(
        arch=m["arch"],
        encoder_name=m["encoder"],
        encoder_weights=m.get("encoder_weights", "imagenet") if pretrained and m.get("pretrained", True) else None,
        in_channels=3,
        classes=NUM_CLASSES,
    )
    return _mps_fixes(model)


def _no_decay(name, param):
    return param.ndim <= 1 or name.endswith(".bias") or "pos_embed" in name or "position_embeddings" in name \
        or "cls_token" in name or "reg_token" in name or "mask_token" in name


def param_groups(model, cfg):
    """AdamW parameter groups.

    - encoder params get train.lr; everything else train.lr * decoder_lr_mult
    - PFM with train.layer_decay: encoder layer i gets lr * decay^(L + 1 - i)
    - train.no_wd_norm_bias: no weight decay on norms, biases and embeddings
    Each group carries "lr_scale" so the scheduler can scale it.
    """
    t = cfg["train"]
    base_lr, wd = t["lr"], t["weight_decay"]
    is_pfm = cfg["model"]["arch"] == "PFM"
    decay = t.get("layer_decay")
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if is_pfm:
            lid = model.layer_id(name)
            in_encoder = lid is not None
        else:
            in_encoder = name.startswith("encoder.")
            lid = None
        if in_encoder:
            scale = 1.0
            if decay and lid is not None:
                scale = decay ** (model.depth + 1 - lid)
            key = f"enc{lid if lid is not None else ''}"
        else:
            scale = t["decoder_lr_mult"]
            key = "dec"
        nd = t.get("no_wd_norm_bias") and _no_decay(name, p)
        key += "_nd" if nd else ""
        g = groups.setdefault(key, {"params": [], "lr_scale": scale, "weight_decay": 0.0 if nd else wd})
        g["params"].append(p)
    out = []
    for g in groups.values():
        g["lr"] = base_lr * g["lr_scale"]
        out.append(g)
    return out
