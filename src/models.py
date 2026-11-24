"""Model factory built on segmentation_models_pytorch (smp)."""
import segmentation_models_pytorch as smp

from .data import NUM_CLASSES


def _make_contiguous(module, inputs):
    return tuple(x.contiguous() for x in inputs)


def build_model(cfg):
    m = cfg["model"]
    model = smp.create_model(
        arch=m["arch"],
        encoder_name=m["encoder"],
        encoder_weights=m.get("encoder_weights", "imagenet"),
        in_channels=3,
        classes=NUM_CLASSES,
    )
    # smp 0.5.0's SegFormer decoder feeds a non-contiguous tensor into a
    # Conv+BatchNorm block. BatchNorm's backward pass on Apple MPS fails on
    # that ("view size is not compatible ..."). Making the input contiguous
    # changes memory layout only, not the computation.
    fuse = getattr(getattr(model, "decoder", None), "fuse_stage", None)
    if fuse is not None:
        fuse.register_forward_pre_hook(_make_contiguous)
    return model
