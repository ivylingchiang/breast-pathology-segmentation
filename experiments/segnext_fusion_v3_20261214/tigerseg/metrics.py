import numpy as np
import torch

from .common import CLASS_NAMES


def confusion_matrix(prediction, target):
    valid = target != 255
    encoded = target[valid].long() * 4 + prediction[valid].long()
    return torch.bincount(encoded, minlength=16).reshape(4, 4)


def summarize(confusion):
    matrix = np.asarray(confusion, dtype=np.float64)
    true = matrix.sum(1)
    predicted = matrix.sum(0)
    tp = matrix.diagonal()
    union = true + predicted - tp
    dice_denominator = true + predicted
    iou = np.divide(tp, union, out=np.full(4, np.nan), where=union > 0)
    dice = np.divide(2 * tp, dice_denominator, out=np.full(4, np.nan), where=dice_denominator > 0)
    nullable = lambda x: float(x) if np.isfinite(x) else None
    average = lambda x: nullable(np.nanmean(x)) if np.isfinite(x).any() else None
    return {
        "miou": average(iou),
        "macro_dice": average(dice),
        "pixel_accuracy": nullable(tp.sum() / matrix.sum()) if matrix.sum() else None,
        "per_class": {
            name: {"iou": nullable(iou[c]), "dice": nullable(dice[c]), "true_pixels": int(true[c])}
            for c, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": matrix.astype(np.int64).tolist(),
        "aggregation": "Sum confusion over all valid pixels first; average classes 0..3. A class absent from both truth and prediction is null and excluded from the macro mean.",
    }
