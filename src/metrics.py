"""Dataset-level segmentation metrics.

TP, FP and FN are summed over the whole split before IoU and Dice are
computed, so patches that lack a class do not distort that class's score.
Pixels labelled 255 are excluded.
"""
import torch

from .data import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES


class ConfusionMatrix:
    def __init__(self, num_classes=NUM_CLASSES):
        self.n = num_classes
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    @torch.no_grad()
    def update(self, pred, target):
        """pred, target: integer tensors of the same shape."""
        pred = pred.reshape(-1).cpu()
        target = target.reshape(-1).cpu()
        keep = target != IGNORE_INDEX
        idx = target[keep] * self.n + pred[keep]
        self.mat += torch.bincount(idx, minlength=self.n * self.n).reshape(self.n, self.n)

    def compute(self):
        m = self.mat.double()
        tp = m.diag()
        fp = m.sum(0) - tp  # predicted as class c, truly another class
        fn = m.sum(1) - tp  # truly class c, predicted as another class
        iou = tp / (tp + fp + fn).clamp(min=1)
        dice = 2 * tp / (2 * tp + fp + fn).clamp(min=1)
        result = {
            "mIoU": iou.mean().item(),
            "mDice": dice.mean().item(),
            "pixel_acc": (tp.sum() / m.sum().clamp(min=1)).item(),
        }
        for c, name in enumerate(CLASS_NAMES):
            result[f"IoU_{c}"] = iou[c].item()
            result[f"Dice_{c}"] = dice[c].item()
        result["confusion_matrix"] = self.mat.tolist()
        return result


def format_metrics(m):
    per_class = "  ".join(f"{c}:{m[f'IoU_{c}']:.3f}" for c in range(NUM_CLASSES))
    return f"mIoU {m['mIoU']:.4f}  mDice {m['mDice']:.4f}  acc {m['pixel_acc']:.4f}  IoU[{per_class}]"

