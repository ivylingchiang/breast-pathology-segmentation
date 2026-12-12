import torch
import torch.nn.functional as F


def primary_logits(output):
    return output["main"] if isinstance(output, dict) else output


def segmentation_loss(logits, target, kind="ce", dice_weight=0.5, label_smoothing=0.0, aux_weight=0.4):
    if isinstance(logits, dict):
        if "deep_supervision" in logits:
            outputs = logits["deep_supervision"]
            weights = [1 / (2 ** i) for i in range(len(outputs))]
            if len(weights) > 1:
                weights[-1] = 0.0
            total = sum(weights)
            loss = outputs[0].float().sum() * 0.0
            for output, weight in zip(outputs, weights):
                if not weight:
                    continue
                labels = (target if output.shape[-2:] == target.shape[-2:] else
                          F.interpolate(target[:, None].float(), size=output.shape[-2:], mode="nearest")[:, 0].long())
                loss = loss + weight / total * segmentation_loss(output, labels, kind, dice_weight, label_smoothing)
            return loss
        return (segmentation_loss(logits["main"], target, kind, dice_weight, label_smoothing)
                + aux_weight * segmentation_loss(logits["aux"], target, kind, dice_weight, label_smoothing))
    # Compute probabilities/reductions in FP32 even when model forward uses AMP.
    logits = logits.float()
    valid = target != 255
    valid_count = valid.sum()
    ce = F.cross_entropy(logits, target, ignore_index=255, reduction="sum", label_smoothing=label_smoothing) / valid_count.clamp_min(1)
    if kind == "ce":
        return ce
    if kind not in {"ce_dice", "jaccard", "nnunet_ce_dice"}:
        raise ValueError(kind)
    safe_target = target.masked_fill(~valid, 0)
    one_hot = F.one_hot(safe_target, num_classes=4).permute(0, 3, 1, 2).float()
    valid = valid[:, None]
    one_hot = one_hot * valid
    probabilities = logits.softmax(dim=1) * valid
    axes = (0, 2, 3)
    intersection = (probabilities * one_hot).sum(axes)
    if kind == "jaccard":
        # TIAger's squared-denominator soft Jaccard, epsilon=1. Ignore applies to both terms.
        union = probabilities.square().sum(axes) + one_hot.square().sum(axes) - intersection
        return (1 - (intersection + 1.0) / (union + 1.0)).mean()
    denominator = probabilities.sum(axes) + one_hot.sum(axes)
    if kind == "nnunet_ce_dice":
        # nnU-Net-style batch Dice excludes background class 0; all foreground classes enter.
        foreground_dice = 1 - (2 * intersection[1:] + 1e-5) / (denominator[1:] + 1e-5)
        return ce + foreground_dice.mean()
    present = one_hot.sum(axes) > 0
    per_class = 1 - (2 * intersection + 1e-6) / (denominator + 1e-6)
    # Only classes represented in this batch enter Dice; CE still penalizes false positives.
    dice = (per_class * present).sum() / present.sum().clamp_min(1)
    return (1 - dice_weight) * ce + dice_weight * dice
