import torch
import torch.nn.functional as F


def primary_logits(output):
    return output["main"] if isinstance(output, dict) else output


def _lovasz_grad(gt_sorted):
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_softmax_loss(logits, target):
    """Batch-level Lovasz-Softmax over classes present in valid pixels (255 excluded)."""
    probs = logits.float().softmax(1)
    probs = probs.permute(0, 2, 3, 1).reshape(-1, 4)
    flat_target = target.reshape(-1)
    keep = flat_target != 255
    probs, flat_target = probs[keep], flat_target[keep]
    if flat_target.numel() == 0:
        return logits.sum() * 0.0
    losses = []
    for c in range(4):
        fg = (flat_target == c).float()
        if fg.sum() == 0:
            continue
        errors = (fg - probs[:, c]).abs()
        errors_sorted, perm = torch.sort(errors, descending=True)
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg[perm])))
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def segmentation_loss(logits, target, kind="ce", dice_weight=0.5, label_smoothing=0.0, aux_weight=0.4,
                      lovasz_weight=0.3, focal_gamma=2.0, class_weights=None):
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
                loss = loss + weight / total * segmentation_loss(
                    output, labels, kind, dice_weight, label_smoothing, aux_weight,
                    lovasz_weight, focal_gamma, class_weights)
            return loss
        return (segmentation_loss(logits["main"], target, kind, dice_weight, label_smoothing, aux_weight,
                                  lovasz_weight, focal_gamma, class_weights)
                + aux_weight * segmentation_loss(logits["aux"], target, kind, dice_weight, label_smoothing, aux_weight,
                                                 lovasz_weight, focal_gamma, class_weights))
    # Compute probabilities/reductions in FP32 even when model forward uses AMP.
    logits = logits.float()
    valid = target != 255
    valid_count = valid.sum()
    ce_weight = None
    if class_weights is not None:
        ce_weight = torch.as_tensor(class_weights, dtype=torch.float32, device=logits.device)
    if kind in {"focal_dice_lovasz", "focal_dice"}:
        ce_pix = F.cross_entropy(logits, target, weight=ce_weight, ignore_index=255,
                                 reduction="none", label_smoothing=label_smoothing)
        pt = torch.exp(-ce_pix[valid]) if valid_count > 0 else ce_pix.new_zeros(())
        ce = (((1.0 - pt) ** focal_gamma) * ce_pix[valid]).sum() / valid_count.clamp_min(1) if valid_count > 0 else logits.sum() * 0.0
    else:
        if ce_weight is not None:
            ce_pix = F.cross_entropy(logits, target, weight=ce_weight, ignore_index=255,
                                     reduction="none", label_smoothing=label_smoothing)
            pixel_w = torch.where(valid, ce_weight[target.clamp(max=3)], torch.zeros_like(ce_pix))
            ce = ce_pix[valid].sum() / pixel_w[valid].sum().clamp_min(1e-6) if valid_count > 0 else logits.sum() * 0.0
        else:
            ce = F.cross_entropy(logits, target, ignore_index=255, reduction="sum", label_smoothing=label_smoothing) / valid_count.clamp_min(1)
    if kind == "ce":
        return ce
    if kind == "lovasz":
        return lovasz_softmax_loss(logits, target)
    if kind == "ce_lovasz":
        return (1.0 - lovasz_weight) * ce + lovasz_weight * lovasz_softmax_loss(logits, target)
    if kind not in {"ce_dice", "jaccard", "nnunet_ce_dice", "ce_dice_lovasz", "focal_dice_lovasz", "focal_dice"}:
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
    if kind in {"ce_dice", "focal_dice"}:
        return (1 - dice_weight) * ce + dice_weight * dice
    lovasz = lovasz_softmax_loss(logits, target)
    ce_w = max(0.0, 1.0 - dice_weight - lovasz_weight)
    return ce_w * ce + dice_weight * dice + lovasz_weight * lovasz
