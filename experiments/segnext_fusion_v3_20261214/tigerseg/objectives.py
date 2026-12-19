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


def _hierarchical_pathology_loss(logits, target, valid, dcis_pos_weight=2.0, hier_mode="all"):
    """Enforce clinical tissue hierarchy: Epithelial vs Stroma, Benign vs Neoplastic, DCIS vs Invasive."""
    if hier_mode not in {"all", "dcis_only"}:
        raise ValueError(f"Unknown hier_mode: {hier_mode}")
    if valid.sum() == 0:
        return logits.sum() * 0.0
    terms = []
    if hier_mode == "all":
        # 1. Epithelial ({1, 2, 3}) vs Other ({0})
        epi_logit = torch.logsumexp(logits[:, 1:], dim=1) - logits[:, 0]
        epi_tgt = (target > 0).float()
        terms.append(F.binary_cross_entropy_with_logits(epi_logit[valid], epi_tgt[valid]))

        # 2. Benign Gland ({3}) vs Neoplastic ({1, 2}) restricted to epithelial pixels
        epi_mask = valid & (target > 0)
        if epi_mask.any():
            ben_logit = logits[:, 3] - torch.logsumexp(logits[:, 1:3], dim=1)
            ben_tgt = (target == 3).float()
            terms.append(F.binary_cross_entropy_with_logits(ben_logit[epi_mask], ben_tgt[epi_mask]))

    # 3. Conditional DCIS ({2}) vs Invasive ({1}) restricted to neoplastic pixels (focal + gentle pos weight)
    mal_mask = valid & ((target == 1) | (target == 2))
    if mal_mask.any():
        dcis_logit = (logits[:, 2] - logits[:, 1])[mal_mask]
        dcis_tgt = (target[mal_mask] == 2).float()
        bce = F.binary_cross_entropy_with_logits(dcis_logit, dcis_tgt, reduction="none")
        pt = torch.exp(-bce)
        pw = torch.where(dcis_tgt > 0.5, float(dcis_pos_weight), 1.0)
        terms.append((((1.0 - pt) ** 1.5) * pw * bce).sum() / pw.sum().clamp_min(1.0))

    if not terms:
        return logits.sum() * 0.0
    return torch.stack(terms).mean()


def _boundary_contour_loss(probs, one_hot, valid):
    """Differentiable morphological contour Dice + L1 loss for foreground classes 1..3."""
    valid_f = valid.float()
    # Ignore boundaries near padded/invalid 255 pixels so padding edges are never penalized
    safe_valid = -F.max_pool2d(-valid_f, kernel_size=5, stride=1, padding=2) > 0.5
    if not safe_valid.any():
        return probs.sum() * 0.0
    fg_gt = one_hot[:, 1:]
    fg_pr = probs[:, 1:]
    gt_edge = (F.max_pool2d(fg_gt, 5, 1, 2) - (-F.max_pool2d(-fg_gt, 5, 1, 2))) * safe_valid
    pr_edge = (F.max_pool2d(fg_pr, 3, 1, 1) - (-F.max_pool2d(-fg_pr, 3, 1, 1))) * safe_valid
    axes = (0, 2, 3)
    inter = (pr_edge * gt_edge).sum(axes)
    denom = pr_edge.sum(axes) + gt_edge.sum(axes)
    present = gt_edge.sum(axes) > 0
    dice = 1.0 - (2.0 * inter + 1e-4) / (denom + 1e-4)
    edge_dice = (dice * present).sum() / present.sum().clamp_min(1)
    edge_l1 = (pr_edge - gt_edge).abs().sum() / (3.0 * safe_valid.float().sum().clamp_min(1.0))
    return edge_dice + edge_l1


def segmentation_loss(logits, target, kind="ce", dice_weight=0.5, label_smoothing=0.0, aux_weight=0.4,
                      lovasz_weight=0.3, focal_gamma=2.0, class_weights=None,
                      hier_weight=0.0, boundary_weight=0.0, dcis_pos_weight=2.0, hier_mode="all"):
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
                    lovasz_weight, focal_gamma, class_weights,
                    hier_weight=hier_weight, boundary_weight=boundary_weight, dcis_pos_weight=dcis_pos_weight,
                    hier_mode=hier_mode)
            return loss
        return (segmentation_loss(logits["main"], target, kind, dice_weight, label_smoothing, aux_weight,
                                  lovasz_weight, focal_gamma, class_weights,
                                  hier_weight=hier_weight, boundary_weight=boundary_weight, dcis_pos_weight=dcis_pos_weight,
                                  hier_mode=hier_mode)
                + aux_weight * segmentation_loss(logits["aux"], target, kind, dice_weight, label_smoothing, aux_weight,
                                                 lovasz_weight, focal_gamma, class_weights,
                                                 hier_weight=hier_weight, boundary_weight=boundary_weight, dcis_pos_weight=dcis_pos_weight,
                                                 hier_mode=hier_mode))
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
        base_loss = ce
    elif kind == "lovasz":
        base_loss = lovasz_softmax_loss(logits, target)
    elif kind == "ce_lovasz":
        base_loss = (1.0 - lovasz_weight) * ce + lovasz_weight * lovasz_softmax_loss(logits, target)
    elif kind not in {"ce_dice", "jaccard", "nnunet_ce_dice", "ce_dice_lovasz", "focal_dice_lovasz", "focal_dice"}:
        raise ValueError(kind)
    else:
        safe_target = target.masked_fill(~valid, 0)
        one_hot = F.one_hot(safe_target, num_classes=4).permute(0, 3, 1, 2).float()
        valid_4d = valid[:, None]
        one_hot = one_hot * valid_4d
        probabilities = logits.softmax(dim=1) * valid_4d
        axes = (0, 2, 3)
        intersection = (probabilities * one_hot).sum(axes)
        if kind == "jaccard":
            # TIAger's squared-denominator soft Jaccard, epsilon=1. Ignore applies to both terms.
            union = probabilities.square().sum(axes) + one_hot.square().sum(axes) - intersection
            base_loss = (1 - (intersection + 1.0) / (union + 1.0)).mean()
        else:
            denominator = probabilities.sum(axes) + one_hot.sum(axes)
            if kind == "nnunet_ce_dice":
                # nnU-Net-style batch Dice excludes background class 0; all foreground classes enter.
                foreground_dice = 1 - (2 * intersection[1:] + 1e-5) / (denominator[1:] + 1e-5)
                base_loss = ce + foreground_dice.mean()
            else:
                present = one_hot.sum(axes) > 0
                per_class = 1 - (2 * intersection + 1e-6) / (denominator + 1e-6)
                # Only classes represented in this batch enter Dice; CE still penalizes false positives.
                dice = (per_class * present).sum() / present.sum().clamp_min(1)
                if kind in {"ce_dice", "focal_dice"}:
                    base_loss = (1 - dice_weight) * ce + dice_weight * dice
                else:
                    lovasz = lovasz_softmax_loss(logits, target)
                    ce_w = max(0.0, 1.0 - dice_weight - lovasz_weight)
                    base_loss = ce_w * ce + dice_weight * dice + lovasz_weight * lovasz
                if boundary_weight > 0:
                    base_loss = base_loss + float(boundary_weight) * _boundary_contour_loss(probabilities, one_hot, valid_4d)
        if hier_weight > 0:
            base_loss = base_loss + float(hier_weight) * _hierarchical_pathology_loss(
                logits, target, valid, dcis_pos_weight=dcis_pos_weight, hier_mode=hier_mode
            )
        return base_loss
    if hier_weight > 0:
        base_loss = base_loss + float(hier_weight) * _hierarchical_pathology_loss(
            logits, target, valid, dcis_pos_weight=dcis_pos_weight, hier_mode=hier_mode
        )
    if boundary_weight > 0:
        safe_target = target.masked_fill(~valid, 0)
        one_hot = F.one_hot(safe_target, num_classes=4).permute(0, 3, 1, 2).float() * valid[:, None]
        probabilities = logits.softmax(dim=1) * valid[:, None]
        base_loss = base_loss + float(boundary_weight) * _boundary_contour_loss(probabilities, one_hot, valid[:, None])
    return base_loss
