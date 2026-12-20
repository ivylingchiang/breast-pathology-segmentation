"""Segmentation losses. Every loss ignores pixels labelled 255.

build_loss(cfg, class_freq) returns a callable:
    total, parts = loss_fn(logits, target, epoch, soft=None, kd_mask=None)
`parts` maps each active term to its float value for logging.
"""
import torch
import torch.nn.functional as F

from .data import IGNORE_INDEX, NUM_CLASSES


# --- Lovász-Softmax (Berman et al., CVPR 2018) -------------------------------
# Adapted from https://github.com/bermanmaxim/LovaszSoftmax (MIT licence).

def _lovasz_grad(gt_sorted):
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_softmax(logits, target):
    """Batch-level Lovász-Softmax over classes present in the batch."""
    probs = logits.float().softmax(1)
    c = probs.shape[1]
    probs = probs.permute(0, 2, 3, 1).reshape(-1, c)
    target = target.reshape(-1)
    keep = target != IGNORE_INDEX
    probs, target = probs[keep], target[keep]
    if target.numel() == 0:
        return logits.sum() * 0.0
    losses = []
    for k in range(c):
        fg = (target == k).float()
        if fg.sum() == 0:
            continue
        errors = (fg - probs[:, k]).abs()
        errors_sorted, perm = torch.sort(errors, descending=True)
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg[perm])))
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


# --- Dice and Focal ------------------------------------------------------------

def soft_dice(logits, target, eps=1.0):
    """1 - mean soft Dice over classes present in the batch."""
    probs = logits.float().softmax(1)
    valid = (target != IGNORE_INDEX).unsqueeze(1).float()
    onehot = F.one_hot(target.clamp(max=NUM_CLASSES - 1), NUM_CLASSES).permute(0, 3, 1, 2).float()
    onehot = onehot * valid
    probs = probs * valid
    dims = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    denom = probs.sum(dims) + onehot.sum(dims)
    present = onehot.sum(dims) > 0
    if not present.any():
        return logits.sum() * 0.0
    dice = (2 * inter + eps) / (denom + eps)
    return 1.0 - dice[present].mean()


def focal_loss(logits, target, gamma=2.0, weight=None):
    ce = F.cross_entropy(logits.float(), target, weight=weight, ignore_index=IGNORE_INDEX, reduction="none")
    keep = target != IGNORE_INDEX
    if not keep.any():
        return logits.sum() * 0.0
    pt = torch.exp(-ce[keep])
    return ((1 - pt) ** gamma * ce[keep]).mean()


# --- In situ vs Invasive -----------------------------------------------------------

def subtype_loss(logits, target, insitu_weight=1.0):
    """Cross-entropy between Invasive (1) and In situ (2), on pixels labelled one of the two,
    using those two logits only.

    The 4-class CE is dominated by tumour vs Other (Other is ~63% of pixels, In situ ~3%); this term
    trains the In situ / Invasive decision on its own, as the "DCIS vs invasive" branch of a
    hierarchical loss does. insitu_weight > 1 weights In situ pixels more (they are ~9% of tumour).
    """
    keep = (target == 1) | (target == 2)
    if not keep.any():
        return logits.sum() * 0.0
    two = logits.float()[:, 1:3].permute(0, 2, 3, 1)[keep]
    t = (target[keep] == 2).long()
    w = torch.tensor([1.0, float(insitu_weight)], device=logits.device)
    return F.cross_entropy(two, t, weight=w)


def hier_loss(logits, target, mode="all", dcis_pos_weight=2.0):
    """Three-level hierarchical loss of the exp/segnext-fusion track (Kevin's v3,
    experiments/segnext_fusion_v3_20261214/tigerseg/objectives.py, _hierarchical_pathology_loss), ported as is.

    Mean of up to three binary terms on the 4-class logits:
      1. epithelium {1, 2, 3} vs Other {0}            (all pixels; logsumexp of 1..3 against 0)
      2. Normal gland {3} vs tumour {1, 2}            (epithelium pixels)
      3. In situ {2} vs Invasive {1}                  (tumour pixels; focal, gamma 1.5, In situ weighted by dcis_pos_weight)
    mode "dcis_only" keeps term 3 only (close to subtype_loss, which is plain weighted CE on the same pixels).
    """
    if mode not in ("all", "dcis_only"):
        raise ValueError(f"unknown hier mode: {mode}")
    logits = logits.float()
    valid = target != IGNORE_INDEX
    if not valid.any():
        return logits.sum() * 0.0
    terms = []
    if mode == "all":
        epi = torch.logsumexp(logits[:, 1:], dim=1) - logits[:, 0]
        terms.append(F.binary_cross_entropy_with_logits(epi[valid], (target[valid] > 0).float()))
        epi_mask = valid & (target > 0)
        if epi_mask.any():
            ben = logits[:, 3] - torch.logsumexp(logits[:, 1:3], dim=1)
            terms.append(F.binary_cross_entropy_with_logits(ben[epi_mask], (target[epi_mask] == 3).float()))
    mal = valid & ((target == 1) | (target == 2))
    if mal.any():
        x = (logits[:, 2] - logits[:, 1])[mal]
        y = (target[mal] == 2).float()
        bce = F.binary_cross_entropy_with_logits(x, y, reduction="none")
        pt = torch.exp(-bce)
        pw = torch.where(y > 0.5, float(dcis_pos_weight), 1.0)
        terms.append((((1.0 - pt) ** 1.5) * pw * bce).sum() / pw.sum().clamp_min(1.0))
    if not terms:
        return logits.sum() * 0.0
    return torch.stack(terms).mean()


# --- Knowledge distillation -----------------------------------------------------

def kd_loss(logits, teacher_probs, mask, T=2.0):
    """T^2 * KL(teacher_T || student_T) averaged over pixels where mask is True.

    teacher_probs: (B, C, H, W) probabilities at temperature 1. They are
    re-tempered as p^(1/T) / sum, which equals softmax(logits / T).
    """
    if not mask.any():
        return logits.sum() * 0.0
    log_ps = F.log_softmax(logits.float() / T, dim=1)
    t = teacher_probs.float().clamp(min=1e-6) ** (1.0 / T)
    t = t / t.sum(1, keepdim=True)
    kl = (t * (t.log() - log_ps)).sum(1)
    return kl[mask].mean() * T * T


# --- Builder -------------------------------------------------------------------

def class_weights_from_freq(spec, class_freq):
    if spec is None:
        return None
    if spec == "sqrt_inv":
        w = torch.tensor(class_freq, dtype=torch.float32).clamp(min=1e-6) ** -0.5
        return w / w.mean()
    return torch.tensor(spec, dtype=torch.float32)


def build_loss(cfg, class_freq=None, device="cpu"):
    lc = cfg["loss"]
    kd = cfg.get("kd")
    weight = class_weights_from_freq(lc["class_weights"], class_freq)
    if weight is not None:
        weight = weight.to(device)

    def loss_fn(logits, target, epoch, soft=None, kd_mask=None):
        parts = {}
        total = logits.new_zeros((), dtype=torch.float32)
        hard_scale = 1.0 - kd["alpha"] if kd else 1.0
        if lc["ce"]:
            ce = F.cross_entropy(logits.float(), target, weight=weight, ignore_index=IGNORE_INDEX,
                                 label_smoothing=lc["label_smoothing"])
            if torch.isnan(ce):  # whole batch ignored
                ce = logits.sum() * 0.0
            total = total + hard_scale * lc["ce"] * ce
            parts["ce"] = ce
        if lc["lovasz"] and epoch >= lc["lovasz_start_epoch"]:
            lv = lovasz_softmax(logits, target)
            total = total + hard_scale * lc["lovasz"] * lv
            parts["lovasz"] = lv
        if lc["dice"]:
            d = soft_dice(logits, target)
            total = total + hard_scale * lc["dice"] * d
            parts["dice"] = d
        if lc["focal"]:
            fl = focal_loss(logits, target, lc["focal_gamma"], weight)
            total = total + hard_scale * lc["focal"] * fl
            parts["focal"] = fl
        if lc.get("subtype"):
            st = subtype_loss(logits, target, lc.get("subtype_insitu_weight", 1.0))
            total = total + hard_scale * lc["subtype"] * st
            parts["subtype"] = st
        if lc.get("hier"):  # loss.hier (weight), loss.hier_mode, loss.hier_dcis_pos_weight; off unless set
            hl = hier_loss(logits, target, lc.get("hier_mode", "all"), lc.get("hier_dcis_pos_weight", 2.0))
            total = total + hard_scale * lc["hier"] * hl
            parts["hier"] = hl
        if kd and soft is not None:
            k = kd_loss(logits, soft, kd_mask, kd.get("T", 2.0))
            total = total + kd["alpha"] * k
            parts["kd"] = k
        return total, {k: float(v.detach()) for k, v in parts.items()}

    return loss_fn
