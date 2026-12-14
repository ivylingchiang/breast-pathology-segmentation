"""Frozen, class-aware probability fusion, including mixed local/context inputs.

Level 1 averages seed probabilities *within* each expert. Level 2 mixes experts
with one weight per class. No labels enter forward(), and no gate is fitted.
"""
import math

import torch
from torch import nn


ARCHITECTURE = "class_probability_fusion"
ENSEMBLE_ARCHITECTURES = {ARCHITECTURE, "probability_ensemble"}


def fusion_layout(config):
    """Validate the saved contract before constructing any expensive backbone."""
    members = config.get("member_configs", [])
    groups = config.get("fusion_groups", [])
    if not members or not groups:
        raise ValueError("Fusion needs member_configs and fusion_groups")
    if any(c["architecture"] in ENSEMBLE_ARCHITECTURES for c in members):
        raise ValueError("Nested ensembles are unsupported; list seed members explicitly")
    scales = [c.get("context_scale", 1) for c in members]
    if any(s not in {1, 2, 4} for s in scales):
        raise ValueError("Fusion context_scale must be 1, 2, or 4")
    context_scales = set(scales) - {1}
    if len(context_scales) > 1:
        raise ValueError("One fusion input cannot supply both context_scale=2 and 4")
    required_scale = max(scales)
    if config.get("context_scale", 1) != required_scale:
        raise ValueError("Fusion context_scale must match its widest member view")
    used, names = [], set()
    for group in groups:
        name, indices = group["name"], group["members"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Expert group names must be nonempty and distinct")
        names.add(name)
        if not indices or any(type(i) is not int for i in indices):
            raise ValueError("Expert groups need integer member indices")
        used.extend(indices)
        temperature = group.get("temperature", 1.0)
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Expert temperature must be finite and positive")
    if sorted(used) != list(range(len(members))):
        raise ValueError("Every member must belong to exactly one expert group")
    weights = torch.as_tensor(config.get("fusion_weights", []), dtype=torch.float64)
    if weights.shape != (len(groups), 4) or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("fusion_weights must be a finite nonnegative [experts, 4] matrix")
    if (weights.sum(0) <= 0).any() or (weights.sum(1) <= 0).any():
        raise ValueError("Every class and expert must have positive total weight")
    # A class is averaged over experts, independently of arbitrary weight scale.
    return scales, weights / weights.sum(0, keepdim=True)


class ClassProbabilityFusion(nn.Module):
    def __init__(self, members, config):
        super().__init__()
        self.scales, weights = fusion_layout(config)
        if len(members) != len(self.scales):
            raise ValueError("Member module count differs from member_configs")
        self.members = nn.ModuleList(members)
        self.groups = config["fusion_groups"]
        self.context_scale = config.get("context_scale", 1)
        self.register_buffer("class_weights", weights.float())
        temperatures = config.get("group_temperatures", [1.0] * len(self.groups))
        bias = config.get("class_bias", [1.0] * 4)
        if len(temperatures) != len(self.groups) or len(bias) != 4 or any(not math.isfinite(x) or x <= 0 for x in [*temperatures, *bias]):
            raise ValueError("Positive finite group temperatures/class biases required")
        self.group_temperatures, self.class_bias = temperatures, bias
        self.fusion_gate = None
        if config.get("fusion_gate"):
            from .fusion_gate import ExpertGate
            self.fusion_gate = ExpertGate(weights.float(), config["fusion_gate"]["kind"])
        self.offload_members = False  # Runtime choice; never changes the saved policy.
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        if mode:
            raise RuntimeError("ClassProbabilityFusion is frozen inference; do not train it on Validation")
        return super().train(False)

    def prepare_for_inference(self, device, offload_members=False):
        self.offload_members = bool(offload_members)
        self.to("cpu" if self.offload_members else device)
        return self.eval()

    @torch.inference_mode()
    def forward(self, image):
        expected_channels = 6 if self.context_scale > 1 else 3
        if image.ndim != 4 or image.shape[1] != expected_channels:
            raise ValueError(f"Fusion expects N,{expected_channels},H,W local/context input")
        fused = torch.zeros((image.shape[0], 4, *image.shape[-2:]), device=image.device, dtype=torch.float32)
        experts = []
        for group_index, group in enumerate(self.groups):
            expert = torch.zeros_like(fused)
            for index in group["members"]:
                member = self.members[index]
                if self.offload_members:
                    member.to(image.device)
                try:
                    view = image if self.scales[index] > 1 else image[:, :3]
                    logits = member(view)
                    if not isinstance(logits, torch.Tensor) or logits.shape != fused.shape:
                        raise ValueError("Each expert must return N,4,H,W logits in eval mode")
                    if not torch.isfinite(logits).all():
                        raise RuntimeError(f"Non-finite expert logits: {group['name']} member {index}")
                    expert.add_((logits.float() / group.get("temperature", 1.0)).softmax(1))
                    del logits
                finally:
                    if self.offload_members:
                        member.to("cpu")
            expert.div_(len(group["members"]))
            temperature = self.group_temperatures[group_index]
            if temperature != 1:
                expert = (expert.clamp_min(1e-30).log() / temperature).softmax(1)
            if self.fusion_gate is not None:
                experts.append(expert)
            fused.add_(expert * self.class_weights[group_index].to(image.device)[None, :, None, None])
        if self.fusion_gate is not None:
            self.fusion_gate.to(image.device)
            fused = self.fusion_gate(torch.stack(experts, 1)).exp()
        fused.mul_(torch.tensor(self.class_bias, device=image.device)[None, :, None, None])
        # Class-specific averaging does not itself sum to one across classes.
        # Renormalize, then return log-probabilities for the existing evaluator.
        fused.clamp_min_(torch.finfo(torch.float32).tiny)
        fused.div_(fused.sum(1, keepdim=True))
        return fused.log_()
