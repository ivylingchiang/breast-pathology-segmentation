"""Minimal native PyTorch replacements for MSCAN's MMCV utilities."""
import torch
from torch import nn


class BaseModule(nn.Module):
    def __init__(self, init_cfg=None):
        super().__init__()
        self.init_cfg = init_cfg


def build_norm_layer(config, channels):
    if config.get("type", "BN") not in {"BN", "SyncBN"}:
        raise ValueError("MSCAN adapter supports BN/SyncBN only")
    norm = nn.BatchNorm2d(channels, eps=config.get("eps", 1e-5), momentum=config.get("momentum", 0.1))
    norm.requires_grad_(config.get("requires_grad", True))
    return "bn", norm


def constant_init(module, val, bias=0):
    nn.init.constant_(module.weight, val)
    if module.bias is not None:
        nn.init.constant_(module.bias, bias)


def normal_init(module, mean=0, std=1, bias=0):
    nn.init.normal_(module.weight, mean, std)
    if module.bias is not None:
        nn.init.constant_(module.bias, bias)


def trunc_normal_init(module, std=1, bias=0):
    nn.init.trunc_normal_(module.weight, std=std)
    if module.bias is not None:
        nn.init.constant_(module.bias, bias)
