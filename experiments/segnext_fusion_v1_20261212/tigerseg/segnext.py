"""SegNeXt-S native HamHead port; official MSCAN backbone is vendored.

Original: Visual-Attention-Network/SegNeXt, Apache-2.0.
See tigerseg/vendor/segnext/LICENSE, NOTICE.txt and references/segnext_ham_head.py.txt.
Adaptations: FP32 NMF, device-agnostic tensors, fixed evaluation basis for repeatability.
"""
import torch
from argparse import Namespace
from torch import nn
from torch.nn import functional as F

from .common import PROJECT

MSCAN_S_URL = "https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segnext/mscan_s_20230227-f33ccdf2.pth"


def conv_gn(cin, cout, relu=True, norm=True):
    layers = [nn.Conv2d(cin, cout, 1, bias=not norm)]
    if norm:
        layers.append(nn.GroupNorm(32, cout))
    if relu:
        layers.append(nn.ReLU(inplace=False))
    return nn.Sequential(*layers)


class NMF2D(nn.Module):
    def __init__(self, channels=256, rank=16):
        super().__init__()
        self.rank = rank
        initial = torch.rand(channels, rank, generator=torch.Generator().manual_seed(0))
        self.register_buffer("eval_bases", F.normalize(initial, dim=0))

    def forward(self, image):
        # Matrix updates/reductions stay in FP32 under outer bf16 autocast.
        with torch.autocast(device_type=image.device.type, enabled=False):
            batch, channels, height, width = image.shape
            values = image.float().reshape(batch, channels, height * width)
            if self.training:
                bases = F.normalize(torch.rand(batch, channels, self.rank, device=image.device), dim=1)
            else:
                bases = self.eval_bases[None].expand(batch, -1, -1).contiguous()
            coefficients = (values.transpose(1, 2) @ bases).softmax(-1)
            for _ in range(6 if self.training else 7):
                coefficients = coefficients * (values.transpose(1, 2) @ bases) / (coefficients @ (bases.transpose(1, 2) @ bases) + 1e-6)
                bases = bases * (values @ coefficients) / (bases @ (coefficients.transpose(1, 2) @ coefficients) + 1e-6)
            coefficients = coefficients * (values.transpose(1, 2) @ bases) / (coefficients @ (bases.transpose(1, 2) @ bases) + 1e-6)
            result = (bases @ coefficients.transpose(1, 2)).reshape(batch, channels, height, width)
        return result.to(image.dtype)


class LightHamHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.squeeze = conv_gn(128 + 320 + 512, 256)
        self.ham_in = conv_gn(256, 256, relu=False, norm=False)
        self.nmf = NMF2D()
        self.ham_out = conv_gn(256, 256, relu=False)
        self.align = conv_gn(256, 256)
        self.classifier = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(256, 4, 1))

    def forward(self, features):
        selected = features[1:]
        resized = [F.interpolate(value, size=selected[0].shape[-2:], mode="bilinear", align_corners=False) for value in selected]
        squeezed = self.squeeze(torch.cat(resized, 1))
        reconstructed = self.ham_out(self.nmf(F.relu(self.ham_in(squeezed))))
        return self.classifier(self.align(F.relu(squeezed + reconstructed)))


class SegNeXtSmall(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        from .vendor.segnext.mscan import MSCAN
        self.encoder = MSCAN(embed_dims=[64, 128, 320, 512], mlp_ratios=[8, 8, 4, 4],
                             depths=[2, 2, 4, 2], drop_path_rate=0.1, norm_cfg={"type": "BN"})
        self.encoder.init_weights()
        if pretrained:
            with torch.serialization.safe_globals([Namespace]):
                payload = torch.hub.load_state_dict_from_url(MSCAN_S_URL, model_dir=str(PROJECT / ".cache/torch/hub/checkpoints"),
                                                             map_location="cpu", weights_only=True, check_hash=True)
            state = payload.get("state_dict", payload)
            state = {key.removeprefix("module.").removeprefix("backbone."): value for key, value in state.items()
                     if not key.removeprefix("module.").startswith(("head.", "decode_head.", "auxiliary_head."))}
            # OpenMMLab flattens the MLP depthwise-conv wrapper; the author's code nests it.
            state = {(key.replace(".mlp.dwconv.", ".mlp.dwconv.dwconv.")
                      if ".mlp.dwconv." in key and ".mlp.dwconv.dwconv." not in key else key): value
                     for key, value in state.items()}
            self.encoder.load_state_dict(state, strict=True)
        self.decoder = LightHamHead()

    def forward(self, image):
        result = self.decoder(self.encoder(image))
        return F.interpolate(result, size=image.shape[-2:], mode="bilinear", align_corners=False)


class SegNeXtContext(nn.Module):
    """One shared MSCAN encoder, center-aligned multiscale features, matched-view control."""
    def __init__(self, config, pretrained=True):
        super().__init__()
        self.context_scale = config.get("context_scale", 2)
        if self.context_scale not in {1, 2}:
            raise ValueError("SegNeXtContext requires context_scale 1 or 2")
        base = SegNeXtSmall(pretrained=pretrained)
        self.encoder, self.decoder = base.encoder, base.decoder
        self.fusions = nn.ModuleList([nn.Sequential(nn.Conv2d(c * 2, c, 1, bias=False),
                                                    nn.GroupNorm(32, c), nn.ReLU(inplace=False))
                                     for c in [128, 320, 512]])

    def paired_views(self, image):
        expected = 3 if self.context_scale == 1 else 6
        if image.shape[1] != expected:
            raise ValueError(f"SegNeXtContext expects {expected} channels")
        local = image[:, :3]
        context = local if self.context_scale == 1 else image[:, 3:]
        return torch.cat([local, context], dim=0)

    def calibration_features(self, image):
        return self.encoder(self.paired_views(image))

    def forward(self, image):
        features = self.calibration_features(image)
        batch = image.shape[0]
        fused = [features[0][:batch]]
        for feature, fusion in zip(features[1:], self.fusions):
            local, context = feature[:batch], feature[batch:]
            h, w = context.shape[-2:]
            ch, cw = max(1, h // self.context_scale), max(1, w // self.context_scale)
            y, x = (h - ch) // 2, (w - cw) // 2
            context = F.interpolate(context[:, :, y:y+ch, x:x+cw], size=local.shape[-2:],
                                    mode="bilinear", align_corners=False)
            fused.append(fusion(torch.cat([local, context], dim=1)))
        return F.interpolate(self.decoder(fused), size=image.shape[-2:], mode="bilinear", align_corners=False)
