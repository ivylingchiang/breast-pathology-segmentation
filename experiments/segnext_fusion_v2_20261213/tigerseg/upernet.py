"""Native PyTorch standard UPerNet head (PSP + top-down FPN).

Adapted from OpenMMLab UPerHead v1.2.2, Apache-2.0.
Copyright (c) OpenMMLab. All rights reserved.
Source: https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/mmseg/models/decode_heads/uper_head.py
License: references/OpenMMLab_LICENSE. No MMCV dependency; single-device BatchNorm.
"""
import torch
from torch import nn
from torch.nn import functional as F


def conv_norm_relu(cin, cout, kernel):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=False),
    )


def upsample(value, size):
    return F.interpolate(value, size=size, mode="bilinear", align_corners=False)


class UPerNetHead(nn.Module):
    """Fuse four encoder scales at stride 4; caller restores input resolution."""
    def __init__(self, in_channels=(64, 128, 320, 512), channels=512,
                 classes=4, pool_scales=(1, 2, 3, 6), dropout=0.1):
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError("UPerNetHead requires four feature levels")
        self.pool_scales = tuple(pool_scales)
        self.ppm = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(scale), conv_norm_relu(in_channels[-1], channels, 1))
            for scale in self.pool_scales
        ])
        self.psp_bottleneck = conv_norm_relu(in_channels[-1] + len(self.ppm) * channels, channels, 3)
        self.laterals = nn.ModuleList([conv_norm_relu(cin, channels, 1) for cin in in_channels[:-1]])
        self.smoothing = nn.ModuleList([conv_norm_relu(channels, channels, 3) for _ in in_channels[:-1]])
        self.fusion = conv_norm_relu(len(in_channels) * channels, channels, 3)
        self.dropout = nn.Dropout2d(dropout)
        self.classifier = nn.Conv2d(channels, classes, 1)

    def forward(self, features):
        if len(features) != 4:
            raise ValueError("Expected four encoder feature maps")
        deepest = features[-1]
        pooled = [deepest] + [upsample(branch(deepest), deepest.shape[-2:]) for branch in self.ppm]
        top = self.psp_bottleneck(torch.cat(pooled, dim=1))
        pyramid = [layer(feature) for layer, feature in zip(self.laterals, features[:-1])] + [top]
        for index in range(len(pyramid) - 1, 0, -1):
            pyramid[index - 1] = pyramid[index - 1] + upsample(pyramid[index], pyramid[index - 1].shape[-2:])
        outputs = [layer(feature) for layer, feature in zip(self.smoothing, pyramid[:-1])] + [pyramid[-1]]
        # Standard UPerNet fuses at the finest feature level, unlike AIVIS UPer-UHead-V2.
        fused = self.fusion(torch.cat([upsample(value, outputs[0].shape[-2:]) for value in outputs], dim=1))
        return self.classifier(self.dropout(fused))
