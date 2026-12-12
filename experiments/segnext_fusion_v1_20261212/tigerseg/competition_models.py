"""Four-class adaptations of public TIGER methods; see references/SOURCES.txt.

AIVIS components below are ported from its Apache-2.0 OpenMMLab fork.
Copyright (c) OpenMMLab. All rights reserved. See references/OpenMMLab_LICENSE.
"""
import math
from argparse import Namespace
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.resnet import Bottleneck, ResNet

from .common import PROJECT

VAN_URL = "https://huggingface.co/Visual-Attention-Network/VAN-Base-original/resolve/main/van_base_828.pth.tar"
RESNET_URL = "https://download.openmmlab.com/pretrain/third_party/resnet101_v1c-e67eebb6.pth"


def imagenet_state(url):
    # The official VAN classification archive also stores harmless argparse metadata.
    with torch.serialization.safe_globals([Namespace]):
        return torch.hub.load_state_dict_from_url(
            url, model_dir=str(PROJECT / ".cache/torch/hub/checkpoints"),
            map_location="cpu", weights_only=True,
        )


def resize(value, size):
    return F.interpolate(value, size=size, mode="bilinear", align_corners=False)


class BiototemVAN(nn.Module):
    def __init__(self, pretrained, standard_uper=False):
        super().__init__()
        from .vendor.biototem.impl_van import VAN
        from .vendor.biototem.impl_uper import LikeUPerHead
        from .vendor.biototem.impl_fcn import FCNHead
        self.encoder = VAN(
            img_size=512, patch_size=4, embed_dims=[64, 128, 320, 512],
            num_heads=[1, 2, 5, 8], mlp_ratios=[8, 8, 4, 4], qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), depths=[3, 3, 12, 3],
            sr_ratios=[8, 4, 2, 1], drop_path_rate=0.1,
        )
        if pretrained:
            state = imagenet_state(VAN_URL)["state_dict"]
            state = {k: v for k, v in state.items() if not k.startswith("head.")}
            self.encoder.load_state_dict(state, strict=True)
        if standard_uper:
            from .upernet import UPerNetHead
            self.decoder = UPerNetHead()
        else:
            self.decoder = LikeUPerHead([64, 128, 320, 512], 4096, 256, 4, [1, 1, 2, 3])
        self.auxiliary = FCNHead(
            in_channels=320, in_index=2, channels=256, num_classes=4,
            num_convs=2, concat_input=True, dropout_ratio=0.1,
            norm_cfg={"type": "BN", "requires_grad": False}, align_corners=False,
        )

    def forward(self, image):
        features = self.encoder(image)
        main = resize(self.decoder(features), image.shape[-2:])
        if self.training:
            return {"main": main, "aux": resize(self.auxiliary(features), image.shape[-2:])}
        return main


class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mlp = nn.Sequential(nn.Flatten(), nn.Linear(channels, channels // 16),
                                 nn.ReLU(), nn.Linear(channels // 16, channels))

    def forward(self, value):
        gate = self.mlp(F.adaptive_avg_pool2d(value, 1)) + self.mlp(F.adaptive_max_pool2d(value, 1))
        return value * gate.sigmoid()[:, :, None, None]


class AttentionBottleneck(Bottleneck):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cbam = ChannelAttention(self.conv3.out_channels)

    def forward(self, image):
        value = self.relu(self.bn1(self.conv1(image)))
        value = self.relu(self.bn2(self.conv2(value)))
        value = self.cbam(self.bn3(self.conv3(value)))
        identity = image if self.downsample is None else self.downsample(image)
        return self.relu(value + identity)


def conv_bn_relu(cin, cout, kernel=3):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class AttentionResNet101(ResNet):
    def __init__(self, pretrained):
        super().__init__(AttentionBottleneck, [3, 4, 23, 3])
        del self.conv1, self.bn1, self.fc, self.avgpool
        # ResNet-V1c uses a three-convolution deep stem and strided projection shortcuts.
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        for module in self.stem.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if pretrained:
            source = imagenet_state(RESNET_URL)
            state = source.get("state_dict", source)
            state = {k.removeprefix("module."): v for k, v in state.items()
                     if not k.removeprefix("module.").startswith("fc.")}
            missing, unexpected = self.load_state_dict(state, strict=False)
            if unexpected or any(".cbam." not in key for key in missing):
                raise RuntimeError(f"Unexpected ImageNet checkpoint mismatch: {missing}, {unexpected}")

    def forward(self, image):
        value = self.maxpool(self.stem(image))
        outputs = []
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            value = layer(value); outputs.append(value)
        return outputs


class UpBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        # AIVIS/MMCV InterpConv defaults to bilinear upsampling followed by a 1x1 conv.
        self.up_conv = conv_bn_relu(cin, cout, 1)
        self.lateral = conv_bn_relu(512, cout, 1)
        self.convs = nn.Sequential(conv_bn_relu(cout * 2, cout), conv_bn_relu(cout, cout))

    def forward(self, skip, value):
        return self.convs(torch.cat([self.lateral(skip), self.up_conv(resize(value, skip.shape[-2:]))], 1))


class AivisUPerUHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.ppm = nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(scale), conv_bn_relu(2048, 512, 1))
                                  for scale in [1, 2, 3, 6]])
        self.bottleneck = conv_bn_relu(4096, 512)
        self.laterals = nn.ModuleList([conv_bn_relu(cin, 512, 1) for cin in [256, 512, 1024]])
        self.fpn_convs = nn.ModuleList([conv_bn_relu(512, 512) for _ in range(3)])
        self.fpn_bottleneck = conv_bn_relu(2048, 512)
        self.up_blocks = nn.ModuleList([UpBlock(512, 256), UpBlock(256, 128), UpBlock(128, 64)])
        self.dropout = nn.Dropout2d(0.1)
        self.classifier = nn.Conv2d(64, 4, 1)

    def forward(self, features):
        last = features[-1]
        top = self.bottleneck(torch.cat([last] + [resize(pool(last), last.shape[-2:]) for pool in self.ppm], 1))
        laterals = [layer(value) for layer, value in zip(self.laterals, features[:-1])] + [top]
        for index in range(3, 0, -1):
            laterals[index-1] = laterals[index-1] + resize(laterals[index], laterals[index-1].shape[-2:])
        # AIVIS V2 fuses at the coarsest level, then uses three U-Net skip blocks.
        fpn = [layer(value) for layer, value in zip(self.fpn_convs, laterals[:-1])] + [laterals[-1]]
        value = self.fpn_bottleneck(torch.cat([resize(item, top.shape[-2:]) for item in fpn], 1))
        for block, skip in zip(self.up_blocks, reversed(laterals[:-1])):
            value = block(skip, value)
        return self.classifier(self.dropout(value))


class AivisSegmentation(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.encoder = AttentionResNet101(pretrained)
        self.decoder = AivisUPerUHead()
        self.auxiliary = nn.Sequential(conv_bn_relu(1024, 256), nn.Dropout2d(0.1), nn.Conv2d(256, 4, 1))

    def forward(self, image):
        features = self.encoder(image)
        main = resize(self.decoder(features), image.shape[-2:])
        if self.training:
            return {"main": main, "aux": resize(self.auxiliary(features[2]), image.shape[-2:])}
        return main


class ProbabilityEnsemble(nn.Module):
    """Return log of arithmetic mean class probabilities, never average raw logits."""
    def __init__(self, members):
        super().__init__()
        if not members:
            raise ValueError("Ensemble needs at least one member")
        self.members = nn.ModuleList(members)

    def forward(self, image):
        total = None
        for member in self.members:
            log_prob = member(image).float().log_softmax(1)
            total = log_prob if total is None else torch.logaddexp(total, log_prob)
        return total - math.log(len(self.members))
