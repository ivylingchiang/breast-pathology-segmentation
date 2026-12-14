"""Course adaptations: official nnU-Net architecture and HookNet-inspired feature fusion.

These use the course's fixed splits and training loop, not the authors' full pipelines.
"""
import torch
from torch import nn
from torch.nn import functional as F
import segmentation_models_pytorch as smp


class NNUNet2D(nn.Module):
    def __init__(self, config):
        super().__init__()
        try:
            from dynamic_network_architectures.architectures.unet import PlainConvUNet
        except ImportError as error:
            raise ImportError("Install requirements-research.txt inside the project Conda environment") from error
        channels = config.get("nnunet_features", [32, 64, 128, 256, 512, 512])
        self.network = PlainConvUNet(
            input_channels=3, n_stages=len(channels), features_per_stage=channels,
            conv_op=nn.Conv2d, kernel_sizes=[3] * len(channels), strides=[1] + [2] * (len(channels) - 1),
            n_conv_per_stage=2, n_conv_per_stage_decoder=2, num_classes=4, conv_bias=True,
            norm_op=nn.InstanceNorm2d, norm_op_kwargs={"eps": 1e-5, "affine": True},
            nonlin=nn.LeakyReLU, nonlin_kwargs={"negative_slope": 1e-2, "inplace": True},
            deep_supervision=True,
        )
        self.network.apply(PlainConvUNet.initialize)

    @property
    def encoder(self):
        return self.network.encoder

    def forward(self, image):
        self.network.decoder.deep_supervision = self.training
        output = self.network(image)
        return {"main": output[0], "deep_supervision": output} if self.training else output


class DualScaleUNet(nn.Module):
    """Two U-Net feature branches with center-aligned late fusion, inspired by HookNet.

    Six channels carry [center RGB, surrounding RGB]. scale=1 is a same-view control.
    This is not the original HookNet's valid-convolution hooking implementation.
    """
    def __init__(self, config, pretrained=True):
        super().__init__()
        self.context_scale = config.get("context_scale", 2)
        if self.context_scale not in {1, 2, 4}:
            raise ValueError("context_scale must be 1, 2 or 4")
        kwargs = dict(encoder_name=config["encoder"],
                      encoder_weights=config["encoder_weights"] if pretrained else None,
                      classes=4, in_channels=3)
        target = smp.Unet(**kwargs)
        context = smp.Unet(**kwargs)
        self.encoder, self.decoder = target.encoder, target.decoder
        self.context_encoder, self.context_decoder = context.encoder, context.decoder
        channels = target.segmentation_head[0].in_channels
        self.fusion = nn.Sequential(nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(channels), nn.ReLU(inplace=True), nn.Conv2d(channels, 4, 1))

    def forward(self, image):
        expected = 3 if self.context_scale == 1 else 6
        if image.shape[1] != expected:
            raise ValueError(f"DualScaleUNet scale={self.context_scale} expects {expected} channels")
        local = image[:, :3]
        context = local if self.context_scale == 1 else image[:, 3:]
        local_features = self.decoder(self.encoder(local))
        context_features = self.context_decoder(self.context_encoder(context))
        height, width = context_features.shape[-2:]
        crop_h, crop_w = height // self.context_scale, width // self.context_scale
        y, x = (height - crop_h) // 2, (width - crop_w) // 2
        context_features = context_features[:, :, y:y+crop_h, x:x+crop_w]
        aligned = F.interpolate(context_features, size=local_features.shape[-2:], mode="bilinear", align_corners=False)
        return self.fusion(torch.cat([local_features, aligned], dim=1))
