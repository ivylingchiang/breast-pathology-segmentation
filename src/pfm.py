"""Pathology foundation model (ViT) encoder + UPerNet decoder.

Backbones:
    hf:<repo>       transformers AutoModel (Dinov2Model), e.g. hf:owkin/phikon-v2
    timm:<name>     timm ViT, e.g. timm:hf-hub:MahmoodLab/uni

The ViT returns one 1/16-resolution token map per layer. Four chosen layers
become a feature pyramid (ViTDet / BEiT style):
    layer a -> 2 transposed convs -> 1/4
    layer b -> 1 transposed conv  -> 1/8
    layer c -> identity           -> 1/16
    layer d -> max pool           -> 1/32
An optional CNN branch on the raw image adds local detail at 1/4 and 1/8
(the "CNN adapter" that PFM-DenseBench found to work best). The pyramid goes
into smp's UPerNetDecoder.

`layer_id(name)` gives each parameter's depth for layer-wise LR decay:
0 = embeddings, 1..L = transformer blocks, L + 1 = everything after the ViT.
"""
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.base import SegmentationHead
from segmentation_models_pytorch.decoders.upernet.decoder import UPerNetDecoder


def _conv_bn_relu(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class _HFViT(nn.Module):
    def __init__(self, repo, pretrained, grad_ckpt, drop_path=0.0, reentrant=True):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        # SDPA uses flash / memory-efficient attention on CUDA; eager attention
        # would materialise B x heads x N x N scores (N = 4096 tokens at 1024 px).
        if pretrained:
            self.vit = AutoModel.from_pretrained(repo, attn_implementation="sdpa", drop_path_rate=drop_path)
        else:
            self.vit = AutoModel.from_config(AutoConfig.from_pretrained(repo, drop_path_rate=drop_path),
                                             attn_implementation="sdpa")
        cfg = self.vit.config
        self.dim, self.depth, self.patch = cfg.hidden_size, cfg.num_hidden_layers, cfg.patch_size
        self.n_prefix = 1 + getattr(cfg, "num_register_tokens", 0)
        if grad_ckpt:
            # Reentrant checkpointing drops the gradients of a block whose input needs none, which is
            # every block after a frozen one; the non-reentrant form does not.
            self.vit.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=None if reentrant else {"use_reentrant": False})

    def forward(self, x, layers):
        out = self.vit(pixel_values=x, output_hidden_states=True)
        hs = out.hidden_states  # (embeddings, layer 1, ..., layer L)
        h, w = x.shape[2] // self.patch, x.shape[3] // self.patch
        feats = []
        for i in layers:
            t = self.vit.layernorm(hs[i + 1])[:, self.n_prefix:]
            feats.append(t.transpose(1, 2).reshape(x.shape[0], self.dim, h, w).contiguous())
        return feats

    @staticmethod
    def layer_id(name, depth):
        if name.startswith("vit.embeddings"):
            return 0
        m = re.match(r"vit\.encoder\.layer\.(\d+)\.", name)
        if m:
            return int(m.group(1)) + 1
        return depth + 1  # final layernorm


class _TimmViT(nn.Module):
    def __init__(self, name, pretrained, grad_ckpt, drop_path=0.0, reentrant=True):
        super().__init__()
        import timm

        kwargs = {"dynamic_img_size": True, "drop_path_rate": drop_path}
        if "MahmoodLab/uni" in name.lower() or "mahmoodlab/uni" in name.lower():
            kwargs["init_values"] = 1e-5
        self.vit = timm.create_model(name, pretrained=pretrained, num_classes=0, **kwargs)
        self.dim = self.vit.embed_dim
        self.depth = len(self.vit.blocks)
        self.patch = self.vit.patch_embed.patch_size[0]
        if grad_ckpt:
            self.vit.set_grad_checkpointing(True)

    def forward(self, x, layers):
        return list(self.vit.get_intermediate_layers(x, n=layers, reshape=True, norm=True))

    @staticmethod
    def layer_id(name, depth):
        if re.match(r"vit\.(patch_embed|cls_token|reg_token|pos_embed)", name):
            return 0
        m = re.match(r"vit\.blocks\.(\d+)\.", name)
        if m:
            return int(m.group(1)) + 1
        return depth + 1


class PFMSegmenter(nn.Module):
    def __init__(self, backbone="hf:owkin/phikon-v2", layers=(5, 11, 17, 23), num_classes=4,
                 pretrained=True, adapter=False, grad_checkpointing=False, pyramid_dim=256,
                 decoder_channels=256, drop_path=0.0, freeze_blocks=0):
        super().__init__()
        kind, name = backbone.split(":", 1)
        cls = {"hf": _HFViT, "timm": _TimmViT}[kind]
        self.encoder = cls(name, pretrained, grad_checkpointing, drop_path, reentrant=not freeze_blocks)
        if freeze_blocks:
            # Layer id 0 is the patch embedding, 1..depth the blocks, depth + 1 the final norm.
            for pname, p in self.encoder.named_parameters():
                if self.encoder.layer_id(pname, self.encoder.depth) <= freeze_blocks:
                    p.requires_grad_(False)
        self.layers = list(layers)
        d, p = self.encoder.dim, pyramid_dim

        def up(n):
            mods = [nn.Conv2d(d, p, 1)]
            for _ in range(n):
                mods += [nn.ConvTranspose2d(p, p, 2, 2), nn.BatchNorm2d(p), nn.GELU()]
            return nn.Sequential(*mods)

        self.pyramid = nn.ModuleList([
            up(2),
            up(1),
            nn.Conv2d(d, p, 1),
            nn.Sequential(nn.Conv2d(d, p, 1), nn.MaxPool2d(2)),
        ])
        self.adapter = None
        if adapter:
            self.adapter = nn.ModuleDict({
                "stem": nn.Sequential(_conv_bn_relu(3, 32, s=2), _conv_bn_relu(32, 64, s=2)),  # 1/4
                "down": _conv_bn_relu(64, 128, s=2),                                              # 1/8
                "p4": nn.Conv2d(64, p, 1),
                "p8": nn.Conv2d(128, p, 1),
            })
        self.decoder = UPerNetDecoder(encoder_channels=[3, 0, p, p, p, p], encoder_depth=5,
                                      decoder_channels=decoder_channels)
        self.segmentation_head = SegmentationHead(decoder_channels, num_classes, kernel_size=1, upsampling=4)

    def forward(self, x):
        h, w = x.shape[2:]
        patch = self.encoder.patch
        ph, pw = (-h) % patch, (-w) % patch
        if ph or pw:  # e.g. patch 14 with 512 input
            x = F.pad(x, (0, pw, 0, ph))
        feats = self.encoder(x, self.layers)
        pyr = [m(f) for m, f in zip(self.pyramid, feats)]
        if self.adapter is not None:
            c4 = self.adapter["stem"](x)
            c8 = self.adapter["down"](c4)
            pyr[0] = pyr[0] + F.interpolate(self.adapter["p4"](c4), size=pyr[0].shape[2:], mode="bilinear",
                                            align_corners=False)
            pyr[1] = pyr[1] + F.interpolate(self.adapter["p8"](c8), size=pyr[1].shape[2:], mode="bilinear",
                                            align_corners=False)
        out = self.segmentation_head(self.decoder([x, x] + pyr))
        if out.shape[2:] != (h + ph, w + pw):
            out = F.interpolate(out, size=(h + ph, w + pw), mode="bilinear", align_corners=False)
        return out[:, :, :h, :w]

    def layer_id(self, name):
        """Depth of a parameter for layer-wise LR decay (see module docstring)."""
        if name.startswith("encoder."):
            return self.encoder.layer_id(name[len("encoder."):], self.encoder.depth)
        return None  # decoder side

    @property
    def depth(self):
        return self.encoder.depth
