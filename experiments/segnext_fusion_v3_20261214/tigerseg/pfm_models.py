"""Pathology Foundation Model & Multi-Scale Context Segmentation Architectures.

Supports:
- PhikonV2AdapterUPerNet: owkin/phikon-v2 (ViT-L/16 DINOv2) + multi-scale CNN spatial adapter + UPerNet
- DualScalePhikonUPerNet: shared Phikon-v2 encoder on [local 1.0x, context 0.5x] + spatial adapter + UPerNet
- TimmPathologyUPerNet: open-weight timm / hf-hub:1aurent pathology ViTs (Kaiko ViT-L/14, ViT-B/8) &
  hierarchical backbones (CTransPath Swin, ConvNeXt, Swin-Base) with optional spatial adapter & dual-scale context.
"""
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.base import SegmentationHead
from segmentation_models_pytorch.decoders.upernet.decoder import UPerNetDecoder


def _conv_bn_gelu(cin, cout, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, s, k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.GELU(),
    )


class SpatialDetailBranch(nn.Module):
    """Multi-scale CNN stem injecting crisp 1/4 and 1/8 local boundary detail into ViT pyramids."""

    def __init__(self, pyramid_dim=256, init_scale=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            _conv_bn_gelu(3, 32, k=3, s=2),   # 1/2
            _conv_bn_gelu(32, 64, k=3, s=2),  # 1/4
            _conv_bn_gelu(64, 64, k=3, s=1),
        )
        self.down8 = nn.Sequential(
            _conv_bn_gelu(64, 128, k=3, s=2),  # 1/8
            _conv_bn_gelu(128, 128, k=3, s=1),
        )
        self.proj4 = nn.Sequential(nn.Conv2d(64, pyramid_dim, 1, bias=False), nn.BatchNorm2d(pyramid_dim))
        self.proj8 = nn.Sequential(nn.Conv2d(128, pyramid_dim, 1, bias=False), nn.BatchNorm2d(pyramid_dim))
        self.gamma4 = nn.Parameter(torch.full((1, pyramid_dim, 1, 1), init_scale))
        self.gamma8 = nn.Parameter(torch.full((1, pyramid_dim, 1, 1), init_scale))

    def forward(self, x, pyr0_size, pyr1_size):
        c4 = self.stem(x)
        c8 = self.down8(c4)
        p4 = self.proj4(c4)
        if p4.shape[-2:] != pyr0_size:
            p4 = F.interpolate(p4, size=pyr0_size, mode="bilinear", align_corners=False)
        p8 = self.proj8(c8)
        if p8.shape[-2:] != pyr1_size:
            p8 = F.interpolate(p8, size=pyr1_size, mode="bilinear", align_corners=False)
        return self.gamma4 * p4, self.gamma8 * p8


class _HFViTEncoder(nn.Module):
    def __init__(self, repo="owkin/phikon-v2", pretrained=True, grad_checkpointing=True,
                 drop_path=0.1, freeze_blocks=0, norm_mean=None, norm_std=None):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        if pretrained:
            self.vit = AutoModel.from_pretrained(repo, attn_implementation="sdpa", drop_path_rate=drop_path)
        else:
            cfg = AutoConfig.from_pretrained(repo, drop_path_rate=drop_path)
            self.vit = AutoModel.from_config(cfg, attn_implementation="sdpa")
        cfg = self.vit.config
        self.dim = cfg.hidden_size
        self.depth = cfg.num_hidden_layers
        self.patch = cfg.patch_size
        self.n_prefix = 1 + getattr(cfg, "num_register_tokens", 0)
        if norm_mean is not None and norm_std is not None:
            t_mean = torch.tensor(norm_mean, dtype=torch.float32).view(1, 3, 1, 1)
            t_std = torch.tensor(norm_std, dtype=torch.float32).view(1, 3, 1, 1)
            s_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
            s_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
            self.register_buffer("_renorm_scale", s_std / t_std, persistent=False)
            self.register_buffer("_renorm_bias", (s_mean - t_mean) / t_std, persistent=False)
        else:
            self._renorm_scale = None
            self._renorm_bias = None
        if freeze_blocks:
            for pname, p in self.named_parameters():
                if self.layer_id(pname) <= freeze_blocks:
                    p.requires_grad_(False)
        if grad_checkpointing:
            kwargs = {"use_reentrant": False} if freeze_blocks else None
            self.vit.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)

    def _renorm(self, x):
        if self._renorm_scale is None:
            return x
        return x * self._renorm_scale.to(x.dtype) + self._renorm_bias.to(x.dtype)

    def forward(self, x, layers):
        x = self._renorm(x)
        out = self.vit(pixel_values=x, output_hidden_states=True)
        hs = out.hidden_states
        h, w = x.shape[2] // self.patch, x.shape[3] // self.patch
        feats = []
        for idx in layers:
            tok = self.vit.layernorm(hs[idx + 1])[:, self.n_prefix:]
            feats.append(tok.transpose(1, 2).reshape(x.shape[0], self.dim, h, w).contiguous())
        return feats

    def layer_id(self, name):
        clean = name.removeprefix("vit.")
        if clean.startswith("embeddings"):
            return 0
        m = re.match(r"encoder\.layer\.(\d+)\.", clean)
        if m:
            return int(m.group(1)) + 1
        return self.depth + 1


class _ViTPyramidHead(nn.Module):
    """Build ViTDet [1/4, 1/8, 1/16, 1/32] pyramid + UPerNet + SegmentationHead."""

    def __init__(self, in_dims, pyramid_dim=256, decoder_channels=256, num_classes=4, spatial_adapter=True,
                 patch_stride=16):
        super().__init__()
        p = pyramid_dim
        if isinstance(in_dims, int):
            in_dims = [in_dims] * 4

        def up_block(cin, n_up):
            mods = [nn.Conv2d(cin, p, 1, bias=False), nn.BatchNorm2d(p), nn.GELU()]
            for _ in range(n_up):
                mods += [nn.ConvTranspose2d(p, p, 2, 2, bias=False), nn.BatchNorm2d(p), nn.GELU()]
            return nn.Sequential(*mods)

        if patch_stride <= 8:
            # 1/8 token grid (e.g. ViT-B/8) -> [1/4, 1/8, 1/16, 1/32]
            self.pyramid = nn.ModuleList([
                up_block(in_dims[0], 1),
                nn.Sequential(nn.Conv2d(in_dims[1], p, 1, bias=False), nn.BatchNorm2d(p), nn.GELU()),
                nn.Sequential(nn.Conv2d(in_dims[2], p, 1, bias=False), nn.BatchNorm2d(p), nn.GELU(), nn.MaxPool2d(2)),
                nn.Sequential(nn.Conv2d(in_dims[3], p, 1, bias=False), nn.BatchNorm2d(p), nn.GELU(), nn.MaxPool2d(4)),
            ])
        else:
            self.pyramid = nn.ModuleList([
                up_block(in_dims[0], 2),
                up_block(in_dims[1], 1),
                nn.Sequential(nn.Conv2d(in_dims[2], p, 1, bias=False), nn.BatchNorm2d(p), nn.GELU()),
                nn.Sequential(nn.Conv2d(in_dims[3], p, 1, bias=False), nn.BatchNorm2d(p), nn.GELU(), nn.MaxPool2d(2)),
            ])
        self.spatial_adapter = SpatialDetailBranch(p) if spatial_adapter else None
        self.decoder = UPerNetDecoder(
            encoder_channels=[3, 0, p, p, p, p],
            encoder_depth=5,
            decoder_channels=decoder_channels,
        )
        self.seg_head = SegmentationHead(decoder_channels, num_classes, kernel_size=1, upsampling=4)

    def forward(self, raw_x, feats, target_size):
        pyr = [proj(f) for proj, f in zip(self.pyramid, feats)]
        if self.spatial_adapter is not None:
            d4, d8 = self.spatial_adapter(raw_x, pyr[0].shape[-2:], pyr[1].shape[-2:])
            pyr[0] = pyr[0] + d4
            pyr[1] = pyr[1] + d8
        out = self.seg_head(self.decoder([raw_x, raw_x] + pyr))
        if out.shape[-2:] != target_size:
            out = F.interpolate(out, size=target_size, mode="bilinear", align_corners=False)
        return out


class PhikonV2AdapterUPerNet(nn.Module):
    """Phikon-v2 ViT-L/16 + Multi-Scale Spatial CNN Adapter + UPerNet."""

    def __init__(self, config, pretrained=True):
        super().__init__()
        repo = config.get("backbone_repo", "owkin/phikon-v2")
        self.layers = list(config.get("vit_layers", [5, 11, 17, 23]))
        self.encoder = _HFViTEncoder(
            repo=repo,
            pretrained=pretrained,
            grad_checkpointing=config.get("grad_checkpointing", True),
            drop_path=config.get("drop_path", 0.1),
            freeze_blocks=config.get("freeze_blocks", 0),
            norm_mean=config.get("norm_mean"),
            norm_std=config.get("norm_std"),
        )
        self.head = _ViTPyramidHead(
            in_dims=self.encoder.dim,
            pyramid_dim=config.get("pyramid_dim", 256),
            decoder_channels=config.get("decoder_channels", 256),
            num_classes=4,
            spatial_adapter=config.get("spatial_adapter", True),
            patch_stride=self.encoder.patch,
        )

    def layer_id(self, name):
        if name.startswith("encoder."):
            return self.encoder.layer_id(name[len("encoder."):])
        return None

    @property
    def depth(self):
        return self.encoder.depth

    def forward(self, x):
        h, w = x.shape[-2:]
        p = self.encoder.patch
        ph, pw = (-h) % p, (-w) % p
        xp = F.pad(x, (0, pw, 0, ph)) if (ph or pw) else x
        feats = self.encoder(xp, self.layers)
        out = self.head(xp, feats, xp.shape[-2:])
        return out[:, :, :h, :w]


class DualScalePhikonUPerNet(nn.Module):
    """Shared Phikon-v2 encoder on local (1.0x) and context (0.5x) views + Spatial Adapter + UPerNet."""

    def __init__(self, config, pretrained=True):
        super().__init__()
        self.context_scale = config.get("context_scale", 2)
        if self.context_scale not in {1, 2, 4}:
            raise ValueError("context_scale must be 1, 2, or 4")
        repo = config.get("backbone_repo", "owkin/phikon-v2")
        self.layers = list(config.get("vit_layers", [5, 11, 17, 23]))
        self.encoder = _HFViTEncoder(
            repo=repo,
            pretrained=pretrained,
            grad_checkpointing=config.get("grad_checkpointing", True),
            drop_path=config.get("drop_path", 0.1),
            freeze_blocks=config.get("freeze_blocks", 0),
        )
        d = self.encoder.dim
        proj_dim = config.get("cross_scale_dim", 256)
        self.local_proj = nn.ModuleList([nn.Sequential(nn.Conv2d(d, proj_dim, 1, bias=False), nn.GroupNorm(32, proj_dim)) for _ in self.layers])
        self.ctx_proj = nn.ModuleList([nn.Sequential(nn.Conv2d(d, proj_dim, 1, bias=False), nn.GroupNorm(32, proj_dim)) for _ in self.layers])
        self.fuse = nn.ModuleList([
            nn.Sequential(nn.Conv2d(proj_dim * 2, proj_dim, 1, bias=False), nn.GroupNorm(32, proj_dim), nn.GELU())
            for _ in self.layers
        ])
        self.ctx_gamma = nn.Parameter(torch.full((len(self.layers),), 0.5))
        self.head = _ViTPyramidHead(
            in_dims=proj_dim,
            pyramid_dim=config.get("pyramid_dim", 256),
            decoder_channels=config.get("decoder_channels", 256),
            num_classes=4,
            spatial_adapter=config.get("spatial_adapter", True),
        )

    def layer_id(self, name):
        if name.startswith("encoder."):
            return self.encoder.layer_id(name[len("encoder."):])
        return None

    @property
    def depth(self):
        return self.encoder.depth

    def forward(self, image):
        expected = 3 if self.context_scale == 1 else 6
        if image.shape[1] != expected:
            raise ValueError(f"DualScalePhikonUPerNet scale={self.context_scale} expects {expected} channels")
        local = image[:, :3]
        context = local if self.context_scale == 1 else image[:, 3:]
        b, _, h, w = local.shape
        p = self.encoder.patch
        ph, pw = (-h) % p, (-w) % p
        if ph or pw:
            local_p = F.pad(local, (0, pw, 0, ph))
            context_p = F.pad(context, (0, pw, 0, ph))
        else:
            local_p, context_p = local, context
        both = torch.cat([local_p, context_p], dim=0)
        both_feats = self.encoder(both, self.layers)
        fused_feats = []
        for idx, feat in enumerate(both_feats):
            fl, fc = feat[:b], feat[b:]
            pl = self.local_proj[idx](fl)
            pc = self.ctx_proj[idx](fc)
            ch, cw = pc.shape[-2:]
            crop_h, crop_w = max(1, ch // self.context_scale), max(1, cw // self.context_scale)
            y0, x0 = (ch - crop_h) // 2, (cw - crop_w) // 2
            aligned = F.interpolate(pc[:, :, y0:y0 + crop_h, x0:x0 + crop_w],
                                    size=pl.shape[-2:], mode="bilinear", align_corners=False)
            delta = self.fuse[idx](torch.cat([pl, aligned], dim=1))
            fused_feats.append(pl + self.ctx_gamma[idx] * delta)
        out = self.head(local_p, fused_feats, local_p.shape[-2:])
        return out[:, :, :h, :w]


class MultiScalePhikonUPerNet(nn.Module):
    """Shared HF ViT encoder fusing arbitrary spatial scales (e.g. [1, 2, 4] = 1x/0.5x/0.25x FOV)."""

    def __init__(self, config, pretrained=True):
        super().__init__()
        from .data import resolve_context_scales

        self.context_scales = resolve_context_scales(
            config.get("context_scale", 1), config.get("context_scales")
        )
        self.extra_scales = self.context_scales[1:]
        repo = config.get("backbone_repo", "owkin/phikon-v2")
        self.layers = list(config.get("vit_layers", [5, 11, 17, 23]))
        self.encoder = _HFViTEncoder(
            repo=repo,
            pretrained=pretrained,
            grad_checkpointing=config.get("grad_checkpointing", True),
            drop_path=config.get("drop_path", 0.1),
            freeze_blocks=config.get("freeze_blocks", 0),
            norm_mean=config.get("norm_mean"),
            norm_std=config.get("norm_std"),
        )
        d = self.encoder.dim
        proj_dim = config.get("cross_scale_dim", 256)
        n_views = len(self.context_scales)
        self.local_proj = nn.ModuleList([
            nn.Sequential(nn.Conv2d(d, proj_dim, 1, bias=False), nn.GroupNorm(32, proj_dim))
            for _ in self.layers
        ])
        self.ctx_projs = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(nn.Conv2d(d, proj_dim, 1, bias=False), nn.GroupNorm(32, proj_dim))
                for _ in self.layers
            ])
            for _ in self.extra_scales
        ])
        self.fuse = nn.ModuleList([
            nn.Sequential(nn.Conv2d(proj_dim * n_views, proj_dim, 1, bias=False), nn.GroupNorm(32, proj_dim), nn.GELU())
            for _ in self.layers
        ])
        self.ctx_gamma = nn.Parameter(torch.full((len(self.layers),), 0.5))
        self.head = _ViTPyramidHead(
            in_dims=proj_dim,
            pyramid_dim=config.get("pyramid_dim", 256),
            decoder_channels=config.get("decoder_channels", 256),
            num_classes=4,
            spatial_adapter=config.get("spatial_adapter", True),
            patch_stride=self.encoder.patch,
        )

    def layer_id(self, name):
        if name.startswith("encoder."):
            return self.encoder.layer_id(name[len("encoder."):])
        return None

    @property
    def depth(self):
        return self.encoder.depth

    def forward(self, image):
        expected = 3 * len(self.context_scales)
        if image.shape[1] != expected:
            raise ValueError(f"MultiScalePhikonUPerNet scales={self.context_scales} expects {expected} channels")
        b, _, h, w = image.shape
        p = self.encoder.patch
        ph, pw = (-h) % p, (-w) % p
        views = [image[:, i * 3:(i + 1) * 3] for i in range(len(self.context_scales))]
        padded = [F.pad(v, (0, pw, 0, ph)) if (ph or pw) else v for v in views]
        both_feats = self.encoder(torch.cat(padded, dim=0), self.layers)
        fused_feats = []
        for idx, feat in enumerate(both_feats):
            chunks = feat.split(b, dim=0)
            pl = self.local_proj[idx](chunks[0])
            if not self.extra_scales:
                fused_feats.append(pl)
                continue
            aligned_list = [pl]
            for s_idx, sc in enumerate(self.extra_scales):
                pc = self.ctx_projs[s_idx][idx](chunks[s_idx + 1])
                ch, cw = pc.shape[-2:]
                crop_h, crop_w = max(1, ch // sc), max(1, cw // sc)
                y0, x0 = (ch - crop_h) // 2, (cw - crop_w) // 2
                aligned = F.interpolate(
                    pc[:, :, y0:y0 + crop_h, x0:x0 + crop_w],
                    size=pl.shape[-2:], mode="bilinear", align_corners=False,
                )
                aligned_list.append(aligned)
            delta = self.fuse[idx](torch.cat(aligned_list, dim=1))
            fused_feats.append(pl + self.ctx_gamma[idx] * delta)
        out = self.head(padded[0], fused_feats, padded[0].shape[-2:])
        return out[:, :, :h, :w]


class TimmPathologyUPerNet(nn.Module):
    """Open-weight timm / hf-hub:1aurent pathology ViT or hierarchical backbone + UPerNet."""

    def __init__(self, config, pretrained=True):
        super().__init__()
        import timm

        self.model_name = config["timm_model"]
        self.backbone_kind = config.get("timm_kind", "vit")  # "vit" or "hierarchical"
        drop_path = config.get("drop_path", 0.1)
        self.context_scale = config.get("context_scale", 1)

        if self.backbone_kind == "vit":
            vit_kwargs = {"dynamic_img_size": True, "drop_path_rate": drop_path}
            if config.get("init_values") is not None:
                vit_kwargs["init_values"] = config["init_values"]
            self.encoder = timm.create_model(self.model_name, pretrained=pretrained, num_classes=0, **vit_kwargs)
            data_cfg = getattr(self.encoder, "pretrained_cfg", {}) or {}
            if config.get("grad_checkpointing", True) and hasattr(self.encoder, "set_grad_checkpointing"):
                self.encoder.set_grad_checkpointing(True)
            self.dim = self.encoder.embed_dim
            self.depth = len(self.encoder.blocks)
            self.patch = self.encoder.patch_embed.patch_size[0]
            default_layers = [self.depth // 4 - 1, self.depth // 2 - 1, (3 * self.depth) // 4 - 1, self.depth - 1]
            self.layers = list(config.get("vit_layers", default_layers))
            if self.context_scale > 1:
                proj_dim = config.get("cross_scale_dim", 256)
                self.local_proj = nn.ModuleList([nn.Sequential(nn.Conv2d(self.dim, proj_dim, 1, bias=False), nn.GroupNorm(32, proj_dim)) for _ in self.layers])
                self.ctx_proj = nn.ModuleList([nn.Sequential(nn.Conv2d(self.dim, proj_dim, 1, bias=False), nn.GroupNorm(32, proj_dim)) for _ in self.layers])
                self.fuse = nn.ModuleList([nn.Sequential(nn.Conv2d(proj_dim * 2, proj_dim, 1, bias=False), nn.GroupNorm(32, proj_dim), nn.GELU()) for _ in self.layers])
                self.ctx_gamma = nn.Parameter(torch.full((len(self.layers),), 0.5))
                in_dims = proj_dim
            else:
                in_dims = self.dim
            self.head = _ViTPyramidHead(
                in_dims=in_dims,
                pyramid_dim=config.get("pyramid_dim", 256),
                decoder_channels=config.get("decoder_channels", 256),
                num_classes=4,
                spatial_adapter=config.get("spatial_adapter", True),
                patch_stride=self.patch,
            )
        elif self.backbone_kind == "hierarchical":
            extra = {"features_only": True, "out_indices": tuple(config.get("out_indices", [0, 1, 2, 3])), "drop_path_rate": drop_path}
            if config.get("img_size") is not None:
                extra["img_size"] = config["img_size"]
            self.encoder = timm.create_model(self.model_name, pretrained=pretrained, **extra)
            data_cfg = getattr(self.encoder, "pretrained_cfg", {}) or {}
            channels = self.encoder.feature_info.channels()
            self.expected_channels = channels
            self.depth = len(channels)
            if self.context_scale > 1:
                self.fusions = nn.ModuleList([
                    nn.Sequential(nn.Conv2d(c * 2, c, 1, bias=False), nn.GroupNorm(32 if c >= 32 else 1, c), nn.GELU())
                    for c in channels
                ])
            self.decoder = UPerNetDecoder(
                encoder_channels=[3, 0] + list(channels),
                encoder_depth=5,
                decoder_channels=config.get("decoder_channels", 256),
            )
            self.seg_head = SegmentationHead(config.get("decoder_channels", 256), 4, kernel_size=1, upsampling=4)
        else:
            raise ValueError(f"Unknown timm_kind: {self.backbone_kind}")

        # Re-normalize from ImageNet mean/std (supplied by PatchDataset) if backbone expects different stats (e.g. 0.5/0.5).
        target_mean = torch.tensor(data_cfg.get("mean", [0.485, 0.456, 0.406]), dtype=torch.float32).view(1, 3, 1, 1)
        target_std = torch.tensor(data_cfg.get("std", [0.229, 0.224, 0.225]), dtype=torch.float32).view(1, 3, 1, 1)
        src_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        src_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("_renorm_scale", src_std / target_std, persistent=False)
        self.register_buffer("_renorm_bias", (src_mean - target_mean) / target_std, persistent=False)

    def _renorm(self, x):
        return x * self._renorm_scale.to(x.dtype) + self._renorm_bias.to(x.dtype)

    def layer_id(self, name):
        if not name.startswith("encoder."):
            return None
        clean = name[len("encoder."):]
        if self.backbone_kind == "vit":
            if re.match(r"^(patch_embed|cls_token|reg_token|pos_embed)", clean):
                return 0
            m = re.match(r"blocks\.(\d+)\.", clean)
            if m:
                return int(m.group(1)) + 1
            return self.depth + 1
        if re.match(r"^stem", clean):
            return 0
        m = re.match(r"(?:stages|layers)[._](\d+)\b", clean)
        if m:
            return int(m.group(1)) + 1
        return self.depth + 1

    def _fix_layout(self, feats):
        fixed = []
        for f, c in zip(feats, self.expected_channels):
            if f.ndim == 4 and f.shape[1] != c and f.shape[-1] == c:
                f = f.permute(0, 3, 1, 2).contiguous()
            fixed.append(f)
        return fixed

    def forward(self, image):
        expected_in = 3 if self.context_scale == 1 else 6
        if image.shape[1] != expected_in:
            raise ValueError(f"TimmPathologyUPerNet scale={self.context_scale} expects {expected_in} channels")
        local = self._renorm(image[:, :3])
        h, w = local.shape[-2:]
        if self.backbone_kind == "vit":
            p = self.patch
            ph, pw = (-h) % p, (-w) % p
            local_p = F.pad(local, (0, pw, 0, ph)) if (ph or pw) else local
            if self.context_scale > 1:
                ctx = self._renorm(image[:, 3:])
                ctx_p = F.pad(ctx, (0, pw, 0, ph)) if (ph or pw) else ctx
                b = local_p.shape[0]
                both_feats = self.encoder.get_intermediate_layers(torch.cat([local_p, ctx_p], dim=0),
                                                                  n=self.layers, reshape=True, norm=True)
                feats = []
                for idx, feat in enumerate(both_feats):
                    fl, fc = feat[:b], feat[b:]
                    pl, pc = self.local_proj[idx](fl), self.ctx_proj[idx](fc)
                    ch, cw = pc.shape[-2:]
                    crop_h, crop_w = max(1, ch // self.context_scale), max(1, cw // self.context_scale)
                    y0, x0 = (ch - crop_h) // 2, (cw - crop_w) // 2
                    aligned = F.interpolate(pc[:, :, y0:y0 + crop_h, x0:x0 + crop_w],
                                            size=pl.shape[-2:], mode="bilinear", align_corners=False)
                    feats.append(pl + self.ctx_gamma[idx] * self.fuse[idx](torch.cat([pl, aligned], dim=1)))
            else:
                feats = list(self.encoder.get_intermediate_layers(local_p, n=self.layers, reshape=True, norm=True))
            out = self.head(local_p, feats, local_p.shape[-2:])
            return out[:, :, :h, :w]

        # hierarchical backbone
        if self.context_scale > 1:
            ctx = self._renorm(image[:, 3:])
            b = local.shape[0]
            both = self._fix_layout(self.encoder(torch.cat([local, ctx], dim=0)))
            feats = []
            for feat, fusion in zip(both, self.fusions):
                fl, fc = feat[:b], feat[b:]
                ch, cw = fc.shape[-2:]
                crop_h, crop_w = max(1, ch // self.context_scale), max(1, cw // self.context_scale)
                y0, x0 = (ch - crop_h) // 2, (cw - crop_w) // 2
                aligned = F.interpolate(fc[:, :, y0:y0 + crop_h, x0:x0 + crop_w],
                                        size=fl.shape[-2:], mode="bilinear", align_corners=False)
                feats.append(fusion(torch.cat([fl, aligned], dim=1)))
        else:
            feats = self._fix_layout(self.encoder(local))
        out = self.seg_head(self.decoder([local, local] + feats))
        if out.shape[-2:] != (h, w):
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
        return out
