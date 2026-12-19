"""Pathology foundation model (ViT) encoder + UPerNet decoder.

Backbones (model.backbone):
    hf:<repo>       transformers ViT, e.g. hf:owkin/phikon-v2 (Dinov2Model). The repos in
                    HF_DINOV2_REG (Hibou) are DINOv2 with register tokens; their model cards load
                    them with trust_remote_code. They are loaded into transformers' own
                    Dinov2WithRegistersModel instead, so no code from the repo runs, and every
                    weight must match by name and shape.
    timm:<name>     timm ViT, e.g. timm:hf-hub:bioptimus/H-optimus-0. TIMM_KWARGS holds the extra
                    arguments that each model card passes to timm.create_model.
    conch:<repo>    the image tower of CONCH (MahmoodLab/conch, a CoCa vision-language model). Its
                    checkpoint is open_clip_custom's, not a timm repo: the ViT-B/16 trunk
                    (visual.trunk.*) is loaded into timm's vit_base_patch16_224 at 448 px, so no
                    code from the CONCH package runs, and every trunk weight must match.

The ViT returns one 1/patch-resolution token map per layer (1/16 for patch 16; a patch-14 ViT
gets 512 px input padded to 518, so 37 x 37 tokens). Four chosen layers become a feature
pyramid (ViTDet / BEiT style):
    layer a -> 2 transposed convs -> 1/4
    layer b -> 1 transposed conv  -> 1/8
    layer c -> identity           -> 1/16
    layer d -> max pool           -> 1/32
An optional CNN branch on the raw image adds local detail at 1/4 and 1/8
(the "CNN adapter" that PFM-DenseBench found to work best). The pyramid goes
into the decoder (model.decoder), which resizes each level by size, so 37 x 37 tokens work too:
    upernet         smp's UPerNetDecoder: pyramid pooling (PSP) on the 1/32 level, FPN top-down
                    pathway with 3x3 convs, fusion at 1/4. The default; every run before 2026-12-19.
    upernet_noppm   the same, with the PSP module replaced by one 3x3 conv block of the same width
                    (no pooled global context). Ablation.
    mlp             SegFormer's all-MLP head: each level projected by a 1x1 conv, upsampled to 1/4,
                    concatenated, fused by a 1x1 conv (BatchNorm, ReLU). No pyramid pooling, no
                    top-down pathway, no 3x3 conv. Ablation.
Every decoder starts with the per-level LayerNorm2d of smp's UPerNetDecoder and outputs
decoder_channels maps at 1/4, so the segmentation head is the same.

Input normalisation (model.input_norm). The data pipeline normalises with the ImageNet mean/std.
    none    the ViT gets that input as it is (Phikon-v2's own mean/std are the ImageNet ones)
    model   a fixed per-channel affine maps it to the backbone's own mean/std first, e.g.
            H-optimus-0's (0.707, 0.579, 0.704) / (0.212, 0.230, 0.178). The CNN adapter keeps
            the ImageNet-normalised input.

`layer_id(name)` gives each parameter's depth for layer-wise LR decay:
0 = embeddings, 1..L = transformer blocks, L + 1 = everything after the ViT.
"""
import json
import math
import re
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.base import SegmentationHead
from segmentation_models_pytorch.base import modules as smp_modules
from segmentation_models_pytorch.decoders.upernet.decoder import LayerNorm2d, UPerNetDecoder

from .data import IMAGENET_MEAN, IMAGENET_STD

# hf: repos (lower case) that are DINOv2 with register tokens (model card: trust_remote_code).
HF_DINOV2_REG = {"histai/hibou-l", "histai/hibou-b"}
# hf: DINOv2 repos trained with the original DINOv2 code, whose position embeddings are resized
# the original way (_dinov2_pos_orig). Phikon-v2 is not in it: its runs keep transformers' resize.
HF_DINOV2_ORIG_POS = {"kaiko-ai/midnight"} | HF_DINOV2_REG


def _timm_kwargs():
    """Extra timm.create_model arguments per hf-hub repo (lower case), from the model cards."""
    from timm.layers import SwiGLUPacked

    uni2 = {"img_size": 224, "patch_size": 14, "depth": 24, "num_heads": 24, "init_values": 1e-5,
            "embed_dim": 1536, "mlp_ratio": 2.66667 * 2, "no_embed_class": True, "mlp_layer": SwiGLUPacked,
            "act_layer": nn.SiLU, "reg_tokens": 8}
    return {
        "mahmoodlab/uni": {"init_values": 1e-5},
        "mahmoodlab/uni2-h": uni2,
        "paige-ai/virchow2": {"mlp_layer": SwiGLUPacked, "act_layer": nn.SiLU},
        "bioptimus/h-optimus-0": {"init_values": 1e-5},
        "bioptimus/h-optimus-1": {"init_values": 1e-5},
    }


# Mean/std the model cards give in their own transform code; they win over the repo's config.
CARD_NORM = {
    "bioptimus/h-optimus-0": ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)),
    "bioptimus/h-optimus-1": ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)),
    "kaiko-ai/midnight": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    # CONCH: OpenAI CLIP's mean/std (the CONCH package's image transform).
    "mahmoodlab/conch": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
}


def _hub_json(repo, filename):
    """A JSON file of a Hugging Face repo (from the local cache when HF_HUB_OFFLINE=1)."""
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(repo, filename)).read_text())


def _dinov2_pos_orig(self, embeddings, height, width):
    """Position embeddings resized the way the Hibou repo's code (and DINOv2's original) does it:
    bicubic by scale factor (n + 0.1) / n, no antialiasing. transformers' own version resizes to an
    explicit size with antialiasing, which on Hibou-L at 518 px moves them by 5% on average (up to 23%)."""
    num_patches = embeddings.shape[1] - 1
    num_positions = self.position_embeddings.shape[1] - 1
    if num_patches == num_positions and height == width:
        return self.position_embeddings
    class_pos_embed = self.position_embeddings[:, 0]
    patch_pos_embed = self.position_embeddings[:, 1:]
    dim = embeddings.shape[-1]
    h = height // self.config.patch_size + 0.1
    w = width // self.config.patch_size + 0.1
    n = int(math.sqrt(num_positions))
    patch_pos_embed = patch_pos_embed.reshape(1, n, n, dim).permute(0, 3, 1, 2)
    dtype = patch_pos_embed.dtype
    patch_pos_embed = F.interpolate(patch_pos_embed.float(), scale_factor=(h / n, w / n), mode="bicubic",
                                    align_corners=False).to(dtype)
    if int(h) != patch_pos_embed.shape[-2] or int(w) != patch_pos_embed.shape[-1]:
        raise ValueError("interpolated position embeddings do not match the patch grid")
    patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, -1, dim)
    return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)


def _dinov2_reg(repo, pretrained, drop_path):
    """transformers' Dinov2WithRegistersModel with the repo's config and weights (no repo code)."""
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel, PretrainedConfig

    raw = _hub_json(repo, "config.json")
    if not raw.get("num_register_tokens"):
        raise ValueError(f"{repo}: config.json has no num_register_tokens; not a DINOv2-with-registers repo")
    arch_keys = set(Dinov2WithRegistersConfig().to_dict()) - set(PretrainedConfig().to_dict())
    cfg = Dinov2WithRegistersConfig(**{k: v for k, v in raw.items() if k in arch_keys})
    cfg.drop_path_rate = drop_path
    if not pretrained:
        vit = Dinov2WithRegistersModel._from_config(cfg, attn_implementation="sdpa")
    else:
        vit, info = Dinov2WithRegistersModel.from_pretrained(repo, config=cfg, attn_implementation="sdpa",
                                                             output_loading_info=True)
        bad = {k: v for k, v in info.items() if v and k in ("missing_keys", "unexpected_keys", "mismatched_keys")}
        if bad:
            raise RuntimeError(f"{repo}: weights do not match Dinov2WithRegistersModel: {bad}")
    vit.embeddings.interpolate_pos_encoding = types.MethodType(_dinov2_pos_orig, vit.embeddings)
    return vit


def _conv_bn_relu(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class _HFViT(nn.Module):
    def __init__(self, repo, pretrained, grad_ckpt, drop_path=0.0, reentrant=True):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        self.repo = repo
        # SDPA uses flash / memory-efficient attention on CUDA; eager attention
        # would materialise B x heads x N x N scores (N = 4096 tokens at 1024 px).
        if repo.lower() in HF_DINOV2_REG:
            self.vit = _dinov2_reg(repo, pretrained, drop_path)
        elif pretrained:
            self.vit = AutoModel.from_pretrained(repo, attn_implementation="sdpa", drop_path_rate=drop_path)
        else:
            self.vit = AutoModel.from_config(AutoConfig.from_pretrained(repo, drop_path_rate=drop_path),
                                             attn_implementation="sdpa")
        if repo.lower() in HF_DINOV2_ORIG_POS and repo.lower() not in HF_DINOV2_REG:
            self.vit.embeddings.interpolate_pos_encoding = types.MethodType(_dinov2_pos_orig, self.vit.embeddings)
        cfg = self.vit.config
        self.dim, self.depth, self.patch = cfg.hidden_size, cfg.num_hidden_layers, cfg.patch_size
        self.n_prefix = 1 + getattr(cfg, "num_register_tokens", 0)
        if grad_ckpt:
            # Reentrant checkpointing drops the gradients of a block whose input needs none, which is
            # every block after a frozen one; the non-reentrant form does not.
            self.vit.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=None if reentrant else {"use_reentrant": False})

    def norm_stats(self):
        """(mean, std) the backbone was trained with: the model card's, else preprocessor_config.json."""
        if self.repo.lower() in CARD_NORM:
            return CARD_NORM[self.repo.lower()]
        try:
            p = _hub_json(self.repo, "preprocessor_config.json")
        except Exception as e:  # not cached offline, or not in the repo
            raise RuntimeError(f"{self.repo}: no preprocessor_config.json for input_norm=model "
                               f"(run scripts/download_weights.py online first): {e}") from e
        return tuple(p["image_mean"]), tuple(p["image_std"])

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

        self.repo = name.split("hf-hub:", 1)[-1].lower()
        # dynamic_img_size interpolates the position embeddings to any input size (cards: 224 px).
        kwargs = dict(_timm_kwargs().get(self.repo, {}))
        kwargs.update({"dynamic_img_size": True, "drop_path_rate": drop_path})
        self.vit = timm.create_model(name, pretrained=pretrained, num_classes=0, **kwargs)
        self.dim = self.vit.embed_dim
        self.depth = len(self.vit.blocks)
        self.patch = self.vit.patch_embed.patch_size[0]
        if grad_ckpt:
            self.vit.set_grad_checkpointing(True)

    def norm_stats(self):
        """(mean, std) the backbone was trained with: the model card's, else timm's pretrained_cfg."""
        if self.repo in CARD_NORM:
            return CARD_NORM[self.repo]
        cfg = self.vit.pretrained_cfg
        if "mean" not in cfg or "std" not in cfg:
            raise RuntimeError(f"{self.repo}: pretrained_cfg has no mean/std; add them to CARD_NORM")
        return tuple(cfg["mean"]), tuple(cfg["std"])

    def forward(self, x, layers):
        # Prefix tokens (class, registers) are dropped; norm=True applies the ViT's final norm.
        return list(self.vit.get_intermediate_layers(x, n=layers, reshape=True, norm=True))

    @staticmethod
    def layer_id(name, depth):
        if re.match(r"vit\.(patch_embed|cls_token|reg_token|pos_embed)", name):
            return 0
        m = re.match(r"vit\.blocks\.(\d+)\.", name)
        if m:
            return int(m.group(1)) + 1
        return depth + 1


class _ConchViT(_TimmViT):
    """CONCH's image trunk: timm vit_base_patch16_224 at 448 px with the checkpoint's visual.trunk.*."""

    REPO, FILE, PREFIX = "MahmoodLab/conch", "pytorch_model.bin", "visual.trunk."

    def __init__(self, repo, pretrained, grad_ckpt, drop_path=0.0, reentrant=True):
        nn.Module.__init__(self)
        import timm

        if repo.lower() != self.REPO.lower():
            raise ValueError(f"conch: only {self.REPO} is supported, got {repo}")
        self.repo = repo.lower()
        self.vit = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0, img_size=448,
                                     dynamic_img_size=True, drop_path_rate=drop_path)
        if pretrained:
            from huggingface_hub import hf_hub_download

            ck = torch.load(hf_hub_download(self.REPO, self.FILE), map_location="cpu", weights_only=True)
            ck = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
            # The classifier head (if any) is unused here: the segmenter reads the blocks' tokens.
            trunk = {k[len(self.PREFIX):]: v for k, v in ck.items()
                     if k.startswith(self.PREFIX) and not k.startswith(self.PREFIX + "head.")}
            if not trunk:
                raise RuntimeError(f"{self.REPO}: no {self.PREFIX}* weights in {self.FILE}; "
                                   f"first keys: {list(ck)[:5]}")
            own = self.vit.state_dict()
            bad_shape = {k: (tuple(v.shape), tuple(own[k].shape)) for k, v in trunk.items()
                         if k in own and v.shape != own[k].shape}
            missing = sorted(set(own) - set(trunk))
            unexpected = sorted(set(trunk) - set(own))
            if bad_shape or missing or unexpected:
                raise RuntimeError(f"{self.REPO}: trunk does not match vit_base_patch16_224@448: "
                                   f"missing {missing[:5]}, unexpected {unexpected[:5]}, shapes {bad_shape}")
            self.vit.load_state_dict(trunk, strict=True)
        self.dim = self.vit.embed_dim
        self.depth = len(self.vit.blocks)
        self.patch = self.vit.patch_embed.patch_size[0]
        if grad_ckpt:
            self.vit.set_grad_checkpointing(True)


class _MLPDecoder(nn.Module):
    """SegFormer-style all-MLP head on the [1/4, 1/8, 1/16, 1/32] pyramid (model.decoder = mlp).
    Takes the same input list as smp's UPerNetDecoder ([x, x] + pyramid) and returns `channels`
    maps at 1/4."""

    def __init__(self, in_channels, channels):
        super().__init__()
        self.feature_norms = nn.ModuleList([LayerNorm2d(c, eps=1e-6) for c in in_channels])
        self.proj = nn.ModuleList([nn.Conv2d(c, channels, 1) for c in in_channels])
        self.fuse = nn.Sequential(nn.Conv2d(len(in_channels) * channels, channels, 1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU(inplace=True))

    def forward(self, features):
        feats = features[2:]
        size = feats[0].shape[2:]
        outs = []
        for norm, proj, f in zip(self.feature_norms, self.proj, feats):
            o = proj(norm(f))
            outs.append(o if o.shape[2:] == size else F.interpolate(o, size=size, mode="bilinear",
                                                                   align_corners=False))
        return self.fuse(torch.cat(outs[::-1], dim=1))


DECODERS = ("upernet", "upernet_noppm", "mlp")


class PFMSegmenter(nn.Module):
    def __init__(self, backbone="hf:owkin/phikon-v2", layers=(5, 11, 17, 23), num_classes=4,
                 pretrained=True, adapter=False, grad_checkpointing=False, pyramid_dim=256,
                 decoder_channels=256, drop_path=0.0, freeze_blocks=0, input_norm="none",
                 decoder="upernet"):
        super().__init__()
        kind, name = backbone.split(":", 1)
        cls = {"hf": _HFViT, "timm": _TimmViT, "conch": _ConchViT}[kind]
        self.encoder = cls(name, pretrained, grad_checkpointing, drop_path, reentrant=not freeze_blocks)
        # x_model = (x_data * in_std + in_mean - mean) / std; not saved in checkpoints (None: identity).
        self.register_buffer("norm_scale", None, persistent=False)
        self.register_buffer("norm_shift", None, persistent=False)
        if input_norm == "model":
            mean, std = (torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1) for v in self.encoder.norm_stats())
            in_mean, in_std = (torch.from_numpy(v).float().view(1, 3, 1, 1) for v in (IMAGENET_MEAN, IMAGENET_STD))
            if not (torch.allclose(mean, in_mean) and torch.allclose(std, in_std)):
                self.norm_scale = in_std / std
                self.norm_shift = (in_mean - mean) / std
            print(f"PFM input_norm=model: {name} mean {tuple(mean.flatten().tolist())} "
                  f"std {tuple(std.flatten().tolist())}", flush=True)
        elif input_norm != "none":
            raise ValueError(f"model.input_norm must be none or model, got {input_norm!r}")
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
        if decoder not in DECODERS:
            raise ValueError(f"model.decoder must be one of {DECODERS}, got {decoder!r}")
        if decoder == "mlp":
            self.decoder = _MLPDecoder([p] * 4, decoder_channels)
        else:
            self.decoder = UPerNetDecoder(encoder_channels=[3, 0, p, p, p, p], encoder_depth=5,
                                          decoder_channels=decoder_channels)
            if decoder == "upernet_noppm":
                self.decoder.psp = smp_modules.Conv2dReLU(p, decoder_channels, kernel_size=3, padding=1,
                                                          use_norm="batchnorm")
        self.segmentation_head = SegmentationHead(decoder_channels, num_classes, kernel_size=1, upsampling=4)

    def forward(self, x):
        h, w = x.shape[2:]
        patch = self.encoder.patch
        ph, pw = (-h) % patch, (-w) % patch
        if ph or pw:  # e.g. patch 14 with 512 input
            x = F.pad(x, (0, pw, 0, ph))
        xv = x if self.norm_scale is None else x * self.norm_scale + self.norm_shift
        feats = self.encoder(xv, self.layers)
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
