"""CPU checks for the 2026-12-19 ablation code (model.decoder, DINOv2 ViT-g/14 backbone).

Run from the live repo root with the network on (DINOv2 weights are downloaded once):
    CUDA_VISIBLE_DEVICES= .venv/bin/python ~/abl2/test_abl2.py ~/bak_1219_abl2/pfm.py

1. Default decoder unchanged: the new PFMSegmenter (decoder=upernet) has the same state-dict keys as an
   existing checkpoint, loads it strictly, and gives the same output as the old pfm.py on one image.
2. upernet_noppm and mlp: output shape, every parameter gets a gradient, the PSP module is gone.
3. DINOv2 ViT-g/14 (timm vit_giant_patch14_reg4_dinov2.lvd142m) against H-optimus-0: same parameter names
   and shapes except the position embedding grid, ImageNet mean/std (so input_norm=model is the
   identity), and different weights.
"""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from src import pfm  # noqa: E402

torch.manual_seed(0)
x = torch.randn(1, 3, 448, 448)
ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    ok &= bool(cond)


def state(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for k in ("model", "ema", "state_dict"):
        if isinstance(ck, dict) and k in ck and isinstance(ck[k], dict):
            return ck[k], k
    return ck, "top"


# 1. default decoder, against a real checkpoint and the old code
run = "w_uni2h_e6_lr5e-05_base_sd43"
kw = dict(backbone="timm:hf-hub:MahmoodLab/UNI2-h", layers=[5, 11, 17, 23], pretrained=False, input_norm="model")
new = pfm.PFMSegmenter(**kw).eval()
sd, where = state(ROOT / "weights" / run / "final.pt")
missing, unexpected = set(new.state_dict()) - set(sd), set(sd) - set(new.state_dict())
check(not missing and not unexpected, f"upernet keys == {run}/final.pt[{where}] keys "
      f"(missing {sorted(missing)[:3]}, unexpected {sorted(unexpected)[:3]})")
new.load_state_dict(sd, strict=True)
spec = importlib.util.spec_from_file_location("src.pfm_old", sys.argv[1])
old_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old_mod)
old = old_mod.PFMSegmenter(**kw).eval()
old.load_state_dict(sd, strict=True)
with torch.no_grad():
    yo, yn = old(x), new(x)
check(yo.shape == yn.shape == (1, 4, 448, 448) and torch.equal(yo, yn),
      f"upernet output identical to the old pfm.py (max diff {(yo - yn).abs().max().item():.2e})")
del old, sd

# 2. the two ablation decoders (decoder side only; the encoder is shared and frozen for speed)
for dec in ("upernet_noppm", "mlp"):
    m = pfm.PFMSegmenter(**kw, decoder=dec).train()
    m.encoder.load_state_dict(new.encoder.state_dict())
    for p in m.encoder.parameters():
        p.requires_grad_(False)
    y = m(x)
    y.float().pow(2).mean().backward()
    dec_params = [(n, p) for n, p in m.named_parameters() if not n.startswith("encoder.")]
    no_grad = [n for n, p in dec_params if p.grad is None or not torch.isfinite(p.grad).all()]
    n_dec = sum(p.numel() for _, p in dec_params if _.startswith("decoder."))
    check(y.shape == (1, 4, 448, 448) and not no_grad,
          f"{dec}: output {tuple(y.shape)}, decoder params {n_dec / 1e6:.2f}M, params without grad {no_grad[:3]}")
    names = [n for n, _ in m.named_modules()]
    check(not any("psp.blocks" in n for n in names), f"{dec}: no pyramid pooling module")
    if dec == "mlp":
        check(not any("fpn_" in n for n in names), "mlp: no FPN top-down blocks")
n_up = sum(p.numel() for n, p in new.named_parameters() if n.startswith("decoder."))
print(f"upernet decoder params {n_up / 1e6:.2f}M", flush=True)
del new

# 3. DINOv2 ViT-g/14 (natural images) against H-optimus-0 (pathology)
dino = pfm._TimmViT("vit_giant_patch14_reg4_dinov2.lvd142m", pretrained=True, grad_ckpt=False)
hopt = pfm._TimmViT("hf-hub:bioptimus/H-optimus-0", pretrained=False, grad_ckpt=False)
sd_d, sd_h = dino.state_dict(), hopt.state_dict()
diff_shape = {k: (tuple(sd_d[k].shape), tuple(sd_h[k].shape)) for k in sd_d if k in sd_h and sd_d[k].shape != sd_h[k].shape}
check(set(sd_d) == set(sd_h), f"same parameter names ({len(sd_d)})")
check(set(diff_shape) <= {"vit.pos_embed"}, f"same shapes except the position embedding: {diff_shape}")
nd, nh = sum(v.numel() for v in sd_d.values()), sum(v.numel() for v in sd_h.values())
print(f"params: DINOv2 {nd / 1e9:.3f}B, H-optimus-0 {nh / 1e9:.3f}B; depth {dino.depth}/{hopt.depth}, dim {dino.dim}/{hopt.dim}, "
      f"patch {dino.patch}/{hopt.patch}, reg tokens {dino.vit.num_reg_tokens}/{hopt.vit.num_reg_tokens}", flush=True)
mean, std = dino.norm_stats()
check(all(abs(a - b) < 1e-3 for a, b in zip(mean + std, (0.485, 0.456, 0.406, 0.229, 0.224, 0.225))),
      f"DINOv2 mean/std are ImageNet's {mean} {std}")
seg = pfm.PFMSegmenter(backbone="timm:vit_giant_patch14_reg4_dinov2.lvd142m", layers=[9, 19, 29, 39],
                       pretrained=False, input_norm="model")
check(seg.norm_scale is None, "input_norm=model is the identity for DINOv2")
with torch.no_grad():
    f = dino(torch.randn(1, 3, 518, 518), [9, 19, 29, 39])
check([tuple(t.shape) for t in f] == [(1, 1536, 37, 37)] * 4, f"4 feature maps of 1536 x 37 x 37: {[tuple(t.shape) for t in f]}")
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
