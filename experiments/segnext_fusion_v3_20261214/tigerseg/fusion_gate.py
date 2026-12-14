"""Small residual expert gates; inputs contain predictions, never target masks."""
import torch
from torch import nn
from torch.nn import functional as F


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.SiLU())


class ExpertGate(nn.Module):
    def __init__(self, weights, kind="unet"):
        super().__init__()
        prior = torch.as_tensor(weights, dtype=torch.float32)
        if prior.shape != (4, 4) or not torch.isfinite(prior).all() or (prior < 0).any() or (prior.sum(0) <= 0).any():
            raise ValueError("ExpertGate needs four experts and four classes with valid weights")
        prior = prior / prior.sum(0, keepdim=True)
        self.register_buffer("prior", prior)
        self.kind = kind
        if kind == "pointwise":
            self.body = nn.Sequential(nn.Conv2d(20, 32, 1), nn.SiLU())
        elif kind == "unet":
            self.enc1, self.enc2, self.enc3 = block(20, 32), block(32, 64), block(64, 128)
            self.dec2, self.dec1 = block(192, 64), block(96, 32)
        else:
            raise ValueError("Gate kind must be pointwise or unet")
        self.head = nn.Conv2d(32, 16, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, probabilities, return_prior_loss=False):
        if probabilities.ndim != 5 or probabilities.shape[1:3] != (4, 4):
            raise ValueError("Expected B,4 experts,4 classes,H,W")
        p = probabilities.float().clamp_min(1e-30)
        p = p / p.sum(2, keepdim=True)
        entropy = -(p * p.log()).sum(2) / 1.3862943611198906
        features = torch.cat([p.flatten(1, 2), entropy], dim=1)
        if self.kind == "pointwise":
            value = self.body(features)
        else:
            a = self.enc1(features)
            b = self.enc2(F.avg_pool2d(a, 2))
            c = self.enc3(F.avg_pool2d(b, 2))
            value = self.dec2(torch.cat([F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1))
            value = self.dec1(torch.cat([F.interpolate(value, size=a.shape[-2:], mode="bilinear", align_corners=False), a], 1))
        delta = 2 * self.head(value).float().tanh().reshape(p.shape)
        prior = self.prior[None, :, :, None, None]
        weights = (prior.clamp_min(1e-30).log() + delta).masked_fill(prior == 0, -torch.inf).softmax(1)
        score = (weights * p).sum(1).clamp_min(1e-30)
        logq = (score / score.sum(1, keepdim=True)).log()
        if return_prior_loss:
            kl = (weights * (weights.clamp_min(1e-30).log() - prior.clamp_min(1e-30).log())).sum(1).mean(1)
            return logq, kl
        return logq
