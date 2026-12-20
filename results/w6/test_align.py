import sys, numpy as np, torch
sys.path.insert(0, "/home/ivy/ML2026-Pathology-Segmentation")
from src.infer import load_checkpoint, predict_split, load_masks, ROOT
dev = torch.device("cuda")
model, cfg = load_checkpoint(ROOT / "weights/w_uni2h_e6_lr5e-05_base_sd43/final.pt", dev)
N = 48
out = {m: predict_split(model, cfg, "validation", dev, m, 8, limit=N)[:N].argmax(1) for m in ["plain", "s99", "s75", "s50"]}
masks, _ = load_masks(ROOT / cfg["data_root"], "validation")
m = np.asarray(masks[:N]); valid = m != 255
for k, p in out.items():
    print(k, "pixel acc vs GT %.3f" % (p[valid] == m[valid]).mean(), "agree w/ plain %.3f" % (p == out["plain"]).mean())
for k in ["s99", "s75", "s50"]:
    best = []
    for dy in (-6, -3, 0, 3, 6):
        for dx in (-6, -3, 0, 3, 6):
            a = out["plain"][:, 8:-8, 8:-8]; b = np.roll(out[k], (dy, dx), (1, 2))[:, 8:-8, 8:-8]
            best.append(((a == b).mean(), dy, dx))
    print(k, "best shift", max(best), "zero shift", [x for x in best if x[1] == 0 and x[2] == 0][0])
