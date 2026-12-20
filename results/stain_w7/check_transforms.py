"""Old (backup) vs new transforms.py: identical output for configs without hed_sigma; new keys take effect."""
import importlib.util, sys
from pathlib import Path
import numpy as np
ROOT = Path.home() / "ML2026-Pathology-Segmentation"
def load(p, n):
    import importlib.machinery as M; return M.SourceFileLoader(n, str(p)).load_module()
old = load(Path.home() / "stain_w7" / "transforms.py.bak_1219", "old_t")
new = load(ROOT / "src" / "transforms.py", "new_t")
img = np.load(ROOT / "data/TIGER_4class_student/cache/train_images.npy", mmap_mode="r")[:16].copy() if (ROOT / "data/TIGER_4class_student/cache/train_images.npy").exists() else (np.random.default_rng(1).integers(0, 256, (16, 512, 512, 3))).astype(np.uint8)
msk = np.zeros(img.shape[:3], np.uint8)
for cfg in ({"d4": True}, {"d4": True, "hed": True}, {"d4": True, "hed": True, "color": True}):
    a = old.Augmenter(cfg); b = new.Augmenter(cfg)
    same = all((a(i, m, rng=np.random.default_rng(k))[0] == b(i, m, rng=np.random.default_rng(k))[0]).all() for k, (i, m) in enumerate(zip(img, msk)))
    print(cfg, "identical" if same else "DIFFERENT"); assert same
w = new.Augmenter({"hed": True, "hed_sigma": 0.35, "hed_beta_sigma": 0.05})
d = np.mean([np.abs(w(i, m, rng=np.random.default_rng(k))[0].astype(float) - i).mean() for k, (i, m) in enumerate(zip(img, msk))])
d0 = np.mean([np.abs(new.Augmenter({"hed": True})(i, m, rng=np.random.default_rng(k))[0].astype(float) - i).mean() for k, (i, m) in enumerate(zip(img, msk))])
print(f"mean |pixel change|: hed default {d0:.1f}, wide {d:.1f}"); assert d > 2 * d0
print("OK")
