"""Parameter count of the 5 models in outputs/final/ensemble.json (from their final.pt). CPU, read-only."""
import json
from pathlib import Path
import torch
R = Path.home() / "ML2026-Pathology-Segmentation"
spec = json.loads((R / "outputs/final/ensemble.json").read_text())
print(json.dumps(spec, indent=1)[:1500])
runs = sorted({m.split(":")[0] for m in json.dumps(spec).replace('"', ' ').split() if m.startswith(("w_", "w6_"))})
tot = 0
for run in runs:
    f = R / "weights" / run / "final.pt"
    ck = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
    sd = ck.get("model", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
    n = sum(v.numel() for k, v in sd.items() if torch.is_tensor(v))
    enc = sum(v.numel() for k, v in sd.items() if torch.is_tensor(v) and ("encoder" in k or "backbone" in k))
    tot += n
    print(f"{run}: total {n/1e6:.1f}M, encoder-like {enc/1e6:.1f}M, keys {list(ck.keys())[:6] if isinstance(ck, dict) else '-'}", flush=True)
print(f"sum over {len(runs)} models: {tot/1e6:.1f}M")
