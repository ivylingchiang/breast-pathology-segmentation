"""Teacher probabilities on Train for knowledge distillation.

Usage:
    python scripts/make_soft_labels.py [--ensemble outputs/final/ensemble.json] [--out outputs/t7_softlabels]

Runs every ensemble member on the Train patches with its own mode (plain /
tta / slide), averages the softmax, and writes
    <out>/train_probs.npy   (N, 512, 512, 4) uint8, in train_patch_ids.txt order
    <out>/teacher.json      which ensemble produced it
The class bias of the ensemble is not applied: students learn the teacher's
probabilities, not its decisions. Memory: about 8 GB of RAM for the sum.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.infer import load_checkpoint, predict_split  # noqa: E402
from train import pick_device  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble", default=str(ROOT / "outputs" / "final" / "ensemble.json"))
    parser.add_argument("--out", default=str(ROOT / "outputs" / "t7_softlabels"))
    parser.add_argument("--max-patches", type=int, help="smoke test: only the first N patches are real")
    parser.add_argument("--weights-root", default=str(ROOT / "weights"))
    args = parser.parse_args()

    spec = json.loads(Path(args.ensemble).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    final = out / "train_probs.npy"
    if final.exists():
        print(f"{final} exists, skipped")
        return
    if spec.get("subtype"):
        sys.exit("ensembles with subtype fusion are not supported here (see scripts/ensemble.py)")
    device = pick_device()
    acc = None
    for m in spec["members"]:
        model, cfg = load_checkpoint(Path(args.weights_root) / m["run"] / "best.pt", device)
        probs = predict_split(model, cfg, "train", device, m["mode"], limit=args.max_patches)
        acc = probs.astype(np.uint16) if acc is None else acc + probs
        print(f"teacher member {m['run']}:{m['mode']} done", flush=True)
        del model, probs
    k = len(spec["members"])
    tmp = out / "train_probs.tmp.npy"
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                   shape=(acc.shape[0], acc.shape[2], acc.shape[3], acc.shape[1]))
    for i in range(0, len(acc), 64):
        mm[i:i + 64] = np.round(acc[i:i + 64] / k).astype(np.uint8).transpose(0, 2, 3, 1)
    mm.flush()
    del mm
    shutil.move(tmp, final)
    (out / "teacher.json").write_text(json.dumps({"ensemble": spec, "source": str(args.ensemble)}, indent=2))
    print(f"wrote {final}")


if __name__ == "__main__":
    main()
