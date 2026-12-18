"""Validation-only overlapping ROI inference with frozen weights; no training."""
import argparse
import hashlib
import json
import time

import numpy as np
from PIL import Image
import torch

from .analyze_cases import matrix, describe
from .common import amp_dtype, manifest, manifest_hashes, project_path, runtime_device, write_json
from .models import build_model
from .train import autocast


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/R_segnext_small/best.pt")
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--output", default="output/segnext_overlap256_validation_20261207")
    args = parser.parse_args()
    if args.stride not in {256, 512}:
        parser.error("Use stride 256 (overlap) or 512 (control)")
    output = project_path(args.output)
    if output.exists():
        parser.error("Choose a fresh output directory")
    path = project_path(args.checkpoint)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["config"]
    if config.get("context_scale", 1) != 1 or config.get("overfit"):
        parser.error("Only standard single-view, non-debug models supported")
    if payload["manifest_hashes"] != manifest_hashes(config["data_root"]):
        raise RuntimeError("Dataset changed")
    device = runtime_device("cuda")
    torch.set_num_threads(8)
    dtype = amp_dtype(device, config["amp"])
    model = build_model(config, pretrained=False).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    base, rows = manifest(config["data_root"], "roi", "validation")
    mean = torch.tensor([.485, .456, .406])[:, None, None]
    std = torch.tensor([.229, .224, .225])[:, None, None]
    (output / "rois").mkdir(parents=True)
    total = np.zeros((4, 4), dtype=np.int64)
    cases = []
    count_windows = 0
    started = time.perf_counter()
    for row in rows:
        with Image.open(base / row["image_path"]) as source:
            image = source.convert("RGB")
        width, height = image.size
        coordinates = [(x, y) for y in range(0, height, args.stride) for x in range(0, width, args.stride)]
        logits_sum = np.zeros((4, height, width), dtype=np.float32)
        coverage = np.zeros((height, width), dtype=np.uint8)
        for start in range(0, len(coordinates), 4):
            batch_coordinates = coordinates[start:start+4]
            crops = []
            for x, y in batch_coordinates:
                tile = Image.new("RGB", (512, 512), "white")
                tile.paste(image.crop((x, y, min(x+512, width), min(y+512, height))), (0, 0))
                value = torch.from_numpy(np.array(tile)).permute(2, 0, 1).float().div_(255)
                crops.append((value - mean) / std)
            with autocast(device, dtype):
                logits = model(torch.stack(crops).to(device))
            if not torch.isfinite(logits).all():
                raise RuntimeError("Nonfinite logits")
            logits = logits.float().cpu().numpy()
            for (x, y), tile in zip(batch_coordinates, logits):
                h, w = min(512, height-y), min(512, width-x)
                logits_sum[:, y:y+h, x:x+w] += tile[:, :h, :w]
                coverage[y:y+h, x:x+w] += 1
        assert coverage.min() >= 1 and coverage.max() <= 4
        prediction = (logits_sum / coverage[None]).argmax(0).astype(np.uint8)
        with Image.open(base / row["mask_path"]) as source:
            truth = np.array(source)
        with Image.open(base / row["valid_mask_path"]) as source:
            truth[np.array(source) != 1] = 255
        cm = matrix(truth, prediction)
        total += cm
        cases.append(dict(roi_id=row["roi_id"], patient_id=row["patient_id"], **describe(cm)))
        prediction[truth == 255] = 255
        Image.fromarray(prediction).save(output / "rois" / f"{row['roi_id']}.png")
        count_windows += len(coordinates)
        print(f"{row['roi_id']}: mIoU={cases[-1]['miou']:.4f}", flush=True)
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(split="validation", stride=args.stride, crop_size=512, fusion="uniform mean logits before argmax",
                  checkpoint=str(path), checkpoint_sha256=checksum, model_training_started=False,
                  seconds=time.perf_counter()-started, windows=count_windows, cases=cases, **describe(total))
    write_json(output / "metrics.json", result)
    print(json.dumps({k:v for k,v in result.items() if k not in {"cases", "confusion_matrix"}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
