"""Score false foreground on GT-other pixels of official Train; never fit a model."""
import argparse
import json

import torch
from torch.utils.data import DataLoader

from .common import amp_dtype, manifest_hashes, project_path, runtime_device, write_json
from .data import make_dataset
from .models import build_model
from .refinement_sampling import file_hash, load_hard_negatives
from .train import autocast


def score_batch(logits, target):
    """Argmax false positives on GT 0, weighted probability mass; ignore/tumor excluded."""
    probabilities = logits.float().softmax(1)
    other = target == 0
    foreground = logits.argmax(1) != 0
    mass = .25 * probabilities[:, 1] + probabilities[:, 2] + probabilities[:, 3]
    counts = other.sum((1, 2))
    scores = (mass * other * foreground).sum((1, 2)) / counts.clamp_min(1)
    result = []
    for i in range(target.shape[0]):
        result.append(dict(score=float(scores[i]), other_pixels=int(counts[i]),
                           false_positive_pixels={str(c): int((other[i] & (logits[i].argmax(0) == c)).sum()) for c in [1, 2, 3]}))
    return result


def score_positive_batch(logits, target):
    probability = logits.float().softmax(1)[:, 2]
    positive = target == 2
    missed = logits.argmax(1) != 2
    counts = positive.sum((1, 2))
    score = ((1 - probability) * positive * missed).sum((1, 2)) / counts.clamp_min(1)
    return [dict(score=float(score[i]), positive_pixels=int(counts[i]),
                 missed_pixels=int((positive[i] & missed[i]).sum())) for i in range(len(target))]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/R_segnext_small/best.pt")
    parser.add_argument("--output", default="output/hard_negatives/R_segnext_small_train_v1.json")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--kind", choices=["negative", "positive"], default="negative")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size >= 1 and workers >= 0 required")
    path, output = project_path(args.checkpoint), project_path(args.output)
    if output.exists():
        parser.error("Hard-negative output exists; validate/reuse it or choose a fresh output")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["config"]
    if config.get("overfit") or payload["manifest_hashes"] != manifest_hashes(config["data_root"]):
        raise ValueError("Need a non-debug checkpoint matching the official manifests")
    device = runtime_device("cuda")
    torch.set_num_threads(8)
    model = build_model(config, pretrained=False).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    from .train_scope import scope_rows
    data = make_dataset(config, "train", rows=scope_rows(config) if config.get("train_scope") else None, augment=False)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    dtype = amp_dtype(device, config["amp"])
    records = []
    lookup = {r["patch_id"]: r for r in data.rows}
    from tqdm import tqdm
    for image, target, ids in tqdm(loader, desc="Mine official Train hard negatives"):
        image, target = image.to(device), target.to(device)
        with autocast(device, dtype):
            logits = model(image)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite mining logits")
        scoring = score_positive_batch if args.kind == "positive" else score_batch
        for pid, record in zip(ids, scoring(logits, target)):
            records.append(dict(patch_id=pid, patient_id=lookup[pid]["patient_id"], split="train", **record))
    table = dict(schema=1, split="train", checkpoint=str(path), checkpoint_sha256=file_hash(path),
                 manifest_hashes=payload["manifest_hashes"], source_run=config["run_name"], source_epoch=payload["epoch"],
                 score_definition="Mean (.25*p1+p2+p3) on GT-other pixels with argmax != 0; no Validation/Test images", patches=records)
    if args.kind == "positive":
        table.update(kind="positive", score_definition="Mean 1-p2 on missed GT2 pixels, normalized by GT2 count; scoped Train only")
    write_json(output, table)
    if args.kind == "positive":
        from .refinement_sampling import load_hard_positives
        load_hard_positives(dict(config, hard_positive_manifest=str(output), hard_positive_checkpoint=str(path)))
    else:
        load_hard_negatives(dict(config, hard_negative_manifest=str(output), hard_negative_checkpoint=str(path)))
    print(json.dumps(dict(output=str(output), patches=len(records), positive_scores=sum(r["score"] > 0 for r in records),
                          split="train", model_training_started=False)), flush=True)


if __name__ == "__main__":
    main()
