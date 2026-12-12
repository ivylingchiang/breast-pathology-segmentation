"""Provenance-checked expert caches and label-free fusion evaluation."""
import json
import os
import random
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .common import CLASS_NAMES, amp_dtype, manifest, manifest_hashes, project_path, write_json
from .data import make_dataset
from .metrics import confusion_matrix, summarize
from .models import build_model
from .refinement_sampling import file_hash
from .train import autocast
from .train_scope import scope_rows

NAMES = ["R", "S0", "S2", "P1"]
WEIGHTS = [[.4, .3, .420, .1], [.4, .2, .105, .7], [.2, .5, .175, .2], [0, 0, .3, 0]]


@torch.inference_mode()
def cache_predictions(groups, rows, split, root, device, require_oof=False, reuse=None):
    root = project_path(root)
    if list(groups) != NAMES or split not in {"train", "validation"} or not rows or any(r["split"] != split for r in rows):
        raise ValueError("Cache needs four ordered experts and Train/Validation rows")
    if len({r["patch_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate cache IDs")
    sources = {name: [{"checkpoint": str(project_path(p)), "sha256": file_hash(p)} for p in paths] for name, paths in groups.items()}
    first = torch.load(project_path(groups["R"][0]), map_location="cpu", weights_only=False)
    data_root = str(project_path(first["config"]["data_root"]))
    hashes = manifest_hashes(data_root)
    if first.get("manifest_hashes") != hashes:
        raise ValueError("Cache source dataset manifests changed")
    del first
    header = dict(schema=1, split=split, row_ids=[r["patch_id"] for r in rows], data_root=data_root,
                  sources=sources, manifest_hashes=hashes, expert_names=NAMES, require_oof=require_oof,
                  encoding="float16 log of float32 seed-mean probability", amp="bf16 on CUDA; float32 on CPU", device_type=device.type)
    root.mkdir(parents=True, exist_ok=True)
    meta = root / "metadata.json"
    if meta.exists() and json.loads(meta.read_text()) != header:
        raise RuntimeError(f"Cache provenance changed: {root}")
    write_json(meta, header)
    previous = json.loads((project_path(reuse) / "metadata.json").read_text()) if reuse else {}
    for name in NAMES:
        path, receipt = root / f"{name}.npy", root / f"{name}.done.json"
        if not path.exists() and previous.get("manifest_hashes") == hashes and previous.get("row_ids") == header["row_ids"] and previous.get("device_type") == header["device_type"] and previous.get("sources", {}).get(name) == sources[name]:
            original = project_path(reuse) / f"{name}.npy"
            original_receipt = project_path(reuse) / f"{name}.done.json"
            if original.exists() and original_receipt.exists():
                saved = json.loads(original_receipt.read_text())
                if saved["sha256"] != file_hash(original):
                    raise RuntimeError("Reusable cache changed")
                os.link(original, path)
                write_json(receipt, saved)
        if receipt.exists():
            if not path.exists() or json.loads(receipt.read_text())["sha256"] != file_hash(path):
                raise RuntimeError(f"Cache bytes changed: {path}")
            continue
        modules, configs = [], []
        for source in sources[name]:
            payload = torch.load(source["checkpoint"], map_location="cpu", weights_only=False)
            cfg = payload["config"]
            if cfg.get("overfit") or payload["manifest_hashes"] != hashes:
                raise ValueError("Only matching official checkpoints may populate caches")
            if require_oof:
                if split != "train" or not cfg.get("train_scope"):
                    raise ValueError("OOF requires a scoped Train checkpoint")
                fit = scope_rows(cfg)
                if {r["patient_id"] for r in fit} & {r["patient_id"] for r in rows}:
                    raise ValueError("OOF prediction patients were seen during fitting")
                if not {r["patch_id"] for r in rows} <= {r["patch_id"] for r in scope_rows(cfg, heldout=True)}:
                    raise ValueError("OOF prediction outside held-out scope")
            module = build_model(cfg, pretrained=False).to(device)
            module.load_state_dict(payload["model"], strict=True)
            modules.append(module.eval()); configs.append(cfg)
            del payload
        if len({c.get("context_scale", 1) for c in configs}) != 1:
            raise ValueError("Seeds inside an expert need matching input signatures")
        data = make_dataset(configs[0], split, rows=rows, augment=False)
        loader = DataLoader(data, batch_size=1, shuffle=False, num_workers=0)
        mmap = np.lib.format.open_memmap(path.with_suffix(".partial.npy"), mode="w+", dtype=np.float16, shape=(len(rows), 4, 512, 512))
        dtype = amp_dtype(device, configs[0].get("amp", "bf16"))
        for offset, (image, _, ids) in enumerate(tqdm(loader, desc=f"cache {split}/{name}")):
            if ids[0] != rows[offset]["patch_id"]:
                raise RuntimeError("Cache loader order changed")
            image = image.to(device)
            probability = torch.zeros((1, 4, 512, 512), device=device)
            for module in modules:
                with autocast(device, dtype):
                    logits = module(image)
                if not torch.isfinite(logits).all():
                    raise RuntimeError("Non-finite cache logits")
                probability.add_(logits.float().softmax(1))
            probability.div_(len(modules))
            mmap[offset] = probability.clamp_min(1e-30).log()[0].cpu().numpy().astype(np.float16)
        mmap.flush(); del mmap, modules, loader, data
        path.with_suffix(".partial.npy").replace(path)
        write_json(receipt, {"sha256": file_hash(path), "source_sha256": [s["sha256"] for s in sources[name]]})
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_json(root / "status.json", {"state": "complete", "split": split, "rows": len(rows), "test_evaluated": False})
    return root


class CachedPredictions(Dataset):
    def __init__(self, root, augment=False):
        self.root = project_path(root)
        self.meta = json.loads((self.root / "metadata.json").read_text())
        if json.loads((self.root / "status.json").read_text()).get("state") != "complete":
            raise ValueError("Incomplete prediction cache")
        if self.meta["manifest_hashes"] != manifest_hashes(self.meta["data_root"]):
            raise ValueError("Cache manifests changed")
        self.base, rows = manifest(self.meta["data_root"], split=self.meta["split"])
        lookup = {r["patch_id"]: r for r in rows}
        self.rows = [lookup[pid] for pid in self.meta["row_ids"]]
        if augment and (self.meta["split"] != "train" or not self.meta.get("require_oof")):
            raise ValueError("Gate augmentation requires OOF Train cache")
        self.augment, self.maps = augment, None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.maps is None:
            self.maps = [np.load(self.root / f"{name}.npy", mmap_mode="r") for name in NAMES]
        logp = torch.from_numpy(np.stack([a[index] for a in self.maps]))
        row = self.rows[index]
        with Image.open(self.base / row["mask_path"]) as source:
            target = np.array(source, dtype=np.int64)
        with Image.open(self.base / row["valid_mask_path"]) as source:
            target[np.array(source) != 1] = 255
        target = torch.from_numpy(target)
        if self.augment:
            k = random.randrange(4)
            logp, target = logp.rot90(k, [-2, -1]), target.rot90(k, [-2, -1])
            for axis in [-1, -2]:
                if random.random() < .5:
                    logp, target = logp.flip(axis), target.flip(axis)
        return logp, target, row["patch_id"]


def probabilities(logp, temperatures=None):
    temperatures = temperatures or [1.] * 4
    t = torch.as_tensor(temperatures, device=logp.device).reshape(1, 4, 1, 1, 1)
    if not torch.isfinite(t).all() or (t <= 0).any():
        raise ValueError("Invalid expert temperature")
    return (logp.float() / t).softmax(2)


def fixed_fusion(p, bias=1., weights=None):
    w = torch.as_tensor(weights if weights is not None else WEIGHTS, device=p.device)
    w = w / w.sum(0, keepdim=True)
    score = (p * w[None, :, :, None, None]).sum(1)
    score = score * torch.tensor([1, 1, bias, 1], device=p.device)[None, :, None, None]
    return (score / score.sum(1, keepdim=True)).clamp_min(1e-30).log()


@torch.inference_mode()
def evaluate_cache(root, device, temperatures=None, bias=1., gate=None, output=None, export=False, diagnostics=False):
    data = CachedPredictions(root)
    loader = DataLoader(data, batch_size=2, shuffle=False, num_workers=0)
    cm = torch.zeros((4, 4), dtype=torch.int64, device=device)
    cases = defaultdict(lambda: torch.zeros_like(cm))
    lookup = {r["patch_id"]: r for r in data.rows}
    coverage = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    nll, brier, count = 0., 0., 0
    bins = torch.zeros((3, 15), dtype=torch.float64, device=device)
    class_bins = torch.zeros((4, 3, 15), dtype=torch.float64, device=device)
    if gate is not None:
        gate.eval().to(device)
    if export:
        (output / "patches").mkdir(parents=True, exist_ok=True)
    for logp, target, ids in tqdm(loader, desc="evaluate cached probabilities", leave=False):
        p, target = probabilities(logp.to(device), temperatures), target.to(device)
        if gate is not None:
            with autocast(device, amp_dtype(device, "bf16")):
                logq = gate(p)
        else:
            logq = fixed_fusion(p, bias)
        if not torch.isfinite(logq).all():
            raise RuntimeError("Non-finite cached fusion")
        pred, q = logq.argmax(1), logq.exp()
        cm += confusion_matrix(pred, target)
        valid = target != 255
        count += int(valid.sum())
        nll += float(F.nll_loss(logq, target, ignore_index=255, reduction="sum"))
        onehot = F.one_hot(target.masked_fill(~valid, 0), 4).permute(0, 3, 1, 2)
        brier += float(((q - onehot).square().sum(1) * valid).sum())
        conf = q.max(1).values[valid]
        correct = (pred[valid] == target[valid]).float()
        indices = (conf * 15).long().clamp(max=14)
        for j, value in enumerate([torch.ones_like(conf), conf, correct]):
            bins[j] += torch.bincount(indices, weights=value.double(), minlength=15)
        for c in range(4):
            pc = q[:, c][valid]
            idx = (pc * 15).long().clamp(max=14)
            for j, value in enumerate([torch.ones_like(pc), pc, (target[valid] == c).float()]):
                class_bins[c, j] += torch.bincount(idx, weights=value.double(), minlength=15)
        expert_pred = p.argmax(2)
        for i, pid in enumerate(ids):
            row = lookup[pid]
            cases[row["roi_id"]] += confusion_matrix(pred[i], target[i])
            if diagnostics:
                any_correct = (expert_pred[i] == target[i][None]).any(0)
                for c in range(4):
                    gt = target[i] == c
                    coverage[row["roi_id"]][c] += int((gt & any_correct & (pred[i] != c)).sum())
            if export:
                array = pred[i].masked_fill(target[i] == 255, 255).byte().cpu().numpy()
                Image.fromarray(array).save(output / "patches" / f"{pid}.png")
    metrics = summarize(cm.cpu().numpy())
    def ece(value):
        mass, confidence, correct = value
        return float((confidence - correct).abs().sum() / mass.sum().clamp_min(1))
    metrics.update(nll=nll / count, brier=brier / count, ece=ece(bins),
                   classwise_ece={name: ece(class_bins[c]) for c, name in enumerate(CLASS_NAMES)},
                   reliability_bins=bins.cpu().tolist(), split=data.meta["split"], temperatures=temperatures or [1.] * 4,
                   in_situ_multiplier=bias, cache=str(data.root), test_evaluated=False)
    case_report = {rid: {**summarize(value.cpu().numpy()), "recoverable_by_hard_expert_selection": coverage[rid].tolist() if diagnostics else None}
                   for rid, value in cases.items()}
    if output is not None:
        write_json(output / "metrics.json", metrics)
        write_json(output / "cases.json", case_report)
        if export:
            from .evaluate import reconstruct
            reconstruct(data.meta["data_root"], data.meta["split"], output, cm.cpu())
    return metrics, case_report


def merge_oof(fold_roots, root):
    root = project_path(root)
    metas = [json.loads((project_path(p) / "metadata.json").read_text()) for p in fold_roots]
    if any(not m.get("require_oof") or m["split"] != "train" for m in metas):
        raise ValueError("Only independently held-out Train predictions may be merged")
    data_root = metas[0]["data_root"]
    _, rows = manifest(data_root, split="train")
    expected = [r["patch_id"] for r in rows]
    all_ids = [pid for m in metas for pid in m["row_ids"]]
    if len(all_ids) != len(expected) or len(set(all_ids)) != len(all_ids) or set(all_ids) != set(expected):
        raise ValueError("OOF caches must cover official Train once")
    header = dict(metas[0], row_ids=expected, sources={"folds": metas}, device_type="merged_oof")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "metadata.json").exists() and json.loads((root / "metadata.json").read_text()) != header:
        raise RuntimeError("OOF source caches changed")
    write_json(root / "metadata.json", header)
    index = {pid: i for i, pid in enumerate(expected)}
    for name in NAMES:
        path = root / f"{name}.npy"
        receipt = root / f"{name}.done.json"
        if receipt.exists() and json.loads(receipt.read_text())["sha256"] == file_hash(path):
            continue
        out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(rows), 4, 512, 512))
        for fold, meta in zip(fold_roots, metas):
            inp = np.load(project_path(fold) / f"{name}.npy", mmap_mode="r")
            for i, pid in enumerate(meta["row_ids"]):
                out[index[pid]] = inp[i]
        out.flush(); del out
        write_json(receipt, {"sha256": file_hash(path)})
    write_json(root / "status.json", {"state": "complete", "rows": len(rows), "test_evaluated": False})
    return root
