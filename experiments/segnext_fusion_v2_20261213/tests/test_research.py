import csv
import json
import random

import numpy as np
import pytest
import torch
from PIL import Image

from tigerseg.common import read_config
from tigerseg.data import PatchDataset, make_dataset
from tigerseg.models import build_model
from tigerseg.objectives import segmentation_loss
from tigerseg.run_ablations import CORE, RESEARCH, REFINEMENT, GROUPS
from tigerseg.segnext import NMF2D
from tigerseg.strategies import balanced_patch_weights
from tigerseg.train import make_optimizer


@pytest.fixture
def paired_dataset(tmp_path):
    (tmp_path / "patches").mkdir(); (tmp_path / "rois").mkdir()
    labels = np.tile(np.arange(16) % 4, (16, 1)).astype(np.uint8)
    image = np.repeat((labels * 85)[:, :, None], 3, axis=2)
    Image.fromarray(image).save(tmp_path / "patch.png")
    Image.fromarray(labels).save(tmp_path / "mask.png")
    Image.fromarray(np.ones((16, 16), dtype=np.uint8)).save(tmp_path / "valid.png")
    canvas = np.zeros((32, 32, 3), dtype=np.uint8); canvas[:16, :16] = image
    Image.fromarray(canvas).save(tmp_path / "roi.png")
    patch = dict(patch_id="p", roi_id="r", patient_id="patient", split="train", x=0, y=0,
                 image_path="patch.png", mask_path="mask.png", valid_mask_path="valid.png")
    roi = dict(roi_id="r", patient_id="patient", split="train", image_path="roi.png", mask_path="MUST_NOT_READ")
    for filename, row in [("patch_manifest.csv", patch), ("roi_manifest.csv", roi)]:
        with (tmp_path / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row.keys()); writer.writeheader(); writer.writerow(row)
    return tmp_path, patch


def test_context_roi_padding_and_rgb_only_reads(paired_dataset):
    root, _ = paired_dataset
    data = PatchDataset(root, "train", context_scale=2)
    image, target, _ = data[0]
    assert image.shape == (6, 16, 16)
    # Top-left context is outside the ROI and must be white, not black padding.
    white = (torch.ones(3) - data.mean[:, 0, 0]) / data.std[:, 0, 0]
    assert torch.allclose(image[3:, 0, 0], white)
    assert set(target.unique().tolist()) == {0, 1, 2, 3}


def test_context_cannot_cross_patient_or_split(paired_dataset):
    root, row = paired_dataset
    with pytest.raises(ValueError, match="same patient"):
        PatchDataset(root, "train", rows=[dict(row, patient_id="other")], context_scale=2)
    with pytest.raises(ValueError, match="same patient"):
        PatchDataset(root, "validation", rows=[row], context_scale=2)


def test_paired_augmentation_preserves_local_view_and_label_alignment(paired_dataset):
    root, _ = paired_dataset
    plain = PatchDataset(root, "train", augment=True, stain=True)
    paired = PatchDataset(root, "train", augment=True, stain=True, context_scale=2)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    single_image, single_target, _ = plain[0]
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    pair_image, pair_target, _ = paired[0]
    assert torch.equal(single_image, pair_image[:3])
    assert torch.equal(single_target, pair_target)


def test_context_cache_preserves_pixels_and_avoids_redecoding_same_roi(paired_dataset, monkeypatch):
    root, row = paired_dataset
    uncached = PatchDataset(root, "train", context_scale=2)
    cached = PatchDataset(root, "train", context_scale=2, context_cache_rois=2)
    expected = np.array(uncached.context_image(row, (16,16)))
    calls = []
    original = Image.open
    def record(path, *args, **kwargs):
        calls.append(path)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Image, "open", record)
    for _ in range(2):
        assert np.array_equal(np.array(cached.context_image(row,(16,16))), expected)
    assert len(calls) == 1 and len(cached._roi_cache) == 1


def test_class_balanced_sampling_distribution_and_split_guard():
    rows = [dict(split="train", **{f"class_{c}_pixels": int(c == label) * 10 for c in range(4)}) for label in [0, 0, 3]]
    assert torch.equal(balanced_patch_weights(rows), torch.tensor([0.25, 0.25, 0.5], dtype=torch.float64))
    with pytest.raises(ValueError, match="Train"):
        balanced_patch_weights([dict(rows[0], split="validation")])


@pytest.mark.parametrize("kind", ["ce_dice", "nnunet_ce_dice"])
def test_deep_supervision_masks_ignore_and_backpropagates_only_weighted_scales(kind):
    outputs = [torch.randn(1, 4, size, size, requires_grad=True) for size in [8, 4, 2]]
    target = torch.randint(0, 4, (1, 8, 8)); target[:, :4, :4] = 255
    loss = segmentation_loss({"main": outputs[0], "deep_supervision": outputs}, target, kind)
    loss.backward()
    assert all(torch.count_nonzero(value.grad[:, :, :value.shape[-1] // 2, :value.shape[-1] // 2]) == 0 for value in outputs[:2])
    assert outputs[-1].grad is None
    empty = segmentation_loss({"main": outputs[0], "deep_supervision": outputs}, torch.full_like(target, 255), kind)
    assert empty.item() == 0 and torch.isfinite(empty)


@pytest.mark.parametrize("name", RESEARCH)
def test_research_architectures_have_finite_four_class_training_and_eval(name):
    torch.set_num_threads(2)
    config = read_config(f"configs/{name}.yaml")
    model = build_model(config, pretrained=False)
    channels = 6 if config.get("context_scale", 1) > 1 else 3
    image = torch.randn(2, channels, 64, 64)
    target = torch.randint(0, 4, (2, 64, 64)); target[:, 0, :] = 255
    model.train(); output = model(image)
    loss = segmentation_loss(output, target, config["loss"]); loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.eval()
    with torch.inference_mode():
        prediction = model(image)
    assert prediction.shape == (2, 4, 64, 64) and torch.isfinite(prediction).all()


def test_nmf_evaluation_is_deterministic_and_batch_independent():
    model = NMF2D(channels=32, rank=4).eval()
    image = torch.rand(2, 32, 8, 8)
    a, b = model(image), model(image)
    assert torch.equal(a, b)
    assert torch.allclose(a[:1], model(image[:1]), atol=1e-6)


def test_research_optimizer_groups_and_sgd_recipe():
    class Small(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.encoder = torch.nn.Linear(2, 2); self.decoder = torch.nn.Linear(2, 2)
    model = Small()
    config = read_config("configs/R_segnext_small.yaml")
    optimizer = make_optimizer(model, config)
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([6e-5, 6e-4])
    params = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert len(params) == len(set(params)) == len(list(model.parameters()))
    optimizer = make_optimizer(model, read_config("configs/N_nnunet2d_pathology_adapt.yaml"))
    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.defaults["momentum"] == 0.99 and optimizer.defaults["nesterov"]


def test_research_groups_and_homogeneous_ensemble_signature():
    assert GROUPS["all"] == CORE + RESEARCH + REFINEMENT and len(set(GROUPS["all"])) == 19
    original = read_config("configs/P0_dualscale_resnet34_sameview.yaml")
    context = read_config("configs/P1_dualscale_resnet34_context2.yaml")
    differences = {key for key in original.keys() | context.keys() if original.get(key) != context.get(key)}
    assert differences == {"run_name", "context_scale"}
    with pytest.raises(ValueError, match="input signature"):
        build_model(dict(original, architecture="probability_ensemble", member_configs=[original, context]), pretrained=False)


@pytest.mark.parametrize("pause_epoch", [0, 1])
@pytest.mark.parametrize("strategy", ["balanced_presence", "patient_mixed", "hard_negative"])
def test_context_deep_supervision_sgd_resume_matches_uninterrupted_training(tmp_path, monkeypatch, pause_epoch, strategy):
    """Exercise the real training/checkpoint loop with paired data and stochastic transforms."""
    import sys
    from tigerseg import train
    from torch.nn import functional as F
    root = tmp_path / "data"
    (root / "patches").mkdir(parents=True); (root / "rois").mkdir()
    patch_rows, roi_rows = [], []
    for split in ["train", "validation"]:
        for i in range(2):
            pid = f"{split}_{i}"
            target = np.tile((np.arange(64) // 8) % 4, (64, 1)).astype(np.uint8)
            valid = np.ones_like(target); valid[:8] = 0; target[:8] = 255
            image = np.repeat((np.tile(np.arange(64) * 4, (64, 1))).astype(np.uint8)[:, :, None], 3, axis=2)
            Image.fromarray(image).save(root / f"{pid}_image.png")
            Image.fromarray(target).save(root / f"{pid}_mask.png")
            Image.fromarray(valid).save(root / f"{pid}_valid.png")
            row = dict(patch_id=pid, roi_id=pid, patient_id=pid, split=split, x=0, y=0,
                       image_path=f"{pid}_image.png", mask_path=f"{pid}_mask.png", valid_mask_path=f"{pid}_valid.png",
                       **{f"class_{c}_pixels": int((target == c).sum()) for c in range(4)})
            patch_rows.append(row)
            roi_rows.append({key: row[key] for key in ["roi_id", "patient_id", "split", "image_path"]})
    for filename, rows in [("patch_manifest.csv", patch_rows), ("roi_manifest.csv", roi_rows)]:
        with (root / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    (root / "class_map.json").write_text("{}")
    config = dict(read_config("configs/N_nnunet2d_pathology_adapt.yaml"), data_root=str(root),
                  output_root=str(tmp_path / "runs"), context_scale=2, epochs=2, workers=0, patience=0)
    config["sampling_strategy"] = "patient_mixed" if strategy == "hard_negative" else strategy
    if strategy == "hard_negative":
        from tigerseg.refinement_sampling import file_hash
        from tigerseg.common import manifest_hashes
        checkpoint=tmp_path/"mining_source.pt";checkpoint.write_bytes(b"frozen test mining source")
        artifact=tmp_path/"hard_scores.json"
        artifact.write_text(json.dumps(dict(schema=1,split="train",manifest_hashes=manifest_hashes(root),
            checkpoint_sha256=file_hash(checkpoint),patches=[dict(patch_id=r["patch_id"],patient_id=r["patient_id"],
            split="train",score=.5,other_pixels=r["class_0_pixels"]) for r in patch_rows if r["split"]=="train"])))
        config.update(sampling_hard_fraction=.15,sampling_min_other_pixels=64,
                      hard_negative_manifest=str(artifact),hard_negative_checkpoint=str(checkpoint))

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.encoder = torch.nn.Conv2d(6, 4, 1); self.dropout = torch.nn.Dropout2d(0.2)
        def forward(self, image):
            output = self.dropout(self.encoder(image))
            if self.training:
                return {"main": output, "deep_supervision": [output, F.avg_pool2d(output, 2), F.avg_pool2d(output, 4)]}
            return output

    monkeypatch.setattr(train, "build_model", lambda *args, **kwargs: Tiny())
    monkeypatch.setattr(train, "read_config", lambda path: dict(config, run_name=path))
    monkeypatch.setattr(sys, "argv", ["train", "--config", "continuous", "--device", "cpu"])
    train.main()
    expected = torch.load(tmp_path / "runs/continuous/last.pt", weights_only=False)
    save = train.atomic_save

    class Paused(Exception):
        pass

    def interrupt_after_checkpoint(path, payload):
        save(path, payload)
        if path.name == "last.pt" and payload["epoch"] == pause_epoch:
            raise Paused()

    monkeypatch.setattr(train, "atomic_save", interrupt_after_checkpoint)
    monkeypatch.setattr(sys, "argv", ["train", "--config", "resumed", "--device", "cpu"])
    with pytest.raises(Paused):
        train.main()
    monkeypatch.setattr(train, "atomic_save", save)
    monkeypatch.setattr(sys, "argv", ["train", "--resume", str(tmp_path / "runs/resumed/last.pt"), "--device", "cpu"])
    train.main()
    actual = torch.load(tmp_path / "runs/resumed/last.pt", weights_only=False)
    assert actual["epoch"] == expected["epoch"] == 2
    assert actual["metrics"] == expected["metrics"]
    assert all(torch.equal(value, actual["model"][key]) for key, value in expected["model"].items())
