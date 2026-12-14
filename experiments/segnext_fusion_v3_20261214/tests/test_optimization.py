import copy
import csv
import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from tigerseg.common import manifest, manifest_hashes, write_json
from tigerseg.fusion_gate import ExpertGate
from tigerseg.mine_hard_negatives import score_positive_batch
from tigerseg.prediction_cache import WEIGHTS, fixed_fusion, probabilities
from tigerseg.refinement_sampling import mixed_patch_weights
from tigerseg.run_fusion_optimization import patient_folds
from tigerseg.train_scope import scope_rows, verify_initialization


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "data"
    (root / "patches").mkdir(parents=True); (root / "rois").mkdir()
    rows = []
    for split, count in [("train", 6), ("validation", 1)]:
        for i in range(count):
            pid = f"{split}_{i}"
            target = np.tile(np.arange(32) % 4, (32, 1)).astype(np.uint8)
            valid = np.ones((32, 32), dtype=np.uint8); valid[0] = 0
            target[0] = 255
            Image.fromarray(np.repeat((target % 4 * 60)[:, :, None], 3, 2)).save(root / f"{pid}_image.png")
            Image.fromarray(target).save(root / f"{pid}_mask.png")
            Image.fromarray(valid).save(root / f"{pid}_valid.png")
            rows.append(dict(patch_id=pid, roi_id=pid, patient_id=pid, source="a" if i % 2 else "b", split=split,
                             image_path=f"{pid}_image.png", mask_path=f"{pid}_mask.png", valid_mask_path=f"{pid}_valid.png",
                             **{f"class_{c}_pixels": int((target == c).sum()) for c in range(4)}))
    for name in ["patch_manifest.csv", "roi_manifest.csv"]:
        with (root / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    (root / "class_map.json").write_text("{}")
    return root, rows


def make_scope(root, tmp_path):
    _, rows = manifest(root, split="train")
    scope = {"schema": 1, "manifest_hashes": manifest_hashes(root),
             "fit_ids": [r["patch_id"] for r in rows[:4]], "holdout_ids": [r["patch_id"] for r in rows[4:]]}
    path = tmp_path / "scope.json"; write_json(path, scope)
    return path, scope


def test_scopes_preserve_official_splits_and_reject_global_initialization(dataset, tmp_path):
    root, _ = dataset
    path, scope = make_scope(root, tmp_path)
    config = {"data_root": str(root), "train_scope": str(path)}
    assert [r["patch_id"] for r in scope_rows(config)] == scope["fit_ids"]
    assert [r["patch_id"] for r in scope_rows(config, heldout=True)] == scope["holdout_ids"]
    with pytest.raises(ValueError, match="outside"):
        verify_initialization(config, {"config": {"data_root": str(root)}, "manifest_hashes": manifest_hashes(root)})
    changed = dict(scope, holdout_ids=["validation_0", *scope["holdout_ids"][1:]])
    write_json(path, changed)
    with pytest.raises(ValueError, match="partition"):
        scope_rows(config)


def test_patient_folds_deterministic_and_all_patients_held_once(dataset):
    root, _ = dataset
    rows = manifest(root, split="train")[1]
    folds = patient_folds(rows, 3, 42)
    assert folds == patient_folds(rows, 3, 42)
    held = sum(folds["patients"], [])
    assert len(held) == len(set(held)) == 6
    assert all(v[1] > 0 and v[2] > 0 for v in folds["balance_vectors"])
    with pytest.raises(ValueError, match="Train"):
        patient_folds([dict(rows[0], split="validation")])


def test_positive_scoring_only_uses_missed_gt2():
    p = torch.tensor([[[[.1, .05], [.1, .1]], [[.7, .1], [.1, .1]], [[.1, .8], [.1, .1]], [[.1, .05], [.7, .7]]]])
    score = score_positive_batch(p.log(), torch.tensor([[[2, 2], [0, 255]]]))[0]
    assert score == {"score": pytest.approx(.45), "positive_pixels": 2, "missed_pixels": 1}


def test_positive_sampling_keeps_patient_cap_and_requires_matching_ids(dataset):
    root, _ = dataset
    rows = manifest(root, split="train")[1]
    scores = {r["patch_id"]: float(i == 0) for i, r in enumerate(rows)}
    cfg = {"sampling_positive_fraction": .8, "sampling_min_positive_pixels": 64, "sampling_patient_cap_multiplier": 2}
    weights = mixed_patch_weights(rows, cfg, positive_scores=scores)
    assert weights.sum().item() == pytest.approx(1)
    assert weights.max().item() <= 2 / 6 + 1e-12
    with pytest.raises(ValueError, match="scores"):
        mixed_patch_weights(rows, cfg, positive_scores={"validation_0": 1})


@pytest.mark.parametrize("kind", ["pointwise", "unet"])
def test_zero_initialized_gate_matches_t2_and_has_finite_gradients(kind):
    torch.set_num_threads(2)
    model = ExpertGate(WEIGHTS, kind)
    logp = torch.randn(2, 4, 4, 32, 32)
    p = probabilities(logp)
    output, prior = model(p, return_prior_loss=True)
    torch.testing.assert_close(output, fixed_fusion(p), atol=1e-6, rtol=1e-6)
    assert prior.abs().max() < 1e-6
    target = torch.randint(0, 4, (2, 32, 32)); target[:, 0] = 255
    from tigerseg.objectives import segmentation_loss
    loss = segmentation_loss(output, target, "ce_dice") + .01 * prior[target != 255].mean()
    loss.backward()
    assert model.head.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_ensemble_supports_group_after_mean_temperature_bias_and_gate_roundtrip():
    from tigerseg.fusion import ClassProbabilityFusion
    class ConstantMember(torch.nn.Module):
        def __init__(self, p):
            super().__init__(); self.register_buffer("logits", torch.tensor(p).float().log())
        def forward(self, image):
            return self.logits[None, :, None, None].expand(len(image), 4, *image.shape[-2:])
    cfg = {"member_configs": [{"architecture": "unet"}] * 4, "fusion_groups": [{"name": str(i), "members": [i]} for i in range(4)],
           "fusion_weights": WEIGHTS, "group_temperatures": [1., 1., 1., 1.], "fusion_gate": {"kind": "pointwise"}, "class_bias": [1, 1, 1.5, 1]}
    values = [[.4, .3, .2, .1], [.1, .2, .3, .4], [.25] * 4, [.1, .1, .7, .1]]
    model = ClassProbabilityFusion([ConstantMember(p) for p in values], cfg)
    output = model(torch.zeros(1, 3, 4, 4))
    p = torch.tensor(values)[None, :, :, None, None].expand(1, 4, 4, 4, 4)
    torch.testing.assert_close(output, fixed_fusion(p, bias=1.5))
    restored = ClassProbabilityFusion([ConstantMember([.25] * 4) for _ in values], cfg)
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(torch.zeros(1, 3, 4, 4)), output)


def test_fixed_epoch_training_never_calls_validation(dataset, tmp_path, monkeypatch):
    from tigerseg import train
    root, _ = dataset
    scope, _ = make_scope(root, tmp_path)
    cfg = dict(architecture="tiny", data_root=str(root), output_root=str(tmp_path / "runs"), run_name="oof",
               train_scope=str(scope), validation_mode="fixed_epoch", stop_after_epoch=1,
               batch_size=2, workers=0, epochs=4, patience=0, seed=42, augment=False,
               learning_rate=.01, weight_decay=0, amp="off", loss="ce", dice_weight=.5)
    monkeypatch.setattr(train, "read_config", lambda p: copy.deepcopy(cfg))
    monkeypatch.setattr(train, "build_model", lambda *a, **k: torch.nn.Conv2d(3, 4, 1))
    monkeypatch.setattr(train, "validate", lambda *a: pytest.fail("OOF must not select on Validation"))
    monkeypatch.setattr(sys, "argv", ["train", "--config", "unused", "--device", "cpu"])
    train.main()
    run = tmp_path / "runs/oof"
    payload = torch.load(run / "best.pt", weights_only=False)
    assert payload["epoch"] == 1 and payload["metrics"] is None
    assert not (run / "best_validation.json").exists()
    state = torch.load(run / "last.pt", weights_only=False)
    assert state["scheduler"]["T_max"] == 4
    assert json.loads((run / "status.json").read_text())["reason"] == "fixed_epoch_no_validation"


def make_cache(root, rows, output, split):
    from tigerseg.refinement_sampling import file_hash
    selected = [r for r in rows if r["split"] == split]
    output.mkdir()
    write_json(output / "metadata.json", {"schema": 1, "data_root": str(root), "split": split,
               "row_ids": [r["patch_id"] for r in selected], "manifest_hashes": manifest_hashes(root), "require_oof": split == "train"})
    for e, name in enumerate(["R", "S0", "S2", "P1"]):
        arrays = []
        for row in selected:
            target = np.array(Image.open(root / row["mask_path"])); target[target == 255] = 0
            onehot = np.eye(4)[target].transpose(2, 0, 1)
            arrays.append(np.log(onehot * (.55 + .05 * e) + (1 - onehot) * ((.45 - .05 * e) / 3)))
        np.save(output / f"{name}.npy", np.stack(arrays).astype(np.float16))
        write_json(output / f"{name}.done.json", {"sha256": file_hash(output / f"{name}.npy")})
    write_json(output / "status.json", {"state": "complete"})
    return output


def test_gate_resume_matches_uninterrupted_and_rejects_in_sample_cache(dataset, tmp_path, monkeypatch):
    from tigerseg import train_fusion_gate as module
    root, rows = dataset
    train_cache = make_cache(root, rows, tmp_path / "train_cache", "train")
    val_cache = make_cache(root, rows, tmp_path / "val_cache", "validation")
    device = torch.device("cpu")
    module.fit_gate(train_cache, val_cache, tmp_path / "whole", "pointwise", device=device, epochs=2)
    original = module.atomic_save
    def interrupt(path, payload):
        original(path, payload)
        if path.name == "last.pt" and payload["epoch"] == 1:
            raise RuntimeError("simulated stop")
    monkeypatch.setattr(module, "atomic_save", interrupt)
    with pytest.raises(RuntimeError, match="simulated"):
        module.fit_gate(train_cache, val_cache, tmp_path / "resumed", "pointwise", device=device, epochs=2)
    monkeypatch.setattr(module, "atomic_save", original)
    module.fit_gate(train_cache, val_cache, tmp_path / "resumed", "pointwise", device=device, epochs=2)
    a = torch.load(tmp_path / "whole/last.pt", weights_only=False)
    b = torch.load(tmp_path / "resumed/last.pt", weights_only=False)
    assert a["records"] == b["records"]
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], atol=0, rtol=0)
    meta = json.loads((train_cache / "metadata.json").read_text()); meta["require_oof"] = False
    write_json(train_cache / "metadata.json", meta)
    with pytest.raises(ValueError, match="OOF"):
        module.fit_gate(train_cache, val_cache, tmp_path / "invalid", "pointwise", device=device, epochs=2)


def test_list_mode_never_touches_gpu_or_starts_work(monkeypatch):
    from tigerseg import run_fusion_optimization as module
    monkeypatch.setattr(module, "runtime_device", lambda *a: pytest.fail("No GPU in list mode"))
    monkeypatch.setattr(module, "Workflow", lambda *a: pytest.fail("No workflow in list mode"))
    monkeypatch.setattr(sys, "argv", ["workflow", "--list"])
    module.main()


@pytest.mark.parametrize("stage", ["diagnose", "report"])
def test_workflow_starts_directly_on_the_requested_device(tmp_path, monkeypatch, stage):
    from types import SimpleNamespace
    from tigerseg import run_fusion_optimization as module
    calls = []
    root = tmp_path / "workflow"
    root.mkdir()
    monkeypatch.setattr(module, "PROJECT", tmp_path)
    monkeypatch.setattr(module, "project_path", lambda path: root)
    monkeypatch.setattr(module, "read_config", lambda path: {"run_root": "workflow"})
    monkeypatch.setattr(module, "runtime_device", lambda device: calls.append(("device", device)) or torch.device(device))
    def workflow(config, device):
        calls.append(("workflow", device.type))
        return SimpleNamespace(**{stage: lambda: calls.append(("stage", stage))})
    monkeypatch.setattr(module, "Workflow", workflow)
    monkeypatch.setattr(sys, "argv", ["workflow", "--stage", stage])
    module.main()
    expected = []
    if stage != "report":
        expected.append(("device", "cuda"))
    expected.extend([("workflow", "cpu" if stage == "report" else "cuda"), ("stage", stage)])
    assert calls == expected


def test_temperature_is_applied_after_seed_mean():
    from tigerseg.fusion import ClassProbabilityFusion
    class Member(torch.nn.Module):
        def __init__(self, p):
            super().__init__(); self.register_buffer("logp", torch.as_tensor(p).detach().clone().log())
        def forward(self, image):
            return self.logp[None, :, None, None].expand(len(image), 4, *image.shape[-2:])
    a = torch.tensor([.9, .05, .025, .025]); b = torch.tensor([.1, .3, .3, .3])
    cfg = {"member_configs": [{"architecture": "unet"}] * 5,
           "fusion_groups": [{"name": "R", "members": [0, 1]}, *[{"name": str(i), "members": [i]} for i in range(2, 5)]],
           "fusion_weights": [[1.] * 4] * 4, "group_temperatures": [2., 1., 1., 1.]}
    model = ClassProbabilityFusion([Member(p) for p in [a, b, *[torch.full((4,), .25)] * 3]], cfg)
    result = model(torch.zeros(1, 3, 1, 1)).exp().flatten()
    calibrated = ((a + b) / 2).sqrt(); calibrated /= calibrated.sum()
    torch.testing.assert_close(result, (calibrated + .75) / 4)
    before = (a.sqrt() / a.sqrt().sum() + b.sqrt() / b.sqrt().sum()) / 2
    assert not torch.allclose(result, (before + .75) / 4)
