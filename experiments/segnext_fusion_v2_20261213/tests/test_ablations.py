import copy
import json
import sys

import pytest
import torch

from tigerseg.common import read_config
from tigerseg.models import build_model
from tigerseg.objectives import segmentation_loss
from tigerseg.run_ablations import GROUPS, class_coverage
from tigerseg.upernet import UPerNetHead


def changed_keys(first, second):
    return {key for key in first.keys() | second.keys() if first.get(key) != second.get(key)} - {"run_name"}


def test_ablation_pairs_change_only_the_intended_factor():
    cfg = [read_config(f"configs/{name}.yaml") for name in GROUPS["efficient"]]
    assert changed_keys(cfg[0], cfg[1]) == {"stain_augment"}
    assert changed_keys(cfg[1], cfg[2]) == {"loss"}
    assert changed_keys(cfg[1], cfg[3]) == {"sampling_class_weights"}
    assert changed_keys(cfg[2], cfg[4]) == {"sampling_class_weights"}
    for item in cfg:
        assert item["freeze_encoder_epochs"] == 0 and item["learning_rate"] == 1e-4
        assert item["seed"] == 42 and item["batch_size"] == 4
    old = read_config("configs/H_biototem_van_b2.yaml")
    new = read_config("configs/K_van_b2_upernet.yaml")
    assert changed_keys(old, new) == {"architecture"}


def test_standard_upernet_pools_to_fixed_bins_and_fuses_at_finest_scale():
    torch.set_num_threads(2)
    head = UPerNetHead(in_channels=(8, 16, 24, 32), channels=8).train()
    features = [torch.randn(2, c, h, w, requires_grad=True)
                for c, h, w in [(8, 31, 35), (16, 16, 18), (24, 8, 9), (32, 4, 5)]]
    for scale, branch in zip([1, 2, 3, 6], head.ppm):
        assert branch(features[-1]).shape == (2, 8, scale, scale)
    output = head(features)
    assert output.shape == (2, 4, 31, 35)
    output.square().mean().backward()
    assert all(value.grad is not None and torch.isfinite(value.grad).all() for value in features)


def test_van_standard_head_training_gradient_and_checkpoint_roundtrip(tmp_path):
    torch.set_num_threads(2)
    config = read_config("configs/K_van_b2_upernet.yaml")
    model = build_model(config, pretrained=False).train()
    assert isinstance(model.decoder, UPerNetHead)
    image = torch.randn(2, 3, 64, 64)
    target = torch.randint(0, 4, (2, 64, 64)); target[:, 0, :] = 255
    output = model(image)
    assert output["main"].shape == output["aux"].shape == (2, 4, 64, 64)
    loss = segmentation_loss(output, target, "ce_dice"); loss.backward()
    assert model.decoder.classifier.weight.grad is not None
    assert model.encoder.patch_embed1.proj.weight.grad is not None
    path = tmp_path / "model.pt"
    torch.save({"model": model.state_dict(), "config": config}, path)
    del output, loss, model
    payload = torch.load(path, map_location="cpu", weights_only=True)
    restored = build_model(payload["config"], pretrained=False).eval()
    restored.load_state_dict(payload["model"], strict=True)
    with torch.inference_mode():
        assert restored(image[:1]).shape == (1, 4, 64, 64)


def test_class_collapse_report_distinguishes_missing_predictions_from_errors():
    coverage = class_coverage({"confusion_matrix": [[5, 0, 0, 0], [0, 5, 0, 0], [0, 4, 0, 0], [3, 0, 0, 0]]})
    assert coverage["missing_predictions"] == ["in_situ_carcinoma", "normal_glands"]
    assert coverage["classes"]["in_situ_carcinoma"]["recall"] == 0
    assert coverage["classes"]["in_situ_carcinoma"]["precision"] is None
    coverage = class_coverage({"confusion_matrix": [[5, 0, 2, 0], [0, 5, 0, 0], [0, 4, 0, 0], [0, 0, 0, 3]]})
    assert coverage["missing_predictions"] == []
    assert coverage["zero_true_positives"] == ["in_situ_carcinoma"]


def test_list_mode_never_trains_or_exports(monkeypatch):
    from tigerseg import run_ablations
    def reject(*args, **kwargs):
        raise AssertionError("--list must be read-only")
    monkeypatch.setattr(run_ablations.subprocess, "run", reject)
    monkeypatch.setattr(run_ablations, "write_json", reject)
    monkeypatch.setattr(sys, "argv", ["run_ablations", "--group", "all", "--list"])
    run_ablations.main()


def test_suite_reports_class_collapse_without_accessing_test(tmp_path, monkeypatch):
    from tigerseg import run_ablations
    monkeypatch.setattr(run_ablations, "PROJECT", tmp_path)
    monkeypatch.setattr(run_ablations, "GROUPS", {"tiny": ["one"]})
    monkeypatch.setattr(run_ablations, "read_config", lambda path: {"output_root": str(tmp_path / "runs")})
    metrics = {"miou": 0.3, "confusion_matrix": [[10, 0, 0, 0], [0, 10, 0, 0], [0, 2, 0, 0], [2, 0, 0, 0]]}
    commands = []
    def train(command, **kwargs):
        commands.append(command)
        assert "--resume" in command and "tigerseg.run_suite" in command
        run = tmp_path / "runs/one"; run.mkdir()
        (run / "best_validation.json").write_text(json.dumps(metrics))
    monkeypatch.setattr(run_ablations.subprocess, "run", train)
    monkeypatch.setattr(run_ablations, "export_validation", lambda *args: pytest.fail("No export requested"))
    monkeypatch.setattr(sys, "argv", ["run_ablations", "--group", "tiny", "--resume"])
    run_ablations.main()
    status = json.loads((tmp_path / "runs/comparison_ablations_tiny.workflow.status.json").read_text())
    assert status["state"] == "complete" and not status["test_evaluated"]
    assert status["models_with_missing_predictions"] == ["one"]
    assert len(commands) == 1


def test_training_seed_override_and_resume_guard(tmp_path, monkeypatch):
    from tigerseg import train
    from tigerseg.common import read_config as real_read
    cfg = dict(real_read("configs/L0_efficientb0_ce_dice.yaml"), output_root=str(tmp_path))
    monkeypatch.setattr(train, "read_config", lambda path: cfg)
    class ReachedDevice(Exception):
        pass
    def device(name):
        raise ReachedDevice()
    monkeypatch.setattr(train, "runtime_device", device)
    # The parser accepts explicit seeds for fresh runs, but never silently overrides resumed RNG.
    monkeypatch.setattr(sys, "argv", ["train", "--seed", "43", "--run-name", "seed43"])
    with pytest.raises(ReachedDevice):
        train.main()
    assert cfg["seed"] == 43 and cfg["run_name"] == "seed43"
    monkeypatch.setattr(sys, "argv", ["train", "--resume", "unused.pt", "--seed", "43"])
    with pytest.raises(SystemExit) as error:
        train.main()
    assert error.value.code == 2


def test_ensemble_cli_refuses_incomplete_or_duplicate_members(monkeypatch):
    from tigerseg import ensemble
    monkeypatch.setattr(sys, "argv", ["ensemble", "--members", "missing", "missing", "--run-name", "new"])
    with pytest.raises(SystemExit):
        ensemble.main()
    monkeypatch.setattr(sys, "argv", ["ensemble", "--members", "missing_a", "missing_b", "--run-name", "new"])
    with pytest.raises(SystemExit):
        ensemble.main()
