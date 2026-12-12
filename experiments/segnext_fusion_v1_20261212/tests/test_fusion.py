import copy
import json

import pytest
import torch
from torch import nn

from tigerseg.common import CLASS_NAMES, write_json
from tigerseg.fusion import ARCHITECTURE, ClassProbabilityFusion, fusion_layout
from tigerseg import run_fusion


class ConstantMember(nn.Module):
    def __init__(self, probabilities, channels=3):
        super().__init__()
        self.logits = nn.Parameter(torch.as_tensor(probabilities).detach().clone().float().log())
        self.channels = channels
        self.seen = None

    def forward(self, image):
        assert image.shape[1] == self.channels
        self.seen = image.detach().clone()
        return self.logits[None, :, None, None].expand(image.shape[0], 4, *image.shape[-2:])


def policy(scales=(1, 1, 1), weights=None):
    return {"architecture": ARCHITECTURE, "context_scale": max(scales),
            "member_configs": [{"architecture": "unet", "context_scale": scale} for scale in scales],
            "fusion_groups": [{"name": "A", "members": [0]}, {"name": "B", "members": list(range(1, len(scales)))}],
            "fusion_weights": weights or [[1, 1, 1, 1], [1, 1, 1, 1]]}


def test_seed_average_then_expert_average_not_flat_member_average():
    probabilities = torch.tensor([[.7, .1, .1, .1], [.1, .7, .1, .1], [.1, .1, .7, .1]])
    model = ClassProbabilityFusion([ConstantMember(p) for p in probabilities], policy())
    result = model(torch.zeros(2, 3, 2, 3)).exp()
    expected = (probabilities[0] + probabilities[1:].mean(0)) / 2
    torch.testing.assert_close(result[0, :, 0, 0], expected)
    assert not torch.allclose(result[0, :, 0, 0], probabilities.mean(0))
    torch.testing.assert_close(result.sum(1), torch.ones(2, 2, 3))
    assert not any(p.requires_grad for p in model.parameters())
    assert not result.requires_grad
    with pytest.raises(RuntimeError, match="frozen"):
        model.train()


def test_class_weights_normalize_per_class_and_preserve_four_way_competition():
    cfg = policy((1, 1), [[2, 0, 1, 1], [0, 8, 1, 3]])
    p = torch.tensor([[.6, .1, .2, .1], [.1, .5, .1, .3]])
    model = ClassProbabilityFusion([ConstantMember(x) for x in p], cfg)
    result = model(torch.zeros(1, 3, 1, 1)).exp().flatten()
    scores = torch.tensor([.6, .5, .15, .25])
    torch.testing.assert_close(result, scores / scores.sum())
    assert model(torch.zeros(1, 3, 1, 1)).argmax(1).item() == 0


def test_local_and_context_members_receive_the_correct_views_and_offload_matches():
    cfg = policy((1, 2))
    local = ConstantMember([.4, .3, .2, .1])
    context = ConstantMember([.1, .2, .3, .4], channels=6)
    model = ClassProbabilityFusion([local, context], cfg)
    image = torch.arange(24).reshape(1, 6, 2, 2).float()
    expected = model(image)
    torch.testing.assert_close(local.seen, image[:, :3])
    torch.testing.assert_close(context.seen, image)
    model.prepare_for_inference(torch.device("cpu"), offload_members=True)
    torch.testing.assert_close(model(image), expected)
    restored = ClassProbabilityFusion([ConstantMember([.25] * 4), ConstantMember([.25] * 4, 6)], cfg)
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored(image), expected)
    with pytest.raises(ValueError, match="expects"):
        model(image[:, :3])


def test_temperature_applies_before_seed_average_and_nonfinite_logits_rejected():
    cfg = policy((1, 1))
    cfg["fusion_groups"][0]["temperature"] = 2
    a, b = ConstantMember([.7, .1, .1, .1]), ConstantMember([.25] * 4)
    model = ClassProbabilityFusion([a, b], cfg)
    expected = (a.logits.div(2).softmax(0) + b.logits.softmax(0)) / 2
    torch.testing.assert_close(model(torch.zeros(1, 3, 1, 1)).exp().flatten(), expected)
    with torch.no_grad():
        a.logits[0] = float("nan")
    with pytest.raises(RuntimeError, match="Non-finite"):
        model(torch.zeros(1, 3, 1, 1))


@pytest.mark.parametrize("change", [
    lambda c: c.update(context_scale=2),
    lambda c: c["member_configs"][0].update(architecture="probability_ensemble"),
    lambda c: c["member_configs"][0].update(architecture=ARCHITECTURE),
    lambda c: c["member_configs"][0].update(context_scale=3),
    lambda c: (c["member_configs"][0].update(context_scale=2), c["member_configs"][1].update(context_scale=4), c.update(context_scale=4)),
    lambda c: c["fusion_groups"][1].update(members=[0, 1]),
    lambda c: c["fusion_groups"][1].update(members=[1]),
    lambda c: c["fusion_groups"][0].update(temperature=0),
    lambda c: c["fusion_groups"][0].update(temperature=float("nan")),
    lambda c: c["fusion_groups"][0].update(temperature=True),
    lambda c: c.update(fusion_weights=[[1, 1, 1, 1], [1, -1, 1, 1]]),
    lambda c: c.update(fusion_weights=[[1, 1, float("inf"), 1], [1, 1, 1, 1]]),
    lambda c: c.update(fusion_weights=[[1, 1, 0, 1], [1, 1, 0, 1]]),
    lambda c: c.update(fusion_weights=[[1, 1, 1, 1], [0, 0, 0, 0]]),
])
def test_invalid_policies_fail_before_backbone_construction(change):
    cfg = policy()
    change(cfg)
    with pytest.raises(ValueError):
        fusion_layout(cfg)


def test_shipped_p1_profile_changes_only_in_situ_score_before_renormalization():
    suite = run_fusion.load_suite(run_fusion.DEFAULT_SUITE)
    t1 = suite["profiles"]["T1_class_weighted"]["weights"]
    t2 = suite["profiles"]["T2_class_weighted_context"]["weights"]
    for name in t1:
        for c in (0, 1, 3):
            assert t2[name][c] == t1[name][c]
        assert t2[name][2] == pytest.approx(t1[name][2] * .7)
    assert t2["P1"] == [0, 0, .3, 0]


def fixture_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(run_fusion, "PROJECT", tmp_path)
    hashes = {"patch_manifest.csv": "fixed"}
    cfg = {"architecture": "unet", "data_root": str(tmp_path / "Tiger"), "overfit": 0}
    runs = tmp_path / "runs"
    for name, probs in [("a", [.7, .1, .1, .1]), ("b", [.1, .7, .1, .1])]:
        run = runs / name
        write_json(run / "config.json", cfg)
        write_json(run / "status.json", {"state": "complete"})
        torch.save({"config": cfg, "manifest_hashes": hashes, "epoch": 3,
                    "model": ConstantMember(probs).state_dict()}, run / "best.pt")
    suite = {"schema_version": 1, "suite_name": "tiny", "experts": {"A": {"members": ["a"]}, "B": {"members": ["b"]}},
             "profiles": {"fusion": {"weights": {"A": [1] * 4, "B": [1] * 4}}}}
    monkeypatch.setattr(run_fusion, "manifest_hashes", lambda root: hashes)
    monkeypatch.setattr(run_fusion, "build_model", lambda config, pretrained: ClassProbabilityFusion([ConstantMember([.25] * 4) for _ in config["member_configs"]], config))
    return suite, run_fusion.plan_profile(suite, "fusion")


def test_self_contained_assembly_resume_and_tamper_guards(tmp_path, monkeypatch):
    _, plan = fixture_plan(tmp_path, monkeypatch)
    run = run_fusion.assemble_profile(plan)
    payload = torch.load(run / "best.pt", weights_only=False)
    assert payload["member_epochs"] == [3, 3]
    assert payload["training_started"] is False
    model = run_fusion.build_model(payload["config"], pretrained=False)
    model.load_state_dict(payload["model"])
    torch.testing.assert_close(model(torch.zeros(1, 3, 1, 1)).exp().flatten(), torch.tensor([.4, .4, .1, .1]))
    assert run_fusion.assemble_profile(plan, resume=True) == run
    with pytest.raises(RuntimeError, match="Output exists"):
        run_fusion.assemble_profile(plan)
    changed = copy.deepcopy(plan)
    changed["config"]["fusion_weights"][0][0] = 2
    with pytest.raises(RuntimeError, match="changed"):
        run_fusion.assemble_profile(changed, resume=True)
    (run / "best.pt").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="provenance"):
        run_fusion.assemble_profile(plan, resume=True)


def test_assembly_rejects_changed_member_and_manifest_mismatch(tmp_path, monkeypatch):
    _, plan = fixture_plan(tmp_path, monkeypatch)
    path = tmp_path / "runs/a/best.pt"
    payload = torch.load(path, weights_only=False)
    payload["manifest_hashes"] = {"other": "dataset"}
    torch.save(payload, path)
    with pytest.raises(RuntimeError, match="changed during assembly"):
        run_fusion.assemble_profile(plan)
    plan["members"][0]["sha256"] = run_fusion.file_hash(path)
    with pytest.raises(RuntimeError, match="manifest mismatch"):
        run_fusion.assemble_profile(plan)
    assert not (tmp_path / "runs/fusion").exists()


def test_validation_export_command_never_trains_or_uses_test(tmp_path, monkeypatch):
    _, plan = fixture_plan(tmp_path, monkeypatch)
    run = run_fusion.assemble_profile(plan)
    commands = []

    def fake_evaluate(command, **kwargs):
        commands.append(command)
        from tigerseg.metrics import summarize
        metrics = summarize(torch.eye(4, dtype=torch.int64).numpy())
        metrics.update(split="validation", checkpoint_sha256=run_fusion.file_hash(run / "best.pt"))
        write_json(run / "evaluation/validation/metrics.json", metrics)
        write_json(run / "evaluation/validation/status.json", {"state": "complete"})

    monkeypatch.setattr(run_fusion.subprocess, "run", fake_evaluate)
    metrics = run_fusion.export_validation(run, device="cpu", offload_members=True)
    assert metrics["miou"] == 1
    assert "tigerseg.evaluate" in commands[0] and "validation" in commands[0]
    assert "test" not in commands[0] and "tigerseg.train" not in commands[0]
    assert "--offload-members" in commands[0]
    run_fusion.export_validation(run, device="cpu")
    assert len(commands) == 1
    bad = json.loads((run / "evaluation/validation/metrics.json").read_text())
    bad["checkpoint_sha256"] = "wrong"
    write_json(run / "evaluation/validation/metrics.json", bad)
    with pytest.raises(RuntimeError, match="do not match"):
        run_fusion.export_validation(run)
