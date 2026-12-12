import copy
import json
import sys

import numpy as np
import pytest
import torch

from tigerseg.common import read_config
from tigerseg.mine_hard_negatives import score_batch
from tigerseg.models import build_model
from tigerseg.objectives import segmentation_loss
from tigerseg.refinement_sampling import cap_patient_mass, mixed_patch_weights, load_hard_negatives, file_hash
from tigerseg.run_ablations import REFINEMENT
from tigerseg.run_seeds import seed_plans, seed_summary


def row(pid, patient, label):
    return dict(patch_id=pid, patient_id=patient, split="train", **{f"class_{c}_pixels": 1024 * (label == c) for c in range(4)})


def differences(a, b):
    return {key for key in a.keys() | b.keys() if a.get(key) != b.get(key)} - {"run_name"}


def test_refinement_ablation_controls_are_isolated():
    configs = [read_config(f"configs/{name}.yaml") for name in REFINEMENT]
    old = read_config("configs/R_segnext_small.yaml")
    assert differences(old, configs[0]) == {"loss"}
    assert differences(configs[0], configs[3]) == {"stain_augment"}
    assert differences(configs[4], configs[5]) == {"context_scale"}
    assert differences(configs[0], configs[1]) == {"sampling_strategy", "sampling_balanced_fraction", "sampling_min_class_pixels", "sampling_patient_cap_multiplier"}
    assert all(c["seed"] == 42 and c["batch_size"] == 4 and c["epochs"] == 80 for c in configs)
    assert all(c["head_lr_multiplier"] == 10 and c["learning_rate"] == 6e-5 for c in configs)


def test_patient_balanced_component_and_uniform_mix_have_hand_calculated_weights():
    rows = [row("a", "p1", 0), row("b", "p1", 0), row("c", "p2", 0), row("d", "p3", 3)]
    config = dict(sampling_balanced_fraction=.4, sampling_patient_cap_multiplier=10.)
    # Balanced: class0/3 each 1/2; class0 patients p1/p2 each 1/2; p1 has two patches.
    expected = .6 * np.full(4, .25) + .4 * np.array([.125, .125, .25, .5])
    assert np.allclose(mixed_patch_weights(rows, config), expected)
    with pytest.raises(ValueError, match="Train"):
        mixed_patch_weights([dict(rows[0], split="validation")], config)


def test_patient_cap_redistributes_excess_without_changing_within_patient_ratio():
    weights = np.array([.6, .3, .05, .05])
    out = cap_patient_mass(weights, ["p1", "p1", "p2", "p3"], 1.5)
    assert np.allclose(out, [1/3, 1/6, .25, .25])
    assert out[:2].sum() <= .5 + 1e-12
    assert np.allclose(cap_patient_mass(np.array([1.,0.]), ["a","b"], 1), [1.,0.])


def test_hard_sampling_adds_only_patient_balanced_top_scoring_train_negatives():
    rows = [row("a", "p1", 0), row("b", "p1", 0), row("c", "p2", 0), row("d", "p3", 2)]
    config = dict(sampling_balanced_fraction=0., sampling_hard_fraction=.2,
                  sampling_hard_top_fraction=.5, sampling_patient_cap_multiplier=10.)
    scores = dict(a=.9,b=.1,c=.2,d=1.)  # d has no GT-other, so cannot be a hard negative.
    assert np.allclose(mixed_patch_weights(rows, config, scores), [.3,.2,.3,.2])
    for invalid in [dict(scores,a=float("nan")), dict(scores,a=2)]:
        with pytest.raises(ValueError):
            mixed_patch_weights(rows, config, invalid)
    with pytest.raises(ValueError, match="No eligible"):
        mixed_patch_weights(rows, config, dict.fromkeys(scores, 0.))


def test_mining_score_uses_only_false_foreground_on_gt_other_not_tumor_or_ignore():
    target = torch.tensor([[[0,0],[2,255]]])
    logits = torch.tensor([[[[-8.,8.],[-8.,-8.]], [[-8.,-8.],[-8.,-8.]],
                            [[8.,-8.],[8.,8.]], [[-8.,-8.],[-8.,-8.]]]])
    result = score_batch(logits, target)[0]
    assert result["score"] == pytest.approx(.5, abs=1e-5)
    assert result["other_pixels"] == 2
    assert result["false_positive_pixels"] == {"1":0,"2":1,"3":0}
    assert score_batch(logits, torch.full_like(target,255))[0]["score"] == 0


def test_mining_table_rejects_validation_ids_duplicates_and_stale_sources(tmp_path, monkeypatch):
    from tigerseg import refinement_sampling as module
    rows = [row("a","p1",0), row("b","p2",0)]
    monkeypatch.setattr(module, "manifest", lambda *a, **k: (tmp_path, rows))
    monkeypatch.setattr(module, "manifest_hashes", lambda *a: {"patch":"official"})
    checkpoint=tmp_path/"source.pt";checkpoint.write_bytes(b"frozen")
    path=tmp_path/"scores.json"
    config=dict(data_root="unused", hard_negative_manifest=str(path), hard_negative_checkpoint=str(checkpoint))
    valid=dict(schema=1,split="train",manifest_hashes={"patch":"official"},checkpoint_sha256=file_hash(checkpoint),
               patches=[dict(patch_id=r["patch_id"],patient_id=r["patient_id"],split="train",score=.5,other_pixels=1024) for r in rows])
    path.write_text(json.dumps(valid));assert load_hard_negatives(config)=={"a":.5,"b":.5}
    for changed in [dict(valid,split="validation"),dict(valid,patches=[valid["patches"][0]]*2),dict(valid,checkpoint_sha256="stale")]:
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError):load_hard_negatives(config)
    changed=copy.deepcopy(valid);changed["patches"][0]["patient_id"]="wrong"
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError):load_hard_negatives(config)


def test_context_models_match_parameter_count_and_every_fusion_receives_gradient():
    torch.set_num_threads(2)
    first = read_config("configs/S4_segnext_context_sameview.yaml")
    second = read_config("configs/S5_segnext_context2.yaml")
    a, b = build_model(first, pretrained=False), build_model(second, pretrained=False)
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    b.load_state_dict(a.state_dict(), strict=True)
    local = torch.randn(2,3,64,64)
    paired = torch.cat([local,torch.randn_like(local)],dim=1)
    target = torch.randint(0,4,(2,64,64));target[:,:8]=255
    for model,image in [(a,local),(b,paired)]:
        model.train();output=model(image)
        loss=segmentation_loss(output,target,"ce_dice");loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.fusions.parameters())
        assert model.encoder.patch_embed1.proj[0].weight.grad is not None
        model.eval()
        with torch.inference_mode():
            assert model(image).shape==(2,4,64,64)
        with pytest.raises(ValueError,match="channels"):
            model(torch.randn(2,9,64,64))


def test_seed_plans_reuse_base_and_preserve_sampling_source_and_settings():
    config=read_config("configs/S2_segnext_hard_negatives.yaml")
    plans=seed_plans(config,[42,43,44])
    assert plans[0]==config
    assert plans[1]["run_name"]==config["run_name"]+"_seed43"
    assert differences(plans[0],plans[1])=={"seed"}
    with pytest.raises(ValueError):seed_plans(config,[42,42])
    summary=seed_summary([dict(miou=m,per_class={"in_situ_carcinoma":dict(iou=m,precision=m,recall=m)}) for m in [.4,.5,.6]])
    assert summary["miou"]["mean"]==pytest.approx(.5)
    assert summary["miou"]["std"]==pytest.approx(.1)


def test_seed_list_mode_cannot_train_or_write(monkeypatch):
    from tigerseg import run_seeds
    def reject(*a,**k):raise AssertionError("Read-only list")
    monkeypatch.setattr(run_seeds.subprocess,"run",reject)
    monkeypatch.setattr(run_seeds,"write_json",reject)
    monkeypatch.setattr(sys,"argv",["run_seeds","--config","configs/S0_segnext_ce_dice.yaml","--list"])
    run_seeds.main()


def test_resume_refuses_changed_sampling_artifact_before_model_build(tmp_path, monkeypatch):
    from tigerseg import train
    artifact=tmp_path/"scores.json";artifact.write_text("original")
    config=dict(data_root="unused",hard_negative_manifest=str(artifact),batch_size=4,epochs=2,workers=0)
    path=tmp_path/"last.pt"
    torch.save(dict(config=config,manifest_hashes={},sampling_artifacts={str(artifact):file_hash(artifact)}),path)
    artifact.write_text("changed")
    monkeypatch.setattr(train,"manifest_hashes",lambda *a:{})
    monkeypatch.setattr(train,"build_model",lambda *a,**k:pytest.fail("Must reject before modeling"))
    monkeypatch.setattr(sys,"argv",["train","--resume",str(path),"--device","cpu"])
    with pytest.raises(RuntimeError,match="sampling artifact changed"):train.main()


def test_context_bn_calibration_uses_both_views_from_train_only(monkeypatch):
    from tigerseg import data
    from tigerseg.strategies import calibrate_encoder_bn
    def dataset(config,split,augment):
        assert split=="train" and augment is False
        image=torch.cat([torch.zeros(3,8,8),torch.full((3,8,8),10.)])
        return [(image,torch.zeros(8,8),str(i)) for i in range(4)]
    monkeypatch.setattr(data,"make_dataset",dataset)
    class Encoder(torch.nn.Sequential):
        def forward(self,value):return [super().forward(value)]
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.encoder=Encoder(torch.nn.BatchNorm2d(3))
        def calibration_features(self,value):
            return self.encoder(torch.cat([value[:,:3],value[:,3:]],0))
    model=Model()
    calibrate_encoder_bn(model,dict(data_root="unused",batch_size=2,workers=0,seed=42),torch.device("cpu"),None)
    assert torch.allclose(model.encoder[0].running_mean,torch.full((3,),5.))


def test_seed_runner_reports_all_seeds_without_test_or_ensemble(tmp_path, monkeypatch):
    import yaml
    from tigerseg import run_seeds
    monkeypatch.setattr(run_seeds,"PROJECT",tmp_path)
    config=dict(run_name="recipe",output_root=str(tmp_path/"runs"),seed=42)
    monkeypatch.setattr(run_seeds,"read_config",lambda path:config)
    def fake_suite(command,**kwargs):
        start=command.index("--configs")+1;end=command.index("--comparison-output")
        for path in command[start:end]:
            plan=yaml.safe_load(open(path).read());run=tmp_path/"runs"/plan["run_name"];run.mkdir()
            score=.4 if plan["seed"]==42 else .6
            matrix=np.eye(4,dtype=int)*10
            from tigerseg.metrics import summarize
            metrics=summarize(matrix);metrics["miou"]=score
            (run/"best_validation.json").write_text(json.dumps(metrics))
    monkeypatch.setattr(run_seeds.subprocess,"run",fake_suite)
    monkeypatch.setattr(run_seeds,"export_validation",lambda *a:pytest.fail("No ROI requested"))
    monkeypatch.setattr(sys,"argv",["run_seeds","--config","unused","--seeds","42","43"])
    run_seeds.main()
    summary=json.loads((tmp_path/"runs/comparison_seeds_recipe.summary.json").read_text())
    assert summary["miou"]["mean"]==pytest.approx(.5)
    assert summary["seeds"]==[42,43] and not summary["test_evaluated"]


def test_suite_prepares_train_artifact_before_starting_requested_run(tmp_path, monkeypatch):
    from tigerseg import run_suite, prepare_sampling
    config=dict(run_name="recipe",output_root=str(tmp_path/"runs"),hard_negative_manifest="frozen.json")
    monkeypatch.setattr(run_suite,"read_config",lambda path:config)
    calls=[]
    monkeypatch.setattr(prepare_sampling,"ensure_sampling_dependency",lambda cfg:calls.append("prepare"))
    def train(command,**kwargs):
        calls.append("train");run=tmp_path/"runs/recipe";run.mkdir(parents=True)
        (run/"best_validation.json").write_text(json.dumps(dict(miou=.5,macro_dice=.6,per_class={})))
    monkeypatch.setattr(run_suite.subprocess,"run",train)
    monkeypatch.setattr(sys,"argv",["run_suite","--configs","recipe","--comparison-output",str(tmp_path/"comparison.json")])
    run_suite.main()
    assert calls==["prepare","train"]
