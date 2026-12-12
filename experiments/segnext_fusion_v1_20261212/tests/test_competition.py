import copy

import numpy as np
import pytest
import torch

from tigerseg.common import read_config
from tigerseg.competition_models import ProbabilityEnsemble
from tigerseg.data import PatchDataset
from tigerseg.models import build_model
from tigerseg.objectives import segmentation_loss
from tigerseg.strategies import patch_weights, set_training_phase, stain_augment
from tigerseg.train import make_loader


@pytest.mark.parametrize("kind", ["jaccard", "ce_dice"])
def test_new_losses_ignore_pixels_and_all_ignore(kind):
    target = torch.tensor([[[0, 1], [2, 255]]])
    logits = torch.randn(1, 4, 2, 2, requires_grad=True)
    changed = logits.detach().clone(); changed[:, :, 1, 1] = 100
    kwargs = {"kind": kind, "label_smoothing": 0.08}
    assert segmentation_loss(logits, target, **kwargs).item() == pytest.approx(segmentation_loss(changed, target, **kwargs).item())
    segmentation_loss(logits, target, **kwargs).backward()
    assert torch.count_nonzero(logits.grad[:, :, 1, 1]) == 0
    empty_loss = segmentation_loss(logits, torch.full_like(target, 255), **kwargs)
    assert empty_loss.item() == 0


def test_jaccard_matches_hand_calculation_and_aux_gradients():
    logits = torch.zeros(1, 4, 1, 1, requires_grad=True)
    target = torch.zeros(1, 1, 1, dtype=torch.long)
    # Class 0: intersection .25, union .8125. Other classes: union .0625.
    expected = ((1 - 1.25 / 1.8125) + 3 * (1 - 1 / 1.0625)) / 4
    assert segmentation_loss(logits, target, "jaccard").item() == pytest.approx(expected)
    aux = torch.zeros_like(logits, requires_grad=True)
    loss = segmentation_loss({"main": logits, "aux": aux}, target, "ce")
    loss.backward()
    assert torch.allclose(aux.grad, logits.grad * 0.4)


def test_stain_preserves_invalid_pixels_whitespace_and_geometry():
    image = np.full((10, 12, 3), 255, dtype=np.uint8)
    image[:5, :5] = [120, 60, 90]
    valid = np.ones((10, 12), dtype=bool); valid[0] = False
    np.random.seed(42); altered = stain_augment(image, valid)
    assert altered.shape == image.shape and altered.dtype == np.uint8
    assert np.array_equal(altered[0], image[0])
    assert np.array_equal(altered[7:], image[7:])
    assert not np.array_equal(altered[1:5, :5], image[1:5, :5])


def test_weighted_train_sampler_is_reproducible_and_cannot_use_validation():
    data = PatchDataset("Tiger", "train")
    config = read_config("configs/H_biototem_van_b2.yaml"); config["workers"] = 0
    a = make_loader(data, config, True, torch.Generator().manual_seed(42))
    b = make_loader(data, config, True, torch.Generator().manual_seed(42))
    assert list(a.sampler) == list(b.sampler)
    assert len(a.sampler) == len(data)
    validation = PatchDataset("Tiger", "validation")
    with pytest.raises(ValueError, match="Train"):
        patch_weights(validation.rows, [1, 3, 20, 10])


def test_encoder_warmup_freezes_gradients_and_batchnorm_then_unfreezes():
    class Small(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.BatchNorm2d(4))
            self.decoder = torch.nn.Conv2d(4, 4, 1)
        def forward(self, x):
            return self.decoder(self.encoder(x))
    model = Small().train(); optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    config = read_config("configs/I_tiager_seed42.yaml")
    before = model.encoder[1].running_mean.clone()
    set_training_phase(model, optimizer, config, 10)
    model(torch.randn(2, 3, 4, 4)).sum().backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert torch.equal(before, model.encoder[1].running_mean)
    model.train(); set_training_phase(model, optimizer, config, 11)
    model(torch.randn(2, 3, 4, 4)).sum().backward()
    assert all(p.grad is not None for p in model.encoder.parameters())
    assert optimizer.param_groups[0]["lr"] == 0.0004


def test_bn_calibration_uses_only_train_and_preserves_parameters(monkeypatch):
    from tigerseg import data
    from tigerseg.strategies import calibrate_encoder_bn
    splits = []
    def dataset(root, split, **kwargs):
        splits.append(split)
        assert kwargs.get("augment") is False
        return [(torch.ones(3, 4, 4) * i, torch.zeros(4, 4), str(i)) for i in range(4)]
    monkeypatch.setattr(data, "PatchDataset", dataset)
    class Encoder(torch.nn.Sequential):
        def forward(self, value):
            return [super().forward(value)]
    model = torch.nn.Module()
    model.encoder = Encoder(torch.nn.Conv2d(3, 4, 1), torch.nn.BatchNorm2d(4))
    original = {name: value.clone() for name, value in model.named_parameters()}
    calibrate_encoder_bn(model, {"data_root": "unused", "batch_size": 2, "workers": 0, "seed": 42}, torch.device("cpu"), None)
    assert splits == ["train"]
    assert model.encoder[1].num_batches_tracked.item() == 2
    assert model.encoder[1].momentum == 0.1 and model.training
    assert all(torch.equal(value, original[name]) for name, value in model.named_parameters())


def test_ensemble_averages_probabilities_and_state_roundtrips():
    class Constant(torch.nn.Module):
        def __init__(self, value):
            super().__init__(); self.logits = torch.nn.Parameter(torch.tensor(value).float())
        def forward(self, x):
            return self.logits[None, :, None, None].expand(x.shape[0], -1, *x.shape[-2:])
    values = [[8, 0, 0, 0], [0, 2, 1, 1]]
    model = ProbabilityEnsemble([Constant(v) for v in values]).eval()
    image = torch.zeros(1, 3, 2, 2)
    result = model(image).exp()[0, :, 0, 0]
    expected = torch.stack([torch.tensor(v).float().softmax(0) for v in values]).mean(0)
    assert torch.allclose(result, expected)
    assert not torch.allclose(result, torch.tensor(values).float().mean(0).softmax(0))
    restored = copy.deepcopy(model); restored.load_state_dict(model.state_dict())
    assert torch.equal(restored(image), model(image))


def test_real_ensemble_config_rebuilds_without_external_checkpoints():
    config = read_config("configs/I_tiager_seed42.yaml")
    ensemble_config = dict(config, architecture="probability_ensemble", member_configs=[config, dict(config, seed=43)])
    model = build_model(ensemble_config, pretrained=False).eval()
    restored = build_model(ensemble_config, pretrained=False).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    with torch.inference_mode():
        image = torch.randn(1, 3, 64, 64)
        prediction = restored(image)
    assert prediction.shape == (1, 4, 64, 64)
    assert torch.allclose(prediction.exp().sum(1), torch.ones(1, 64, 64), atol=1e-6)


@pytest.mark.parametrize("name", ["H_biototem_van_b2", "I_tiager_seed42", "J_aivis_seed42"])
def test_competition_forward_and_auxiliary_shapes(name):
    torch.set_num_threads(2)
    model = build_model(read_config(f"configs/{name}.yaml"), pretrained=False)
    image = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        model.train(); outputs = model(image)
        if isinstance(outputs, dict):
            assert outputs["aux"].shape == (2, 4, 128, 128)
            assert outputs["main"].shape == (2, 4, 128, 128)
        else:
            assert outputs.shape == (2, 4, 128, 128)
        model.eval(); assert model(image).shape == (2, 4, 128, 128)
