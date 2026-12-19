import pytest
import torch

from tigerseg.data import RoiCropTrainDataset, make_dataset
from tigerseg.objectives import segmentation_loss
from tigerseg.pfm_models import SpatialDetailBranch, TimmPathologyUPerNet, _ViTPyramidHead
from tigerseg.train import make_optimizer


def test_roi_crop_train_only_contract():
    with pytest.raises(ValueError, match="official Train"):
        RoiCropTrainDataset("Tiger", "validation")
    with pytest.raises(ValueError, match="official Train"):
        RoiCropTrainDataset("Tiger", "test")
    # Also ensure make_dataset uses PatchDataset for validation even when train_roi_crop=True
    cfg = {"data_root": "Tiger", "train_roi_crop": True, "augment": True}
    val_ds = make_dataset(cfg, "validation", augment=False)
    assert val_ds.rows[0]["split"] == "validation" and len(val_ds) == 764

    # Dual-scale ROI crop dataset returns 6 channels (local + context) and preserves ignore=255
    dual_ds = RoiCropTrainDataset(
        "Tiger",
        "train",
        augment=True,
        stain=True,
        context_scale=2,
        stain_scale_range=(0.65, 1.4),
        stain_shift_range=(-0.05, 0.05),
        length=4,
    )
    img, tgt, _ = dual_ds[0]
    assert img.shape == (6, 512, 512)
    assert tgt.shape == (512, 512)
    assert ((tgt == 255) | ((tgt >= 0) & (tgt < 4))).all()

    # Triple-scale [1, 2, 4] returns 9 channels (1x local + 0.5x mid + 0.25x macro)
    tri_ds = RoiCropTrainDataset(
        "Tiger",
        "train",
        augment=True,
        stain=True,
        context_scales=[1, 2, 4],
        length=2,
    )
    timg, ttgt, _ = tri_ds[0]
    assert timg.shape == (9, 512, 512)
    assert ((ttgt == 255) | ((ttgt >= 0) & (ttgt < 4))).all()


def test_lovasz_and_focal_ignore_255():
    logits = torch.randn(2, 4, 32, 32, requires_grad=True)
    target = torch.randint(0, 4, (2, 32, 32))
    target[:, :8, :] = 255

    for kind in ["lovasz", "ce_lovasz", "ce_dice_lovasz", "focal_dice_lovasz"]:
        loss = segmentation_loss(logits, target, kind=kind, dice_weight=0.35, lovasz_weight=0.30)
        assert torch.isfinite(loss)
        loss.backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()
        logits.grad.zero_()

    # Hierarchical & morphological contour boundary terms remain finite and ignore 255 strictly
    hl = segmentation_loss(
        logits, target, kind="ce_dice_lovasz", dice_weight=0.35, lovasz_weight=0.30,
        hier_weight=0.25, boundary_weight=0.20, dcis_pos_weight=2.0,
    )
    assert torch.isfinite(hl)
    hl.backward()
    assert torch.isfinite(logits.grad).all()
    logits.grad.zero_()

    # Modifying logits solely on ignored 255 pixels should not change loss (even with boundary/hier)
    logits2 = logits.detach().clone().requires_grad_(True)
    with torch.no_grad():
        logits2[:, :, :8, :] += 10.0
    l1 = segmentation_loss(
        logits, target, kind="ce_dice_lovasz", dice_weight=0.35, lovasz_weight=0.30,
        hier_weight=0.25, boundary_weight=0.20,
    )
    l2 = segmentation_loss(
        logits2, target, kind="ce_dice_lovasz", dice_weight=0.35, lovasz_weight=0.30,
        hier_weight=0.25, boundary_weight=0.20,
    )
    assert torch.allclose(l1, l2, atol=1e-5)


def test_spatial_detail_branch_and_vit_pyramid_head():
    x = torch.randn(2, 3, 64, 64)
    feats = [torch.randn(2, 16, 4, 4) for _ in range(4)]
    head = _ViTPyramidHead(in_dims=16, pyramid_dim=32, decoder_channels=32, num_classes=4, spatial_adapter=True)
    # Note: SpatialDetailBranch uses GroupNorm/BatchNorm; with batch_size=2 it works in train & eval.
    out = head(x, feats, (64, 64))
    assert out.shape == (2, 4, 64, 64)
    out.sum().backward()

    # Patch-stride 8 (e.g. ViT-B/8) outputs 1/8 grids (8x8 on 64x64)
    feats8 = [torch.randn(2, 16, 8, 8) for _ in range(4)]
    head8 = _ViTPyramidHead(in_dims=16, pyramid_dim=32, decoder_channels=32, num_classes=4,
                            spatial_adapter=True, patch_stride=8)
    out8 = head8(x, feats8, (64, 64))
    assert out8.shape == (2, 4, 64, 64)
    out8.sum().backward()


class _DummyBlockModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.depth = 4
        self.encoder = torch.nn.Module()
        self.encoder.embeddings = torch.nn.Linear(4, 4)
        self.encoder.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(4)])
        self.head = torch.nn.Linear(4, 4)

    def layer_id(self, name):
        if name.startswith("encoder.embeddings"):
            return 0
        if name.startswith("encoder.blocks."):
            idx = int(name.split(".")[2])
            return idx + 1
        return None


def test_llrd_and_no_wd_optimizer_groups():
    m = _DummyBlockModel()
    cfg = {
        "optimizer": "adamw",
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "head_lr_multiplier": 4.0,
        "layer_decay": 0.5,
        "no_wd_norm_bias": True,
    }
    opt = make_optimizer(m, cfg)
    lrs = sorted({g["lr"] for g in opt.param_groups})
    # depth=4 -> lid=0: 1e-4 * 0.5^5, lid=4: 1e-4 * 0.5^1, head: 4e-4
    assert any(abs(x - 4e-4) < 1e-12 for x in lrs)
    assert any(abs(x - 1e-4 * 0.5) < 1e-12 for x in lrs)
    assert any(abs(x - 1e-4 * (0.5 ** 5)) < 1e-12 for x in lrs)
    wds = {g["weight_decay"] for g in opt.param_groups}
    assert wds == {0.0, 0.01}


def test_hierarchical_llrd_layer_id():
    dummy = torch.nn.Module()
    dummy.backbone_kind = "hierarchical"
    dummy.depth = 4
    assert TimmPathologyUPerNet.layer_id(dummy, "encoder.stem_0.weight") == 0
    assert TimmPathologyUPerNet.layer_id(dummy, "encoder.stages_0.blocks.1.weight") == 1
    assert TimmPathologyUPerNet.layer_id(dummy, "encoder.stages_3.blocks.2.gamma") == 4
    assert TimmPathologyUPerNet.layer_id(dummy, "decoder.psp.weight") is None


def test_hierarchical_loss_modes():
    from tigerseg.objectives import segmentation_loss

    torch.manual_seed(0)
    logits = torch.randn(2, 4, 16, 16, requires_grad=True)
    target = torch.randint(0, 4, (2, 16, 16))
    target[0, :4, :4] = 255
    loss_all = segmentation_loss(
        logits, target, kind="ce_dice_lovasz", dice_weight=0.35, lovasz_weight=0.30,
        hier_weight=0.25, boundary_weight=0.15, dcis_pos_weight=2.0, hier_mode="all",
    )
    loss_dcis = segmentation_loss(
        logits, target, kind="ce_dice_lovasz", dice_weight=0.35, lovasz_weight=0.30,
        hier_weight=0.25, boundary_weight=0.15, dcis_pos_weight=2.0, hier_mode="dcis_only",
    )
    loss_none = segmentation_loss(
        logits, target, kind="ce_dice_lovasz", dice_weight=0.35, lovasz_weight=0.30,
        hier_weight=0.0, boundary_weight=0.15, dcis_pos_weight=2.0,
    )
    assert torch.isfinite(loss_all) and torch.isfinite(loss_dcis) and torch.isfinite(loss_none)
    assert float(loss_dcis.detach()) > float(loss_none.detach())
    # When no neoplastic pixels exist, dcis_only gracefully contributes 0
    tgt_no_mal = torch.zeros(1, 16, 16, dtype=torch.long)
    tgt_no_mal[0, :8, :8] = 3
    loss_dcis_empty = segmentation_loss(
        logits[:1], tgt_no_mal, kind="ce", hier_weight=0.25, hier_mode="dcis_only",
    )
    loss_ce_only = segmentation_loss(logits[:1], tgt_no_mal, kind="ce", hier_weight=0.0)
    assert torch.allclose(loss_dcis_empty, loss_ce_only)
    with pytest.raises(ValueError, match="hier_mode"):
        segmentation_loss(logits, target, kind="ce", hier_weight=0.25, hier_mode="bad_mode")
