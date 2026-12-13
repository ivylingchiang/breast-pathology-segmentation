import csv
import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from tigerseg.common import manifest_hashes, read_config
from tigerseg.data import PatchDataset
from tigerseg.evaluate import stitch_roi
from tigerseg.metrics import confusion_matrix, summarize
from tigerseg.models import build_model
from tigerseg.objectives import segmentation_loss


@pytest.mark.parametrize("kind", ["ce", "ce_dice"])
def test_ignored_logits_do_not_change_loss_or_receive_gradient(kind):
    target = torch.tensor([[[0, 1], [2, 255]]])
    logits = torch.randn(1, 4, 2, 2, requires_grad=True)
    changed = logits.detach().clone()
    changed[:, :, 1, 1] = torch.tensor([100.0, -30, 25, 4])
    assert segmentation_loss(logits, target, kind).item() == pytest.approx(segmentation_loss(changed, target, kind).item())
    segmentation_loss(logits, target, kind).backward()
    assert torch.equal(logits.grad[:, :, 1, 1], torch.zeros(1, 4))


@pytest.mark.parametrize("kind", ["ce", "ce_dice"])
def test_all_ignored_is_finite_differentiable_zero(kind):
    logits = torch.randn(1, 4, 2, 2, requires_grad=True)
    loss = segmentation_loss(logits, torch.full((1, 2, 2), 255), kind)
    assert loss.item() == 0
    loss.backward()
    assert torch.count_nonzero(logits.grad) == 0


def test_metrics_from_hand_computed_confusion_exclude_ignore():
    target = torch.tensor([0, 0, 1, 1, 2, 3, 255])
    pred = torch.tensor([0, 1, 1, 1, 2, 0, 2])
    cm = confusion_matrix(pred, target)
    assert cm.tolist() == [[1, 1, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]]
    scores = summarize(cm.numpy())
    assert scores["miou"] == pytest.approx((1/3 + 2/3 + 1 + 0) / 4)
    assert scores["pixel_accuracy"] == pytest.approx(4/6)


def test_absent_classes_are_explicit_null():
    scores = summarize(np.diag([10, 0, 0, 0]))
    assert scores["miou"] == 1
    assert scores["per_class"]["normal_glands"]["iou"] is None


def test_stitch_crops_padding_and_rejects_overlap():
    a = np.zeros((512, 512), dtype=np.uint8)
    b = np.full((512, 512), 255, dtype=np.uint8); b[:3, :2] = 2
    rows = [dict(x=0, y=0, crop_width=512, crop_height=3), dict(x=512, y=0, crop_width=2, crop_height=3)]
    result, covered = stitch_roi(514, 3, zip(rows, [a, b]))
    assert result.shape == (3, 514) and covered.all()
    assert (result[:, 512:] == 2).all()
    with pytest.raises(ValueError, match="overlapping"):
        stitch_roi(514, 3, [(rows[0], a), (rows[0], a)])


@pytest.mark.parametrize("name", ["A_unet_ce", "C_deeplab_ce", "E_unetplusplus_ce_dice", "F_fpn_ce_dice", "G_segformer_b0_ce_dice"])
def test_architecture_forward_has_four_output_channels(name):
    torch.set_num_threads(2)
    model = build_model(read_config(f"configs/{name}.yaml"), pretrained=False).eval()
    with torch.inference_mode():
        result = model(torch.randn(1, 3, 128, 128))
    assert result.shape == (1, 4, 128, 128)


def test_actual_dataset_transform_keeps_labels_and_pixel_counts():
    config = read_config("configs/A_unet_ce.yaml")
    plain = PatchDataset(config["data_root"], "train")
    augmented = PatchDataset(config["data_root"], "train", augment=True)
    image, target, name = plain[0]
    transformed, transformed_target, transformed_name = augmented[0]
    assert image.shape == transformed.shape == (3, 512, 512)
    assert target.dtype == transformed_target.dtype == torch.int64
    assert name == transformed_name
    assert torch.equal(torch.bincount(target.ravel(), minlength=256), torch.bincount(transformed_target.ravel(), minlength=256))


def test_evaluation_exports_integer_pngs_and_reconstructs_roi(tmp_path, monkeypatch):
    """Exercise prediction -> valid masking -> PNG -> crop/stitch -> ROI metrics, without fitting."""
    from tigerseg import evaluate
    root = tmp_path / "data"; root.mkdir()
    truth = np.tile(np.arange(530, dtype=np.uint16) % 4, (520, 1)).astype(np.uint8)
    image = np.repeat((truth * 85)[:, :, None], 3, axis=2)
    roi_row = {"roi_id": "roi_demo", "patient_id": "patient_demo", "split": "validation", "width": 530, "height": 520}
    for folder in ["images", "masks", "valid_masks"]:
        path = root / "rois/validation" / folder; path.mkdir(parents=True)
        data = image if folder == "images" else truth if folder == "masks" else np.ones_like(truth)
        Image.fromarray(data).save(path / "roi_demo.png")
        roi_row[{"images": "image_path", "masks": "mask_path", "valid_masks": "valid_mask_path"}[folder]] = f"rois/validation/{folder}/roi_demo.png"
    rows = []
    for y in [0, 512]:
        for x in [0, 512]:
            w, h = min(512, 530-x), min(512, 520-y)
            pid = f"roi_demo_y{y:05d}_x{x:05d}"
            row = dict(patch_id=pid, roi_id="roi_demo", patient_id="patient_demo", split="validation", x=x, y=y, crop_width=w, crop_height=h)
            for folder in ["images", "masks", "valid_masks"]:
                path = root / "patches/validation" / folder; path.mkdir(parents=True, exist_ok=True)
                if folder == "images":
                    data = np.full((512, 512, 3), 255, dtype=np.uint8); data[:h, :w] = image[y:y+h, x:x+w]
                else:
                    data = np.full((512, 512), 255 if folder == "masks" else 0, dtype=np.uint8)
                    data[:h, :w] = truth[y:y+h, x:x+w] if folder == "masks" else 1
                Image.fromarray(data).save(path / f"{pid}.png")
                row[{"images": "image_path", "masks": "mask_path", "valid_masks": "valid_mask_path"}[folder]] = f"patches/validation/{folder}/{pid}.png"
            rows.append(row)
    for name, records in [("patch_manifest.csv", rows), ("roi_manifest.csv", [roi_row])]:
        with (root / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys()); writer.writeheader(); writer.writerows(records)
    (root / "class_map.json").write_text("{}")
    config = {"data_root": str(root), "overfit": 0, "amp": "off"}
    checkpoint = tmp_path / "model.pt"
    torch.save({"config": config, "model": {}, "epoch": 1, "manifest_hashes": manifest_hashes(root)}, checkpoint)

    class ColorClassifier(torch.nn.Module):
        def forward(self, value):
            red = (value[:, 0:1] * 0.229 + 0.485) * 3
            labels = torch.arange(4, dtype=value.dtype)[None, :, None, None]
            return -(red-labels).square()

    monkeypatch.setattr(evaluate, "build_model", lambda *a, **k: ColorClassifier())
    output = tmp_path / "predictions"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--checkpoint", str(checkpoint), "--split", "validation", "--reconstruct", "--device", "cpu", "--workers", "0", "--output", str(output)])
    evaluate.main()
    assert json.loads((output / "metrics.json").read_text())["miou"] == 1
    assert np.array_equal(np.array(Image.open(output / "rois/roi_demo.png")), truth)
    assert len(list((output / "patches").glob("*.png"))) == 4
    with Image.open(output / "patches" / f"{rows[-1]['patch_id']}.png") as mask:
        assert mask.mode == "L" and mask.size == (512, 512)
        assert np.array(mask)[100, 100] == 255
    assert (output / "previews/roi_demo.png").is_file()
