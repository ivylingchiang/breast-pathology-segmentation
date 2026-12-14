"""Download/verify ImageNet encoder weights on CPU; no training or GPU use."""
import argparse

import torch

from .common import PROJECT, project_path, read_config, write_json
from .models import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", default=["configs/A_unet_ce.yaml", "configs/C_deeplab_ce.yaml"])
    parser.add_argument("--output", default="output/pretrained_weights.json")
    args = parser.parse_args()
    cache = PROJECT / ".cache/torch"
    torch.hub.set_dir(str(cache))
    report = []
    for config_path in args.configs:
        config = read_config(config_path)
        model = build_model(config, pretrained=True)
        if config["architecture"] in {"biototem_van", "van_upernet", "aivis_uper"}:
            from .competition_models import VAN_URL, RESNET_URL
            settings = {"url": RESNET_URL if config["architecture"] == "aivis_uper" else VAN_URL,
                        "dataset": "ImageNet-1K classification only"}
        elif config["architecture"] == "nnunet2d":
            settings = {"source": "random initialization; official PlainConvUNet architecture", "dataset": None}
        elif config["architecture"] in {"segnext_small", "segnext_context"}:
            from .segnext import MSCAN_S_URL
            settings = {"url": MSCAN_S_URL, "dataset": "ImageNet-1K classification only"}
        elif config["encoder"].startswith("tu-"):
            settings = dict(model.encoder.model.pretrained_cfg)
        else:
            settings = __import__("segmentation_models_pytorch").encoders.encoders[config["encoder"]]["pretrained_settings"]["imagenet"]
        report.append({"config": str(project_path(config_path)), "architecture": config["architecture"], "encoder": config["encoder"], "weights": config["encoder_weights"], "parameters": sum(p.numel() for p in model.parameters()), "encoder_weight_source": settings, "torch_cache": str(cache), "huggingface_cache": str(PROJECT / ".cache/huggingface")})
        del model
    write_json(project_path(args.output), report)
    print(report)


if __name__ == "__main__":
    main()
