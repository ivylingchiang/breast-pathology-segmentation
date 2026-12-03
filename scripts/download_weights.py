"""Download every pretrained weight the plan needs, so the runner can work offline.

Usage:
    huggingface-cli login            # once
    python scripts/download_weights.py [--uni]

Then set HF_HUB_OFFLINE=1 (scripts/run_all.sh does this).
"""
import argparse

import segmentation_models_pytorch as smp
import timm
from transformers import AutoModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uni", action="store_true", help="also UNI (needs approved access on Hugging Face)")
    args = parser.parse_args()
    for name in ["convnext_small.fb_in22k_ft_in1k", "convnext_base.fb_in22k_ft_in1k"]:
        timm.create_model(name, pretrained=True)
        print("ok", name)
    smp.create_model("Segformer", encoder_name="mit_b2", encoder_weights="imagenet", classes=4)
    print("ok mit_b2")
    AutoModel.from_pretrained("owkin/phikon-v2")
    print("ok owkin/phikon-v2")
    if args.uni:
        timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)
        print("ok MahmoodLab/uni")


if __name__ == "__main__":
    main()
