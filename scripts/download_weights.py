"""Download every pretrained weight the plan needs, so the runner can work offline.

Usage:
    huggingface-cli login            # once
    python scripts/download_weights.py [--uni] [--fm hibou hopt0 uni2h vir2 conch midnight gigapath hopt1] [--fm-only]

--fm fetches week-4 foundation models (scripts/plan_w4.py) through the same code that trains
them (src/pfm.py), so config, weights and mean/std all land in the cache. Each of them is gated:
accept its terms on Hugging Face with the logged-in account first.

Then set HF_HUB_OFFLINE=1 (scripts/run_all.sh does this).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

FM = ("hibou", "hopt0", "uni2h", "vir2", "conch", "midnight", "gigapath", "hopt1")  # weeks 4 and 5


def fetch_fm(key):
    from plan import MODELS
    from src.config import from_dict, load_raw
    from src.models import build_model

    raw = load_raw(MODELS[key])
    raw["name"] = f"download_{key}"
    cfg = from_dict(raw)
    model = build_model(cfg)  # weights, config and (input_norm: model) the mean/std
    n = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    print(f"ok {key} {cfg['model']['backbone']}: {n:.0f}M encoder params, depth {model.depth}, "
          f"patch {model.encoder.patch}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uni", action="store_true", help="also UNI (needs approved access on Hugging Face)")
    parser.add_argument("--fm", nargs="+", default=[], choices=FM, help="week-4 foundation models (gated)")
    parser.add_argument("--fm-only", action="store_true", help="only the --fm models")
    args = parser.parse_args()
    if not args.fm_only:
        import segmentation_models_pytorch as smp
        import timm
        from transformers import AutoModel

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
    failed = []
    for key in args.fm:
        try:
            fetch_fm(key)
        except Exception as e:  # e.g. gated repo without approved access
            failed.append(key)
            print(f"FAILED {key}: {type(e).__name__}: {str(e)[:300]}", flush=True)
    if failed:
        sys.exit(f"not downloaded: {failed}")


if __name__ == "__main__":
    main()
