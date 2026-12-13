"""Inspect versions and run a tiny CUDA operation, without fitting any model."""
import argparse
import importlib.metadata
import platform

import torch

from .common import project_path, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="output/environment_check.json")
    args = parser.parse_args()
    report = {
        "python": platform.python_version(), "cuda_runtime": torch.version.cuda,
        "packages": {name: importlib.metadata.version(name) for name in ["torch", "torchvision", "segmentation-models-pytorch", "numpy", "Pillow", "timm"]},
        "cuda_available": torch.cuda.is_available(), "model_training_started": False,
    }
    if report["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        report.update(gpu=props.name, total_memory_gib=props.total_memory / 2**30,
                      compute_capability=list(torch.cuda.get_device_capability()),
                      compiled_architectures=torch.cuda.get_arch_list(),
                      bf16_supported=torch.cuda.is_bf16_supported())
        x = torch.ones((64, 64), device="cuda")
        y = x @ x
        torch.cuda.synchronize()
        report["cuda_operation_passed"] = bool(torch.all(y == 64))
        del x, y
        torch.cuda.empty_cache()
    write_json(project_path(args.output), report)
    import json
    print(json.dumps(report, indent=2))
    if not report["cuda_available"] or not report.get("cuda_operation_passed"):
        raise SystemExit("CUDA check failed. In the Codex sandbox GPU devices may be hidden; run this check in the host terminal.")


if __name__ == "__main__":
    main()
