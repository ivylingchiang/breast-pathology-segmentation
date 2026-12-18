"""Check real 512px Train batches on GPU; never save diagnostic model weights."""
import gc
import time
import argparse

import torch
from torch.utils.data import DataLoader

from .common import amp_dtype, read_config, runtime_device, seed_everything, write_json, project_path
from .data import make_dataset, overfit_rows
from .models import build_model
from .objectives import primary_logits
from .strategies import set_training_phase, calibrate_encoder_bn
from .train import autocast, configured_loss, make_optimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", default=["configs/H_biototem_van_b2.yaml", "configs/I_tiager_seed42.yaml", "configs/J_aivis_seed42.yaml"])
    parser.add_argument("--output", default="output/competition_gpu_smoke.json")
    args = parser.parse_args()
    torch.set_num_threads(8)
    device = runtime_device("cuda")
    report = []
    for config_path in args.configs:
        config = read_config(config_path)
        name = config["run_name"]
        seed_everything(config["seed"])
        data = make_dataset(config, "train", augment=config.get("augment", True),
                            rows=overfit_rows(config["data_root"], config["batch_size"]))
        image, target, _ = next(iter(DataLoader(data, batch_size=len(data))))
        image, target = image.to(device), target.to(device)
        model = build_model(config, pretrained=True).to(device)
        dtype = amp_dtype(device, config["amp"])
        if config.get("calibrate_encoder_bn"):
            calibrate_encoder_bn(model, config, device, dtype)
        optimizer = make_optimizer(model, config)
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start = time.perf_counter()
        steps = []
        for epoch in ([1, 11] if config.get("freeze_encoder_epochs") else [1]):
            model.train(); set_training_phase(model, optimizer, config, epoch)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, dtype):
                output = model(image); loss = configured_loss(output, target, config)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite diagnostic loss: {name}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.get("gradient_clip_norm", 1.0), error_if_nonfinite=True)
            optimizer.step()
            assert primary_logits(output).shape == (len(data), 4, 512, 512)
            steps.append({"phase_epoch": epoch, "loss": loss.item(), "gradient_norm": norm.item()})
        model.eval()
        with torch.inference_mode(), autocast(device, dtype):
            prediction = model(image)
            assert prediction.shape == (len(data), 4, 512, 512) and torch.isfinite(prediction).all()
        torch.cuda.synchronize()
        entry = {"run_name": name, "batch_size": len(data), "steps": steps,
                 "parameters": sum(p.numel() for p in model.parameters()),
                 "seconds": time.perf_counter() - start,
                 "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30}
        report.append(entry); print(entry, flush=True)
        del model, optimizer, image, target, output, loss, prediction, norm
        gc.collect(); torch.cuda.empty_cache()
    write_json(project_path(args.output), report)


if __name__ == "__main__":
    main()
