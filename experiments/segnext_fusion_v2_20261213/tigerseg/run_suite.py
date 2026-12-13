"""Run selected experiments sequentially; compare only Validation results."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from .common import PROJECT, project_path, read_config, write_json

CONFIGS = ["A_unet_ce", "B_unet_ce_dice", "C_deeplab_ce", "D_deeplab_ce_dice"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Continue incomplete runs; skip runs already marked complete")
    parser.add_argument("--configs", nargs="+", default=CONFIGS, help="Config stems or YAML paths, in execution order")
    parser.add_argument("--comparison-output", default="runs/comparison.json")
    args = parser.parse_args()
    experiments = []
    for name in args.configs:
        path = str(Path("configs") / f"{name}.yaml") if not name.endswith((".yaml", ".yml")) else name
        config = read_config(path)
        run = project_path(config["output_root"]) / config["run_name"]
        state = json.loads((run / "status.json").read_text()) if (run / "status.json").exists() else {}
        if run.exists() and not args.resume:
            parser.error(f"Run exists: {run}; use --resume to continue/skip it")
        if args.resume and run.exists() and json.loads((run / "config.json").read_text()) != dict(config, overfit=0):
            parser.error(f"Configuration changed for {name}. Resume individually or restore original settings.")
        if run.exists() and state.get("state") != "complete" and not (run / "last.pt").exists():
            parser.error(f"Incomplete run has no checkpoint: {run}; preserve it and choose a new run name.")
        experiments.append((path, config, run, state))
    run_names = [config["run_name"] for _, config, _, _ in experiments]
    if len(run_names) != len(set(run_names)):
        parser.error("Duplicate run names in suite")
    comparison_path = project_path(args.comparison_output)
    status_path = comparison_path.with_name(comparison_path.stem + ".status.json")
    results = []
    for path, config, run, state in experiments:
        write_json(status_path, {"state": "running", "current_run": config["run_name"], "completed": [r["run_name"] for r in results]})
        try:
            if state.get("state") != "complete":
                if config.get("hard_negative_manifest"):
                    from .prepare_sampling import ensure_sampling_dependency
                    ensure_sampling_dependency(config)
                command = [sys.executable, "-m", "tigerseg.train"]
                command += ["--resume", str(run / "last.pt")] if args.resume and (run / "last.pt").exists() else ["--config", path]
                subprocess.run(command, cwd=PROJECT, check=True)
            metrics = json.loads((run / "best_validation.json").read_text())
            results.append({"run_name": config["run_name"], "validation_miou": metrics["miou"], "validation_macro_dice": metrics["macro_dice"], "per_class": metrics["per_class"], "checkpoint": str(run / "best.pt")})
            write_json(comparison_path, results)
        except BaseException as error:
            write_json(status_path, {"state": "failed", "current_run": config["run_name"], "completed": [r["run_name"] for r in results], "error": repr(error)})
            raise
    winner = max(results, key=lambda row: row["validation_miou"])
    write_json(status_path, {"state": "complete", "completed": [r["run_name"] for r in results], "selected_on_validation": winner})
    print(json.dumps({"comparison": results, "selected_on_validation": winner}, indent=2))


if __name__ == "__main__":
    main()
