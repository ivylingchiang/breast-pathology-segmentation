"""Manually validate one chosen recipe across fixed-split seeds; no Test selection."""
import argparse
import fcntl
import json
import re
import subprocess
import sys

import numpy as np
import yaml

from .common import PROJECT, project_path, read_config, write_json
from .run_ablations import class_coverage
from .run_competition_methods import export_validation


def seed_plans(config, seeds):
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or any(s < 0 or s >= 2**32 for s in seeds):
        raise ValueError("Choose at least two distinct seeds in [0, 2**32)")
    name = config["run_name"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in {".", ".."}:
        raise ValueError("Use a simple run_name")
    return [dict(config, seed=seed, run_name=name if seed == config["seed"] else f"{name}_seed{seed}") for seed in seeds]


def seed_summary(records):
    def stats(values):
        return dict(mean=float(np.mean(values)), std=float(np.std(values, ddof=1)), values=[float(v) for v in values])
    result = dict(seed_count=len(records), miou=stats([r["miou"] for r in records]), per_class={})
    for name in records[0]["per_class"]:
        result["per_class"][name] = {}
        for metric in ["iou", "precision", "recall"]:
            values = [r["per_class"][name][metric] for r in records]
            result["per_class"][name][metric] = stats(values) if all(v is not None for v in values) else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reconstruct", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    config = read_config(args.config)
    try:
        plans = seed_plans(config, args.seeds)
    except ValueError as error:
        parser.error(str(error))
    if args.list:
        print(json.dumps(plans, ensure_ascii=False, indent=2))
        return
    (PROJECT / "runs").mkdir(exist_ok=True)
    with (PROJECT / "runs/ablations.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("An ablation/seed suite is already running")
        from .prepare_sampling import ensure_sampling_dependency
        from .refinement_sampling import sampling_artifacts
        ensure_sampling_dependency(config)
        artifacts = sampling_artifacts(config)
        if artifacts:
            for plan in plans:
                provenance = project_path(plan["output_root"]) / plan["run_name"] / "provenance.json"
                if provenance.exists() and json.loads(provenance.read_text()).get("sampling_artifacts", {}) != artifacts:
                    parser.error("Seed members must share the same frozen hard-negative artifact; use a new recipe name")
        paths = []
        for plan in plans:
            # Immutable resolved YAMLs preserve all non-seed settings, including mining source.
            path = PROJECT / "output/seed_plans" / f"{plan['run_name']}.yaml"
            if path.exists() and yaml.safe_load(path.read_text()) != plan:
                parser.error(f"Seed plan changed: {path}; use a new run_name")
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text(yaml.safe_dump(plan, sort_keys=False))
            paths.append(str(path))
        comparison = PROJECT / "runs" / f"comparison_seeds_{config['run_name']}.json"
        command = [sys.executable, "-u", "-m", "tigerseg.run_suite", "--configs", *paths,
                   "--comparison-output", str(comparison)]
        if args.resume:
            command.append("--resume")
        subprocess.run(command, cwd=PROJECT, check=True)
        records = []
        for plan in plans:
            run = project_path(plan["output_root"]) / plan["run_name"]
            metrics = export_validation(run) if args.reconstruct else json.loads((run / "best_validation.json").read_text())
            coverage = class_coverage(metrics)
            write_json(run / "class_coverage.json", coverage)
            per_class = {name: dict(values, precision=coverage["classes"][name]["precision"],
                                   recall=coverage["classes"][name]["recall"]) for name, values in metrics["per_class"].items()}
            records.append(dict(seed=plan["seed"], run_name=plan["run_name"], miou=metrics["miou"], per_class=per_class))
        summary = dict(config=args.config, seeds=args.seeds, test_evaluated=False, records=records,
                       sampling_artifacts=artifacts, **seed_summary(records))
        target = comparison.with_name(comparison.stem + ".summary.json")
        write_json(target, summary)
        print(f"Seed mean mIoU={summary['miou']['mean']:.4f}; sample std={summary['miou']['std']:.4f}; {target}", flush=True)


if __name__ == "__main__":
    main()
