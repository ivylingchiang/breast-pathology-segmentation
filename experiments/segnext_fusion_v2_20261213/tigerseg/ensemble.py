"""Package manually chosen completed runs into an equal-probability ensemble."""
import argparse
import json
import re

import torch

from .common import PROJECT, write_json
from .run_ablations import class_coverage
from .run_competition_methods import assemble, export_validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", nargs="+", required=True, help="Completed run directory names under runs/")
    parser.add_argument("--run-name", required=True, help="New ensemble run name, different from every member")
    parser.add_argument("--assemble-only", action="store_true", help="Save self-contained checkpoint on CPU; skip Validation inference")
    args = parser.parse_args()
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in {".", ".."} for name in args.members + [args.run_name]):
        parser.error("Use simple run directory names, without path separators")
    if len(args.members) < 2 or len(set(args.members)) != len(args.members) or args.run_name in args.members:
        parser.error("Choose at least two distinct members and a new ensemble name")
    if (PROJECT / "runs" / args.run_name).exists():
        parser.error("Ensemble output already exists; choose a new --run-name")
    for name in args.members:
        run = PROJECT / "runs" / name
        if not (run / "status.json").exists() or json.loads((run / "status.json").read_text()).get("state") != "complete":
            parser.error(f"Member has not completed training: {name}")
        if not (run / "best.pt").exists():
            parser.error(f"Missing member checkpoint: {name}")
    torch.set_num_threads(8)
    run = assemble(args.members, args.run_name)
    print(f"Self-contained probability ensemble: {run / 'best.pt'}", flush=True)
    if not args.assemble_only:
        try:
            metrics = export_validation(run)
            write_json(run / "best_validation.json", metrics)
            write_json(run / "class_coverage.json", class_coverage(metrics))
            write_json(run / "status.json", {"state": "complete", "members": args.members,
                                              "best_miou": metrics["miou"], "test_evaluated": False})
        except BaseException as error:
            write_json(run / "status.json", {"state": "validation_failed", "error": repr(error)})
            raise


if __name__ == "__main__":
    main()
