"""Run S0/S2 seed comparisons directly and sequentially; never evaluate Test."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from .common import PROJECT, project_path, read_config, write_json
from .refinement_sampling import file_hash, load_hard_negatives, sampling_artifacts
from .run_seeds import seed_plans

RECIPES = ["S0_segnext_ce_dice", "S2_segnext_hard_negatives"]
SEEDS = [42, 43, 44]


def timestamp():
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat()


def preflight():
    result = []
    for name in RECIPES:
        config = read_config(f"configs/{name}.yaml")
        artifacts = sampling_artifacts(config)
        if artifacts:
            load_hard_negatives(config)
        for plan in seed_plans(config, SEEDS):
            run = project_path(plan["output_root"]) / plan["run_name"]
            state = "new"
            if run.exists():
                if json.loads((run / "config.json").read_text()) != dict(plan, overfit=0):
                    raise RuntimeError(f"Configuration changed: {run}")
                status = run / "status.json"
                state = json.loads(status.read_text()).get("state") if status.exists() else "incomplete"
                checkpoint = run / ("best.pt" if state == "complete" else "last.pt")
                if not checkpoint.exists():
                    raise RuntimeError(f"Missing checkpoint: {run}; preserve and inspect it")
                if artifacts and json.loads((run / "provenance.json").read_text()).get("sampling_artifacts") != artifacts:
                    raise RuntimeError(f"Sampling artifact mismatch: {run}")
            result.append(dict(recipe=name, seed=plan["seed"], run_name=plan["run_name"], state=state))
    return result


def combine(first, second):
    if first["seeds"] != SEEDS or second["seeds"] != SEEDS or first["test_evaluated"] or second["test_evaluated"]:
        raise RuntimeError("Need matching fixed-split seed summaries without Test evaluation")
    by_seed = {r["seed"]: r["miou"] for r in first["records"]}
    deltas = [{"seed": r["seed"], "s2_minus_s0_percentage_points": (r["miou"] - by_seed[r["seed"]]) * 100}
              for r in second["records"]]
    return dict(S0=first, S2=second, paired_seed_differences=deltas,
                mean_difference_percentage_points=(second["miou"]["mean"] - first["miou"]["mean"]) * 100,
                test_evaluated=False, ensemble_created=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", default="segnext_seeds_" + datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y%m%dT%H%M%S"))
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if Path(args.job_id).name != args.job_id or args.job_id in {".", ".."}:
        parser.error("Use a simple job-id")
    plans = preflight()
    if args.preflight_only:
        print(json.dumps(plans, indent=2), flush=True)
        return
    run_root = PROJECT / "runs"
    run_root.mkdir(exist_ok=True)
    status = run_root / f"{args.job_id}.status.json"
    with (run_root / "segnext_seed_comparison.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("An S0/S2 seed comparison dispatcher is already active")
        sources = {str(p.relative_to(PROJECT)): file_hash(p) for p in (PROJECT / "tigerseg").rglob("*.py")}
        sources.update({str(p.relative_to(PROJECT)): file_hash(p) for p in (PROJECT / "configs").glob("*.yaml")})
        receipt = dict(created_at=timestamp(), plans=plans, seeds=SEEDS,
                       source_sha256=sources, test_evaluated=False)
        write_json(run_root / f"{args.job_id}.launch.json", receipt)
        completed, current = [], None
        try:
            for name in RECIPES:
                current = name
                # Preserve recipe/source consistency between sequential jobs.
                preflight()
                changed = [name for name, digest in sources.items() if file_hash(PROJECT / name) != digest]
                if changed:
                    raise RuntimeError(f"Code/config changed during the run: {changed}; relaunch after review")
                log = run_root / f"{args.job_id}.{name}.log"
                write_json(status, dict(state="running", current_recipe=name, completed=completed,
                                        log=str(log), updated_at=timestamp(), test_evaluated=False))
                command = [sys.executable, "-u", "-m", "tigerseg.run_seeds", "--config", f"configs/{name}.yaml",
                           "--seeds", "42", "43", "44", "--resume", "--reconstruct"]
                print(f"{timestamp()} Starting {name}; log={log}", flush=True)
                with log.open("a") as stream:
                    subprocess.run(command, cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT, check=True)
                completed.append(name)
            summaries = [json.loads((run_root / f"comparison_seeds_{name}.summary.json").read_text()) for name in RECIPES]
            comparison = combine(*summaries)
            comparison.update(completed_at=timestamp(), launch_receipt=str(run_root / f"{args.job_id}.launch.json"))
            target = run_root / "comparison_seeds_S0_vs_S2.json"
            write_json(target, comparison)
            write_json(status, dict(state="complete", completed=completed, comparison=str(target),
                                    updated_at=timestamp(), test_evaluated=False))
            print(f"Complete: {target}", flush=True)
        except BaseException as error:
            write_json(status, dict(state="failed", current_recipe=current, completed=completed,
                                    error=repr(error), updated_at=timestamp(), test_evaluated=False))
            raise


if __name__ == "__main__":
    main()
