"""Unattended experiment runner (dev/IMPLEMENTATION.md §2.7, §5).

Usage:
    python scripts/runner.py --deadline "2026-12-11 12:00"            # the real thing
    python scripts/runner.py --dry-run --deadline "2026-12-11 12:00"  # plan + time estimates only
    python scripts/runner.py --smoke                                   # every stage, a few batches each
    python scripts/runner.py --gpus 0,1 ...                            # one worker per GPU

Order: all P0 runs stage by stage (1 -> 8), then P1, then P2, then the final
ensemble (stage 9); with PLAN=w2, scripts/plan_w2.py's stages 10-16, then 17;
with PLAN=w3, scripts/plan_w3.py's stages 20-21, then 22; with PLAN=w5, scripts/plan_w5.py's
stages 40-43 and 46-48, then 44-45; with PLAN=w4, scripts/plan_w4.py's
stages 30-31, then 32.
Inside a stage, runs go in parallel over the GPUs; a stage finishes before the
next starts, because the next one's automatic decisions read its results
(scripts/plan.py).

Safety:
- A run is done when outputs/<run>/summary.json exists (train) or its marker
  file exists (cmd). Restarting the runner skips done runs; train.py resumes
  unfinished ones from weights/<run>/last.pt.
- Exit 3 (OOM): retry with half the batch and twice the gradient accumulation.
  Exit 4 (NaN): retry once with half the LR. Other failures: retry once.
- Timeout per run: 2 x estimate + 15 min.
- A run that would end after the deadline is skipped (stage 9 gets the reserve).
- A finished ensemble is copied to outputs/final; week 2's w2b only if its
  Validation mIoU is not below w2a's, week 3's w3 only if not below outputs/final's.
- ALLOW_ROI_CONTEXT=1 enables stage 4 and slide inference.
- Never passes --split test.
"""
import argparse
import datetime as dt
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import plan  # noqa: E402
import summarize  # noqa: E402
from src.config import deep_merge, from_dict, load_raw  # noqa: E402

PRIORITIES = ["P0", "P1", "P2"]
END_RESERVE_H = 1.5
EXIT_OOM, EXIT_NAN = 3, 4

# Fallback speeds (img/s on one A100/4090-class GPU) until benchmark.json exists.
DEFAULT_SPEED = {
    "sf2_r0": (60, 200), "sf2": (150, 450), "cnx": (55, 170), "cnx_b": (35, 110), "pfm": (22, 70),
    "pfm_adapter": (20, 65), "cnx_1024": (14, 45), "pfm_adapter_1024": (5, 16),
    # Week 4 backbones until benchmarked: the 5090's Phikon-v2 speed (38, 150) scaled by forward
    # FLOPs at 512 px (patch 14 pads to 518: 1369 tokens instead of 1024).
    "hibou": (27, 105), "uni2h": (13, 50), "vir2": (13, 52), "hopt0": (7, 30),
    # Week 5 until benchmarked: CONCH (ViT-B/16, 1024 tokens) about Phikon-v2's speed x 2.5;
    # the 1.1B ViT-g models at H-optimus-0's 12/12 probe (7.4 img/s with the EMA in CPU memory).
    "conch": (90, 300), "midnight": (7, 30), "gigapath": (7, 30), "hopt1": (7, 30),
}
MODE_COST = {"plain": 1, "tta": 8, "slide": 4, "tta_slide": 32}

log = logging.getLogger("runner")


# --- estimates -----------------------------------------------------------------------

class Estimator:
    def __init__(self, path):
        self.bench = json.loads(Path(path).read_text()) if Path(path).exists() else {}

    def speed(self, family):
        b = self.bench.get(family)
        if b and b.get("train_img_s"):
            return b["train_img_s"], b["infer_img_s"]
        base = family.split("_infer_")[0]
        if base != family:
            return self.speed(base)
        if family == "pfm_1024":
            # Not benchmarked; at 512 px the adapter adds under 2%, so use the adapter's 1024 px speed.
            return self.speed("pfm_adapter_1024")
        if family.endswith("_adapter") and family != "pfm_adapter":
            # Week 5 (frozen encoder + CNN adapter): the backbone's own speed; freezing only speeds it up.
            return self.speed(family[:-len("_adapter")])
        m = re.fullmatch(r"(.+)_(\d+)", family)
        if m and self.bench.get(m.group(1), {}).get("train_img_s"):
            # Crop not benchmarked (week 3: 384, 768): the 512 px speed scaled by pixel count, 25% margin.
            f = (512 / int(m.group(2))) ** 2 * 0.75
            train_s, infer_s = self.speed(m.group(1))
            return train_s * f, infer_s * f
        return DEFAULT_SPEED.get(family, DEFAULT_SPEED["cnx"])

    def loader(self, source):
        return self.bench.get("loader", {}).get(source, 1e9)

    def hours(self, run, cfg=None):
        fam = run["family"]
        if run["kind"] == "train":
            t = cfg["train"]
            n = cfg["data"]["epoch_len"] or 3583
            train_s, infer_s = self.speed(fam)
            rate = min(train_s, self.loader(cfg["data"]["source"]) or train_s)
            evals = t["epochs"] / max(1, t.get("eval_every", 1))
            sec = t["epochs"] * n / rate + evals * 764 / infer_s + 90
            return sec * 1.1 / 3600
        if fam == "ensemble":
            # ~0.2 h for 20 candidates (week 1's ensembles); greedy selection grows with the count.
            argv = run["argv"]
            i = argv.index("--candidates") + 1 if "--candidates" in argv else len(argv)
            n = next((j for j, a in enumerate(argv[i:]) if a.startswith("--")), len(argv) - i)
            return 0.25 * max(1.0, n / 20)
        if fam == "softlabels":
            return 0.6
        if fam == "decide":  # scripts/decide_final.py, CPU: ~20 min for ~120 candidates
            return 0.5
        base, mode = fam.split("_infer_")
        _, infer_s = self.speed(base)
        return (764 * MODE_COST.get(mode, 8) / infer_s + 90) / 3600


# --- state ---------------------------------------------------------------------------

class State:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, name):
        return self.data.setdefault(name, {"status": None, "attempts": 0})

    def update(self, name, **kw):
        with self.lock:
            self.get(name).update(kw)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1))
            os.replace(tmp, self.path)


# --- runner ---------------------------------------------------------------------------

class Runner:
    def __init__(self, args):
        self.args = args
        self.smoke = args.smoke
        self.out_root = ROOT / "outputs" / ("_smoke" if self.smoke else "")
        self.weights_root = ROOT / "weights" / ("_smoke" if self.smoke else "")
        self.cfg_dir = (self.out_root / "configs") if self.smoke else ROOT / "configs" / "exp"
        self.allow_context = os.environ.get("ALLOW_ROI_CONTEXT", "0") == "1"
        self.ctx = plan.Ctx(self.out_root, self.weights_root, self.allow_context, self.smoke)
        self.state = State(self.out_root / "runner_state.json")
        self.est = Estimator(ROOT / "outputs" / "benchmark.json")
        self.deadline = dt.datetime.strptime(args.deadline, "%Y-%m-%d %H:%M") if args.deadline else None
        self.gpus = args.gpus.split(",") if args.gpus else [None]
        self.stop = False

    # -- helpers
    def merged_cfg(self, run):
        raw = dict(run["raw"])
        base = raw.pop("_base_", None)
        merged = deep_merge(load_raw(base), raw) if base else raw
        return from_dict(merged)

    def is_done(self, run):
        if run["kind"] == "train":
            return (self.out_root / run["name"] / "summary.json").exists()
        return Path(run["marker"]).exists()

    def deps_ok(self, run):
        for n in run.get("needs", []):
            if not (self.out_root / n / "summary.json").exists():
                return False
        f = run.get("needs_file")
        return f is None or Path(f).exists()

    def hours(self, run):
        cfg = self.merged_cfg(run) if run["kind"] == "train" else None
        return self.est.hours(run, cfg)

    def fits(self, run, hours):
        if self.deadline is None or self.smoke:
            return True
        limit = self.deadline - dt.timedelta(hours=0 if run["priority"] == "END" else END_RESERVE_H)
        return dt.datetime.now() + dt.timedelta(hours=hours) <= limit

    def write_config(self, run):
        self.cfg_dir.mkdir(parents=True, exist_ok=True)
        path = self.cfg_dir / f"{run['name']}.yaml"
        path.write_text(yaml.safe_dump(run["raw"], sort_keys=False, allow_unicode=True))
        return path

    def low_disk(self):
        return shutil.disk_usage(ROOT).free < 20e9

    # -- execution
    def command(self, run, overrides):
        if run["kind"] == "cmd":
            return list(run["argv"])
        cmd = [sys.executable, "scripts/train.py", "--config", str(self.write_config(run))]
        if self.smoke:
            cmd.append("--smoke")
            if self.args.smoke_no_pretrained:
                cmd += ["--set", "model.pretrained=false"]
        for k, v in overrides.items():
            cmd += ["--set", f"{k}={v}"]
        return cmd

    def execute(self, run, gpu):
        name = run["name"]
        st = self.state.get(name)
        overrides = dict(st.get("overrides", {}))
        hours = self.hours(run)
        max_attempts = 3
        while st.get("attempts", 0) < max_attempts and not self.stop:
            if not self.fits(run, hours):
                self.state.update(name, status="skipped_deadline")
                log.info(f"skip {name}: estimated {hours:.2f} h does not fit before the deadline")
                return
            attempt = st.get("attempts", 0) + 1
            env = dict(os.environ)
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu
            env["PYTHONUNBUFFERED"] = "1"
            cmd = self.command(run, overrides)
            logf = self.out_root / "logs" / f"{name}.log"
            logf.parent.mkdir(parents=True, exist_ok=True)
            timeout = (2 * hours + 0.25) * 3600 if not self.smoke else 3600
            self.state.update(name, status="running", attempts=attempt, gpu=gpu, overrides=overrides,
                              started=time.strftime("%Y-%m-%d %H:%M:%S"), est_hours=round(hours, 2))
            log.info(f"start {name} (gpu {gpu}, attempt {attempt}, est {hours:.2f} h)")
            t0 = time.time()
            with open(logf, "a") as f:
                f.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} attempt {attempt}: {' '.join(cmd)}\n")
                f.flush()
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
                try:
                    code = proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    self.state.update(name, status="timeout", last_exit="timeout")
                    log.warning(f"TIMEOUT {name} after {(time.time() - t0) / 3600:.2f} h")
                    return
            took = (time.time() - t0) / 3600
            if code == 0 and self.is_done(run):
                self.state.update(name, status="done", last_exit=0, hours=round(took, 2),
                                  ended=time.strftime("%Y-%m-%d %H:%M:%S"))
                log.info(f"done  {name} in {took:.2f} h")
                if run.get("publish"):
                    self.publish(run)
                return
            self.state.update(name, status="failed", last_exit=code)
            log.warning(f"FAIL  {name} exit {code} (attempt {attempt}); see {logf}")
            if run["kind"] == "train":
                cfg = self.merged_cfg(run)
                last = self.weights_root / name / "last.pt"
                if code == EXIT_OOM:
                    bs = int(overrides.get("train.batch_size", cfg["train"]["batch_size"]))
                    acc = int(overrides.get("train.grad_accum", cfg["train"]["grad_accum"]))
                    if bs <= 2:  # UPerNet's PSP BatchNorm needs batch >= 2
                        self.state.update(name, status="failed_oom_min_batch")
                        return
                    overrides.update({"train.batch_size": bs // 2, "train.grad_accum": acc * 2})
                    last.unlink(missing_ok=True)
                elif code == EXIT_NAN:
                    lr = float(overrides.get("train.lr", cfg["train"]["lr"]))
                    overrides["train.lr"] = lr / 2
                    last.unlink(missing_ok=True)
                    max_attempts = min(max_attempts, attempt + 1)
                else:
                    max_attempts = min(max_attempts, 2)
            else:
                max_attempts = min(max_attempts, 2)
            st = self.state.get(name)

    def publish(self, run):
        """Copy a finished ensemble to outputs/final. With publish_unless_below, keep the current
        final when that other ensemble scored higher on Validation."""
        src, final = Path(run["publish"]), self.out_root / "final"

        def miou(d):
            p = Path(d) / "metrics_validation.json"
            return json.loads(p.read_text())["mIoU"] if p.exists() else None

        rival = run.get("publish_unless_below")
        if rival:
            new, old = miou(src), miou(rival)
            if old is not None and (new is None or new < old):
                log.info(f"not published {src.name}: Validation mIoU {new} below {Path(rival).name} {old:.4f}; "
                         f"outputs/final unchanged")
                return
        if final.exists():
            shutil.rmtree(final)
        shutil.copytree(src, final)
        log.info(f"published {src} -> {final}")

    def run_batch(self, runs):
        """Run a list of runs over the GPU pool; returns when all are handled."""
        q = queue.Queue()
        for r in runs:
            q.put(r)

        def worker(gpu):
            while not self.stop:
                try:
                    r = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    self.execute(r, gpu)
                except Exception as e:  # never let one run kill the runner
                    log.exception(f"runner error on {r['name']}: {e}")
                    self.state.update(r["name"], status="error", last_exit=str(e)[:200])
                finally:
                    try:
                        summarize.write(self.out_root)
                    except Exception as e:
                        log.warning(f"summarize failed: {e}")

        threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in self.gpus]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def pending(self, stage, prio):
        try:
            runs = plan.stage_runs(stage, self.ctx)
        except Exception as e:
            log.exception(f"plan for stage {stage} failed: {e}")
            return []
        runs = [r for r in runs if r["priority"] == prio]
        if self.args.only_stage and stage != self.args.only_stage:
            return []
        if self.smoke and self.args.smoke_per_stage:
            trains = [r for r in runs if r["kind"] == "train"][: self.args.smoke_per_stage]
            cmds = [r for r in runs if r["kind"] == "cmd"]
            keep = {r["name"] for r in trains} | {r["name"] for r in cmds}
            runs = [r for r in runs if r["name"] in keep]
        out = []
        for r in runs:
            if self.is_done(r):
                continue
            st = self.state.get(r["name"])
            if st.get("status") in ("timeout", "skipped_deadline") or st.get("attempts", 0) >= 3:
                continue
            out.append(r)
        return out

    def run(self):
        prios = PRIORITIES[: PRIORITIES.index(self.args.max_priority) + 1] + ["END"]
        main_stages, end_stages = plan.stage_order()
        log.info(f"runner start: plan {plan.PLAN}, gpus {self.gpus}, deadline {self.deadline}, "
                 f"context {self.allow_context}, smoke {self.smoke}, priorities {prios}")
        for prio in prios:
            stages = end_stages if prio == "END" else main_stages
            for stage in stages:
                for phase in (0, 1):
                    runs = [r for r in self.pending(stage, prio) if r.get("phase", 0) == phase]
                    runs = [r for r in runs if self.deps_ok(r) or self._skip_dep(r)]
                    if not runs:
                        continue
                    if self.low_disk():
                        log.warning("less than 20 GB free disk; skipping P2 and pruning probability files")
                        self.prune_probs()
                        if prio == "P2":
                            return
                    log.info(f"== {prio} stage {stage} phase {phase}: {len(runs)} runs")
                    self.run_batch(runs)
        summarize.write(self.out_root)
        log.info("runner finished")

    def _skip_dep(self, run):
        log.warning(f"skip {run['name']}: dependency missing")
        self.state.update(run["name"], status="skipped_dependency")
        return False

    def prune_probs(self):
        keep = set(self.ctx.candidates(top=10, min_stage=3))
        for p in self.out_root.glob("*/probs_*.npy"):
            # Week-2 runs (w_*) keep theirs: the w2a/w2b ensembles choose among all of them.
            if p.parent.name not in keep and not p.parent.name.startswith("w_"):
                p.unlink()

    # -- dry run
    def dry_run(self):
        now = dt.datetime.now()
        total = {p: 0.0 for p in PRIORITIES + ["END"]}
        clock = now
        n_gpu = len(self.gpus)
        print(f"{'prio':4} {'stage':>5} {'run':34} {'family':22} {'est h':>6}  finishes (approx)")
        main_stages, end_stages = plan.stage_order()
        for prio in PRIORITIES + ["END"]:
            stages = end_stages if prio == "END" else main_stages
            for stage in stages:
                runs = plan.stage_runs(stage, self.ctx)
                for r in runs:
                    if r["priority"] != prio or self.is_done(r):
                        continue
                    h = self.hours(r)
                    total[prio] += h
                    clock += dt.timedelta(hours=h / n_gpu)
                    late = self.deadline and clock > self.deadline - dt.timedelta(
                        hours=0 if prio == "END" else END_RESERVE_H)
                    print(f"{prio:4} {stage:5} {r['name']:34} {r['family']:22} {h:6.2f}  "
                          f"{clock:%m-%d %H:%M}{'  LATE -> skipped' if late else ''}")
        print("\nGPU hours by priority:", {k: round(v, 1) for k, v in total.items()},
              f"| {n_gpu} GPU(s) | all done ≈ {clock:%Y-%m-%d %H:%M}")
        if not self.est.bench:
            print("(no outputs/benchmark.json yet: estimates use default A100-class speeds)")
        print("Note: stage 6/9 candidates and stage 7 depend on results, so they appear only once "
              "earlier stages finish.")


def setup_logging(out_root):
    out_root.joinpath("logs").mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(out_root / "logs" / "runner.log")):
        h.setFormatter(fmt)
        log.addHandler(h)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deadline", help='e.g. "2026-12-11 12:00" (local time)')
    parser.add_argument("--gpus", help="comma-separated CUDA device ids; default: one worker, default device")
    parser.add_argument("--max-priority", default="P2", choices=PRIORITIES)
    parser.add_argument("--only-stage", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="every stage with tiny runs, in outputs/_smoke")
    parser.add_argument("--smoke-per-stage", type=int, help="smoke: at most N training runs per stage")
    parser.add_argument("--smoke-no-pretrained", action="store_true", help="smoke: skip weight downloads")
    parser.add_argument("--keep-smoke", action="store_true", help="smoke: do not wipe the previous smoke outputs")
    args = parser.parse_args()

    if args.smoke and not args.keep_smoke and not args.dry_run:
        for d in (ROOT / "outputs" / "_smoke", ROOT / "weights" / "_smoke"):
            shutil.rmtree(d, ignore_errors=True)
    runner = Runner(args)
    if args.dry_run:
        runner.dry_run()
        return
    setup_logging(runner.out_root)
    try:
        runner.run()
    except KeyboardInterrupt:
        runner.stop = True
        log.info("interrupted; running subprocesses finish their current epoch state on next start")


if __name__ == "__main__":
    main()
