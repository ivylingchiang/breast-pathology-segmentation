"""Manual, resumable 1 -> 2 -> 4 -> 3 experiments. Never evaluates Test."""
import argparse
import copy
import fcntl
import json
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import torch
import yaml

from .common import PROJECT, manifest, manifest_hashes, project_path, read_config, runtime_device, write_json
from .fusion import ARCHITECTURE
from .fusion_gate import ExpertGate
from .metrics import summarize
from .models import build_model
from .prediction_cache import NAMES, WEIGHTS, CachedPredictions, cache_predictions, evaluate_cache, merge_oof
from .refinement_sampling import file_hash, load_hard_negatives, load_hard_positives
from .run_fusion import export_validation
from .train import atomic_save
from .train_fusion_gate import fit_gate
from .train_scope import scope_rows

STAGES = ["diagnose", "postprocess", "finetune", "oof", "gate", "report"]


def immutable_json(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise RuntimeError(f"Plan changed; use a new output root: {path}")
    write_json(path, value)


def patient_folds(rows, folds=3, seed=42):
    """Multi-label patient balancing; no official Validation/Test IDs enter here."""
    if folds < 2 or not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Folds require official Train rows")
    groups = defaultdict(list)
    for row in rows:
        groups[row["patient_id"]].append(row)
    patients = sorted(groups)
    sources = sorted({r["source"] for r in rows})
    vectors = []
    for pid in patients:
        group = groups[pid]
        counts = np.array([sum(int(r[f"class_{c}_pixels"]) for r in group) for c in range(4)])
        vectors.append([1, int(any(int(r["class_2_pixels"]) >= 64 for r in group)),
                        int(any(int(r["class_3_pixels"]) >= 64 for r in group)), len(group),
                        *counts.tolist(), *[sum(r["source"] == source for r in group) for source in sources]])
    vectors = np.asarray(vectors, dtype=float)
    if len(patients) < folds or any((vectors[:, c] > 0).sum() < folds for c in [1, 2]):
        raise ValueError("Not enough patients supporting minority classes for folds")
    target = vectors.sum(0) / folds
    scale = np.maximum(target, 1)
    importance = np.array([8, 8, 8, 1, 1, 1, 2, 2] + [1] * len(sources))
    best = None
    for trial in range(64):
        rng = np.random.default_rng(seed + trial)
        order = sorted(range(len(patients)), key=lambda i: (-3 * vectors[i, 1] - 2 * vectors[i, 2], rng.random()))
        total = np.zeros((folds, vectors.shape[1])); assigned = [[] for _ in range(folds)]
        for i in order:
            costs = []
            for k in range(folds):
                before = (((total[k] - target) / scale) ** 2 * importance).sum()
                after = (((total[k] + vectors[i] - target) / scale) ** 2 * importance).sum()
                costs.append(after - before if len(assigned[k]) < int(np.ceil(len(patients) / folds)) else np.inf)
            k = int(np.argmin(costs))
            total[k] += vectors[i]; assigned[k].append(patients[i])
        score = (((total - target) / scale) ** 2 * importance).sum()
        if (total[:, 1:3] > 0).all() and (best is None or score < best[0]):
            best = score, assigned, total
    if best is None:
        raise ValueError("Could not construct patient-disjoint minority-supported folds")
    return {"seed": seed, "patients": [sorted(p) for p in best[1]], "balance_vectors": best[2].tolist(),
            "balance_columns": ["patients", "dcis_patients", "gland_patients", "patches", "pixels0", "pixels1", "pixels2", "pixels3", *sources]}


class Workflow:
    def __init__(self, config, device):
        self.config, self.device = config, device
        self.root, self.cache_root = project_path(config["run_root"]), project_path(config["cache_root"])
        self.groups = {name: [PROJECT / "runs" / run / "best.pt" for run in config["source_runs"][name]] for name in NAMES}
        for paths in self.groups.values():
            for path in paths:
                if not path.exists() or json.loads((path.parent / "status.json").read_text()).get("state") != "complete":
                    raise ValueError(f"Missing/incomplete expert: {path}")
        self.data_root = json.loads((self.groups["R"][0].parent / "config.json").read_text())["data_root"]
        _, self.train_rows = manifest(self.data_root, split="train")
        _, self.val_rows = manifest(self.data_root, split="validation")
        self.root.mkdir(parents=True, exist_ok=True); self.cache_root.mkdir(parents=True, exist_ok=True)
        immutable_json(self.root / "plan.json", {"config": config, "manifest_hashes": manifest_hashes(self.data_root),
                    "source_sha256": {name: [file_hash(p) for p in paths] for name, paths in self.groups.items()}, "test_evaluated": False})

    def child(self, module, *args):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        command = [sys.executable, "-u", "-m", module, *map(str, args)]
        print("RUN", command, flush=True)
        subprocess.run(command, cwd=PROJECT, check=True)

    def fit(self, name, config):
        cfg = dict(config, run_name=name, output_root=str(self.root), overfit=0)
        plan = self.root / "plans" / f"{name}.yaml"
        plan.parent.mkdir(exist_ok=True)
        if plan.exists() and yaml.safe_load(plan.read_text()) != cfg:
            raise RuntimeError(f"Training recipe changed: {name}")
        plan.write_text(yaml.safe_dump(cfg, sort_keys=False))
        run = self.root / name
        if run.exists():
            if json.loads((run / "config.json").read_text()) != cfg:
                raise RuntimeError(f"Run configuration changed: {run}")
            state = json.loads((run / "status.json").read_text()).get("state") if (run / "status.json").exists() else None
            if state == "complete":
                if not (run / "best.pt").exists():
                    raise RuntimeError("Completed training has no best checkpoint")
                return run / "best.pt"
            if not (run / "last.pt").exists():
                raise RuntimeError(f"Incomplete run without last.pt: {run}; preserve it")
            self.child("tigerseg.train", "--resume", run / "last.pt", "--device", self.device.type)
        else:
            self.child("tigerseg.train", "--config", plan, "--device", self.device.type)
        return run / "best.pt"

    def val_cache(self, groups=None, name="validation_multi", reuse=None):
        return cache_predictions(groups or self.groups, self.val_rows, "validation", self.cache_root / name,
                                 self.device, reuse=reuse)

    def mine(self, checkpoint, output, kind):
        cfg = torch.load(checkpoint, map_location="cpu", weights_only=False)["config"]
        if output.exists():
            extra = {f"hard_{kind}_manifest": str(output), f"hard_{kind}_checkpoint": str(checkpoint)}
            (load_hard_negatives if kind == "negative" else load_hard_positives)(dict(cfg, **extra))
        else:
            self.child("tigerseg.mine_hard_negatives", "--checkpoint", checkpoint, "--output", output, "--kind", kind, "--workers", "2")

    def package(self, name, groups, temperatures=None, bias=1., gate_path=None):
        run = self.root / "exports" / name
        sources, configs, group_cfg = [], [], []
        for expert, paths in groups.items():
            indices = []
            for path in paths:
                payload = torch.load(path, map_location="cpu", weights_only=False)
                if payload["manifest_hashes"] != manifest_hashes(self.data_root) or payload["config"].get("overfit"):
                    raise ValueError("Export source dataset mismatch")
                indices.append(len(configs)); configs.append(payload["config"])
                sources.append({"checkpoint": str(path), "sha256": file_hash(path), "epoch": payload["epoch"]})
                del payload
            group_cfg.append({"name": expert, "members": indices, "temperature": 1.})
        cfg = {"architecture": ARCHITECTURE, "run_name": name, "data_root": self.data_root,
               "context_scale": max(c.get("context_scale", 1) for c in configs), "context_cache_rois": 2,
               "amp": "bf16", "overfit": 0, "member_configs": configs, "fusion_groups": group_cfg,
               "fusion_weights": WEIGHTS, "group_temperatures": temperatures or [1.] * 4,
               "class_bias": [1., 1., bias, 1.]}
        gate_payload = torch.load(gate_path, map_location="cpu", weights_only=False) if gate_path else None
        if gate_payload:
            cfg["fusion_gate"] = {"kind": gate_payload["kind"]}
        provenance = {"config": cfg, "sources": sources, "gate_sha256": file_hash(gate_path) if gate_path else None}
        run.mkdir(parents=True, exist_ok=True)
        immutable_json(run / "export_plan.json", provenance)
        if not (run / "best.pt").exists():
            model = build_model(cfg, pretrained=False)
            for module, source in zip(model.members, sources):
                module.load_state_dict(torch.load(source["checkpoint"], map_location="cpu", weights_only=False)["model"])
            if gate_payload:
                model.fusion_gate.load_state_dict(gate_payload["model"], strict=True)
            write_json(run / "config.json", cfg)
            atomic_save(run / "best.pt", {"model": model.state_dict(), "config": cfg, "epoch": 0,
                        "manifest_hashes": manifest_hashes(self.data_root), "export_provenance": provenance})
            write_json(run / "checkpoint_provenance.json", {"sha256": file_hash(run / "best.pt")})
        if json.loads((run / "checkpoint_provenance.json").read_text())["sha256"] != file_hash(run / "best.pt"):
            raise RuntimeError("Export checkpoint changed")
        # The parent may already have used CUDA and multiple CPU threads.
        # Synchronous loading also keeps full-ROI context caches in one process.
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return export_validation(run, reconstruct=True, batch_size=1, workers=0, device=self.device.type)

    def diagnose(self):
        cache = self.val_cache()
        metrics, cases = evaluate_cache(cache, self.device, output=self.cache_root / "diagnostics", diagnostics=True)
        self.heatmaps(cache)
        original = json.loads((PROJECT / "runs/T2_class_weighted_context/best_validation.json").read_text())
        write_json(self.cache_root / "diagnostics/parity.json", {"cached_miou": metrics["miou"], "original_t2_miou": original["miou"],
                    "delta_percentage_points": 100 * (metrics["miou"] - original["miou"]),
                    "note": "FP16 probability cache can change ties; all cached candidates share the same baseline."})
        if abs(metrics["miou"] - original["miou"]) * 100 > .05:
            raise RuntimeError("Cached T2 differs by >0.05 percentage points; inspect parity.json before comparing methods")
        return metrics

    def heatmaps(self, cache):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        data = CachedPredictions(cache)
        for rid in ["roi_0160", "roi_0194", "roi_0153", "roi_0230", "roi_0247"]:
            indices = [i for i, r in enumerate(data.rows) if r["roi_id"] == rid]
            if not indices:
                continue
            index = max(indices, key=lambda i: int(data.rows[i]["class_2_pixels"]))
            logp, target, _ = data[index]
            p = logp.float().softmax(1)
            fig, axes = plt.subplots(1, 5, figsize=(15, 3))
            for e, name in enumerate(NAMES):
                axes[e].imshow(p[e, 2], vmin=0, vmax=1, cmap="Blues"); axes[e].set_title(f"{name}: p(in situ)")
            axes[4].imshow(target == 2, vmin=0, vmax=1, cmap="Blues"); axes[4].set_title("GT in situ")
            for axis in axes: axis.axis("off")
            fig.suptitle(rid); fig.tight_layout()
            path = self.cache_root / "diagnostics/heatmaps" / f"{rid}.png"
            path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=120); plt.close(fig)

    def postprocess(self):
        cache = self.val_cache()
        policies = [("C0", [1., 1., 1., 1.], 1.), ("C1", [.75, 1., 1., 1.], 1.),
                    ("C2", [1.5, 1., 1., 1.], 1.), ("C3", [1., 1., 1., .75], 1.), ("C4", [1., 1., 1., 1.5], 1.),
                    ("B1", [1., 1., 1., 1.], 1.25), ("B2", [1., 1., 1., 1.], 1.5), ("B3", [1., 1., 1., 1.], 2.)]
        rows = []
        for name, temp, bias in policies:
            metrics, _ = evaluate_cache(cache, self.device, temp, bias, output=self.cache_root / "postprocess" / name)
            rows.append(dict(name=name, temperatures=temp, bias=bias, metrics=metrics))
            write_json(self.root / "postprocess.json", rows)
        temp = max(rows[:5], key=lambda r: r["metrics"]["miou"])["temperatures"]
        bias = max([rows[0], *rows[5:]], key=lambda r: r["metrics"]["miou"])["bias"]
        metrics, _ = evaluate_cache(cache, self.device, temp, bias, output=self.cache_root / "postprocess/CB")
        rows.append(dict(name="CB", temperatures=temp, bias=bias, metrics=metrics))
        write_json(self.root / "postprocess.json", rows)
        best = max(rows, key=lambda r: r["metrics"]["miou"])
        self.package("postprocess_best", self.groups, best["temperatures"], best["bias"])

    def finetune_config(self, alpha, seed, teacher, positive, negative, scope=None):
        cfg = read_config("configs/S2_segnext_hard_negatives.yaml")
        cfg.update(loss="ce", seed=seed, init_checkpoint=str(teacher), hard_negative_checkpoint=str(teacher),
                   hard_negative_manifest=str(negative), hard_positive_checkpoint=str(teacher), hard_positive_manifest=str(positive),
                   sampling_positive_fraction=alpha, sampling_min_positive_pixels=256, epochs=self.config["finetune_epochs"],
                   patience=5, learning_rate=.00001, head_lr_multiplier=10., scheduler="cosine", workers=2,
                   calibrate_encoder_bn=False,
                   pretraining_description=f"Fine-tune {teacher}; fresh optimizer/scheduler; initialization hash recorded in sampling_artifacts")
        if scope:
            cfg.update(train_scope=str(scope), validation_mode="fixed_epoch", patience=0)
        return cfg

    def finetune(self):
        teacher = self.groups["R"][0]
        positive = self.cache_root / "mining/positive.json"
        negative = PROJECT / "output/hard_negatives/R_segnext_small_train_v1.json"
        self.mine(teacher, positive, "positive")
        base_cache = self.val_cache()
        rows = []
        for i, alpha in enumerate(self.config["positive_fractions"]):
            path = self.fit(f"H{i}_s42", self.finetune_config(alpha, 42, teacher, positive, negative))
            groups = dict(self.groups, R=[path])
            cache = self.val_cache(groups, f"validation_H{i}_s42", reuse=base_cache)
            metric, _ = evaluate_cache(cache, self.device, output=self.cache_root / f"finetune/H{i}_s42")
            rows.append({"variant": i, "alpha": alpha, "seed": 42, "checkpoint": str(path), "fusion_metrics": metric})
            write_json(self.root / "finetune.json", rows)
        best = max(rows, key=lambda r: r["fusion_metrics"]["miou"])
        metrics = self.package("finetune_best", dict(self.groups, R=[project_path(best["checkpoint"])]))
        original = json.loads((PROJECT / "runs/T2_class_weighted_context/best_validation.json").read_text())
        selection = {"checkpoint": best["checkpoint"] if metrics["miou"] > original["miou"] else str(teacher),
                     "alpha": best["alpha"] if metrics["miou"] > original["miou"] else None,
                     "selected_on": "Full Validation fusion mIoU, seed42; other seeds confirm rather than replace the selected source"}
        immutable_json(self.root / "selected_R.json", selection)
        for variant in sorted({0, best["variant"]}):
            for seed in self.config["finetune_seeds"]:
                if seed == 42:
                    continue
                alpha = self.config["positive_fractions"][variant]
                path = self.fit(f"H{variant}_s{seed}", self.finetune_config(alpha, seed, teacher, positive, negative))
                cache = self.val_cache(dict(self.groups, R=[path]), f"validation_H{variant}_s{seed}", reuse=base_cache)
                metric, _ = evaluate_cache(cache, self.device, output=self.cache_root / f"finetune/H{variant}_s{seed}")
                rows.append({"variant": variant, "alpha": alpha, "seed": seed, "checkpoint": str(path), "fusion_metrics": metric})
                write_json(self.root / "finetune.json", rows)

    def single_groups(self):
        selection = self.root / "selected_R.json"
        if not selection.exists():
            raise RuntimeError("Run --stage finetune first to freeze the expert set")
        selected = json.loads(selection.read_text())
        return {name: [project_path(selected["checkpoint"]) if name == "R" else self.groups[name][0]] for name in NAMES}

    def oof(self):
        groups = self.single_groups()
        split = dict(patient_folds(self.train_rows, self.config["folds"], self.config["seed"]), manifest_hashes=manifest_hashes(self.data_root))
        immutable_json(self.root / "folds.json", split)
        selection = json.loads((self.root / "selected_R.json").read_text())
        heldout_caches = []
        for k, patients in enumerate(split["patients"]):
            hold = [r for r in self.train_rows if r["patient_id"] in patients]
            fit = [r for r in self.train_rows if r["patient_id"] not in patients]
            scope = self.root / "scopes" / f"fold{k}.json"
            immutable_json(scope, {"schema": 1, "manifest_hashes": split["manifest_hashes"],
                           "fit_ids": [r["patch_id"] for r in fit], "holdout_ids": [r["patch_id"] for r in hold]})
            fold_groups = {}
            teacher = None
            for expert in NAMES:
                cfg = read_config({"R": "configs/R_segnext_small.yaml", "S0": "configs/S0_segnext_ce_dice.yaml",
                                   "S2": "configs/S2_segnext_hard_negatives.yaml", "P1": "configs/P1_dualscale_resnet34_context2.yaml"}[expert])
                cfg.update(train_scope=str(scope), validation_mode="fixed_epoch", seed=42, patience=0, workers=2,
                           epochs=self.config["oof_scheduler_horizon"], stop_after_epoch=self.config["oof_stop_epochs"][expert])
                if expert == "S2":
                    negative = self.cache_root / f"fold{k}/negative.json"
                    self.mine(teacher, negative, "negative")
                    cfg.update(hard_negative_checkpoint=str(teacher), hard_negative_manifest=str(negative))
                path = self.fit(f"fold{k}_{expert}", cfg)
                if expert == "R": teacher = path
                fold_groups[expert] = [path]
            if selection["alpha"] is not None:
                positive, negative = self.cache_root / f"fold{k}/positive.json", self.cache_root / f"fold{k}/negative.json"
                self.mine(teacher, positive, "positive")
                cfg = self.finetune_config(selection["alpha"], 42, teacher, positive, negative, scope)
                cfg["stop_after_epoch"] = torch.load(groups["R"][0], map_location="cpu", weights_only=False)["epoch"]
                fold_groups["R"] = [self.fit(f"fold{k}_H", cfg)]
            heldout_caches.append(cache_predictions(fold_groups, hold, "train", self.cache_root / f"fold{k}/heldout", self.device, require_oof=True))
        cache = merge_oof(heldout_caches, self.cache_root / "oof")
        self.val_cache(groups, "validation_single", reuse=self.cache_root / "validation_multi")
        self.calibrate_oof(cache)

    def calibrate_oof(self, cache):
        """Fit four scalar temperatures on uniformly sampled valid OOF Train pixels."""
        data = CachedPredictions(cache)
        if not data.meta.get("require_oof"):
            raise ValueError("Temperature fitting requires OOF predictions")
        masses = np.array([sum(int(r[f"class_{c}_pixels"]) for c in range(4)) for r in data.rows], dtype=float)
        rng = np.random.default_rng(42)
        chosen, counts = np.unique(rng.choice(len(data), size=1000, p=masses / masses.sum()), return_counts=True)
        xs, ys = [], []
        for index, repetitions in zip(chosen, counts):
            logp, target, _ = data[int(index)]
            valid = torch.nonzero(target.flatten() != 255).flatten().numpy()
            selected = rng.choice(valid, size=int(repetitions) * 1000, replace=True)
            xs.append(logp.flatten(2)[:, :, selected].permute(2, 0, 1).float())
            ys.append(target.flatten()[selected])
        x, y = torch.cat(xs).to(self.device), torch.cat(ys).to(self.device)
        logt = torch.zeros(4, device=self.device, requires_grad=True)
        optimizer = torch.optim.LBFGS([logt], lr=.25, max_iter=50, line_search_fn="strong_wolfe")
        def closure():
            optimizer.zero_grad()
            t = logt.exp().clamp(.5, 3.)
            logp = (x / t[None, :, None]).log_softmax(2)
            loss = -logp.gather(2, y[:, None, None].expand(-1, 4, 1)).mean()
            loss.backward()
            return loss
        optimizer.step(closure)
        temperatures = logt.detach().exp().clamp(.5, 3.).cpu().tolist()
        write_json(self.root / "oof_temperatures.json", {"temperatures": temperatures, "fit_split": "OOF Train only", "pixels": len(y)})
        del x, y, xs, ys
        metric, _ = evaluate_cache(self.cache_root / "validation_single", self.device, temperatures,
                                   output=self.cache_root / "oof_calibration")
        self.package("oof_calibrated", self.single_groups(), temperatures)

    def gate(self):
        cache, val = self.cache_root / "oof", self.cache_root / "validation_single"
        groups = self.single_groups()
        baseline, _ = evaluate_cache(val, self.device, output=self.cache_root / "gate_baseline")
        write_json(self.root / "gate_baseline.json", baseline)
        records = []
        for kind in ["pointwise", "unet"]:
            path = fit_gate(cache, val, self.root / f"gate_{kind}_s42", kind, 42, self.device,
                            self.config["gate_epochs"], self.config["gate_patience"])
            metrics = self.package(f"gate_{kind}_s42", groups, gate_path=path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
            model = ExpertGate(WEIGHTS, kind); model.load_state_dict(saved["model"])
            evaluate_cache(val, self.device, gate=model, output=self.cache_root / f"gates/{kind}_s42")
            del model, saved
            records.append({"kind": kind, "seed": 42, "metrics": metrics, "gate_checkpoint": str(path)})
            write_json(self.root / "gates.json", records)
        winner = max(records, key=lambda r: r["metrics"]["miou"])["kind"]
        for seed in self.config["gate_seeds"]:
            if seed == 42: continue
            path = fit_gate(cache, val, self.root / f"gate_{winner}_s{seed}", winner, seed, self.device,
                            self.config["gate_epochs"], self.config["gate_patience"])
            metrics = self.package(f"gate_{winner}_s{seed}", groups, gate_path=path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
            model = ExpertGate(WEIGHTS, winner); model.load_state_dict(saved["model"])
            evaluate_cache(val, self.device, gate=model, output=self.cache_root / f"gates/{winner}_s{seed}")
            del model, saved
            records.append({"kind": winner, "seed": seed, "metrics": metrics, "gate_checkpoint": str(path)})
            write_json(self.root / "gates.json", records)

    def report(self):
        rows = []
        original = PROJECT / "runs/T2_class_weighted_context/evaluation/validation"
        for output in [original, *sorted((self.root / "exports").glob("*/evaluation/validation"))]:
            path = output / "metrics.json"
            if path.exists():
                metrics = json.loads(path.read_text())
                rows.append({"run": output.parents[1].name, "metrics": metrics})
        write_json(self.root / "comparison.json", {"verified_exports": rows,
                   "best_on_validation": max(rows, key=lambda r: r["metrics"]["miou"])["run"] if rows else None,
                   "test_evaluated": False, "note": "Multi-seed T2 and single-seed gate baselines are reported separately."})
        # Paired resampling by patient; no pixel-level pseudo-replication.
        patients = sorted({r["patient_id"] for r in self.val_rows})
        roi_patient = {r["roi_id"]: r["patient_id"] for r in self.val_rows}
        base_rows = json.loads((self.cache_root / "diagnostics/cases.json").read_text()) if (self.cache_root / "diagnostics/cases.json").exists() else {}
        summaries = []
        case_paths = [*sorted((self.cache_root / "postprocess").glob("*/cases.json")),
                      *sorted((self.cache_root / "finetune").glob("*/cases.json")),
                      *sorted((self.cache_root / "gates").glob("*/cases.json"))]
        for path in case_paths:
            other = json.loads(path.read_text())
            if path.parent.parent.name == "gates":
                baseline_path = self.cache_root / "gate_baseline/cases.json"
                reference = json.loads(baseline_path.read_text()) if baseline_path.exists() else {}
            else:
                reference = base_rows
            if not reference: continue
            base = np.zeros((len(patients), 4, 4), dtype=np.int64); candidate = np.zeros_like(base)
            for rid in reference:
                i = patients.index(roi_patient[rid])
                base[i] += np.array(reference[rid]["confusion_matrix"])
                candidate[i] += np.array(other[rid]["confusion_matrix"])
            rng = np.random.default_rng(42)
            differences = []
            for _ in range(1000):
                index = rng.integers(0, len(patients), len(patients))
                differences.append(100 * (summarize(candidate[index].sum(0))["miou"] - summarize(base[index].sum(0))["miou"]))
            summaries.append({"candidate": str(path.parent.relative_to(self.cache_root)),
                              "reference": "single-seed fixed gate baseline" if path.parent.parent.name == "gates" else "cached multi-seed T2",
                              "paired_patient_bootstrap_delta_pp_95pct": np.percentile(differences, [2.5, 97.5]).tolist()})
        write_json(self.root / "patient_bootstrap.json", summaries)
        seed_summaries = []
        for filename, group_key, metric_key in [("finetune.json", "variant", "fusion_metrics"), ("gates.json", "kind", "metrics")]:
            path = self.root / filename
            if not path.exists(): continue
            grouped = defaultdict(list)
            for row in json.loads(path.read_text()): grouped[str(row[group_key])].append(row)
            for name, records in grouped.items():
                values = [r[metric_key]["miou"] for r in records]
                per_class = {c: {"mean_iou": float(np.mean([r[metric_key]["per_class"][c]["iou"] for r in records])),
                                 "sample_std_iou": float(np.std([r[metric_key]["per_class"][c]["iou"] for r in records], ddof=1)) if len(records) > 1 else None}
                             for c in records[0][metric_key]["per_class"]}
                seed_summaries.append({"family": filename, "variant": name, "seeds": [r["seed"] for r in records],
                                       "mean_miou": float(np.mean(values)), "sample_std_miou": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                                       "per_class": per_class, "note": "Mean of separate evaluations; not a probability ensemble."})
        write_json(self.root / "seed_summaries.json", seed_summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fusion_optimization.yaml")
    parser.add_argument("--stage", choices=["all", *STAGES], default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--list", action="store_true", help="Print the frozen protocol; no GPU/files/training")
    args = parser.parse_args()
    config = read_config(args.config)
    if args.list:
        print(json.dumps({"stages": STAGES, "config": config, "oof_base_jobs": 4 * config["folds"],
                          "possible_extra_fold_finetunes": config["folds"], "test_evaluated": False}, indent=2))
        return
    root = project_path(config["run_root"])
    if (root / "plan.json").exists() and not args.resume:
        parser.error("Workflow already exists; use --resume with unchanged settings")
    torch.set_num_threads(4)
    if args.stage != "report":
        device = runtime_device("cuda")
    else:
        device = torch.device("cpu")
    (PROJECT / "runs").mkdir(exist_ok=True)
    with (PROJECT / "runs/ablations.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another ML_Final ablation/seed/fusion workflow is active")
        workflow = Workflow(config, device)
        source = {str(p.relative_to(PROJECT)): file_hash(p) for p in (PROJECT / "tigerseg").rglob("*.py")}
        write_json(root / ("invocation_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json"),
                   {"source_sha256": source, "stage": args.stage, "pid": os.getpid(), "test_evaluated": False})
        current = None
        try:
            for current in STAGES if args.stage == "all" else [args.stage]:
                write_json(root / "workflow.status.json", {"state": "running", "stage": current, "pid": os.getpid(), "test_evaluated": False})
                getattr(workflow, current)()
                write_json(root / f"{current}.complete.json", {"state": "complete", "test_evaluated": False})
            completed = [stage for stage in STAGES if (root / f"{stage}.complete.json").exists()]
            write_json(root / "workflow.status.json", {"state": "complete", "requested_stages": STAGES if args.stage == "all" else [args.stage],
                       "completed_stages": completed, "all_stages_complete": completed == STAGES, "test_evaluated": False})
        except BaseException as error:
            write_json(root / "workflow.status.json", {"state": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                       "stage": current, "error": repr(error), "test_evaluated": False})
            raise


if __name__ == "__main__":
    main()
