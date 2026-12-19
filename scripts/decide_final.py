"""Replace outputs/final with a new ensemble only when it is clearly better (docs/evaluation.md 5.4).

Usage (the week-4 runner runs it as stage 33):
    python scripts/decide_final.py --candidate outputs/ens_w4 --tag w4
    python scripts/decide_final.py --candidate outputs/ens_w3 --tag w3check --dry-run --out-dir /tmp/w3check

Validation only, CPU only. Both checks must pass:
  A. Like for like (5.4 step 1): both ensembles without their class bias, because a bias fitted on
     Validation flatters the Validation score. Paired patient bootstrap of Δ pooled mIoU
     (candidate − reference, 2000 resamples): the 95% CI must exclude 0, the rule for a final model
     in 5.3.
  B. Choosing members on Validation flatters an ensemble, and more so the larger its pool. For 20
     random patient halves: greedy-select from each pool on half A, exactly as `ensemble.py build`
     does, and score on half B without a bias (pixels subsampled 4x). The candidate's pool must
     score higher on B on average.
If both pass, outputs/final moves to outputs/final_before_<tag> and the candidate is copied to
outputs/final (undo: move final_before_<tag> back). Otherwise outputs/final stays (5.4 step 4: no clear difference -> keep the reference).
Writes <out-dir>/decision.json and report.md (default outputs/decide_<tag>) and, without --dry-run,
a decisions.md entry under key <tag>_final.

On 12/8 data (ens_w3 vs ens_w2b) this gives A: Δ +0.022 (−0.002 to +0.048), B: −0.004, so no switch,
the same as the decision taken by hand on 12/9.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import ensemble as E  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src.infer import load_masks  # noqa: E402

SUB = 4
REPEATS = 20
N_BOOT = 2000


def nobias_cms(spec, masks, root, weights_root, chunk=64):
    """Per-patch confusion matrices of the ensemble without its class bias."""
    if spec.get("insitu_filter"):
        sys.exit(f"{spec.get('name', 'ensemble')} has an insitu_filter, which this comparison does not apply; "
                 "compare with scripts/ensemble.py apply instead")
    probs = E.ensemble_probs(spec, "validation", root, weights_root)
    zero = np.zeros(len(spec["bias"]), dtype=np.float32)
    pred = np.zeros((probs.shape[0],) + probs.shape[2:], dtype=np.uint8)
    for i in range(0, len(pred), chunk):
        pred[i:i + chunk] = E.decide(np.log(probs[i:i + chunk].astype(np.float32) / 255.0 + 1e-6), zero)
    return ev.per_patch_cm(pred, masks)


def check_a(ref, cand, masks, patients, root, weights_root):
    cms_r = nobias_cms(ref, masks, root, weights_root)
    cms_c = nobias_cms(cand, masks, root, weights_root)
    pr, pc = ev.panel_from_cm(cms_r.sum(0)), ev.panel_from_cm(cms_c.sum(0))
    keys = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3"]
    d = ev.paired_bootstrap(cms_c, [cms_r], patients, keys, n_boot=N_BOOT, seed=0)
    return {"reference_mIoU": pr["mIoU"], "candidate_mIoU": pc["mIoU"],
            "reference_IoU": [pr[f"IoU_{c}"] for c in range(4)], "candidate_IoU": [pc[f"IoU_{c}"] for c in range(4)],
            "delta": d, "passed": d["mIoU"]["ci95"][0] > 0}


def check_b(ref, cand, masks_full, patients, root):
    """Pools re-selected on half the patients and scored on the other half (no bias)."""
    t0 = time.time()
    pools = {"reference": list(ref["single_mIoU_subsampled"]), "candidate": list(cand["single_mIoU_subsampled"])}
    masks = np.asarray(masks_full[:, ::SUB, ::SUB])
    cands = {}
    for k in sorted(set(pools["reference"]) | set(pools["candidate"])):
        run, mode = k.split(":")
        cands[k] = np.load(Path(root) / run / f"probs_validation_{mode}.npy", mmap_mode="r")[:, :, ::SUB, ::SUB].copy()
    print(f"[decide] B: {len(cands)} candidates loaded in {time.time() - t0:.0f}s", flush=True)

    def miou(pred, m):
        return E.miou_from(pred.astype(np.uint8), m)

    def select(pool, a, ma):  # as ensemble.py build: best single, then greedy while it gains > 1e-4, <= 5
        sub = {k: cands[k][a] for k in pool}
        single = {k: miou(sub[k].argmax(1), ma) for k in pool}
        order = sorted(single, key=single.get, reverse=True)
        members, best = [order[0]], single[order[0]]
        acc = sub[order[0]].astype(np.uint16)
        while len(members) < 5:
            trials = {k: miou((acc + sub[k]).argmax(1), ma) for k in order if k not in members}
            if not trials:
                break
            k = max(trials, key=trials.get)
            if trials[k] <= best + 1e-4:
                break
            members.append(k)
            best = trials[k]
            acc += sub[k]
        return members

    def score(members, idx, m):
        return miou(sum(cands[k][idx].astype(np.uint16) for k in members).argmax(1), m)

    patients = np.asarray(patients)
    uniq = np.array(sorted(set(patients.tolist())))
    rng = np.random.default_rng(0)
    rows = []
    for r in range(REPEATS):
        a = np.isin(patients, rng.permutation(uniq)[: len(uniq) // 2])
        b = ~a
        row = {}
        for n, pool in pools.items():
            members = select(pool, a, masks[a])
            row[n] = {"members": members, "B": score(members, b, masks[b])}
        rows.append(row)
        print(f"[decide] B repeat {r}: reference {row['reference']['B']:.4f} candidate {row['candidate']['B']:.4f} "
              f"| {time.time() - t0:.0f}s", flush=True)
    gain = np.array([x["candidate"]["B"] - x["reference"]["B"] for x in rows])
    return {"pools": {n: len(p) for n, p in pools.items()}, "repeats": REPEATS, "sub": SUB,
            "reference_B": float(np.mean([x["reference"]["B"] for x in rows])),
            "candidate_B": float(np.mean([x["candidate"]["B"] for x in rows])),
            "gain_mean": float(gain.mean()), "gain_sd": float(gain.std(ddof=1)),
            "candidate_ahead": int((gain > 0).sum()), "rows": rows, "passed": bool(gain.mean() > 0)}


def publish(ref_dir, cand_dir, tag):
    """Move the current final aside (<name>_before_<tag>) and copy the candidate in its place."""
    backup = ref_dir.with_name(f"{ref_dir.name}_before_{tag}")
    if backup.exists():
        backup = backup.with_name(backup.name + time.strftime("_%Y%m%d_%H%M%S"))
    shutil.move(str(ref_dir), str(backup))
    shutil.copytree(cand_dir, ref_dir)
    return backup


def members_str(spec):
    return ", ".join(f"{m['run']}:{m['mode']}" for m in spec["members"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True, help="ensemble folder, e.g. outputs/ens_w4")
    parser.add_argument("--reference", default=str(ROOT / "outputs" / "final"))
    parser.add_argument("--tag", required=True, help="e.g. w4: names the output folder and the decisions key")
    parser.add_argument("--out-dir", help="default outputs/decide_<tag>")
    parser.add_argument("--root", default=str(ROOT / "outputs"))
    parser.add_argument("--weights-root", default=str(ROOT / "weights"))
    parser.add_argument("--dry-run", action="store_true", help="decide and report, but change nothing")
    args = parser.parse_args()
    t0 = time.time()
    ref_dir, cand_dir = Path(args.reference), Path(args.candidate)
    ref = json.loads((ref_dir / "ensemble.json").read_text())
    cand = json.loads((cand_dir / "ensemble.json").read_text())
    out = Path(args.out_dir or ROOT / "outputs" / f"decide_{args.tag}")
    out.mkdir(parents=True, exist_ok=True)

    masks, ds = load_masks(E.DATA_ROOT, "validation")
    patients = list(ds.patients)
    a = check_a(ref, cand, masks, patients, args.root, args.weights_root)
    da = a["delta"]["mIoU"]
    print(f"[decide] A: reference {a['reference_mIoU']:.4f}, candidate {a['candidate_mIoU']:.4f}, "
          f"Δ {da['delta']:+.4f} ({da['ci95'][0]:+.4f} to {da['ci95'][1]:+.4f}) -> "
          f"{'pass' if a['passed'] else 'fail'} | {time.time() - t0:.0f}s", flush=True)
    b = check_b(ref, cand, masks, patients, args.root)
    switch = a["passed"] and b["passed"]
    verdict = (f"switch {ref_dir.name} to {cand_dir.name}" if switch
               else f"keep {ref_dir.name}; no clear difference")

    text = (f"{verdict}. A (no bias, paired patient bootstrap): {cand_dir.name} {a['candidate_mIoU']:.4f} vs "
            f"{ref_dir.name} {a['reference_mIoU']:.4f}, Δ {da['delta']:+.4f} "
            f"({da['ci95'][0]:+.4f} to {da['ci95'][1]:+.4f}) {'pass' if a['passed'] else 'fail'}; "
            f"B (pools re-selected on half the patients, scored on the other half, {REPEATS} halves): "
            f"gain {b['gain_mean']:+.4f} ± {b['gain_sd']:.4f}, ahead in {b['candidate_ahead']}/{REPEATS} "
            f"{'pass' if b['passed'] else 'fail'}")
    decision = {"tag": args.tag, "reference": str(ref_dir), "candidate": str(cand_dir), "switch": switch,
                "dry_run": args.dry_run, "verdict": verdict, "A": a, "B": b,
                "reference_members": members_str(ref), "candidate_members": members_str(cand),
                "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    names = ["Other", "Invasive", "In situ", "Normal"]
    lines = [f"# Final model decision ({args.tag})", "", f"**{verdict}**", "",
             f"- Reference {ref_dir.name}: {members_str(ref)}; bias {ref['bias']}",
             f"- Candidate {cand_dir.name}: {members_str(cand)}; bias {cand['bias']}", "",
             "## A. Like for like: both without class bias, paired patient bootstrap", "",
             "| | mIoU | " + " | ".join(f"IoU {n}" for n in names) + " |", "|---|--:|" + "--:|" * 4,
             f"| {ref_dir.name} | {a['reference_mIoU']:.4f} | " + " | ".join(f"{v:.3f}" for v in a["reference_IoU"]) + " |",
             f"| {cand_dir.name} | {a['candidate_mIoU']:.4f} | " + " | ".join(f"{v:.3f}" for v in a["candidate_IoU"]) + " |",
             "", "| Metric | Δ (candidate − reference) | 95% CI |", "|---|--:|--:|"]
    for k, lab in zip(["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3"], ["mIoU"] + [f"IoU {n}" for n in names]):
        d = a["delta"][k]
        lines.append(f"| {lab} | {d['delta']:+.4f} | {d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f} |")
    lines += ["", f"Passes when the mIoU CI excludes 0: **{'pass' if a['passed'] else 'fail'}**", "",
              "## B. Members re-selected on half the patients, scored on the other half", "",
              f"Pools: reference {b['pools']['reference']} candidates, candidate {b['pools']['candidate']}; "
              f"{REPEATS} halves, pixels subsampled {SUB}x, no bias.", "",
              f"- Reference pool on B: {b['reference_B']:.4f}; candidate pool on B: {b['candidate_B']:.4f}",
              f"- Gain {b['gain_mean']:+.4f} ± {b['gain_sd']:.4f}; candidate ahead in {b['candidate_ahead']} of {REPEATS}",
              "", f"Passes when the mean gain is above 0: **{'pass' if b['passed'] else 'fail'}**", ""]
    (out / "decision.json").write_text(json.dumps(decision, indent=1))
    (out / "report.md").write_text("\n".join(lines))
    print(f"[decide] {text}", flush=True)

    if args.dry_run:
        print("[decide] dry run: nothing changed", flush=True)
        return
    import plan

    plan.Ctx().log(f"{args.tag}_final", text)
    if switch:
        backup = publish(ref_dir, cand_dir, args.tag)
        print(f"[decide] {ref_dir} <- {cand_dir}; the previous one is in {backup}", flush=True)


if __name__ == "__main__":
    main()
