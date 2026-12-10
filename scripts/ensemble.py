"""Build an ensemble on Validation, or apply a saved one to a split.

Build (Validation only):
    python scripts/ensemble.py build --candidates RUN:MODE [RUN:MODE ...] [--max-members 5] [--out outputs/final]
    Each candidate needs outputs/<RUN>/probs_validation_<MODE>.npy (predict.py --save-probs).
    1. Greedy forward selection: start from the best single candidate and keep
       adding the one that raises mIoU most (equal-weight average of softmax).
    2. Class bias: add per-class offsets b_c to log-probabilities (b_0 = 0),
       found by coordinate descent to maximise mIoU.
    3. Honest estimate of the bias gain: 20 random patient halves; fit on one
       half, measure the gain on the other.
    Writes <out>/ensemble.json, metrics_validation.json, pred_validation/*.png.

Apply:
    python scripts/ensemble.py apply --ensemble outputs/final/ensemble.json --split validation
    python scripts/ensemble.py apply --ensemble outputs/final/ensemble.json --split test --final
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.data import NUM_CLASSES, PatchDataset  # noqa: E402
from src.infer import (load_checkpoint, load_masks, per_patch_cm, predict_split, report,  # noqa: E402
                       write_pngs)
from src.metrics import format_metrics, metrics_from_cm  # noqa: E402

DATA_ROOT = ROOT / "data" / "TIGER_4class_student"
SUB = 2  # pixel subsampling for the selection and bias searches


def miou_from(pred, masks):
    """pred, masks: uint8 arrays of equal shape; masks may contain 255."""
    keep = masks != 255
    idx = masks[keep].astype(np.int64) * NUM_CLASSES + pred[keep]
    cm = np.bincount(idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)
    return metrics_from_cm(cm)["mIoU"]


def log_avg(prob_list):
    p = np.zeros(prob_list[0].shape, dtype=np.float32)
    for q in prob_list:
        p += q.astype(np.float32)
    return np.log(p / (255.0 * len(prob_list)) + 1e-6)


def decide(logp, bias):
    return (logp + np.asarray(bias, dtype=np.float32)[None, :, None, None]).argmax(1).astype(np.uint8)


def fit_bias(logp, masks, grid=np.arange(-1.5, 1.51, 0.25), rounds=2):
    bias = np.zeros(NUM_CLASSES, dtype=np.float32)
    best = miou_from(decide(logp, bias), masks)
    for _ in range(rounds):
        for c in range(1, NUM_CLASSES):
            for v in grid:
                trial = bias.copy()
                trial[c] = v
                s = miou_from(decide(logp, trial), masks)
                if s > best + 1e-6:
                    best, bias = s, trial
    return bias, best


def build(args):
    t0 = time.time()
    masks_full, _ = load_masks(DATA_ROOT, "validation")
    masks = np.asarray(masks_full[:, ::SUB, ::SUB])
    cands = {}
    for spec in args.candidates:
        run, mode = spec.split(":") if ":" in spec else (spec, "tta")
        path = Path(args.root) / run / f"probs_validation_{mode}.npy"
        if not path.exists():
            print(f"skip {spec}: {path} missing")
            continue
        cands[f"{run}:{mode}"] = np.load(path, mmap_mode="r")[:, :, ::SUB, ::SUB].copy()
    if not cands:
        sys.exit("no candidates with saved probabilities")

    single = {k: miou_from(decide(log_avg([v]), np.zeros(4)), masks) for k, v in cands.items()}
    order = sorted(single, key=single.get, reverse=True)
    members, best = [order[0]], single[order[0]]
    print("single models:", {k: round(v, 4) for k, v in single.items()})
    while len(members) < args.max_members:
        trials = {}
        for k in order:
            if k in members:
                continue
            trials[k] = miou_from(decide(log_avg([cands[m] for m in members + [k]]), np.zeros(4)), masks)
        if not trials:
            break
        k = max(trials, key=trials.get)
        if trials[k] <= best + 1e-4:
            break
        members.append(k)
        best = trials[k]
        print(f"+ {k}: mIoU {best:.4f}")

    logp = log_avg([cands[m] for m in members])
    bias, biased = fit_bias(logp, masks) if not args.no_bias else (np.zeros(NUM_CLASSES, np.float32), best)
    print(f"bias {bias.tolist()} -> mIoU {biased:.4f} (subsampled)")

    # Honest bias gain: fit on half the patients, score on the other half.
    ds = PatchDataset(DATA_ROOT, "validation")
    patients = np.array(ds.patients)
    uniq = np.array(sorted(set(ds.patients)))
    rng = np.random.default_rng(0)
    gains = []
    if not args.no_bias:
        for _ in range(args.honest_repeats):
            half = rng.permutation(uniq)[: len(uniq) // 2]
            a = np.isin(patients, half)
            b_fit, _ = fit_bias(logp[a], masks[a])
            gains.append(miou_from(decide(logp[~a], b_fit), masks[~a]) - miou_from(decide(logp[~a], np.zeros(4)),
                                                                                    masks[~a]))
    del cands, logp

    # Keep the bias only if it also helps on held-out patients.
    fitted_bias = [float(b) for b in bias]
    bias_kept = bool(gains) and float(np.mean(gains)) > 0
    if not bias_kept:
        bias = np.zeros(NUM_CLASSES, dtype=np.float32)
    print(f"bias {'kept' if bias_kept else 'dropped'} (held-out gain "
          f"{np.mean(gains) if gains else 0:+.4f})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = {"members": [{"run": m.split(":")[0], "mode": m.split(":")[1],
                         "weights": weights_file(args.root, *m.split(":"))} for m in members],
            "bias": [float(b) for b in bias],
            "fitted_bias": fitted_bias,
            "bias_kept": bias_kept,
            "single_mIoU_subsampled": single,
            "honest_bias_gain": {"mean": float(np.mean(gains)) if gains else 0.0,
                                 "std": float(np.std(gains)) if gains else 0.0, "repeats": len(gains)},
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "ensemble.json").write_text(json.dumps(spec, indent=2))
    res = apply(out / "ensemble.json", "validation", out, save_png=not args.no_png, root=args.root,
                weights_root=args.weights_root)
    spec["validation"] = {k: v for k, v in res.items() if k != "confusion_matrix"}
    (out / "ensemble.json").write_text(json.dumps(spec, indent=2))
    print(f"ensemble of {len(members)} | honest bias gain {spec['honest_bias_gain']['mean']:+.4f} "
          f"± {spec['honest_bias_gain']['std']:.4f} | {time.time() - t0:.0f}s")


def weights_file(root, run, mode):
    """File name of the weights the saved Validation probabilities came from (best.pt or final.pt)."""
    p = Path(root) / run / f"metrics_validation_{mode}.json"
    if p.exists():
        w = json.loads(p.read_text()).get("weights")
        if w:
            return Path(w).name
    return "best.pt"


def member_probs(member, split, root, weights_root):
    path = Path(root) / member["run"] / f"probs_{split}_{member['mode']}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    from train import pick_device

    device = pick_device()
    model, cfg = load_checkpoint(Path(weights_root) / member["run"] / member.get("weights", "best.pt"), device)
    return predict_split(model, cfg, split, device, member["mode"])


def ensemble_probs(spec, split, root, weights_root, chunk=64):
    """Average the members' uint8 probabilities, (N, C, H, W) uint8."""
    probs = [member_probs(m, split, root, weights_root) for m in spec["members"]]
    n = probs[0].shape[0]
    out = np.zeros(probs[0].shape, dtype=np.uint8)
    for i in range(0, n, chunk):
        acc = sum(p[i:i + chunk].astype(np.float32) for p in probs) / len(probs)
        out[i:i + chunk] = np.round(acc).astype(np.uint8)
    return out


def apply(spec_path, split, out_dir, save_png=True, chunk=64, root=ROOT / "outputs", weights_root=ROOT / "weights"):
    spec = json.loads(Path(spec_path).read_text())
    probs = ensemble_probs(spec, split, root, weights_root)
    bias = np.array(spec["bias"], dtype=np.float32)
    pred = np.zeros((probs.shape[0],) + probs.shape[2:], dtype=np.uint8)
    for i in range(0, len(pred), chunk):
        pred[i:i + chunk] = decide(np.log(probs[i:i + chunk].astype(np.float32) / 255.0 + 1e-6), bias)
    masks, _ = load_masks(DATA_ROOT, split)
    res = report(per_patch_cm(pred, masks), DATA_ROOT, split)
    res["split"] = split
    out_dir = Path(out_dir)
    (out_dir / f"metrics_{split}.json").write_text(json.dumps(res, indent=2))
    if save_png:
        write_pngs(pred, DATA_ROOT, split, out_dir / f"pred_{split}")
    print(f"[ensemble] {split}: {format_metrics(res)}")
    return res


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--candidates", nargs="+", required=True)
    b.add_argument("--max-members", type=int, default=5)
    b.add_argument("--no-bias", action="store_true")
    b.add_argument("--honest-repeats", type=int, default=20)
    b.add_argument("--no-png", action="store_true")
    b.add_argument("--out", default=str(ROOT / "outputs" / "final"))
    b.add_argument("--root", default=str(ROOT / "outputs"), help="where outputs/<run>/probs_* live")
    b.add_argument("--weights-root", default=str(ROOT / "weights"))
    a = sub.add_parser("apply")
    a.add_argument("--ensemble", default=str(ROOT / "outputs" / "final" / "ensemble.json"))
    a.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    a.add_argument("--out", default=None)
    a.add_argument("--final", action="store_true")
    a.add_argument("--root", default=str(ROOT / "outputs"))
    a.add_argument("--weights-root", default=str(ROOT / "weights"))
    args = parser.parse_args()
    if args.cmd == "build":
        build(args)
    else:
        if args.split == "test" and not args.final:
            sys.exit("Refusing to touch Test without --final.")
        apply(args.ensemble, args.split, args.out or Path(args.ensemble).parent, root=args.root,
              weights_root=args.weights_root)


if __name__ == "__main__":
    main()
