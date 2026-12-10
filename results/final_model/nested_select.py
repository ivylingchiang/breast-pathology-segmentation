"""How much does choosing ensemble members on Validation flatter ens_w2b and ens_w3? CPU only.

For 20 random patient halves (the same halves as the honest bias estimate in ensemble.py):
  1. on half A, greedy-select an ensemble from each pool exactly as `ensemble.py build` does
     (start from the best single candidate, add the one that raises mIoU most while it gains
     more than 1e-4, at most 5 members);
  2. score it on half B, without a bias and with a class bias fitted on A;
  3. score the published members of ens_w2b and ens_w3 on B too. They were chosen on all of
     Validation, B included, so their B score is in-sample.
Pools: the candidates each build actually saw (ensemble.json single_mIoU_subsampled).
Pixels are subsampled 4x in each direction (ensemble.py build uses 2x).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HOME = Path.home()
LIVE = HOME / "ML2026-Pathology-Segmentation" / "outputs"
sys.path.insert(0, str(HOME / "evalcheck2"))
sys.path.insert(0, str(HOME / "evalcheck2" / "scripts"))

import ensemble as E  # noqa: E402  (copy of the live scripts/ensemble.py)
from src.data import PatchDataset  # noqa: E402

SUB = 4
REPEATS = 20


def main():
    t0 = time.time()
    specs = {n: json.loads((LIVE / f"ens_{n}" / "ensemble.json").read_text()) for n in ("w2b", "w3")}
    pools = {n: list(s["single_mIoU_subsampled"]) for n, s in specs.items()}
    fixed = {n: [m["run"] + ":" + m["mode"] for m in s["members"]] for n, s in specs.items()}
    keys = sorted(set(pools["w2b"]) | set(pools["w3"]))
    masks_full, _ = E.load_masks(E.DATA_ROOT, "validation")
    masks = np.asarray(masks_full[:, ::SUB, ::SUB])
    cands = {}
    for k in keys:
        run, mode = k.split(":")
        cands[k] = np.load(LIVE / run / f"probs_validation_{mode}.npy", mmap_mode="r")[:, :, ::SUB, ::SUB].copy()
    print(f"loaded {len(cands)} candidates ({sum(v.nbytes for v in cands.values()) / 2**30:.1f} GiB) "
          f"in {time.time() - t0:.0f}s", file=sys.stderr, flush=True)

    def miou(pred, m):
        return E.miou_from(pred.astype(np.uint8), m)

    def select(pool, a, ma):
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
        return members, best

    def logp(members, idx):
        acc = sum(cands[k][idx].astype(np.float32) for k in members)
        return np.log(acc / (255.0 * len(members)) + 1e-6)

    def score(members, idx, m, bias=None):
        if bias is None:
            acc = sum(cands[k][idx].astype(np.uint16) for k in members)
            return miou(acc.argmax(1), m)
        return miou(E.decide(logp(members, idx), bias), m)

    ds = PatchDataset(E.DATA_ROOT, "validation")
    patients = np.array(ds.patients)
    uniq = np.array(sorted(set(ds.patients)))
    rng = np.random.default_rng(0)
    rows = []
    for r in range(REPEATS):
        half = rng.permutation(uniq)[: len(uniq) // 2]
        a = np.isin(patients, half)
        b = ~a
        ma, mb = masks[a], masks[b]
        row = {"repeat": r}
        for n in ("w2b", "w3"):
            members, a_score = select(pools[n], a, ma)
            bias, _ = E.fit_bias(logp(members, a), ma)
            row[n] = {"members": members, "A": a_score, "B": score(members, b, mb),
                      "B_biasA": score(members, b, mb, bias), "bias": [float(x) for x in bias],
                      "fixed_B": score(fixed[n], b, mb)}
        rows.append(row)
        print(f"repeat {r}: w2b pool B {row['w2b']['B']:.4f} ({len(row['w2b']['members'])} m) | "
              f"w3 pool B {row['w3']['B']:.4f} ({len(row['w3']['members'])} m) | "
              f"fixed B w2b {row['w2b']['fixed_B']:.4f} w3 {row['w3']['fixed_B']:.4f} | {time.time() - t0:.0f}s",
              file=sys.stderr, flush=True)

    out = {"sub": SUB, "repeats": REPEATS, "pools": {n: len(p) for n, p in pools.items()}, "fixed": fixed, "rows": rows}
    (HOME / "evalcheck2" / "results" / "nested_select.json").write_text(json.dumps(out, indent=1))

    def stat(x):
        x = np.asarray(x)
        return f"{x.mean():.4f} ± {x.std(ddof=1):.4f}"

    print("## Selection on half the patients, scored on the other half (20 halves, 4x subsampled)\n")
    print("| Pool | Selected on A, scored on A | Scored on B, no bias | Scored on B, bias fitted on A | "
          "Published members on B (in-sample) |")
    print("|---|--:|--:|--:|--:|")
    for n in ("w2b", "w3"):
        print(f"| {n} ({len(pools[n])} candidates) | {stat([x[n]['A'] for x in rows])} | "
              f"{stat([x[n]['B'] for x in rows])} | {stat([x[n]['B_biasA'] for x in rows])} | "
              f"{stat([x[n]['fixed_B'] for x in rows])} |")
    for key, label in (("B", "no bias"), ("B_biasA", "bias fitted on A"), ("fixed_B", "published members")):
        d = np.array([x["w3"][key] - x["w2b"][key] for x in rows])
        print(f"\nw3 − w2b on B, {label}: mean {d.mean():+.4f}, SD {d.std(ddof=1):.4f}, "
              f"w3 ahead in {int((d > 0).sum())} of {len(d)} halves")
    sizes = {n: np.bincount([len(x[n]["members"]) for x in rows], minlength=6)[1:].tolist() for n in ("w2b", "w3")}
    print(f"\nEnsemble sizes chosen on A (1..5 members): {sizes}")
    print(f"\n{time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
