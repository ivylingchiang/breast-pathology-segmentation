"""Collect finished runs into a leaderboard.

Usage:
    python scripts/summarize.py [--root outputs]

Reads <root>/*/summary.json and <root>/runner_state.json, writes
    <root>/runs.csv          one row per run
    <root>/LEADERBOARD.md    ranked by stable mIoU, plus the current ensemble
"""
import argparse
import csv
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLS = ["Other", "Invasive", "In situ", "Normal"]


def collect(root):
    rows = []
    for p in sorted(Path(root).glob("*/summary.json")):
        s = json.loads(p.read_text())
        rows.append(s)
    return rows


def write(root):
    root = Path(root)
    rows = collect(root)
    state_path = root / "runner_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    fields = ["name", "stage", "priority", "stable_mIoU", "best_mIoU", "best_epoch", "last_mIoU"] + \
        [f"stable_IoU_{c}" for c in range(4)] + ["epochs", "sec_per_epoch", "train_minutes", "peak_mem_gb",
                                                  "device", "git_commit"]
    with open(root / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    rows.sort(key=lambda r: r.get("stable_mIoU") or -1, reverse=True)
    lines = [f"# Leaderboard (Validation)", "", f"Updated {time.strftime('%Y-%m-%d %H:%M')}. "
             "Sorted by stable mIoU (mean of the last 20% of evaluations, EMA weights when on).", ""]
    ens = root / "final" / "ensemble.json"
    if ens.exists():
        e = json.loads(ens.read_text())
        v = e.get("validation", {})
        members = ", ".join(f"{m['run']}:{m['mode']}" for m in e["members"])
        lines += ["## Current ensemble", "",
                  f"mIoU **{v.get('mIoU', float('nan')):.4f}** | " +
                  " | ".join(f"{CLS[c]} {v.get(f'IoU_{c}', float('nan')):.3f}" for c in range(4)),
                  "", f"Members: {members}. Bias {e['bias']} "
                  f"({'kept' if e.get('bias_kept') else 'dropped'}; held-out gain "
                  f"{e['honest_bias_gain']['mean']:+.4f}).", ""]
    lines += ["## Runs", "",
              "| # | Run | Stage | Prio | Stable mIoU | Best mIoU (ep) | " + " | ".join(CLS) + " | Min |",
              "|--:|-----|--:|---|--:|--:|" + "--:|" * 4 + "--:|"]
    for i, r in enumerate(rows, 1):
        lines.append(
            f"| {i} | {r['name']} | {r.get('stage') or ''} | {r.get('priority') or ''} | "
            f"{r.get('stable_mIoU') or 0:.4f} | {r.get('best_mIoU') or 0:.4f} ({r.get('best_epoch')}) | " +
            " | ".join(f"{r.get(f'stable_IoU_{c}') or 0:.3f}" for c in range(4)) +
            f" | {r.get('train_minutes') or ''} |")
    bad = {k: v for k, v in state.items() if v.get("status") not in ("done", None)}
    if bad:
        lines += ["", "## Not finished", "", "| Run | Status | Attempts | Last exit |", "|---|---|--:|--:|"]
        for k, v in sorted(bad.items()):
            lines.append(f"| {k} | {v.get('status')} | {v.get('attempts', 0)} | {v.get('last_exit')} |")
    (root / "LEADERBOARD.md").write_text("\n".join(lines) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT / "outputs"))
    args = parser.parse_args()
    rows = write(args.root)
    print(f"{len(rows)} finished runs -> {Path(args.root) / 'LEADERBOARD.md'}")


if __name__ == "__main__":
    main()
