"""Keep one self-contained selected checkpoint locally, outside Git."""
import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads((ROOT / "results/all_models.json").read_text())
    candidates = [r for r in rows if r["family"] == "optimization" or r["run"] == "T2_class_weighted_context"]
    best = max(candidates, key=lambda r: r["miou"])
    base = args.source.resolve() / "runs"
    checkpoint = (base / "fusion_optimization_v1/exports" / best["run"] / "best.pt"
                  if best["family"] == "optimization" else base / best["run"] / "best.pt")
    sha = digest(checkpoint)
    assert sha == best["checkpoint_sha256"]
    target = ROOT / "local_artifacts/checkpoints/selected_model.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or digest(target) != sha:
        shutil.copy2(checkpoint, target)
    assert digest(target) == sha
    record = {"selected_on": "Official Validation pooled mIoU; no Test evaluation", "run": best["run"],
              "frozen_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(), "miou": best["miou"],
              "macro_dice": best["macro_dice"], "parameters": best["parameters"], "source_checkpoint": str(checkpoint),
              "local_checkpoint": str(target.relative_to(ROOT)), "checkpoint_sha256": sha, "bytes": target.stat().st_size,
              "config": f"results/records/{best['run']}/config.json", "self_contained": True,
              "weights_uploaded_to_git": False, "test_evaluated": False}
    (ROOT / "results/selected_model.json").write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
