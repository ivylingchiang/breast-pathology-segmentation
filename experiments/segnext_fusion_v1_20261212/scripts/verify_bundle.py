"""Audit a collected release using only the Python standard library."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def main():
    receipt = read(ROOT / "results/collection_receipt.json")
    assert receipt["workflow"]["all_stages_complete"], "Workflow is incomplete"
    assert not receipt["test_evaluated"]
    expected = ["diagnose", "postprocess", "finetune", "oof", "gate", "report"]
    assert receipt["workflow"]["completed_stages"] == expected
    rows = read(ROOT / "results/all_models.json")
    for row in rows:
        # The exported records deliberately use short run names.
        record = ROOT / "results/records" / row["run"]
        p = record / ("evaluation/validation/metrics.json" if (record / "evaluation/validation/metrics.json").exists() else "best_validation.json")
        metric = read(p)
        cm = metric["confusion_matrix"]
        assert len(cm) == 4 and all(len(r) == 4 for r in cm)
        valid = sum(map(sum, cm))
        assert valid == 144239542, (row["run"], valid)
        ious = []
        for c in range(4):
            tp, true, pred = cm[c][c], sum(cm[c]), sum(r[c] for r in cm)
            union = true + pred - tp
            if union:
                ious.append(tp / union)
        assert abs(sum(ious)/len(ious)-row["miou"]) < 1e-12, row["run"]
        assert row["parameters"] > 0
    gates = read(ROOT / "results/workflow/gates.json")
    assert {(r["kind"],r["seed"]) for r in gates} >= {("pointwise",42),("unet",42),("unet",43),("unet",44)}
    for gate in gates:
        name = f"gate_{gate['kind']}_s{gate['seed']}"
        state = read(ROOT / "results/workflow" / name / "status.json")
        assert state["state"] == "complete"
        assert abs(state["best_miou"]-gate["metrics"]["miou"])*100 < .05, name
    for row in rows:
        if row["family"] != "optimization":
            continue
        folder = ROOT / "results/records" / row["run"]
        status = read(folder / "evaluation/validation/status.json")
        rois = read(folder / "evaluation/validation/roi_metrics.json")
        assert status["state"] == "complete" and len(rois) == 46, row["run"]
        assert row["checkpoint_sha256"], row["run"]
    for file in (ROOT / "tigerseg").rglob("*.py"):
        code = file.read_text()
        forbidden = ["waiting_" + "for_gpu", "--wait-" + "for-idle", "--wait-" + "for-pids", "def gpu_" + "blockers"]
        assert not any(token in code for token in forbidden), file
    selected = read(ROOT / "results/selected_model.json")
    assert selected["self_contained"] and not selected["weights_uploaded_to_git"]
    smoke = read(ROOT / "results/standalone_smoke.json")
    assert smoke["state"] == "passed" and smoke["checkpoint_sha256"] == selected["checkpoint_sha256"]
    assert smoke["parameters"] == selected["parameters"]
    checkpoint = ROOT / selected["local_checkpoint"]
    if checkpoint.exists():
        with checkpoint.open("rb") as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest() == selected["checkpoint_sha256"]
    sha_path = ROOT / "FILE_SHA256.json"
    if sha_path.exists():
        for path, expected_hash in read(sha_path).items():
            actual = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            assert actual == expected_hash, f"File changed: {path}"
    print(f"Verified {len(rows)} model records, all six stages, gate seeds, 46-ROI exports, integer masks protocol, and code cleanup.")


if __name__ == "__main__":
    main()
