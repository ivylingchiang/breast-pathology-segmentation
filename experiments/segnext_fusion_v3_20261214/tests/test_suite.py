import json
import sys

from tigerseg import run_suite


def test_selected_completed_runs_are_compared_without_retraining(tmp_path, monkeypatch):
    configs = {}
    for name, score in [("x", 0.4), ("y", 0.6)]:
        config = {"run_name": name, "output_root": str(tmp_path / "runs")}
        configs[f"configs/{name}.yaml"] = config
        run = tmp_path / "runs" / name
        run.mkdir(parents=True)
        (run / "config.json").write_text(json.dumps(dict(config, overfit=0)))
        (run / "status.json").write_text(json.dumps({"state": "complete"}))
        (run / "best_validation.json").write_text(json.dumps({"miou": score, "macro_dice": score, "per_class": {}}))
    monkeypatch.setattr(run_suite, "read_config", lambda path: configs[path])

    def reject_training(*args, **kwargs):
        raise AssertionError("Completed runs must never launch training")

    monkeypatch.setattr(run_suite.subprocess, "run", reject_training)
    output = tmp_path / "comparison_extended.json"
    monkeypatch.setattr(sys, "argv", ["run_suite", "--resume", "--configs", "x", "y", "--comparison-output", str(output)])
    run_suite.main()
    assert [r["run_name"] for r in json.loads(output.read_text())] == ["x", "y"]
    status = json.loads(output.with_name("comparison_extended.status.json").read_text())
    assert status["state"] == "complete"
    assert status["selected_on_validation"]["run_name"] == "y"
