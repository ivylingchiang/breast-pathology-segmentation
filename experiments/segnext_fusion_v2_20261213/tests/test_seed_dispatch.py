import pytest
import json
import sys

from tigerseg.run_seed_comparison import combine


def test_seed_comparison_pairs_matching_seeds_and_never_uses_test():
    first = dict(seeds=[42,43,44], test_evaluated=False, miou=dict(mean=.5), records=[dict(seed=s,miou=.5) for s in [42,43,44]])
    second = dict(seeds=[42,43,44], test_evaluated=False, miou=dict(mean=.52), records=[dict(seed=s,miou=.52) for s in [44,42,43]])
    result = combine(first, second)
    assert result["mean_difference_percentage_points"] == pytest.approx(2.)
    assert all(r["s2_minus_s0_percentage_points"] == pytest.approx(2.) for r in result["paired_seed_differences"])
    with pytest.raises(RuntimeError):
        combine(first, dict(second,test_evaluated=True))


def test_dispatch_runs_both_recipes_directly_and_writes_comparison(tmp_path, monkeypatch):
    from tigerseg import run_seed_comparison as module
    monkeypatch.setattr(module, "PROJECT", tmp_path)
    monkeypatch.setattr(module, "preflight", lambda: [])
    called = []
    def execute(command, **kwargs):
        assert "tigerseg.run_seeds" in command and "--resume" in command and "--reconstruct" in command
        name = module.RECIPES[len(called)]; called.append(name)
        score = .5 if len(called)==1 else .52
        summary = dict(seeds=module.SEEDS, test_evaluated=False, miou=dict(mean=score),
                       records=[dict(seed=s,miou=score) for s in module.SEEDS])
        (tmp_path / "runs" / f"comparison_seeds_{name}.summary.json").write_text(json.dumps(summary))
    monkeypatch.setattr(module.subprocess, "run", execute)
    monkeypatch.setattr(sys, "argv", ["dispatcher", "--job-id", "test_dispatch"])
    module.main()
    state = json.loads((tmp_path/"runs/test_dispatch.status.json").read_text())
    assert called == module.RECIPES
    assert state["state"] == "complete" and not state["test_evaluated"]
