import numpy as np
import pytest
import torch

from tigerseg.prob_ensemble import (
    blend_probabilities,
    nested_patient_cv_search,
    paired_patient_bootstrap,
    simplex_weight_grid,
)
from tigerseg.infer_roi import _sliding_starts


def test_blend_probabilities_linear_and_log():
    p1 = np.array([[[[0.8, 0.2]], [[0.1, 0.2]], [[0.05, 0.5]], [[0.05, 0.1]]]], dtype=np.float32)
    p2 = np.array([[[[0.6, 0.2]], [[0.2, 0.2]], [[0.10, 0.5]], [[0.10, 0.1]]]], dtype=np.float32)
    lin = blend_probabilities([p1, p2], [0.5, 0.5], mode="linear")
    log = blend_probabilities([p1, p2], [0.5, 0.5], mode="log")
    assert np.allclose(lin.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(log.sum(axis=1), 1.0, atol=1e-5)
    assert int(lin[0, :, 0, 0].argmax()) == 0
    assert int(log[0, :, 0, 1].argmax()) == 2


def test_nested_cv_and_patient_bootstrap():
    rng = np.random.default_rng(7)
    n, h, w = 20, 8, 8
    targets = rng.integers(0, 4, size=(n, h, w), dtype=np.int64)
    targets[:, :2, :] = 255
    pids = [f"p{i // 2}" for i in range(n)]  # 10 distinct patients, 2 patches each

    p_good = np.full((n, 4, h, w), 0.05, dtype=np.float32)
    p_weak = np.full((n, 4, h, w), 0.25, dtype=np.float32)
    for i in range(n):
        for c in range(4):
            p_good[i, c][targets[i] == c] = 0.85

    grid = [(m, wt) for m in ("linear", "log") for wt in simplex_weight_grid(2, step=0.5)]
    cv = nested_patient_cv_search([p_good, p_weak], targets, pids, grid, n_folds=5, random_splits=6, seed=7)
    assert len(cv["folds"]) == 5
    assert cv["oof_pooled"]["miou"] > 0.80
    assert len(cv["half_split_scores"]) == 6

    boot = paired_patient_bootstrap(p_good.argmax(1), p_weak.argmax(1), targets, pids, n_boot=100, seed=7)
    assert boot["delta_miou"] > 0.0
    assert boot["miou_ci"]["ci95_low"] <= boot["delta_miou"] <= boot["miou_ci"]["ci95_high"]


def test_sliding_starts_covers_edges():
    assert _sliding_starts(512, 512, 256) == [0]
    starts = _sliding_starts(1000, 512, 256)
    assert starts[0] == 0 and starts[-1] + 512 == 1000


def test_blend_argmax_chunked_supports_memmap_and_uint8(tmp_path):
    from tigerseg.prob_ensemble import blend_argmax_chunked

    rng = np.random.default_rng(11)
    p1 = rng.dirichlet(np.ones(4), size=(6, 8, 8)).transpose(0, 3, 1, 2).astype(np.float16)
    p2 = rng.dirichlet(np.ones(4), size=(6, 8, 8)).transpose(0, 3, 1, 2).astype(np.float16)
    f1, f2 = tmp_path / "p1.npy", tmp_path / "p2.npy"
    np.save(f1, p1); np.save(f2, p2)
    m1 = np.load(f1, mmap_mode="r")
    m2 = np.load(f2, mmap_mode="r")

    preds = blend_argmax_chunked([m1, m2], [0.5, 0.5], mode="linear", chunk_size=2)
    assert preds.dtype == torch.uint8 and preds.shape == (6, 8, 8)
    expected = ((p1.astype(np.float32) + p2.astype(np.float32)) * 0.5).argmax(axis=1)
    assert np.array_equal(preds.numpy(), expected)
