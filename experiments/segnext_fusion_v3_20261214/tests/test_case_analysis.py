import numpy as np

from tigerseg.analyze_cases import matrix, label_boundary_band, seam_band


def test_case_confusion_ignores_unknown_and_respects_subregion():
    truth = np.array([[0, 1, 255], [2, 3, 2]], dtype=np.uint8)
    pred = np.array([[1, 1, 255], [1, 0, 2]], dtype=np.uint8)
    expected = np.array([[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0], [1, 0, 0, 0]])
    assert np.array_equal(matrix(truth, pred), expected)
    selected = np.array([[False, False, False], [True, False, True]])
    assert matrix(truth, pred, selected)[2].tolist() == [0, 1, 1, 0]


def test_boundary_band_includes_transitions_ignore_and_outer_edge():
    truth = np.zeros((25, 25), dtype=np.uint8)
    truth[:, 12:] = 1
    truth[6, 6] = 255
    band = label_boundary_band(truth, radius=1)
    assert band.shape == truth.shape
    assert band[:, 10:14].all()
    assert band[5:8, 5:8].all()
    assert band[0].all() and band[-1].all()
    assert not band[18, 6]


def test_seams_are_internal_grid_lines_only():
    assert not seam_band((64, 64)).any()
    band = seam_band((1100, 1100), radius=1)
    assert band[511:514].all() and band[:, 1023:1026].all()
    assert not band[0, 0] and not band[1099, 1099]
