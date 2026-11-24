import numpy as np
import pytest
from evaluation.polygon_metrics import ciou, mta, nratio, polis, polygon_iou

SQUARE = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float64)


def test_iou_identical_and_disjoint():
    assert polygon_iou(SQUARE, SQUARE) == pytest.approx(1.0)
    shifted = SQUARE + 100.0
    assert polygon_iou(SQUARE, shifted) == 0.0


def test_polis_identical_is_zero():
    assert polis(SQUARE, SQUARE) == pytest.approx(0.0)


def test_nratio():
    assert nratio(SQUARE, SQUARE) == pytest.approx(1.0)
    six = np.array([[0, 0], [5, 0], [10, 0], [10, 10], [0, 10], [0, 5]], dtype=np.float64)
    assert nratio(six, SQUARE) == pytest.approx(1.5)


def test_mta_identical_is_zero():
    assert mta(SQUARE, SQUARE) == pytest.approx(0.0, abs=1e-6)


def test_mta_rotated_square_is_45():
    # 绕原点旋转 45°：每条边的方向都改变 45°。
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    rot = np.array([[c, -s], [s, c]])
    rotated = SQUARE @ rot.T
    assert mta(rotated, SQUARE) == pytest.approx(45.0, abs=5.0)


def test_ciou_identical():
    iou, c_iou, ps = ciou([SQUARE], [SQUARE], [1.0], (100, 100))
    assert iou == pytest.approx(1.0)
    assert ps == pytest.approx(1.0)
    assert c_iou == pytest.approx(1.0)


def test_ciou_vertex_count_penalty():
    six = np.array([[0, 0], [5, 0], [10, 0], [10, 10], [0, 10], [0, 5]], dtype=np.float64)
    _, c_iou, ps = ciou([six], [SQUARE], [1.0], (100, 100))
    assert ps == pytest.approx(0.8)
    assert c_iou == pytest.approx(0.8, abs=1e-6)


def test_degenerate_prediction_does_not_raise():
    degenerate = np.array([[0, 0], [0, 0], [0, 0]], dtype=np.float64)
    assert polygon_iou(degenerate, SQUARE) == 0.0
    assert np.isfinite(polis(degenerate, SQUARE))


def test_self_intersecting_prediction_does_not_raise():
    bowtie = np.array([[0, 0], [10, 10], [10, 0], [0, 10]], dtype=np.float64)
    value = polygon_iou(bowtie, SQUARE)
    assert 0.0 <= value <= 1.0


def test_empty_prediction_is_finite():
    empty = np.empty((0, 2), dtype=np.float64)
    assert polygon_iou(empty, SQUARE) == 0.0
    assert polis(empty, SQUARE) == 0.0
    assert mta(empty, SQUARE) == 0.0


def test_nonfinite_prediction_is_finite():
    bad = np.array([[np.nan, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float64)
    assert polygon_iou(bad, SQUARE) == 0.0
    assert polis(bad, SQUARE) == 0.0
    assert mta(bad, SQUARE) == 0.0


def test_ciou_degenerate_prediction_is_finite():
    degenerate = np.array([[0, 0], [0, 0], [0, 0]], dtype=np.float64)
    iou, c_iou, ps = ciou([degenerate], [SQUARE], [1.0], (100, 100))
    assert np.isfinite([iou, c_iou, ps]).all()
