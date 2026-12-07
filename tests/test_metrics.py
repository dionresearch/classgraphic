"""Tests for classgraphic.metrics."""

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix

from classgraphic.metrics import (
    PROB_METRICS,
    SCALE_1P_METRICS,
    _brier,
    _confusion,
    _pr_auc,
    _pr_auc_from_pred,
    _pr_auc_from_prob,
    _roc_auc,
)

# --- module-level constants ------------------------------------------------


def test_prob_metrics_shape():
    # (key, label, callable, direction, min, max)
    assert PROB_METRICS.keys() == {
        "roc_auc",
        "pr_auc",
        "brier",
        "logloss",
    }
    for label, func, direction, vmin, vmax, ib, im, c, u in PROB_METRICS.values():
        assert callable(func)
        assert direction in ("higher is better", "lower is better")
        assert vmin <= vmax
        assert len(label) > 0


def test_scale_1p_metrics_display():
    expected = {
        "accuracy",
        "balanced accuracy",
        "f1",
        "f-beta",
        "false positive rate",
        "precision",
        "recall",
        "specificity",
        "Matthews coeff.",
        "Cohen's kappa",
    }
    assert set([val[0] for val in SCALE_1P_METRICS.values()]) == expected


def test_scale_1p_metrics_values():
    for key, entry in SCALE_1P_METRICS.items():
        metric_name, func, direction, low, high, ib, im, c, u = entry
        assert callable(func) or func is None
        assert direction in ("higher is better", "lower is better")
        assert high >= low


def test_prob_metrics_keys():
    expected = {
        "roc_auc",
        "pr_auc",
        "brier",
        "logloss",
    }
    assert set(PROB_METRICS.keys()) == expected


def test_prob_metrics_values():
    for key, entry in PROB_METRICS.items():
        metric_name, func, direction, low, high, ib, im, c, u = entry
        assert callable(func) or func is None
        assert direction in ("higher is better", "lower is better")
        assert high >= low


# --- helper functions ------------------------------------------------------


def test_brier_binary_2d():
    y_true = np.array([0, 1, 1, 0])
    y_prob = np.array([[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]])
    labels = np.array([0, 1])
    expected = np.mean((y_prob[:, 1] - (y_true == 1)) ** 2)
    assert _brier(y_true, y_prob, labels, "binary") == pytest.approx(expected)


def test_brier_1d():
    y_true = np.array([0, 1, 1, 0])
    y_prob = np.array([0.1, 0.9, 0.8, 0.2])
    labels = np.array([0, 1])
    assert _brier(y_true, y_prob, labels, "binary") == pytest.approx(0.025)


def test_brier_returns_float():
    y_true = np.array([0, 1, 1, 0])
    y_prob = np.array([0.1, 0.9, 0.8, 0.2])
    result = _brier(y_true, y_prob, np.array([0, 1]), "binary")
    assert isinstance(result, float)


def test_pr_auc_value():
    y_true = np.array([0, 0, 1, 1])
    y_scores = np.array([0.1, 0.4, 0.35, 0.8])
    labels = np.array([0, 1])
    result = _pr_auc(y_true, y_scores, labels, "binary")
    assert isinstance(result, float)


def test_pr_auc_from_prob_equals_pr_auc():
    y_true = np.array([0, 0, 1, 1])
    y_scores = np.array([0.1, 0.4, 0.35, 0.8])
    labels = np.array([0, 1])
    assert _pr_auc_from_prob(y_true, y_scores, labels, "binary") == _pr_auc(
        y_true, y_scores, labels, "binary"
    )


def test_pr_auc_from_pred_raises():
    with pytest.raises(NotImplementedError):
        _pr_auc_from_pred(
            np.array([0, 1]), np.array([0, 1]), np.array([0, 1]), "binary"
        )


def test_roc_auc_1d_binary():
    y_true = np.array([0, 0, 1, 1])
    y_scores = np.array([0.1, 0.4, 0.35, 0.8])
    labels = np.array([0, 1])
    result = _roc_auc(y_true, y_scores, labels, "binary")
    assert 0.0 <= result <= 1.0
    assert isinstance(result, float)


def test_roc_auc_2d_perfect():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_scores = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.85, 0.1, 0.05],
            [0.05, 0.85, 0.1],
            [0.1, 0.85, 0.05],
            [0.1, 0.1, 0.8],
            [0.05, 0.15, 0.8],
        ]
    )
    labels = np.array([0, 1, 2])
    assert _roc_auc(y_true, y_scores, labels, "binary") == pytest.approx(1.0)


def test_confusion_matrix_decompose():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    labels = np.array([0, 1])
    tn, fp, fn, tp = _confusion(y_true, y_pred, labels, "binary")
    # class 1 as the positive class
    assert tn == 1
    assert fp == 1
    assert fn == 0
    assert tp == 2
    # recomputed via sklearn
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    assert (tn, fp, fn, tp) == (
        cm[:-1, :-1].sum(),
        cm[:-1, -1].sum(),
        cm[-1, :-1].sum(),
        cm[-1, -1],
    )
