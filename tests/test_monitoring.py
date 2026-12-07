"""Tests for the time-aware monitoring / training diagnostic visualizations:
training_curve and model_monitor.
"""

import numpy as np
import pandas as pd

from classgraphic.viz import model_monitor, training_curve


def test_training_curve_with_validation():
    train = [0.9, 0.7, 0.5, 0.4, 0.35, 0.33]
    val = [0.95, 0.8, 0.6, 0.5, 0.5, 0.55]
    fig = training_curve(train, val_loss=val)
    assert fig is not None
    names = [t.name for t in fig.data]
    assert "Training" in names
    assert "Validation" in names
    assert "Epoch" in fig.layout.xaxis.title.text


def test_training_curve_only_train():
    train = [0.9, 0.7, 0.5, 0.4]
    fig = training_curve(train)
    names = [t.name for t in fig.data]
    assert names == ["Training"]


def test_training_curve_dict():
    train = [0.9, 0.7, 0.5]
    val = [0.95, 0.8, 0.6]
    fig = training_curve({"train": train, "val_loss": val})
    names = [t.name for t in fig.data]
    assert names == ["Training", "Validation"]


def test_training_curve_with_metrics():
    m1 = {"name": "auc", "train": [0.5, 0.7], "val": [0.5, 0.6]}
    m2 = {"name": "f1", "train": [0.4, 0.6], "val": None}
    fig = training_curve([0.5, 0.5], val_loss=None, metrics=[m1, m2])
    names = [t.name for t in fig.data]
    assert "auc (train)" in names
    assert "auc (val)" in names
    assert "f1 (train)" in names


def test_training_curve_length_mismatch_raises():
    try:
        training_curve([0.1, 0.2], val_loss=[0.1, 0.2, 0.3])
    except ValueError:
        return
    raise AssertionError("expected ValueError on length mismatch")


def test_model_monitor_auc():
    y = np.array([0, 1] * 40)
    y_pred = np.array([0, 0, 1, 1] * 20)
    y_score = np.random.RandomState(0).rand(80)
    fig = model_monitor(y, y_pred, y_score, score="auc", window=5)
    assert fig is not None
    assert "auc" in fig.layout.title.text
    assert fig.layout.yaxis.title.text == "AUC"


def test_model_monitor_f1():
    y = np.array([0, 1] * 40)
    y_pred = np.array([0, 0, 1, 1] * 20)
    fig = model_monitor(y, y_pred, None, score="f1", window=10)
    assert fig.layout.yaxis.title.text == "F1"


def test_model_monitor_reference_band():
    y = np.array([0, 1] * 40)
    y_pred = np.array([0, 0, 1, 1] * 20)
    y_score = np.random.RandomState(1).rand(80)
    fig = model_monitor(y, y_pred, y_score, score="auc", window=10, reference=(30, 70))
    assert len(fig.layout.shapes) == 1


def test_model_monitor_n_bins():
    y = pd.Series(np.array([0, 1] * 20))
    y_pred = pd.Series(np.array([0, 0, 1, 1] * 10))
    fig = model_monitor(y, y_pred, None, score="f1", n_bins=4)
    assert fig is not None


def test_model_monitor_bad_score():
    y = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 0])
    try:
        model_monitor(y, y_pred, None, score="not_a_metric")
    except ValueError:
        return
    raise AssertionError("expected ValueError on bad score")
