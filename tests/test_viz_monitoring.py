"""Tests for classgraphic.viz.monitoring: model monitoring / training diagnostics.
Covers model_monitor, training_curve (monitoring) plus view and missing.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from classgraphic.viz.monitoring import (
    missing,
    model_monitor,
    training_curve,
    view,
)

# --- fixtures --------------------------------------------------------------


@pytest.fixture
def iris_data():
    """Iris features (DataFrame) and target (Series)."""
    df = load_iris(as_frame=True).frame
    X = df.drop(columns=["target"])
    y = df["target"]
    return X, y


@pytest.fixture
def iris_model(iris_data):
    """A fitted multiclass LogisticRegression on iris."""
    X, y = iris_data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0
    )
    model = LogisticRegression().fit(X_train, y_train)
    return {
        "model": model,
        "X_test": X_test,
        "y": y_test,
        "y_test": y_test.values,
        "y_score": model.predict_proba(X_test),
    }


# --- training_curve --------------------------------------------------------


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


# --- model_monitor ---------------------------------------------------------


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


# --- view ------------------------------------------------------------------


def test_view_two_features(iris_data):
    X, y = iris_data
    # subset to 2 features for a scatter
    X2 = X.iloc[:, :2]
    fig = view(X2, y.values)
    assert fig is not None
    assert "Scatter view" in fig.layout.title.text


def test_view_with_prediction(iris_model):
    model = iris_model["model"]
    fig = view(
        iris_model["X_test"], iris_model["y_test"], model.predict(iris_model["X_test"])
    )
    assert fig is not None
    assert "Scatter view" in fig.layout.title.text


def test_view_extended(iris_data):
    X, y = iris_data
    fig, df = view(X.iloc[:, :2], y.values, extended=True)
    assert fig is not None
    assert isinstance(df, pd.DataFrame)


def test_view_series_input(iris_data):
    X, y = iris_data
    fig = view(X.iloc[:, :2], pd.Series(y.values))
    assert fig is not None


# --- missing ---------------------------------------------------------------


def test_missing_dataframe_with_values():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1.0, 2.0, 3.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = missing(df)
    assert fig is not None
    assert "Missing Data" in fig.layout.title.text
    assert "missing:" in fig.layout.title.text


def test_missing_dataframe_no_values():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    fig = missing(df)
    assert fig is not None
    assert "missing: 0" in fig.layout.title.text


def test_missing_numpy_array():
    X = np.array([[1.0, 2.0], [np.nan, 4.0]])
    with pytest.warns(UserWarning):
        fig = missing(X)
    assert fig is not None
    assert "missing: 1" in fig.layout.title.text


def test_missing_no_warning():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1.0, 2.0, 3.0]})
    fig = missing(df, warning=False)
    assert fig is not None
