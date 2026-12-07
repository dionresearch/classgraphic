"""Tests for classgraphic.viz.diagnostic: model diagnostic visualizations."""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from classgraphic.viz.performance import roc, cumulative_gains, lift, calibration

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


# --- roc -------------------------------------------------------------------


def test_roc_multiclass(iris_model):
    model = iris_model["model"]
    fig = roc(model, iris_model["y_test"], iris_model["y_score"])
    assert fig is not None
    assert "ROC Curve" in fig.layout.title.text
    assert len(fig.data) == 3  # one trace per class


def test_roc_reference_line(iris_model):
    model = iris_model["model"]
    fig = roc(model, iris_model["y_test"], iris_model["y_score"])
    # the diagonal "random" threshold line
    assert any(s.type == "line" for s in fig.layout.shapes)


def test_roc_binary():
    X = np.array([[0.0], [0.1], [0.9], [0.8], [0.4], [0.6], [0.3], [0.35]])
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    model = LogisticRegression().fit(X, y)
    y_probs = model.predict_proba(X)[:, 1]
    fig = roc(model, y, y_probs)
    assert fig is not None
    assert "ROC Curve" in fig.layout.title.text
    assert "AUC" in fig.layout.title.text


# --- cumulative_gains ------------------------------------------------------


def test_cumulative_gains_multiclass(iris_model):
    model = iris_model["model"]
    fig = cumulative_gains(model, iris_model["y_test"], iris_model["y_score"][:, 1])
    assert fig is not None
    assert "Cumulative Gains" in fig.layout.title.text
    assert len(fig.data) == 1
    # ends above the diagonal (model is better than random)
    assert fig.data[0].y[-1] > 0.9


def test_cumulative_gains_reference_line(iris_model):
    model = iris_model["model"]
    fig = cumulative_gains(model, iris_model["y_test"], iris_model["y_score"][:, 1])
    assert any(s.type == "line" for s in fig.layout.shapes)


def test_cumulative_gains_binary():
    X = np.array([[0.0], [0.1], [0.9], [0.8], [0.4], [0.6], [0.3], [0.35]])
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    model = LogisticRegression().fit(X, y)
    y_probs = model.predict_proba(X)[:, 1]
    fig = cumulative_gains(model, y, y_probs)
    assert fig is not None
    assert "Cumulative Gains" in fig.layout.title.text


def test_cumulative_gains_multiclass_2d(iris_model):
    model = iris_model["model"]
    # passing the full 2D probabilities should work too
    fig = cumulative_gains(model, iris_model["y_test"], iris_model["y_score"])
    assert fig is not None
    assert "Cumulative Gains" in fig.layout.title.text


# --- lift -------------------------------------------------------------------


def test_lift_multiclass(iris_model):
    model = iris_model["model"]
    fig = lift(model, iris_model["y_test"], iris_model["y_score"][:, 1])
    assert fig is not None
    assert "Lift" in fig.layout.title.text
    assert len(fig.data) == 1


def test_lift_reference_line(iris_model):
    model = iris_model["model"]
    fig = lift(model, iris_model["y_test"], iris_model["y_score"][:, 1])
    assert any(h.y0 == 1 for h in fig.layout.shapes)


def test_lift_binary():
    X = np.array([[0.0], [0.1], [0.9], [0.8], [0.4], [0.6], [0.3], [0.35]])
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    model = LogisticRegression().fit(X, y)
    y_probs = model.predict_proba(X)[:, 1]
    fig = lift(model, y, y_probs)
    assert fig is not None
    assert "Lift" in fig.layout.title.text
    # best model: lift starts high
    assert fig.data[0].y[0] > 1


def test_cumulative_gains_no_positive_labels():
    model = LogisticRegression()
    with pytest.raises(ValueError):
        cumulative_gains(model, np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))


def test_lift_no_positive_labels():
    model = LogisticRegression()
    with pytest.raises(ValueError):
        lift(model, np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))


# --- calibration -----------------------------------------------------------


def test_calibration_multiclass(iris_model):
    model = iris_model["model"]
    fig = calibration(model, iris_model["y_test"], iris_model["y_score"])
    assert fig is not None
    assert "Calibration" in fig.layout.title.text
    assert len(fig.data) == 2  # model + perfect-diagonal


def test_calibration_binary():
    X = np.array([[0.0], [0.1], [0.9], [0.8], [0.4], [0.6], [0.3], [0.35]])
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    model = LogisticRegression().fit(X, y)
    y_probs = model.predict_proba(X)[:, 1]
    fig = calibration(model, y, y_probs)
    assert fig is not None
    assert "Calibration" in fig.layout.title.text


def test_calibration_no_positive_labels():
    model = LogisticRegression()
    with pytest.raises(ValueError):
        calibration(model, np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
