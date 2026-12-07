"""Tests for classgraphic.viz.diagnostic: model diagnostic visualizations."""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from classgraphic.viz.diagnostic import (
    class_error,
    det,
    feature_importance,
    precision_recall,
    threshold,
)
from classgraphic.viz import roc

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


# --- class_error -----------------------------------------------------------


def test_class_error(iris_model):
    model = iris_model["model"]
    fig = class_error(model, iris_model["y_test"], model.predict(iris_model["X_test"]))
    assert fig is not None
    assert "Classification Error" in fig.layout.title.text
    assert "Count of predicted classes" in fig.layout.xaxis.title.text


def test_class_error_reference_lines(iris_model):
    model = iris_model["model"]
    fig = class_error(model, iris_model["y_test"], model.predict(iris_model["X_test"]))
    assert len([s for s in fig.layout.shapes if s.type == "line"]) == 1


def test_class_error_normalized(iris_model):
    model = iris_model["model"]
    fig = class_error(
        model, iris_model["y_test"], model.predict(iris_model["X_test"]), normalize=True
    )
    assert "normalized" in fig.layout.title.text
    assert "Percentage" in fig.layout.xaxis.title.text
    # no reference line since all bars align at 100%
    assert len(fig.layout.shapes) == 0


def test_class_error_reference_false(iris_model):
    model = iris_model["model"]
    fig = class_error(
        model,
        iris_model["y_test"],
        model.predict(iris_model["X_test"]),
        reference=False,
    )
    assert len([s for s in fig.layout.shapes if s.type == "rect"]) == 0


# --- det -------------------------------------------------------------------


def test_det_binary():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 1])
    y_pred = np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.7, 0.3, 0.25, 0.75, 0.6])
    fig = det("Binary", y, y_pred)
    assert fig is not None
    assert "DET Curve" in fig.layout.title.text
    # custom probit tick marks
    assert len(fig.layout.xaxis.tickvals) == 9
    assert fig.layout.xaxis.range == (-3, 3)


# --- feature_importance ----------------------------------------------------


def test_feature_importance(iris_model):
    model = iris_model["model"]
    fig = feature_importance(model, iris_model["y"])
    assert fig is not None
    assert fig.layout.xaxis.title.text == "coefficient"
    assert fig.layout.yaxis.title.text == "class"


def test_feature_importance_transpose(iris_model):
    model = iris_model["model"]
    fig = feature_importance(model, iris_model["y"], transpose=True)
    assert fig.layout.xaxis.title.text == "coefficient"
    assert fig.layout.yaxis.title.text == "feature"


def test_feature_importance_extended(iris_model):
    model = iris_model["model"]
    fig, df = feature_importance(model, iris_model["y"], extended=True)
    assert fig is not None
    # one row per class, one column per feature value
    assert df.shape == (3, 4)
    assert list(df.index) == ["0", "1", "2"]


def test_feature_importance_extended_transpose(iris_model):
    model = iris_model["model"]
    _, df = feature_importance(model, iris_model["y"], transpose=True, extended=True)
    assert df.shape == (4, 3)


# --- precision_recall ------------------------------------------------------


def test_precision_recall_multiclass(iris_model):
    model = iris_model["model"]
    fig = precision_recall(model, iris_model["y_test"], iris_model["y_score"])
    assert fig is not None
    assert "Precision Recall Curve" in fig.layout.title.text
    assert len(fig.data) == 3  # one trace per class


def test_precision_recall_reference_line(iris_model):
    model = iris_model["model"]
    fig = precision_recall(model, iris_model["y_test"], iris_model["y_score"])
    assert any(s.type == "line" for s in fig.layout.shapes)
    assert fig.layout.shapes[0].line.dash == "dash"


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


# --- threshold -------------------------------------------------------------


def test_threshold_multiclass(iris_model):
    model = iris_model["model"]
    fig = threshold(model, iris_model["y_test"], iris_model["y_score"])
    assert fig is not None
    assert "every threshold" in fig.layout.title.text
    assert len(fig.data) == 3  # one trace per class


def test_threshold_binary():
    X = np.array([[0.0], [0.1], [0.9], [0.8], [0.4], [0.6], [0.3], [0.35]])
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    model = LogisticRegression().fit(X, y)
    y_probs = model.predict_proba(X)[:, 1]
    fig = threshold(model, y, y_probs)
    assert fig is not None
    assert "every threshold" in fig.layout.title.text
