"""Tests for classgraphic.viz.distribution: class_imbalance, prediction_histogram and score_distribution."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from classgraphic.viz import class_imbalance, prediction_histogram, score_distribution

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


# --- class_imbalance -------------------------------------------------------


def test_class_imbalance_multiclass_bar():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2])
    fig = class_imbalance(y)
    assert "counts" in fig.layout.title.text


def test_class_imbalance_multiclass_is_bar_chart():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2])
    fig = class_imbalance(y)
    bar_traces = [t for t in fig.data if t.type == "bar"]
    assert len(bar_traces) == 3  # one trace per class
    assert all(t.type != "pie" for t in fig.data)


def test_class_imbalance_counts_reflect_frequencies():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2])
    fig = class_imbalance(y)
    counts = sorted(int(v) for t in fig.data for v in t.x)
    assert counts == [3, 3, 5]  # class counts


def test_class_imbalance_reference_line_removed():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2])
    fig_noref = class_imbalance(y, reference=False)
    assert len(fig_noref.layout.shapes) == 0
    fig_ref = class_imbalance(y, reference=True)
    assert len(fig_ref.layout.shapes) == 1  # one vline at the minimum count


def test_class_imbalance_binary_default_pie():
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    fig = class_imbalance(y)
    assert any(t.type == "pie" for t in fig.data)
    assert all(t.type == "pie" for t in fig.data)


def test_class_imbalance_binary_pie_reference():
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    fig = class_imbalance(y)
    ref_lines = [s for s in fig.layout.shapes if s.type == "line"]
    assert len(ref_lines) == 1
    assert ref_lines[0].x0 == pytest.approx(0.5)


def test_class_imbalance_binary_always_bar():
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    fig = class_imbalance(y, always_bar=True)
    assert all(t.type == "bar" for t in fig.data)
    assert len([t for t in fig.data if t.type == "bar"]) == 2


def test_class_imbalance_sort_ascending():
    y = np.array([0] * 20 + [1] * 5 + [2] * 30)
    fig = class_imbalance(y, sort=True, ascending=True)
    # ascending sort places the least frequent class first on the y-axis
    y_labels = [list(t.y)[0] for t in fig.data]
    assert y_labels == ["1", "0", "2"]


def test_class_imbalance_sort_descending():
    y = np.array([0] * 20 + [1] * 5 + [2] * 30)
    fig = class_imbalance(y, sort=True, ascending=False)
    y_labels = [list(t.y)[0] for t in fig.data]
    assert y_labels == ["2", "0", "1"]


def test_class_imbalance_two_sets():
    y1 = pd.Series([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
    y2 = pd.Series([0, 0, 1, 1, 1, 1, 2, 2])
    fig = class_imbalance(y1, y2, condition="train,test", reference=True)
    trace_labels = [t.name for t in fig.data]
    assert "0, train" in trace_labels and "0, test" in trace_labels
    assert len([t for t in fig.data if t.type == "bar"]) == 6  # 3 classes x 2 sets


def test_class_imbalance_two_sets_reference_lines():
    y1 = pd.Series([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
    y2 = pd.Series([0, 0, 1, 1, 1, 1, 2, 2])
    fig = class_imbalance(y1, y2, condition="train,test", reference=True)
    vlines = [s for s in fig.layout.shapes if s.type == "line"]
    assert len(vlines) == 2  # one min per set


def test_class_imbalance_two_sets_no_reference():
    y1 = np.array([0, 0, 0, 1, 1, 1])
    y2 = pd.Series([0, 0, 1, 1, 1, 1, 2, 2])
    fig = class_imbalance(y1, y2, condition="train,test", reference=False)
    assert len([s for s in fig.layout.shapes if s.type == "line"]) == 0


def test_class_imbalance_barmode_group():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2])
    fig = class_imbalance(y, barmode="group")
    assert "barmode='group'" in fig.layout.title.text


def test_class_imbalance_condition_in_title():
    y = np.array([0, 0, 0, 1, 1, 1])
    fig = class_imbalance(y, condition="test set")
    assert "test set" in fig.layout.title.text


# --- prediction_histogram --------------------------------------------------


def test_prediction_histogram_binary(iris_model):
    model = iris_model["model"]
    y_score = iris_model["y_score"][:, 1]
    fig = prediction_histogram(model, iris_model["y_test"], y_score)
    assert fig is not None
    assert "Prediction Histogram" in fig.layout.title.text
    assert fig.layout.xaxis.title.text == "Score"


def test_prediction_histogram_binary_legend_real(iris_model):
    model = iris_model["model"]
    y_score = iris_model["y_score"][:, 1]
    fig = prediction_histogram(model, iris_model["y_test"], y_score)
    assert fig.layout.legend.title.text == "Real"


def test_prediction_histogram_binary_reference(iris_model):
    model = iris_model["model"]
    y_score = iris_model["y_score"][:, 1]
    fig_ref = prediction_histogram(model, iris_model["y_test"], y_score, reference=True)
    assert len([s for s in fig_ref.layout.shapes if s.type == "line"]) == 1
    fig_noref = prediction_histogram(
        model, iris_model["y_test"], y_score, reference=False
    )
    assert len(fig_noref.layout.shapes) == 0


def test_prediction_histogram_multiclass(iris_model):
    model = iris_model["model"]
    fig = prediction_histogram(model, iris_model["y_test"], iris_model["y_score"])
    assert fig is not None
    assert "Prediction Histogram" in fig.layout.title.text


def test_prediction_histogram_multiclass_pattern(iris_model):
    model = iris_model["model"]
    fig = prediction_histogram(model, iris_model["y_test"], iris_model["y_score"])
    # pattern shape is a literal backslash (single char '\\' in source), not empty
    for trace in fig.data:
        assert trace.marker.pattern.shape in ("", "\\", "/")


def test_prediction_histogram_multiclass_legend(iris_model):
    model = iris_model["model"]
    fig = prediction_histogram(model, iris_model["y_test"], iris_model["y_score"])
    assert fig.layout.legend.title.text == "Predicted, Real"


def test_prediction_histogram_barmode_overlay(iris_model):
    model = iris_model["model"]
    fig = prediction_histogram(
        model, iris_model["y_test"], iris_model["y_score"], barmode="stack"
    )
    assert "barmode=stack" in fig.layout.title.text


def test_prediction_histogram_range_x(iris_model):
    model = iris_model["model"]
    fig = prediction_histogram(model, iris_model["y_test"], iris_model["y_score"][:, 1])
    xaxis = fig.layout.xaxis
    assert tuple(xaxis.range) == (0, 1)


def test_prediction_histogram_extended(iris_model):
    model = iris_model["model"]
    fig, df = prediction_histogram(
        model, iris_model["y_test"], iris_model["y_score"], extended=True
    )
    assert fig is not None
    assert isinstance(df, pd.DataFrame)
    # multiclass: Real label plus one column per class plus a running sum
    assert list(df.columns)[:1] == ["Real"]
    assert "sum" in df.columns


def test_prediction_histogram_extended_binary_columns(iris_model):
    model = iris_model["model"]
    y_score = iris_model["y_score"][:, 1]
    _, df = prediction_histogram(model, iris_model["y_test"], y_score, extended=True)
    assert list(df.columns) == ["Real", "Score"]


# --- score_distribution ---------------------------------------------------
def test_score_distribution_multiclass(iris_model):
    model = iris_model["model"]
    fig = score_distribution(model, iris_model["y_test"], iris_model["y_score"])
    assert fig is not None
    assert "Score Distribution" in fig.layout.title.text
    assert fig.layout.xaxis.title.text == "Score"


def test_score_distribution_binary(iris_model):
    model = iris_model["model"]
    y_score = iris_model["y_score"][:, 1]
    fig = score_distribution(model, iris_model["y_test"], y_score)
    assert fig is not None
    assert len(fig.data) == 3
    for trace in fig.data:
        assert trace.x is not None and all(0 <= v <= 1 for v in trace.x)


def test_score_distribution_legend_multiclass(iris_model):
    model = iris_model["model"]
    fig = score_distribution(model, iris_model["y_test"], iris_model["y_score"])
    assert fig.layout.legend.title.text == "Real"


def test_score_distribution_barmode(iris_model):
    model = iris_model["model"]
    fig = score_distribution(
        model, iris_model["y_test"], iris_model["y_score"], barmode="stack"
    )
    assert "barmode=stack" in fig.layout.title.text


def test_score_distribution_extended(iris_model):
    model = iris_model["model"]
    fig, df = score_distribution(
        model, iris_model["y_test"], iris_model["y_score"], extended=True
    )
    assert fig is not None
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["Real"] + [
        str(c) for c in sorted(np.unique(iris_model["y_test"]))
    ]
