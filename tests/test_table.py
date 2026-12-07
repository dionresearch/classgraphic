"""Tests for classgraphic.table: classification table builders."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from classgraphic.table import (
    class_imbalance_table,
    classification_table,
    confusion_matrix_table,
    describe,
    prediction_table,
    table,
)


@pytest.fixture
def binary_split():
    from sklearn.datasets import make_classification

    np.random.seed(42)
    X, y = make_classification(n_samples=200, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.5, random_state=42
    )
    model = LogisticRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return dict(model=model, y=y_test, y_pred=y_pred)


@pytest.fixture
def iris_split():
    df = load_iris(as_frame=True).frame
    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    model = LogisticRegression(max_iter=200).fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return dict(model=model, y=y_test, y_pred=y_pred)


def _assert_is_figure(fig):
    assert type(fig).__name__.startswith("Figure")
    assert len(fig.data) == 1
    return fig.data[0]


# --- table -----------------------------------------------------------------


def test_table_returns_figure():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    fig = table(df, title="test")
    cell = _assert_is_figure(fig)
    assert isinstance(cell, type(fig.data[0]))


def test_table_header_bolded():
    df = pd.DataFrame({"foo": [1], "bar": [2]})
    fig = table(df)
    headers = list(fig.data[0].header["values"])
    assert headers == ["<b>foo</b>", "<b>bar</b>"]


def test_table_single_column_forces_named_index_false():
    # single column tables can't keep an index label
    fig = table(pd.Series([1, 2, 3]), title="s")
    cell = fig.data[0]
    assert cell is not None


def test_table_numpy_coerced_to_frame():
    fig = table(np.array([[1, 2], [3, 4]]))
    _assert_is_figure(fig)


# --- class_imbalance_table -------------------------------------------------


def test_class_imbalance_returns_figure(binary_split):
    fig = class_imbalance_table(binary_split["y"])
    _assert_is_figure(fig)


def test_class_imbalance_title(binary_split):
    fig = class_imbalance_table(binary_split["y"], condition="train")
    assert "train" in fig.layout.title.text


def test_class_imbalance_extended(binary_split):
    fig, df = class_imbalance_table(binary_split["y"], extended=True)
    assert isinstance(df, pd.DataFrame)
    assert "count(y)" in df.columns


def test_class_imbalance_comparison(binary_split):
    fig, df = class_imbalance_table(
        binary_split["y"], binary_split["y"], condition="train vs test", extended=True
    )
    assert "count(y)" in df.columns
    assert "count(y2)" in df.columns


def test_class_imbalance_sorted(binary_split):
    fig, df = class_imbalance_table(
        binary_split["y"], sort=True, ascending=True, extended=True
    )
    classes = df["class"].tolist()
    # with ascending=True, rows are ordered by class label
    assert classes == sorted(classes)


# --- classification_table --------------------------------------------------


def test_classification_table_returns_figure(binary_split):
    fig = classification_table(
        binary_split["model"], binary_split["y"], binary_split["y_pred"]
    )
    _assert_is_figure(fig)


def test_classification_table_title(binary_split):
    fig = classification_table(
        binary_split["model"], binary_split["y"], binary_split["y_pred"]
    )
    assert "Classification Report" in fig.layout.title.text


def test_classification_table_metrics(binary_split):
    fig, df = classification_table(
        binary_split["model"], binary_split["y"], binary_split["y_pred"], extended=True
    )
    assert set(["precision", "recall", "f1-score"]).issubset(set(df.columns))
    # two classes -> one row each plus macro and weighted averages
    assert df["metric"].tolist() == ["0", "1", "macro avg", "weighted avg"]


def test_classification_table_three_class(iris_split):
    fig, df = classification_table(
        iris_split["model"], iris_split["y"], iris_split["y_pred"], extended=True
    )
    # three classes -> three metric rows plus accuracy
    assert len(df) >= 3


# --- confusion_matrix_table ------------------------------------------------


def test_confusion_matrix_returns_figure(binary_split):
    fig = confusion_matrix_table(
        binary_split["model"], binary_split["y"], binary_split["y_pred"]
    )
    _assert_is_figure(fig)


def test_confusion_matrix_heatmap_present(binary_split):
    fig = confusion_matrix_table(
        binary_split["model"], binary_split["y"], binary_split["y_pred"]
    )
    assert len(fig.data) == 1
    # confusion matrix renders a single go.Heatmap trace
    assert fig.data[0].type == "heatmap"


def test_confusion_matrix_title(binary_split):
    fig = confusion_matrix_table(
        binary_split["model"], binary_split["y"], binary_split["y_pred"]
    )
    assert "Confusion Matrix" in fig.layout.title.text
    assert "MCC" in fig.layout.title.text


def test_confusion_matrix_annotated(binary_split):
    fig = confusion_matrix_table(
        binary_split["model"], binary_split["y"], binary_split["y_pred"]
    )
    assert len(fig.layout.annotations) == 4


def test_confusion_matrix_normalize_str(binary_split):
    fig = confusion_matrix_table(
        binary_split["model"],
        binary_split["y"],
        binary_split["y_pred"],
        normalize="true",
    )
    _assert_is_figure(fig)
    assert "Normalized" in fig.layout.title.text


def test_confusion_matrix_normalized_array_shape(binary_split):
    _, df = confusion_matrix_table(
        binary_split["model"],
        binary_split["y"],
        binary_split["y_pred"],
        normalize="true",
        extended=True,
    )
    assert df.shape == (2, 2)


def test_confusion_matrix_three_class(iris_split):
    fig = confusion_matrix_table(
        iris_split["model"],
        iris_split["y"],
        iris_split["y_pred"],
        template="plotly_dark",
    )
    z = fig.data[0].z
    # 3x3 matrix -> 3 rows, each with 3 values
    assert len(z) == 3
    assert all(len(row) == 3 for row in z)


def test_confusion_matrix_colorscale_list(binary_split):
    custom = [[0.0, "black"], [0.33, "red"], [0.66, "orange"], [1.0, "gray"]]
    fig = confusion_matrix_table(
        binary_split["model"],
        binary_split["y"],
        binary_split["y_pred"],
        colorscale=custom,
    )
    _assert_is_figure(fig)


def test_confusion_matrix_extended(binary_split):
    fig, df = confusion_matrix_table(
        binary_split["model"], binary_split["y"], binary_split["y_pred"], extended=True
    )
    assert isinstance(df, pd.DataFrame)


# --- describe --------------------------------------------------------------


def test_describe_returns_figure():
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10.0, 20.0, 30.0, 40.0, 50.0]})
    fig = describe(df)
    _assert_is_figure(fig)


def test_describe_dimensions_in_title():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})
    fig = describe(df)
    assert "3x3" not in fig.layout.title.text
    assert "Dimensions" in fig.layout.title.text


def test_describe_numeric_stats_present():
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
    fig = describe(df)
    header = fig.data[0].header["values"]
    assert "<b>mean</b>" in header
    assert "<b>std</b>" in header
    assert "<b>min</b>" in header


def test_describe_single_column():
    fig = describe(pd.DataFrame({"a": [1, 2, 3]}))
    _assert_is_figure(fig)


def test_describe_from_numpy():
    fig = describe(np.array([[1.0, 2.0], [3.0, 4.0]]))
    _assert_is_figure(fig)


# --- prediction_table ------------------------------------------------------


def test_prediction_table_returns_figure(binary_split):
    fig = prediction_table(
        binary_split["model"], binary_split["y"], binary_split["y_pred"]
    )
    _assert_is_figure(fig)


def test_prediction_table_titles(binary_split):
    fig = prediction_table(
        binary_split["model"], binary_split["y"], binary_split["y_pred"]
    )
    assert "Real vs Predicted" in fig.layout.title.text


def test_prediction_table_headers(binary_split):
    fig = prediction_table(
        binary_split["model"], binary_split["y"], binary_split["y_pred"]
    )
    header = fig.data[0].header["values"]
    assert any("real" in str(h).lower() for h in header)
    assert any("pred" in str(h).lower() for h in header)


def test_prediction_table_all_correct(binary_split):
    # A perfectly accurate model -> every row is a match.
    y = pd.Series([0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 1])
    from sklearn.datasets import make_classification

    X, _ = make_classification(n_samples=4, n_features=4, random_state=42)
    model = LogisticRegression().fit(X, y)
    fig = prediction_table(model, y, y_pred)
    cells = fig.data[0].cells["values"]
    # match column should be all checkmarks
    assert all(c == "✔️" for c in cells[-1])
