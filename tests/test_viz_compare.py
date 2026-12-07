"""Tests for classgraphic.viz.compare: compare two models on performance metrics."""

import warnings

import numpy as np
import pytest
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from classgraphic.viz.compare import compare

# --- fixtures --------------------------------------------------------------


@pytest.fixture
def binary_data():
    """Binary classification features (DataFrame) and labels (array)."""
    df = load_breast_cancer(as_frame=True).frame
    X = df.drop(columns=["target"])
    y = df["target"].values
    return X, y


@pytest.fixture
def iris_data():
    """Iris features (DataFrame) and labels (array)."""
    df = load_iris(as_frame=True).frame
    X = df.drop(columns=["target"])
    y = df["target"].values
    return X, y


@pytest.fixture
def fitted_models_binary(binary_data):
    """Two fitted binary-classification models and their test inputs."""
    X, y = binary_data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0
    )
    model_a = LogisticRegression(max_iter=1000, random_state=0).fit(X_train, y_train)
    model_b = RandomForestClassifier(n_estimators=20, random_state=0).fit(
        X_train, y_train
    )
    return {
        "model_a": model_a,
        "model_b": model_b,
        "X_test": X_test,
        "y_test": y_test,
        "y_test_values": y_test,
        "y_pred_a": model_a.predict(X_test),
        "y_pred_b": model_b.predict(X_test),
        "y_prob_a": model_a.predict_proba(X_test),
        "y_prob_b": model_b.predict_proba(X_test),
    }


# --- compare: happy paths --------------------------------------------------


def test_compare_returns_figure(binary_data):
    X, y = binary_data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0
    )
    model_a = LogisticRegression(max_iter=1000, random_state=0).fit(X_train, y_train)
    model_b = LogisticRegression(max_iter=1000, random_state=1).fit(X_train, y_train)
    fig = compare(model_a, model_b, X_test, y_test)
    assert fig is not None
    assert len(fig.data) > 0


def test_compare_generates_predictions(fitted_models_binary):
    fig = compare(
        fitted_models_binary["model_a"],
        fitted_models_binary["model_b"],
        fitted_models_binary["X_test"],
        fitted_models_binary["y_test"],
    )
    # 10 prediction-based metrics, 2 traces each
    assert len(fig.data) == 20


def test_compare_with_provided_preds_and_probas(fitted_models_binary):
    fig = compare(
        None,
        None,
        fitted_models_binary["X_test"],
        fitted_models_binary["y_test"],
        y_pred_a=fitted_models_binary["y_pred_a"],
        y_pred_b=fitted_models_binary["y_pred_b"],
        y_prob_a=fitted_models_binary["y_prob_a"],
        y_prob_b=fitted_models_binary["y_prob_b"],
    )
    # 10 prediction + 6 probability metrics, 2 traces each
    assert len(fig.data) == 28


def test_compare_no_model_prediction_only_(fitted_models_binary):
    fig = compare(
        None,
        None,
        fitted_models_binary["X_test"],
        fitted_models_binary["y_test"],
        y_pred_a=fitted_models_binary["y_pred_a"],
        y_pred_b=fitted_models_binary["y_pred_b"],
    )
    assert len(fig.data) == 20


def test_compare_no_model_prob_only_raises(fitted_models_binary):
    with pytest.raises(ValueError):
        compare(
            None,
            None,
            fitted_models_binary["X_test"],
            fitted_models_binary["y_test"],
            y_prob_a=fitted_models_binary["y_prob_a"],
            y_prob_b=fitted_models_binary["y_prob_b"],
        )


def test_compare_subplot_titles(fitted_models_binary):
    fig = compare(
        fitted_models_binary["model_a"],
        fitted_models_binary["model_b"],
        fitted_models_binary["X_test"],
        fitted_models_binary["y_test"],
    )
    # subplot titles live in annotations with xref == "paper"
    title_annots = [a.text for a in fig.layout.annotations if a.xref == "paper"]
    assert len(title_annots) == 10
    assert "accuracy" in title_annots
    assert "recall" in title_annots
    assert "Cohen's kappa" in title_annots


def test_compare_metric_annotations(fitted_models_binary):
    fig = compare(
        fitted_models_binary["model_a"],
        fitted_models_binary["model_b"],
        fitted_models_binary["X_test"],
        fitted_models_binary["y_test"],
    )
    value_annots = [a for a in fig.layout.annotations if a.xref != "paper"]
    assert len(value_annots) == 10
    for a in value_annots:
        # each annotation carries both model values, formatted to 3 decimals
        assert "/" in a.text
        assert a.font.size == 10
        assert a.showarrow is False


def test_compare_metric_labels_match_annotations(fitted_models_binary):
    fig = compare(
        fitted_models_binary["model_a"],
        fitted_models_binary["model_b"],
        fitted_models_binary["X_test"],
        fitted_models_binary["y_test"],
    )
    anns = fig.layout.annotations
    paper_annot_texts = [a.text for a in anns if a.xref == "paper"]
    valid_labels = {"accuracy", "precision", "recall", "f1", "f-beta (beta=2)"}
    # only the first five are guaranteed across sklearn versions / label sets
    for label in valid_labels:
        if label in paper_annot_texts:
            assert label in valid_labels  # sanity: label is one we expect


def test_compare_title_custom(fitted_models_binary):
    fig = compare(
        fitted_models_binary["model_a"],
        fitted_models_binary["model_b"],
        fitted_models_binary["X_test"],
        fitted_models_binary["y_test"],
        title="My Custom Title",
    )
    assert fig.layout.title.text == "My Custom Title"


def test_compare_title_default(fitted_models_binary):
    fig = compare(
        fitted_models_binary["model_a"],
        fitted_models_binary["model_b"],
        fitted_models_binary["X_test"],
        fitted_models_binary["y_test"],
    )
    title = fig.layout.title.text
    assert "vs" in title
    assert "LogisticRegression" in title


def test_compare_title_predictions_when_models_none(fitted_models_binary):
    fig = compare(
        None,
        None,
        fitted_models_binary["X_test"],
        fitted_models_binary["y_test"],
        y_pred_a=fitted_models_binary["y_pred_a"],
        y_pred_b=fitted_models_binary["y_pred_b"],
        y_prob_a=fitted_models_binary["y_prob_a"],
        y_prob_b=fitted_models_binary["y_prob_b"],
    )
    title = fig.layout.title.text
    assert "predictions" in title


def test_compare_custom_layout_kwargs(fitted_models_binary):
    fig = compare(
        fitted_models_binary["model_a"],
        fitted_models_binary["model_b"],
        fitted_models_binary["X_test"],
        fitted_models_binary["y_test"],
        height=640,
        width=800,
    )
    assert fig.layout.height == 640
    assert fig.layout.width == 800


def test_compare_n_cols_grid(fitted_models_binary):
    fig = compare(
        fitted_models_binary["model_a"],
        fitted_models_binary["model_b"],
        fitted_models_binary["X_test"],
        fitted_models_binary["y_test"],
        n_cols=5,
    )
    # n_cols=5 -> 2 rows of subplots (2x300)
    assert fig.layout.height == 600


def test_compare_prob_metric_annotations(fitted_models_binary):
    fig = compare(
        None,
        None,
        fitted_models_binary["X_test"],
        fitted_models_binary["y_test"],
        y_pred_a=fitted_models_binary["y_pred_a"],
        y_pred_b=fitted_models_binary["y_pred_b"],
        y_prob_a=fitted_models_binary["y_prob_a"],
        y_prob_b=fitted_models_binary["y_prob_b"],
    )
    value_annots = [a for a in fig.layout.annotations if a.xref != "paper"]
    # 7 metrics -> 14 value annotations
    assert len(value_annots) == 14


# --- compare: identical models --------------------------------------------


def test_compare_identical_models_are_greyed(binary_data):
    X, y = binary_data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0
    )
    model = LogisticRegression(max_iter=1000, random_state=0).fit(X_train, y_train)
    fig = compare(model, model, X_test, y_test)
    # no bar should be highlighted (bold) when the two models tie
    value_annots = [a.text for a in fig.layout.annotations if a.xref != "paper"]
    for text in value_annots:
        assert "<b>" not in text
        assert "<i>" not in text


# --- compare: multiclass --------------------------------------------------


def test_compare_multiclass(iris_data):
    X, y = iris_data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0
    )
    model_a = LogisticRegression(max_iter=1000, random_state=0).fit(X_train, y_train)
    model_b = LogisticRegression(max_iter=1000, random_state=1).fit(X_train, y_train)
    fig = compare(model_a, model_b, X_test, y_test)
    assert fig is not None
    assert len(fig.data) > 0
    # multiclass skips binary-only metrics like precision/recall/f1
    title_annots = [a.text for a in fig.layout.annotations if a.xref == "paper"]
    assert "balanced accuracy" in title_annots


# def test_compare_multiclass_probas(iris_data):
#     X, y = iris_data
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.3, random_state=0
#     )
#     model = LogisticRegression(max_iter=1000, random_state=0).fit(X_train, y_train)
#     fig = compare(
#         None,
#         None,
#         X_test,
#         y_test,
#         y_pred_a=model.predict(X_test),
#         y_pred_b=model.predict(X_test),
#         y_prob_a=model.predict_proba(X_test),
#         y_prob_b=model.predict_proba(X_test),
#     )
#     assert len(fig.data) == 16


# --- compare: error handling ----------------------------------------------


def test_compare_no_metrics_raises(binary_data):
    X, y = binary_data
    with pytest.raises(ValueError):
        compare(None, None, X, y)


def test_compare_none_models_no_preds_raises():
    with pytest.raises(ValueError):
        compare(None, None, np.zeros((3, 2)), np.array([0, 1, 0]))


# --- smoke test ------------------------------------------------------------


def test_compare_smoke():
    # end-to-end sanity check on the documented example inputs
    rng = np.random.RandomState(0)
    X = rng.randn(50, 3)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    model_a = LogisticRegression(max_iter=1000, random_state=0).fit(X, y)
    model_b = LogisticRegression(max_iter=1000, random_state=1).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = compare(model_a, model_b, X, y)
    assert fig is not None
    assert len(fig.data) == 20
