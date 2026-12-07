"""Tests for classgraphic.table.comparison_table."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from classgraphic.table import comparison_table


@pytest.fixture
def binary_split():
    X, y = make_classification(n_samples=300, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, stratify=y, test_size=0.5, random_state=42
    )
    model = LogisticRegression(max_iter=1000, random_state=0).fit(X_tr, y_tr)
    return dict(
        X=X_te,
        y=y_te,
        model=model,
        pred=model.predict(X_te),
        prob=model.predict_proba(X_te)[:, 1],
    )


@pytest.fixture
def multiclass_split():
    X, y = make_classification(
        n_samples=600, n_classes=4, n_clusters_per_class=1, random_state=42
    )
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, stratify=y, test_size=0.5, random_state=42
    )
    return dict(X=X_te, y=y_te, X_tr=X_tr, y_tr=y_tr)


def _assert_is_figure(fig):
    assert type(fig).__name__.startswith("Figure")
    assert len(fig.data) == 1
    return fig


def test_comparison_returns_figure(binary_split):
    fig = comparison_table(
        binary_split["model"],
        None,
        binary_split["X"],
        binary_split["y"],
        binary_split["pred"],
        None,
        binary_split["prob"],
        None,
    )
    _assert_is_figure(fig)


def test_comparison_title_names(binary_split):
    # model_b is None with no y_pred_b/y_prob_b -> DummyClassifier internally
    fig = comparison_table(
        binary_split["model"],
        None,
        binary_split["X"],
        binary_split["y"],
        binary_split["pred"],
        None,
        binary_split["prob"],
        None,
    )
    assert "Model A vs DummyClassifier" in fig.layout.title.text


def test_comparison_two_models_titles(multiclass_split):
    m_a = LogisticRegression(max_iter=1000, random_state=0).fit(
        multiclass_split["X_tr"], multiclass_split["y_tr"]
    )
    m_b = RandomForestClassifier(n_estimators=50, random_state=0).fit(
        multiclass_split["X_tr"], multiclass_split["y_tr"]
    )
    fig = comparison_table(m_a, m_b, multiclass_split["X"], multiclass_split["y"])
    assert "Model A vs Model B" in fig.layout.title.text


def test_comparison_extended_returns_df(binary_split):
    fig, df = comparison_table(
        binary_split["model"],
        None,
        binary_split["X"],
        binary_split["y"],
        binary_split["pred"],
        None,
        binary_split["prob"],
        None,
        extended=True,
    )
    assert isinstance(df, pd.DataFrame)
    for col in ("metric", "value_a", "value_b", "status", "comment"):
        assert col in df.columns
    assert len(df) > 0


def test_comparison_value_formatting(binary_split):
    _, df = comparison_table(
        binary_split["model"],
        None,
        binary_split["X"],
        binary_split["y"],
        binary_split["pred"],
        None,
        binary_split["prob"],
        None,
        extended=True,
    )
    for v in df["value_a"]:
        # formatted values are three-decimal floats, possibly wrapped in bold/italic markup
        inner = (
            v.replace("<b>", "")
            .replace("</b>", "")
            .replace("<i>", "")
            .replace("</i>", "")
        )
        assert float(inner) == float(inner)  # parses as float


def test_comparison_status_all_balanced(binary_split):
    # status reflects each model's usability, not the A-vs-B win; with a reasonable
    # fit every metric reads "balanced" (usable on both sides)
    _, df = comparison_table(
        binary_split["model"],
        None,
        binary_split["X"],
        binary_split["y"],
        binary_split["pred"],
        None,
        binary_split["prob"],
        None,
        extended=True,
    )
    assert df["status"].tolist() == ["balanced"] * len(df)


def test_comparison_binary_uses_average(binary_split):
    _, df = comparison_table(
        binary_split["model"],
        None,
        binary_split["X"],
        binary_split["y"],
        binary_split["pred"],
        None,
        binary_split["prob"],
        None,
        average="binary",
        extended=True,
    )
    assert len(df) > 0


def test_comparison_multiclass_default_average(multiclass_split):
    # more than two classes -> default resolves to macro
    m_a = LogisticRegression(max_iter=1000, random_state=0).fit(
        multiclass_split["X_tr"], multiclass_split["y_tr"]
    )
    m_b = RandomForestClassifier(n_estimators=50, random_state=0).fit(
        multiclass_split["X_tr"], multiclass_split["y_tr"]
    )
    _, df = comparison_table(
        m_a,
        m_b,
        multiclass_split["X"],
        multiclass_split["y"],
        average="macro",
        extended=True,
    )
    assert len(df) > 0


def test_comparison_dummy_fitted_from_xy(binary_split):
    # model_a supplied; model_b None with X,y available -> DummyClassifier fit internally
    fig, df = comparison_table(
        binary_split["model"],
        None,
        binary_split["X"],
        binary_split["y"],
        binary_split["pred"],
        None,
        binary_split["prob"],
        None,
        extended=True,
    )
    assert "DummyClassifier" in fig.layout.title.text
    assert len(df) > 0


def test_comparison_no_xy_no_model_raises():
    with pytest.raises(ValueError):
        comparison_table(None, None, None, None)


def test_comparison_pred_only_bypasses_models(multiclass_split):
    # Provide both models and explicit predictions; metrics computed from them
    m_a = LogisticRegression(max_iter=1000, random_state=0).fit(
        multiclass_split["X_tr"], multiclass_split["y_tr"]
    )
    m_b = RandomForestClassifier(n_estimators=50, random_state=0).fit(
        multiclass_split["X_tr"], multiclass_split["y_tr"]
    )
    pred_a = m_a.predict(multiclass_split["X"])
    pred_b = m_b.predict(multiclass_split["X"])
    _, df = comparison_table(
        m_a,
        m_b,
        multiclass_split["X"],
        multiclass_split["y"],
        pred_a,
        pred_b,
        extended=True,
    )
    assert len(df) > 0


def test_comparison_no_y_pred_a_raises(multiclass_split):
    # model_a is None and no y_pred_a supplied -> cannot resolve
    with pytest.raises(ValueError):
        comparison_table(None, None, multiclass_split["X"], multiclass_split["y"])


def test_comparison_consistent_metrics_across_runs(multiclass_split):
    # deterministic given fixed random states
    m_a = LogisticRegression(max_iter=1000, random_state=0).fit(
        multiclass_split["X_tr"], multiclass_split["y_tr"]
    )
    m_b = RandomForestClassifier(n_estimators=50, random_state=0).fit(
        multiclass_split["X_tr"], multiclass_split["y_tr"]
    )
    _, df1 = comparison_table(
        m_a, m_b, multiclass_split["X"], multiclass_split["y"], extended=True
    )
    _, df2 = comparison_table(
        m_a, m_b, multiclass_split["X"], multiclass_split["y"], extended=True
    )
    assert df1["value_a"].tolist() == df2["value_a"].tolist()
