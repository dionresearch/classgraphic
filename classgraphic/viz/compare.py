"""Compare two models on performance metrics using grouped bar subplots.

Metrics that do not apply to the given model configuration (e.g. metrics
requiring probabilities when only predictions are available, or binary-only
metrics on multiclass problems) are skipped. Metrics on similar scales are
grouped into the same subplot. Comparison is side by side between models A and
B for each metric, shown as bars, in a plotly figure.
"""

import math

import numpy as np
from plotly import graph_objects as go
from plotly.subplots import make_subplots
from sklearn.utils.multiclass import unique_labels

from classgraphic.common import resolve
from classgraphic.constants import CAUTION, EQUAL, IMBALANCE, INVALID
from classgraphic.metrics import compute_metrics


def compare(
    model_a,
    model_b=None,
    X=None,
    y=None,
    y_pred_a=None,
    y_pred_b=None,
    y_prob_a=None,
    y_prob_b=None,
    n_cols=2,
    title=None,
    average="default",
    **kwargs,
):
    """Compare two models on performance metrics using grouped bar subplots.

    Compares two models across a set of classification metrics. Metrics that do
    not apply to the given model configuration (e.g. metrics requiring
    probabilities when only predictions are available, or binary-only metrics on
    multiclass problems) are skipped. Metrics on similar scales are grouped into
    the same subplot. Comparison is side by side between model A and B for each
    metric, shown as bars.

    Args:
        model_a: the first model. May be a fitted sklearn model with a `predict`
            method, or None (then y_pred_a/y_prob_a must be provided).
        model_b: the second model. Same requirements as model_a, or None. If None,
            a DummyClassifier is used.
        X (DataFrame or ndarray): feature data matching y. Used to generate
            predictions/probabilities when the corresponding *_a or *_b argument
            is not provided.
        y (array-like): true labels matching X.
        y_pred_a (array-like): predictions from model A. If None and model_a is
            provided, predictions are generated from model_a.
        y_pred_b (array-like): predictions from model B. If None and model_b is
            provided, predictions are generated from model_b.
        y_prob_a (array-like): predicted probabilities from model A. If None and
            model_a is provided, probabilities are generated from model_a.
        y_prob_b (array-like): predicted probabilities from model B. If None and
            model_b is provided, probabilities are generated from model_b.
        n_cols (int): number of columns in the grid of subplots. Defaults to 2.
        title (str): optional title for the figure.
        average (str): default to 'binary' for single class, 'macro' for multiclass.
            Can take None, 'micro', 'macro' or 'weighted'.
        **kwargs: extra keyword arguments forwarded to
            `plotly.subplots.make_subplots` layout (e.g. height, width).

    Returns:
        Figure: a plotly figure with grouped bar subplots comparing models A and B.
    """
    from sklearn.dummy import DummyClassifier

    labels = unique_labels(np.asarray(y))
    if average == "default":
        if len(labels) == 2:
            average = "binary"
        else:
            average = "macro"

    if model_b is None and y_pred_b is None and y_prob_b is None:
        model_b = DummyClassifier(strategy="stratified", random_state=42)
        if X is None and y is None:
            raise ValueError(
                "Model B is None and no X,y provided, can't fit a DummyClassifier"
            )
        if X is None:
            X = y.copy()  # OK: it is a dummy classifier, doesn't use features
        model_b.fit(X, y)
        y_pred_b = model_b.predict(X)
        y_prob_b = model_b.predict_proba(X)
    else:
        y_pred_b = resolve(X, model_b, y_pred_b, is_pred=True)
    y_pred_a = resolve(X, model_a, y_pred_a, is_pred=True)

    metrics = compute_metrics(
        model_a, model_b, X, y, y_pred_a, y_pred_b, y_prob_a, y_prob_b, labels, average
    )

    if not metrics:
        raise ValueError("No applicable metrics could be computed. Check the inputs.")

    # ------------------------------------------------------------------
    # Build subplot grid
    # ------------------------------------------------------------------
    n_metrics = len(metrics)
    n_rows = int(math.ceil(n_metrics / n_cols))

    # keep the requested spacing within Plotly's valid range: the vertical
    # spacing must not exceed 1 / (rows - 1), otherwise make_subplots raises.
    if n_rows > 1:
        vertical_spacing = min(0.12, 0.95 / (n_rows - 1))
    else:
        vertical_spacing = 0.12

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=[m["label"] for m in metrics],
        vertical_spacing=vertical_spacing,
        horizontal_spacing=0.10,
        shared_yaxes="all",
    )

    # Fixed color per model: A -> color 0, B -> color 1
    color_a = "#101950"
    color_b = "#0D9AF6"
    grey_a = "#9A9596"
    grey_b = "#9A9596"

    for i, m in enumerate(metrics):
        row = i // n_cols + 1
        col = i % n_cols + 1
        # plotly names subplot axes by row-major cell index, so the annotation
        # must reference x{idx}/y{idx}
        idx = (row - 1) * n_cols + col
        xref = f"x{idx}"
        yref = f"y{idx}"

        # grey out the metric when both models score exactly the same
        identical = round(m["value_a"], 3) == round(m["value_b"], 3)
        marker_a = grey_a if identical else color_a
        marker_b = grey_b if identical else color_b
        opacity = 0.4 if identical else 1.0

        show_leg = i == 0
        icon = ""
        status = "balanced"
        if m["res"].get("impact", False):
            status = m["res"].get("status")
            if status == "unusable":
                icon = INVALID
            elif status == "cautious":
                icon = CAUTION
            elif status == "imbalanced":
                icon = IMBALANCE

        # one bar per model; only the first metric keeps a legend entry
        fig.add_trace(
            go.Bar(
                x=["A"],
                y=[m["value_a"]],
                name="Model A",
                legendgroup="Model A",
                marker_color=marker_a,
                opacity=opacity,
                showlegend=show_leg,
            ),
            row=row,
            col=col,
        )
        fig.add_trace(
            go.Bar(
                x=["B"],
                y=[m["value_b"]],
                name="Model B",
                legendgroup="Model B",
                marker_color=marker_b,
                opacity=opacity,
                showlegend=show_leg,
            ),
            row=row,
            col=col,
        )
        # numeric values above the bars
        a1 = ""
        a2 = ""
        b1 = ""
        b2 = ""
        if m["value_a"] > m["value_b"] and "higher" in m["direction"]:
            a1, a2 = "<b>", "</b>"
            b1, b2 = "<i>", "</i>"
        elif m["value_a"] > m["value_b"] and "lower" in m["direction"]:
            b1, b2 = "<b>", "</b>"
            a1, a2 = "<i>", "</i>"
        elif m["value_a"] < m["value_b"] and "higher" in m["direction"]:
            b1, b2 = "<b>", "</b>"
            a1, a2 = "<i>", "</i>"
        elif m["value_a"] < m["value_b"] and "lower" in m["direction"]:
            a1, a2 = "<b>", "</b>"
            b1, b2 = "<i>", "</i>"
        if identical and icon == "":
            icon = EQUAL
        direction = m["direction"]
        if status != "balanced":
            direction += "<br>" + m["res"]["comment"]
        fig.add_annotation(
            x=0.5,
            y=0.99,
            xref=xref,
            yref=yref,
            text=f"{icon}{a1}{m['value_a']:.3f}{a2} / {b1}{m['value_b']:.3f}{b2}",
            showarrow=False,
            xanchor="center",
            yanchor="bottom",
            font_size=10,
            hovertext=direction,
        )

    if title is None:
        title = (
            f"{str(model_a)[:40] + '...' if model_a else 'Model A on predictions'} vs<br>"
            f"{str(model_b)[:40] + '...' if model_b else 'Model B on predictions'}"
        )
    # Handle kwargs to avoid height/width conflicts
    layout_kwargs = kwargs.copy()
    height = layout_kwargs.pop("height", None)
    width = layout_kwargs.pop("width", None)
    fig.update_layout(
        title=title,
        showlegend=True,
        legend=dict(x=0.99, orientation="h", yanchor="bottom", xanchor="right", y=1.04),
        height=max(400, n_rows * 300) if height is None else height,
        width=1024 if width is None else width,
        **layout_kwargs,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_coloraxes(showscale=False)
    return fig


if __name__ == "__main__":
    from sklearn.datasets import load_breast_cancer, make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    # Example 1: binary classification, LogisticRegression vs RandomForest
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)

    m_a = RandomForestClassifier(random_state=0).fit(X_tr, y_tr)
    m_b = RandomForestClassifier(
        n_estimators=125, random_state=0, max_leaf_nodes=6, oob_score=True
    ).fit(X_tr, y_tr)

    fig = compare(
        m_a,
        m_b,
        X_te,
        y_te,
        y_pred_a=m_a.predict(X_te),
        y_pred_b=m_b.predict(X_te),
        y_prob_a=m_a.predict_proba(X_te),
        y_prob_b=m_b.predict_proba(X_te),
        n_cols=5,
    )
    fig.show()

    # unusable data
    X, y = make_classification(
        n_samples=3000,
        n_features=20,
        n_classes=2,
        weights=[0.99, 0.01],  # 99% Class 0, 1% Class 1
        flip_y=0,  # Prevents random label noise from altering exact ratios
        random_state=42,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    m_a = RandomForestClassifier(random_state=0).fit(X_tr, y_tr)
    m_b = RandomForestClassifier(
        n_estimators=124, random_state=0, max_leaf_nodes=6, oob_score=True
    ).fit(X_tr, y_tr)

    fig = compare(
        m_a,
        m_b,
        X_te,
        y_te,
        y_pred_a=m_a.predict(X_te),
        y_pred_b=m_b.predict(X_te),
        y_prob_a=m_a.predict_proba(X_te),
        y_prob_b=m_b.predict_proba(X_te),
        n_cols=5,
    )
    fig.show()

    # cautious
    X, y = make_classification(
        n_samples=5000,
        n_features=20,
        n_classes=2,
        weights=[0.91, 0.09],  # 88% Class 0, 12% Class 1
        flip_y=0,  # Prevents random label noise from altering exact ratios
        random_state=42,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    m_a = RandomForestClassifier(random_state=0).fit(X_tr, y_tr)
    m_b = RandomForestClassifier(
        n_estimators=120,
        random_state=0,
    ).fit(X_tr, y_tr)

    fig = compare(
        m_a,
        m_b,
        X_te,
        y_te,
        y_pred_a=m_a.predict(X_te),
        y_pred_b=m_b.predict(X_te),
        y_prob_a=m_a.predict_proba(X_te),
        y_prob_b=m_b.predict_proba(X_te),
        n_cols=5,
    )
    fig.show()

    # multiclass, LogisticRegression vs RandomForest
    X, y = make_classification(
        n_samples=2000,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        n_classes=5,
        n_clusters_per_class=2,  # Splits classes into multiple islands
        class_sep=0.6,  # Lower than default (1.0) to increase overlap
        flip_y=0.05,  # Adds 5% random label noise
        random_state=42,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)

    m_a = LogisticRegression(max_iter=1000, random_state=0).fit(X_tr, y_tr)
    m_b = RandomForestClassifier(n_estimators=400, random_state=0).fit(X_tr, y_tr)

    # passing just model A, model B will be DummyClassifier
    fig = compare(
        m_a,
        None,
        X_te,
        y_te,
        n_cols=4,
    )
    fig.show()

    # passing no models, but predict and probabilities of both models
    fig = compare(
        None,
        None,
        X_te,
        y_te,
        y_pred_a=m_a.predict(X_te),
        y_pred_b=m_b.predict(X_te),
        y_prob_a=m_a.predict_proba(X_te),
        y_prob_b=m_b.predict_proba(X_te),
        n_cols=4,
    )
    fig.show()
