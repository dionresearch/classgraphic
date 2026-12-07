"""Performance related functions."""

import numpy as np
import pandas as pd
from plotly import graph_objects as go, express as px
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, roc_auc_score, auc

from classgraphic.common import get_labels


def roc(model, y, y_probs, ovo=False, ovr=True, **kwargs):
    """Plot Receiver Operating Characteristic (ROC) curve.

    Args:
        model (sklearn model): A scikit learn model (displayed in title)
        y (series or array): the target column for classification
        y_probs (series or array): predicted value probabilities
        ovo (bool): if True, display One vs One macro average and weighted AUC (multiclass)
        ovr (bool): if True, display One vs Rest macro average and weighted AUC (multiclass)
        **kwargs: any Plotly kwargs for `go.Figure`

    Returns:
        Figure
    """
    labels = get_labels(model, y, as_str=False)

    # Create an empty figure, and iteratively add new lines
    # every time we compute a new class
    fig = go.Figure(**kwargs)
    auc_str = ""
    try:
        for i in range(y_probs.shape[1]):
            y_true = labels.iloc[:, i]
            y_score = y_probs[:, i]

            fpr, tpr, _ = roc_curve(y_true, y_score)
            auc_score = roc_auc_score(y_true, y_score)
            name = f"{labels.columns[i]} (AUC={auc_score:.3f})"
            fig.add_trace(go.Scatter(x=fpr, y=tpr, name=name, mode="lines"))
        ovo_text = ""
        if ovo:
            macro_roc_auc_ovo = roc_auc_score(
                y, y_probs, multi_class="ovo", average="macro"
            )
            weighted_roc_auc_ovo = roc_auc_score(
                y, y_probs, multi_class="ovo", average="weighted"
            )
            ovo_text = (
                f"macro-average OVO AUC={macro_roc_auc_ovo:.3f},"
                f" weighted-average OVO AUC={weighted_roc_auc_ovo:.3f}"
            )
        ovr_text = ""
        if ovr:
            macro_roc_auc_ovr = roc_auc_score(
                y, y_probs, multi_class="ovr", average="macro"
            )
            weighted_roc_auc_ovr = roc_auc_score(
                y, y_probs, multi_class="ovr", average="weighted"
            )
            if ovo:
                ovr_text = ", "
            ovr_text += (
                f"macro-average OVO AUC={macro_roc_auc_ovr:.3f},"
                f" weighted-average OVO AUC={weighted_roc_auc_ovr:.3f}"
            )
        title = f"<b>{model} ROC Curve</b><br><sub>{ovo_text}{ovr_text}</sub></b>"
    except IndexError:
        # Single / binary class
        fpr, tpr, thresholds = roc_curve(y, y_probs)
        auc_score = roc_auc_score(y, y_probs)
        auc_str = f"AUC = {auc_score:.3f}"
        df = pd.DataFrame({"False Positive Rate": fpr, "True Positive Rate": tpr})
        title = f"<b>{model} ROC Curve</b><br><sub>{auc_str}</sub></b>"
        fig = px.line(df, x="False Positive Rate", y="True Positive Rate")

    fig.update_layout(
        title=title,
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        xaxis=dict(constrain="domain"),
        legend_orientation="v",
        **kwargs,
    )
    # random threshold line
    fig.add_shape(
        type="line",
        line=dict(dash="dash", color="red"),
        x0=0,
        x1=1,
        y0=0,
        y1=1,
        name="random",
    )
    return fig


def _sort_pos(y, y_probs):
    """Sort binary targets and positive-class probabilities.

    Args:
        y (series or array): the target column for classification
        y_probs (series or array): predicted value probabilities

    Returns:
        tuple(numpy.ndarray, numpy.ndarray): sorted targets, sorted
        positive-class probabilities (highest probability first).
    """
    y_probs = np.asarray(y_probs)
    if y_probs.ndim == 2:
        # keep the positive-class (second column) probability
        y_probs = y_probs[:, 1]
    y = np.asarray(y)
    order = np.argsort(y_probs)[::-1]
    return y[order], y_probs[order]


def cumulative_gains(model, y, y_probs, **kwargs):
    """Plot cumulative gains chart.

    The gains curve shows the percentage of positive targets captured as a
    function of the percentage of the population sampled, sorted by predicted
    probability. The diagonal is a random model reference.

    Args:
        model (sklearn model): A scikit learn model (displayed in title)
        y (series or array): the target column for classification
        y_probs (series or array): predicted value probabilities
        **kwargs: any Plotly kwargs for `go.Figure`

    Returns:
        Figure
    """
    y_sorted, _ = _sort_pos(y, y_probs)
    n = len(y_sorted)
    total_pos = y_sorted.sum()

    if n == 0 or total_pos == 0:
        raise ValueError("cumulative_gains requires positive labels in y.")

    # cumulative gain per record, prepended with the (0, 0) origin
    cum_pos = np.cumsum(y_sorted)
    gains = np.concatenate([[0], cum_pos / total_pos])
    x = np.concatenate(([0.0], np.arange(1, n + 1) / n))

    fig = go.Figure(**kwargs)
    fig.add_trace(go.Scatter(x=x, y=gains, mode="lines", name="Gains"))

    title = (
        f"<b>{model} - Cumulative Gains</b><br><sub>Area Under Curve "
        f"({auc(gains, x):.3f})</sub>"
    )
    fig.update_layout(
        title=title,
        xaxis_title="Percentage of Population",
        yaxis_title="Percentage of Targets",
        xaxis=dict(range=[0, 1], constrain="domain"),
        yaxis=dict(range=[0, 1]),
        **kwargs,
    )
    # random reference line (perfect random model)
    fig.add_shape(
        type="line",
        line=dict(dash="dash", color="red"),
        x0=0,
        x1=1,
        y0=0,
        y1=1,
        name="random",
    )
    return fig


def lift(model, y, y_probs, **kwargs):
    """Plot lift chart.

    The lift curve compares the model's cumulative gains against a random
    model: a value of 1 means the model performs as well as random. It should
    start high (best model) and decrease to 1 at 100% of the population.

    Args:
        model (sklearn model): A scikit learn model (displayed in title)
        y (series or array): the target column for classification
        y_probs (series or array): predicted value probabilities
        **kwargs: any Plotly kwargs for `go.Figure`

    Returns:
        Figure
    """
    y_sorted, _ = _sort_pos(y, y_probs)
    n = len(y_sorted)
    total_pos = y_sorted.sum()

    if n == 0 or total_pos == 0:
        raise ValueError("lift requires positive labels in y.")

    x = np.arange(1, n + 1) / n
    # cumulative gain normalized by total positives
    gains = np.cumsum(y_sorted) / total_pos
    # lift = % of positives captured at this threshold / % of population
    lift_values = gains / x

    fig = go.Figure(**kwargs)
    fig.add_trace(go.Scatter(x=x, y=lift_values, mode="lines", name="Lift"))
    fig.add_hline(y=1, line=dict(dash="dash", color="red"), name="random")

    title = f"<b>{model} - Lift</b>"
    fig.update_layout(
        title=title,
        xaxis_title="Percentage of Population",
        yaxis_title="Lift",
        xaxis=dict(range=[0, 1], constrain="domain"),
        **kwargs,
    )
    return fig


def calibration(model, y, y_probs, n_bins=10, **kwargs):
    """Plot a calibration chart (reliability diagram).

    The reliability diagram compares the model's confidence (average predicted
    probability in each bin) against the observed frequency of positives. A
    perfectly calibrated model follows the diagonal; points above it are
    over-confident, points below under-confident.

    Args:
        model (sklearn model): A scikit learn model (displayed in title)
        y (series or array): the target column for classification
        y_probs (series or array): predicted value probabilities
        n_bins (int): number of bins used to discretize confidence
        **kwargs: any Plotly kwargs for `go.Figure`

    Returns:
        Figure
    """
    y = np.asarray(y)
    probs_sorted = np.asarray(y_probs)
    if probs_sorted.ndim == 2:
        positive_label = model.classes_[1]
        y = (y == positive_label).astype(int)
        probs_sorted = probs_sorted[:, 1]
    y_sorted = _sort_pos(y, probs_sorted)[0]
    n = len(y_sorted)
    total_pos = y_sorted.sum()

    if n == 0 or total_pos == 0:
        raise ValueError("calibration requires positive labels in y.")

    frac_pos, mean_pred = calibration_curve(
        y_sorted, probs_sorted, n_bins=n_bins, strategy="uniform"
    )

    fig = go.Figure(**kwargs)
    fig.add_trace(
        go.Scatter(x=mean_pred, y=frac_pos, mode="markers+lines", name="Model")
    )
    # perfect calibration reference
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(dash="dash", color="red"),
            name="Perfect calibration",
        )
    )
    rms = np.sqrt(np.mean((frac_pos - mean_pred) ** 2))
    title = f"<b>{model} - Calibration</b><br><sub>Uncertainty {rms:.3f}</sub>"
    fig.update_layout(
        title=title,
        xaxis_title="Average Predicted Probability",
        yaxis_title="Observed Frequency",
        xaxis=dict(range=[0, 1], constrain="domain"),
        yaxis=dict(range=[0, 1]),
        **kwargs,
    )
    return fig


if __name__ == "__main__":
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from classgraphic.template import set_default_template

    set_default_template("dion")

    X, y = load_iris(return_X_y=True)
    y = pd.Series(y, name="species")
    X = pd.DataFrame(
        X, columns=["sepal_length", "sepal_width", "petal_length", "petal_width"]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Multiclass ROC (One vs One)
    fig = roc(model, y_test, model.predict_proba(X_test), ovo=True)
    fig.show()

    # Multiclass ROC (One vs Rest)
    fig = roc(model, y_test, model.predict_proba(X_test), ovr=True)
    fig.show()

    # Binary: gains and lift need positive labels; keep class 0 vs the rest
    binary = y_test == 0
    probs = model.predict_proba(X_test)[:, 1]
    fig = cumulative_gains(model, binary, probs)
    fig.show()

    fig = lift(model, binary, probs)
    fig.show()

    # Multiclass calibration chart
    fig = calibration(model, y_test, model.predict_proba(X_test))
    fig.show()
