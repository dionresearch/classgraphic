"""Diagnostic related functions."""

import numpy as np
import pandas as pd
import scipy as sp
from plotly import express as px, graph_objects as go
from sklearn.metrics import (
    confusion_matrix,
    det_curve,
    precision_recall_curve,
    auc,
    average_precision_score,
    roc_curve,
)

from classgraphic.common import get_labels
from classgraphic.viz.monitoring import missing


def class_error(model, y, y_pred, normalize=False, reference=True, **kwargs):
    """Classification error chart.

    Given a `model`, a `target` Series or array and a prediction Series or array, this visualize the
    prediction errors (for each real class, a breakdown of how many predicted by class). If normalize is False,
    it also show balance/imbalance of classes. If normalize is True, the bars all represent 100% of the class,
    and each segment, the percent of that predicted class for the real class.

    Args:
        model (sklearn model): A scikit learn model (displayed in title)
        y (series or array): the target column for classification
        y_pred (series or array): predicted values
        normalize (bool):  if True, each segment is in percent and each true class is equal to 100%
        reference (bool): add a reference line to better compare classes
        **kwargs: any Plotly kwargs for `px.bar`

    Returns:
        Figure
    """
    # labels
    labels = get_labels(model, y, as_str=False).columns
    x_labels = [str(label) + " (pred)" for label in labels]

    # data wrangling
    cm_array = confusion_matrix(y, y_pred, labels=labels)
    df = pd.DataFrame(cm_array, columns=labels).T.reset_index()
    df.columns = ["Real"] + x_labels
    df["Real"] = df["Real"].astype(str)  # in case classes are 0, 1 etc.
    df["total"] = df[x_labels].sum(axis=1)

    # Better labeling
    xaxis_title = "Count of predicted classes"
    normalized = ""
    if normalize:
        df[x_labels] = df[x_labels].divide(df["total"], axis=0) * 100
        df["total"] = 100
        xaxis_title = "Percentage of predicted classes"
        normalized = " (normalized)"

    # plot
    fig = px.bar(
        df,
        y="Real",
        x=x_labels,
        text_auto=True,
        text="total",
        orientation="h",
        **kwargs,
    )
    if reference and not normalize:
        # no point adding the line when normalized since they all align at 100%
        fig.add_vline(
            x=df["total"].min(), line_width=1, line_dash="dash", line_color="black"
        )
    fig.update_layout(
        dict(
            title=f"<b>{model} - Classification Error chart{normalized}</b>",
            xaxis=dict(title=xaxis_title),
        )
    )
    return fig


def det(model, y, y_pred, **kwargs):
    """Plot detection error tradeoff (DET) curve.

    A visualization of error rates for binary classification, plotting the probit of false negative
     rate vs. false positive rate. The interval -3, 3 from the probit is mapped to a percentage.

    Args:
        model (sklearn model): A scikit learn model (displayed in title)
        y (series or array): the target column for classification
        y_pred (series or array): predicted values
        **kwargs: any Plotly kwargs for `px.line`

    Returns:
        Figure
    """
    fpr, fnr, _ = det_curve(y, y_pred)
    df = pd.DataFrame(
        {
            "False Positive Rate": sp.stats.norm.ppf(fpr),
            "False Negative Rate": sp.stats.norm.ppf(fnr),
        }
    )

    # plot
    fig = px.line(
        df,
        x="False Positive Rate",
        y="False Negative Rate",
        range_y=[-3, 3],
        range_x=[-3, 3],
        **kwargs,
    )
    ticks = [0.001, 0.01, 0.05, 0.20, 0.5, 0.80, 0.95, 0.99, 0.999]
    tickvals = sp.stats.norm.ppf(ticks)
    ticktext = [f"{s:.0%}" if (s * 100).is_integer() else f"{s:.1%}" for s in ticks]
    fig.update_xaxes(
        tickmode="array", tickvals=tickvals, ticktext=ticktext, constrain="domain"
    )
    fig.update_yaxes(
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
        scaleanchor="x",
        scaleratio=1,
    )
    fig.update_layout(title=f"<b>{model} - DET Curve</b>", legend_orientation="v")
    return fig


def feature_importance(model, y, transpose=False, extended=False, **kwargs):
    """Feature Importance.

    Args:
        model (sklearn model): A scikit learn model (displayed in title)
        y (series or array): the target column for classification
        transpose (bool): columns become rows, rows become columns
        extended (bool): return a dataframe, besides the Plotly figure
        **kwargs: any Plotly kwargs for `px.histogram`

    Returns:
        Figure
    """
    try:
        features = model.feature_names_in_
    except AttributeError:
        features = None
    labels = get_labels(model, y)
    # depends on the scikit-learn model...
    try:
        importance = model.feature_importances_
    except AttributeError:
        importance = model.coef_
    df = pd.DataFrame(importance)
    if features is not None:
        df.columns = features
    try:
        df.index = labels
    except ValueError:
        # binary class, single value
        df.index = ["Positive"]

    if transpose:
        df = df.T
        legend_title = "class"
        xaxis_title = "coefficient"
        yaxis_title = "feature"
    else:
        legend_title = "feature"
        xaxis_title = "coefficient"
        yaxis_title = "class"

    title = "<b>Feature Importance</b>"
    fig = px.bar(df, orientation="h", title=title, **kwargs)
    fig.update_layout(
        xaxis_title=xaxis_title, yaxis_title=yaxis_title, legend_title=legend_title
    )
    if extended:
        return fig, df
    return fig


def precision_recall(model, y, y_probs, **kwargs):
    """Precision / Recall curve.

    Args:
        model (sklearn model): A scikit learn model (displayed in title)
        y (series or array): the target column for classification
        y_probs (series or array): predicted value probabilities
        **kwargs: any Plotly kwargs for `px.line`

    Returns:
        Figure
    """
    onehot = get_labels(model, y, as_str=False)

    fig = go.Figure()

    try:
        for i in range(y_probs.shape[1]):
            y_true = onehot.iloc[:, i]
            y_prob = y_probs[:, i]

            precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

            pr_auc = auc(recall, precision)
            p_score = average_precision_score(y_true, y_prob)

            name = f"{onehot.columns[i]} (AUC={pr_auc:.3f}, AP={p_score:.3f})"
            fig.add_trace(go.Scatter(x=recall, y=precision, name=name, mode="lines"))
        name = ""
    except IndexError:
        # Single / binary class
        precision, recall, thresholds = precision_recall_curve(y, y_probs)

        pr_auc = auc(recall, precision)
        p_score = average_precision_score(y, y_probs)
        name = f"AUC={pr_auc:.3f}, AP={p_score:.3f}"
        fig = px.line(
            x=recall,
            y=precision,
            labels=dict(x="Recall", y="Precision"),
        )

    fig.update_layout(
        title=f"<b>{model} - Precision Recall Curve</b><br><sub>{name}</sub>",
        xaxis_title="Recall",
        yaxis_title="Precision",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        xaxis=dict(constrain="domain"),
        legend_orientation="v",
        **kwargs,
    )
    fig.add_shape(
        type="line",
        line=dict(dash="dash", color="red"),
        x0=0,
        x1=1,
        y0=1,
        y1=0,
        name="random",
    )
    return fig


def threshold(model, y, y_probs, **kwargs):
    """Plot True Positive Rate vs False Positive Rate for all Threshold.

    Args:
        model (sklearn model): A scikit learn model (displayed in title)
        y (series or array): the target column for classification
        y_probs (series or array): predicted value probabilities

        **kwargs: any Plotly kwargs for `go.Figure`

    Returns:
        Figure
    """
    labels = get_labels(model, y, as_str=False)
    fig = go.Figure()
    try:
        for i in range(y_probs.shape[1]):
            y_true = labels.iloc[:, i]
            y_score = y_probs[:, i]

            fpr, tpr, thresholds = roc_curve(y_true, y_score)
            # Evaluating model performance at various thresholds
            df = pd.DataFrame(
                {"False Positive Rate": fpr, "True Positive Rate": tpr},
                index=thresholds,
            )
            df.index.name = "Thresholds"
            df.columns.name = "Rate"
            df = df.sort_index()
            name = f"{labels.columns[i]}"
            fig.add_trace(
                go.Scatter(
                    x=df["False Positive Rate"],
                    y=df["True Positive Rate"],
                    name=name,
                    mode="lines",
                )
            )

    except IndexError:
        # Single / binary class
        fpr, tpr, thresholds = roc_curve(y, y_probs)

        # Evaluating model performance at various thresholds
        df = pd.DataFrame(
            {"False Positive Rate": fpr, "True Positive Rate": tpr}, index=thresholds
        )
        df.index.name = "Thresholds"
        df.columns.name = "Rate"
        df = df.sort_index()

        fig = px.line(df)

    fig.update_layout(
        title=f"<b>{model} TPR and FPR at every threshold</b>",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        xaxis=dict(constrain="domain", range=[0, 1]),
        legend_orientation="v",
        **kwargs,
    )
    return fig


if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from classgraphic.template import set_default_template
    from classgraphic.viz import roc

    set_default_template("dion")

    random_state = 0
    np.random.seed(random_state)

    binary = True
    if binary:
        # Data
        X, y = make_classification(n_samples=500, random_state=random_state)

        # binary classification
        model = LogisticRegression()
        model.fit(X, y)

        # predictions
        y_score = model.predict_proba(X)[:, 1]
        y_pred = model.predict(X)

        # Figures
        # class error
        fig = class_error(model, y, y_pred, reference=True)
        fig.show()

        # normalized class error
        fig = class_error(model, y, y_pred, normalize=True)
        fig.show()

        # precision recall curve
        fig = precision_recall(model, y, y_score)
        fig.show()

        # roc curve
        # fig = roc(model, y, y_score)
        # fig.show()

        # threshold
        fig = threshold(model, y, y_score)
        fig.show(
            config={
                "displaylogo": False,
                "modeBarButtonsToAdd": [
                    "hoverClosestCartesian",
                    "hoverCompareCartesian",
                ],
            }
        )

        # for DET
        X, y = make_classification(n_samples=1000, random_state=random_state)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.4, random_state=random_state
        )
        svc_model = SVC(random_state=0).fit(X_train, y_train)
        y_pred = svc_model.decision_function(X_test)

        # DET
        fig = det(svc_model, y_test, y_pred, template="plotly")
        fig.show()

    multivar = True
    if multivar:
        df = px.data.iris()
        X = df.drop(columns=["species", "species_id"])
        y = df["species"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.6, random_state=random_state
        )

        # Fit the model
        lr_model = LogisticRegression(max_iter=200)
        lr_model.fit(X_train, y_train)
        y_probs = lr_model.predict_proba(X_test)
        y_pred = lr_model.predict(X_test)

        # class error
        fig = class_error(lr_model, y_test, y_pred)
        fig.show()

        # feature importance
        fig = feature_importance(lr_model, y)
        fig.show()

        fig = feature_importance(lr_model, y, transpose=True)
        fig.show()

        # precision recall curve
        fig = precision_recall(lr_model, y_test, y_probs)
        fig.show()

        # multiclass roc
        # fig = roc(lr_model, y_test, y_probs)
        # fig.show()

        # threshold
        fig = threshold(lr_model, y_test, y_probs)
        fig.show()

        # add missing values
        X = X.mask(np.random.random(X.shape) < 0.05)

        # Missing values
        fig = missing(X, template="plotly_white")
        fig.show()
