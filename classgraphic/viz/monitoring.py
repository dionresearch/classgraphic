"""Monitoring related functions."""

import warnings

import numpy as np
import pandas as pd
from plotly import express as px, graph_objects as go
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from classgraphic.common import missing_matrix


def missing(X, warning=True, **kwargs):
    """Missing data heatmap.

    Missing is defined here as NaN on numerical data types.

    Args:
        X (sklearn model): A scikit learn model (displayed in title)
        warning (bool): Issue a warning if there are some missing values.
        **kwargs: any Plotly kwargs for `px.imshow`

    Returns:
        Figure
    """
    # data wrangling
    data = missing_matrix(X)

    if type(data) is pd.DataFrame:
        missing_count = int(data.sum().sum())
    else:
        missing_count = int(sum(data.flatten()))

    missing_text = f"missing: {missing_count}"

    # plot
    if missing_count:
        try:
            missing_array = data.to_numpy(dtype=int)
            fig = px.imshow(
                missing_array,
                x=data.columns.astype(str),
                aspect="auto",
                labels=dict(color="Missing Value (1 = True)"),
                **kwargs,
            )
        except AttributeError:
            # already an array, no column names
            missing_array = data
            fig = px.imshow(
                missing_array,
                aspect="auto",
                labels=dict(color="Missing Value (1 = True)"),
                **kwargs,
            )
        if warning:
            warnings.warn("The dataset has missing (None or NaN) values.")
    else:
        fig = px.imshow(
            data,
            zmin=0,
            zmax=1,
            aspect="auto",
            labels=dict(color="Missing Value"),
            **kwargs,
        )
    fig.update_coloraxes(showscale=False)

    fig.update_layout(
        title=f"<b>Missing Data (NaN, None)</b><br><sub>{missing_text}</sub>",
        xaxis_title="Feature",
        yaxis_title="Row",
    )
    return fig


def model_monitor(
    y,
    y_pred,
    y_score,
    score="auc",
    time=None,
    window=1,
    n_bins=None,
    reference=None,
    **kwargs,
):
    """Model performance / stability over time.

    Evaluates a performance metric across time windows (strata) as a proxy for model monitoring.
    The metric is computed on consecutive slices of the data, allowing the detection of performance
    drift and instability (e.g. as the real-world data drifts). While the other plots are static
    snapshots taken after training, this plot is meant to track a model in production.

    Args:
        y (series or array): the target column for classification, in temporal order
        y_pred (series or array): predicted values, in the same order as y
        y_score (series or array): predicted score/probabilities, in the same order as y
            Used for the `auc` score. For binary metrics (f1, precision, recall, accuracy),
            y_score may be ignored.
        score (str): one of 'auc' (area under the ROC curve), 'accuracy', 'f1', 'precision',
            'recall'
        time (series or array): optional time index. Defaults to a range index when None.
            Used as the x-axis. Must be the same length as y.
        window (int): the size of the rolling time windows over which the metric is computed.
            Defaults to 1, i.e. one score per observation. Ignored if `n_bins` is set.
        n_bins (int): optional, if set, `window` is ignored and the data is split into
            `n_bins` equally sized slices.
        reference (tuple or None): optional, a (x0, x1) range to overlay a shaded reference band.
            If x0 and/or x1 are None, they are derived from the time index.
        **kwargs: any Plotly kwargs for `px.line`

    Returns:
        Figure
    """
    y = pd.Series(y)
    y_pred = pd.Series(y_pred)
    time = pd.Series(time) if time is not None else pd.RangeIndex(len(y))

    if len(time) != len(y):
        raise ValueError("time must be the same length as y.")

    if n_bins is not None:
        bins = pd.qcut(np.arange(len(y)), q=n_bins, labels=False, duplicates="drop")
        grouped = pd.DataFrame(
            {"time": time, "y": y, "y_pred": y_pred, "score": y_score}
        ).groupby(bins, sort=True)
    else:
        if window < 1:
            raise ValueError("window must be a positive integer.")
        window_index = np.arange(len(y)) // window
        grouped = pd.DataFrame(
            {"time": time, "y": y, "y_pred": y_pred, "score": y_score}
        ).groupby(window_index, sort=True)

    def compute(group):
        row_y = group["y"].values
        row_pred = group["y_pred"].values
        if score == "auc":
            row_score = group["score"].values
            try:
                return roc_auc_score(row_y, row_score)
            except (ValueError, IndexError):
                # not enough classes in this window, fall back to accuracy
                return accuracy_score(row_y, row_pred)
        if score == "accuracy":
            return accuracy_score(row_y, row_pred)
        if score == "f1":
            return f1_score(row_y, row_pred)
        if score == "precision":
            return precision_score(row_y, row_pred)
        if score == "recall":
            return recall_score(row_y, row_pred)
        raise ValueError(f"score={score} not available.")

    times = []
    scores = []
    for _, group in grouped:
        times.append(float(group["time"].mean()))
        scores.append(compute(group))
    df = pd.DataFrame({"Time": times, score: scores})

    # plot
    fig = px.line(df, x="Time", y=score, **kwargs)

    if reference is not None:
        x0, x1 = reference
        if x0 is None:
            x0 = df[score].min()
        if x1 is None:
            x1 = df[score].max()
        fig.add_shape(
            type="rect",
            xref="x",
            yref="paper",
            x0=x0,
            x1=x1,
            y0=0,
            y1=1,
            fillcolor="rgba(128, 128, 128, 0.2)",
            line=dict(width=0),
        )

    fig.update_layout(
        title=f"<b>Model Monitor - {score} over time</b>",
        xaxis_title="Time",
        yaxis_title=score.upper(),
        **kwargs,
    )
    return fig


def training_curve(loss_history, val_loss=None, metrics=None, time=None, **kwargs):
    """Training / Validation loss (or metric) curves.

    The most standard visualization for diagnosing overfitting and underfitting during the
    training process itself. Plots the training loss against the validation loss per epoch.

    Args:
        loss_history (list, ndarray, series, or dict): training loss, one value per epoch.
            The metric is assumed to be a loss to be minimized (lower is better). If a dict, the
            training loss is read from `loss_history["train"]` and the validation loss from
            `loss_history["val_loss"]` (which may be None).
        val_loss (list or ndarray): validation loss, one value per epoch, matching loss_history.
        metrics (list of dict): optional, additional metrics to overlay, each formatted as
            {"name": str, "train": [...], "val": [...]} where `val` may be None. Each metric
            is plotted as its own pair of training/validation lines.
        time (list or ndarray): optional time/epoch index. Defaults to a range index (0, 1, 2, ...)
            when None. Used as the x-axis. Must be the same length as the losses.
        **kwargs: any Plotly kwargs for `go.Scatter`

    Returns:
        Figure
    """
    if not isinstance(loss_history, dict):
        if not isinstance(loss_history, (list, np.ndarray, pd.Series)):
            raise ValueError(
                "loss_history must be a list, ndarray, series or dict of losses."
            )
        train = np.asarray(loss_history, dtype=float)
        val = np.asarray(val_loss, dtype=float) if val_loss is not None else None
        if val is not None and len(val) != len(train):
            raise ValueError("train and validation losses must be the same length.")
    else:
        train = np.asarray(loss_history["train"], dtype=float)
        val = loss_history.get("val_loss")
        val = None if val is None else np.asarray(val, dtype=float)

    if time is None:
        time = np.arange(len(train))
    else:
        time = np.asarray(time)
        if len(time) != len(train):
            raise ValueError("time must be the same length as the losses.")

    # build the base loss curves
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=time, y=train, mode="lines+markers", name="Training", **kwargs)
    )
    if val is not None:
        fig.add_trace(
            go.Scatter(x=time, y=val, mode="lines+markers", name="Validation", **kwargs)
        )

    # optional additional metrics
    if metrics:
        for metric in metrics:
            name = metric["name"]
            m_train = np.asarray(metric["train"], dtype=float)
            m_val = metric.get("val")
            m_val = None if m_val is None else np.asarray(m_val, dtype=float)
            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=m_train,
                    mode="lines+markers",
                    name=f"{name} (train)",
                    **kwargs,
                )
            )
            if m_val is not None:
                fig.add_trace(
                    go.Scatter(
                        x=time,
                        y=m_val,
                        mode="lines+markers",
                        name=f"{name} (val)",
                        **kwargs,
                    )
                )

    fig.update_layout(
        title=(
            "<b>Training & Validation Losses</b>"
            if val is not None
            else "<b>Training Losses</b>"
        ),
        xaxis_title="Epoch",
        yaxis_title="Loss",
    )
    return fig


def view(X, y_real, y_pred=None, nobs=10, extended=False, **kwargs):
    """Scatter view of X, for y and predicted.

    Args:
        X (DataFrame or serues or array): feature data to view
        y_real (series or array): the target column for classification matching X
        y_pred (series or array): optional, predicted value probabilities matching X
        nobs (int): number of observations to display
        extended (bool): if True, return dataframe
        **kwargs: any Plotly kwargs for `px.scatter`

    Returns:
        Figure
    """
    if type(X) is pd.DataFrame:
        df = X
    elif type(X) is pd.Series:
        df = X.to_frame()
    else:
        df = pd.DataFrame(X)
    feature_count = len(df.columns)
    if type(y_real) is pd.DataFrame:
        df2 = y_real
    elif type(y_real) is pd.Series:
        df2 = y_real.to_frame()
    else:
        df2 = pd.DataFrame(y_real)
    df2.columns = ["Real"]
    legend_title = "Real"

    df[list(df2.columns)] = df2.copy()

    if y_pred is not None:
        if type(y_pred) is pd.DataFrame:
            df2 = y_pred
        elif type(y_pred) is pd.Series:
            df2 = y_pred.to_frame()
        else:
            df2 = pd.DataFrame(y_pred)
        df2.columns = ["Predicted"]
        name = list(df.columns)
        name.append("Predicted")
        df = df.reset_index()
        df = pd.concat([df, df2], axis=1, ignore_index=True)
        df = df.drop(0, axis=1)  # removing "index"
        df.columns = name
        legend_title = "Predicted, Real"

    df = df.head(nobs)
    df = df.sort_values(by=["Real"])
    symbol = None
    scatter_args = {}
    params = ["x", "y", "z", "size"]
    for i in range(feature_count):
        try:
            param = params.pop()
        except IndexError:
            break
        scatter_args[param] = df.columns[i]
    if y_pred is not None:
        symbol = df.columns[-1]
        scatter_args["color"] = df.columns[-2]
    else:
        scatter_args["color"] = df.columns[-1]
    scatter_args["symbol"] = symbol

    if feature_count == 2:
        fig = px.scatter(
            df,
            x=df.columns[0],
            y=df.columns[1],
            color=df.columns[2],
            symbol=symbol,
            **kwargs,
        )
    elif feature_count > 2:
        fig = px.scatter_3d(df, **scatter_args, **kwargs)
    fig.update_layout(
        title="Scatter view of X, for y and predicted", legend_title=legend_title
    )
    if extended:
        return fig, df
    return fig


if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from classgraphic.template import set_default_template

    set_default_template("dion")

    random_state = 0
    np.random.seed(random_state)

    df = px.data.iris()
    X = df.drop(columns=["species", "species_id"])
    y = df["species"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.6, random_state=random_state
    )

    # Fit the model
    lr_model = LogisticRegression(max_iter=100)
    lr_model.fit(X_train, y_train)
    y_probs = lr_model.predict_proba(X_test)
    y_pred = lr_model.predict(X_test)

    # view
    fig = view(X_test, y_test, y_pred)
    fig.show()

    # add 10 missing values
    index = np.random.choice(X_train.size, 10, replace=False)
    arr = X_train.to_numpy().copy()
    arr.flat[index] = np.nan
    X_train = pd.DataFrame(arr, index=X_train.index, columns=X_train.columns)

    # Missing values
    fig = missing(X_train)
    fig.show()
