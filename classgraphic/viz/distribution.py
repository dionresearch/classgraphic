"""Class distribution and prediction visualizations.

Holds functions that describe the distribution of classes and of predicted scores.
"""

import numpy as np
import plotly.express as px
import pandas as pd

from classgraphic.common import get_labels, value_count


def class_imbalance(
    y,
    y2=None,
    condition=None,
    sort=False,
    ascending=False,
    reference=True,
    always_bar=False,
    barmode="stack",
    **kwargs,
):
    """Class imbalance visualization.

    Given a `target` Series or array (eg. y, y_test, y_train), this visualize the balance/imbalance of
    classes. For binary classification, the default is a pie chart. For multiclass, it is a bar chart.

    Args:
        y (series or array): usually, the target column for classification
        condition (str): added to title. Something like 'train', 'test'
        sort (bool): if True, data will be sorted by class count
        ascending (bool): if True, sort ascending, else descending
        reference (bool): add a reference line to better compare classes
        always_bar (bool): it True, for binary classification use bar instead of pie chart
        barmode (str): bar mode for the multiclass bar chart. One of 'stack', 'group',
        'relative', 'overlay'. Defaults to 'stack'.
        **kwargs: any Plotly kwargs for `px.pie` or `px.bar`

    Returns:
        Figure
    """
    if condition is None:
        condition = ""
        for_text = ""
    else:
        for_text = " for "
    title = f"<b>Data set classes counts{for_text}{condition}</b>"

    # data wrangling
    values = value_count(y)  # dict of classes, count as list, for Pandas
    df = pd.DataFrame(values).T.reset_index()
    df.columns = ["class", "count"]

    if y2 is not None:
        values2 = value_count(y2)
        df2 = pd.DataFrame(values2).T.reset_index()
        df2.columns = ["class", "count"]
        text = "y"
        text2 = "y2"
        if "," in condition:
            text, text2 = condition.split(",")

        df["set"] = text
        df2["set"] = text2
        df = pd.concat([df, df2], axis="index")
        pattern_shape_map = {}
        pattern_shape_map[text] = ""
        pattern_shape_map[text2] = "/"

    else:
        df["set"] = ""
        pattern_shape_map = {}
    # plot
    if not always_bar and len(values.keys()) == 2:
        # binary, use pie
        fig = px.pie(
            df, values="count", names="class", facet_col="set", title=title, **kwargs
        )
        if reference:
            fig.add_shape(
                type="line",
                line=dict(width=2, dash="dash", color="black"),
                x0=0.5,
                x1=0.5,
                y0=-0.1,
                y1=1.1,
            )
    else:

        # bar chart it is
        if sort:
            df = df.sort_values(by="count", ascending=ascending)
        if y2 is not None:
            # have to make two different bar() calls, else legend is wrong
            fig = px.bar(
                df,
                x="count",
                y="class",
                color="class",
                barmode=barmode,
                pattern_shape="set",
                pattern_shape_map=pattern_shape_map,
                **kwargs,
            )
        else:
            fig = px.bar(
                df, x="count", y="class", color="class", barmode=barmode, **kwargs
            )
        title += f"<br><sub>{barmode=}</sub>"
        if reference:
            if y2 is not None:
                fig.add_vline(
                    x=df["count"][df["set"] == text].min(),
                    line_width=1,
                    line_dash="solid",
                    line_color="black",
                    annotation_text=f"{text} min()",
                )
                fig.add_vline(
                    x=df["count"][df["set"] == text2].min(),
                    line_width=1,
                    line_dash="dash",
                    line_color="black",
                    annotation_text=f"{text2} min()",
                )
            else:
                fig.add_vline(
                    x=df["count"].min(),
                    line_width=1,
                    line_dash="solid",
                    line_color="black",
                    annotation_text=f"{condition} min()",
                )
    fig.update_layout(
        dict(
            title=title,
        )
    )
    return fig


def prediction_histogram(
    model,
    y,
    y_probs,
    nbins=50,
    barmode="overlay",
    reference=True,
    extended=False,
    **kwargs,
):
    """Prediction Histogram chart.

    Args:
        model (sklearn model): A scikit learn model (displayed in title)
        y (series or array): the target column for classification
        y_probs (series or array): predicted value probabilities
        nbins (int): number of bins, default to 50
        barmode (str): one of ['stack', 'group', 'overlay', 'relative', None], defaults to overlay
        reference (bool): add a reference line to better compare classes
        extended (bool): return a dataframe, besides the Plotly figure
        **kwargs: any Plotly kwargs for `px.histogram`

    Returns:
        Figure
    """
    # data wrangling
    labels = get_labels(model, y)
    df1 = pd.DataFrame({"Real": y})
    df1["Real"] = df1["Real"].astype(str)
    df2 = pd.DataFrame(y_probs)
    if y_probs.shape == y.shape:
        color = "Real"
        y = None
        x = "Score"
        df = pd.concat([df1, df2], axis=1, ignore_index=True)
        df.columns = ["Real", "Score"]
        pattern = None
        legend_title = "Real"
    else:
        pattern = "Real"
        color = None
        x = labels
        y = None
        df = pd.concat([df1, df2], axis=1, ignore_index=True)
        df.columns = ["Real"] + labels
        legend_title = "Predicted, Real"
        df = df.sort_values(by=["Real"])
        df["sum"] = df[labels].fillna(0).sum(axis=1)
    # Plot
    fig = px.histogram(
        df,
        x=x,
        y=y,
        color=color,
        range_x=[0, 1],
        nbins=nbins,
        title=f"<b>{model} - Prediction Histogram</b><br><sub>{barmode=:}</sub>",
        barmode=barmode,
        pattern_shape=pattern,
        **kwargs,
    )
    fig.update_layout(xaxis_title="Score", legend_title=legend_title)
    if reference:
        fig.add_vline(0.5, line_width=1, line_dash="dash", line_color="black")
    if extended:
        return fig, df

    return fig


def score_distribution(
    model,
    y,
    y_probs,
    nbins=50,
    barmode="overlay",
    extended=False,
    **kwargs,
):
    """Score Distribution chart.

    Histogram of the predicted class probabilities, split by the true class.
    This is a quick visual check for class separability and calibration.

    Args:
        model (sklearn model): A scikit learn model (displayed in title)
        y (series or array): the target column for classification
        y_probs (series or array): predicted value probabilities
        nbins (int): number of bins, default to 50
        barmode (str): one of ['stack', 'group', 'overlay', 'relative', None], defaults to overlay
        extended (bool): return a dataframe, besides the Plotly figure
        **kwargs: any Plotly kwargs for `px.histogram`

    Returns:
        Figure or (Figure, dataframe) if extended
    """
    # data wrangling
    labels = get_labels(model, y)
    y = np.asarray(y)
    y_probs = np.asarray(y_probs)
    if y_probs.ndim == 1:
        y_probs = y_probs.reshape(-1, 1)
        columns = ["Score"]
    else:
        columns = labels
    score_df = pd.DataFrame(y_probs, columns=columns)
    score_df.insert(0, "Real", y.astype(str))
    long = score_df.melt(id_vars="Real", value_name="_v", var_name="Class")
    long = long.rename(columns={"_v": "Score"})
    long = long.sort_values(by="Real").reset_index(drop=True)
    # Plot
    fig = px.histogram(
        long,
        x="Score",
        color="Real",
        nbins=nbins,
        title=f"<b>{model} - Score Distribution</b><br><sub>{barmode=:}</sub>",
        barmode=barmode,
        **kwargs,
    )
    fig.update_layout(xaxis_title="Score", legend_title="Real")
    if extended:
        ext = score_df.sort_values(by="Real").reset_index(drop=True)
        return fig, ext
    return fig


if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression
    from sklearn.datasets import make_classification
    from classgraphic.template import set_default_template
    from sklearn.model_selection import train_test_split

    set_default_template("dion")

    random_state = 0
    np.random.seed(random_state)

    # Data
    X, y = make_classification(n_samples=500, random_state=random_state)

    # Class split, pie chart
    fig = class_imbalance(y, reference=True)
    fig.show()

    # class split, bar chart
    fig = class_imbalance(y, reference=True, always_bar=True)
    fig.show()

    # binary classification
    model = LogisticRegression()
    model.fit(X, y)

    # predictions
    y_score = model.predict_proba(X)[:, 1]
    y_pred = model.predict(X)

    # Figures

    # prediction histogram
    fig = prediction_histogram(model, y, y_score)
    fig.show()

    df = px.data.iris()
    X = df.drop(columns=["species", "species_id"])
    y = df["species"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.6, random_state=random_state
    )

    # Class split
    fig = class_imbalance(y_train, y_test, condition="train,test", sort=True)
    fig.show()

    fig = class_imbalance(y_train, condition="train", sort=True)
    fig.show()

    # Fit the model
    lr_model = LogisticRegression(max_iter=200)
    lr_model.fit(X_train, y_train)
    y_probs = lr_model.predict_proba(X_test)
    y_pred = lr_model.predict(X_test)

    # prediction histogram
    fig, ph_df = prediction_histogram(
        lr_model, y_test, y_probs, extended=True, template="seaborn"
    )
    fig.show()
    ph_df.to_csv("results.csv")
