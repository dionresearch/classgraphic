"""Classification tables, in plotly and pandas format."""

import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    matthews_corrcoef,
)

from classgraphic.common import (
    complementary_hex_color,
    get_labels,
    heatmap_colorscale,
    light_theme,
    pio,
    value_count,
)


def class_imbalance_table(
    y,
    y2=None,
    condition=None,
    sort=False,
    ascending=False,
    extended=False,
    colorscale=None,
    template=None,
    **kwargs,
):
    """Class imbalance table.

    Given a `target` Series or array (eg. y, y_test, y_train), this visualize the balance/imbalance of
    classes.

    Args:
        y (series or array): usually, the target column for classification
        y2 (series or array): optional. If provided an additional count column will allow for comparison
        condition (str): added to title. Something like 'train', 'test', 'train and test', 'real and test'
        sort (bool): if True, data will be sorted by class count
        ascending (bool): if True, sort ascending, else descending
        extended (bool): return a dataframe, besides the Plotly table figure
        colorscale (str or list): plotly named colorscale (`blues`, `burgyl_r`...) or 2d list mapping
        template (str): template name to use - uses heatmap `colorscale`, not table colors to provide alternating colors
        **kwargs: any Plotly kwargs for go.Table

    Returns:
        Figure (, Dataframe if extended)
    """
    if condition is None:
        condition = ""
    else:
        condition = " - " + condition  # add separator

    # data wrangling
    values = value_count(y)  # dict of classes, count as list, for Pandas
    df = pd.DataFrame(values).T.reset_index()
    df.columns = ["class", "count(y)"]

    if y2 is not None:
        # we are comparing
        values2 = value_count(y2)
        df2 = pd.DataFrame(values2).T.reset_index()
        df2.columns = ["class", "count(y2)"]
        df = pd.merge(df, df2, on="class", how="outer")

    if sort:
        df = df.sort_values(by="class", ascending=ascending)
    total = y.shape

    title = (
        f"<b>Data set classes{condition}</b><br><sub>Total observations: {total})</sub>"
    )

    fig = table(
        df,
        title=title,
        format=[None, ".3~f", ".3~f", ".3~f", None],
        named_index=False,
        colorscale=colorscale,
        template=template,
    )

    if extended:
        return fig, df
    return fig


def classification_table(
    model, y, y_pred, extended=False, colorscale=None, template=None, **kwargs
):
    """Classification report table.

    Renders the scikit-learn classification report (precision, recall, F1,
    support per class) plus accuracy and balanced accuracy as a plotly table.

    Args:
        model: scikit-learn model (displayed in title)
        y (series or array): usually, the target column for classification
        y_pred (series or array): predicted values
        extended (bool): return a dataframe, besides the Plotly table figure
        colorscale (str or list): plotly named colorscale (`blues`, `burgyl_r`...) or 2d list mapping
        template (str): template name to use - uses heatmap `colorscale`, not table colors to provide alternating colors
        **kwargs: any Plotly kwargs for go.Table

    Returns:
        Figure (, Dataframe if extended)
    """
    # data wrangling
    labels = get_labels(model, y, as_str=False).columns

    # data wrangling
    cr_dict = classification_report(y, y_pred, labels=labels, output_dict=True)
    accuracy = cr_dict.pop("accuracy")
    balanced_accuracy = balanced_accuracy_score(
        y,
        y_pred,
    )
    df = pd.DataFrame.from_dict(cr_dict).T
    df = df.reset_index()
    metric = df["index"].copy()
    df["index"] = "<b>" + df["index"] + "</b>"
    df = df.rename({"index": "metric"}, axis=1)

    # plot
    if round(accuracy, 3) == round(balanced_accuracy, 3):
        title = (
            f"<b>{model} - Classification Report</b><br>"
            f"<sub>Accuracy: {accuracy:.3f}"
        )
    else:
        title = (
            f"<b>{model} - Classification Report</b><br>"
            f"<sub>Accuracy: {accuracy:.3f}, Balanced Accuracy: {balanced_accuracy:.3f}"
        )

    fig = table(
        df,
        title,
        format=[None, ".3~f", ".3~f", ".3~f", None],
        colorscale=colorscale,
        template=template,
        **kwargs,
    )
    if extended:
        df["metric"] = metric
        return fig, df
    return fig


def comparison_table(
    model_a,
    model_b=None,
    X=None,
    y=None,
    y_pred_a=None,
    y_pred_b=None,
    y_prob_a=None,
    y_prob_b=None,
    labels=None,
    average="default",
    extended=False,
    colorscale=None,
    template=None,
    **kwargs,
):
    """Comparison table.

    Similar to the compare report, but in a table format.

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
        labels (list): list of labels, optional.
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
    from classgraphic.metrics import compute_metrics, resolve
    from sklearn.dummy import DummyClassifier
    from sklearn.utils.multiclass import unique_labels

    labels = unique_labels(np.asarray(y)) if labels is None else labels
    if average == "default":
        if len(labels) == 2:
            average = "binary"
        else:
            average = "macro"

    b_str = "Model B"
    if model_b is None and y_pred_b is None and y_prob_b is None:
        model_b = DummyClassifier(strategy="stratified", random_state=42)
        if X is None and y is None:
            raise ValueError(
                "Model B is None and no X,y provided, can't fit a DummyClassifier"
            )
        if X is None:
            X = y.copy()  # OK: it is a dummy classifier, doesn't use features
        model_b.fit(X, y)
        b_str = "DummyClassifier"
        y_pred_b = model_b.predict(X)
        y_prob_b = model_b.predict_proba(X)
    else:
        y_pred_b = resolve(X, model_b, y_pred_b, is_pred=True)
    y_pred_a = resolve(X, model_a, y_pred_a, is_pred=True)

    metrics = compute_metrics(
        model_a, model_b, X, y, y_pred_a, y_pred_b, y_prob_a, y_prob_b, labels, average
    )

    data_dict = {
        "metric": [],
        "value_a": [],
        "value_b": [],
        "status": [],
        "comment": [],
    }
    for metric in metrics:
        a1 = ""
        a2 = ""
        b1 = ""
        b2 = ""
        if metric["value_a"] > metric["value_b"] and "higher" in metric["direction"]:
            a1, a2 = "<b>", "</b>"
            b1, b2 = "<i>", "</i>"
        elif metric["value_a"] > metric["value_b"] and "lower" in metric["direction"]:
            b1, b2 = "<b>", "</b>"
            a1, a2 = "<i>", "</i>"
        elif metric["value_a"] < metric["value_b"] and "higher" in metric["direction"]:
            b1, b2 = "<b>", "</b>"
            a1, a2 = "<i>", "</i>"
        elif metric["value_a"] < metric["value_b"] and "lower" in metric["direction"]:
            a1, a2 = "<b>", "</b>"
            b1, b2 = "<i>", "</i>"
        data_dict["metric"].append(metric["key"])
        data_dict["value_a"].append(f"{a1}{metric['value_a']:.3f}{a2}")
        data_dict["value_b"].append(f"{b1}{metric['value_b']:.3f}{b2}")
        data_dict["status"].append(metric["res"]["status"])
        if metric["res"]["status"] != "balanced":
            data_dict["comment"].append(
                "<sup>" + metric["res"]["comment"].replace("<br>", "") + "</sup>"
            )
        else:
            data_dict["comment"].append(metric["direction"])
    df = pd.DataFrame(data_dict)
    fig = table(
        df,
        f"Metrics comparison, Model A vs {b_str}",
        colorscale=colorscale,
        template=template,
    )
    if extended:
        return fig, df
    return fig


def confusion_matrix_table(
    model,
    y,
    y_pred,
    normalize=None,
    extended=False,
    colorscale=None,
    template=None,
    **kwargs,
):
    """Confusion matrix table.

    Args:
        model: scikit-learn model
        y (series or array): the target column for classification
        y_pred (series or array): predicted values
        normalize (str)): one of None, 'true' (or synonym 'real'), 'pred', 'all'
        extended (bool): return a dataframe, besides the Plotly table figure
        colorscale (str or list): plotly named colorscale (`blues`, `burgyl_r`...) or 2d list mapping
        template (str): template name to use - uses heatmap `colorscale`, not table colors to provide alternating colors
        **kwargs: any Plotly kwargs for go.Heatmap

    Returns:
        Figure (table)(, Dataframe if extended)
    """
    # figure out what colorscale to use
    colorscale_list = heatmap_colorscale(colorscale, template)
    light_scale = light_theme(colorscale_list)

    # data wrangling
    labels = get_labels(model, y, as_str=False).columns
    x_labels = [str(label) for label in labels]
    y_labels = [str(label) for label in labels]

    if normalize is None:
        normalized = ""
    else:
        normalized = f"Normalized ({normalize}) - "
    if normalize == "real":
        # CM doesn't know about our synonym
        normalize = "true"
    cm_array = confusion_matrix(y, y_pred, labels=labels, normalize=normalize)
    # (tn, fp), (fn, tp) = cm_array
    df = pd.DataFrame(cm_array)
    df.columns = x_labels
    df.index = y_labels
    mcc = matthews_corrcoef(y, y_pred)
    max = cm_array.max()

    title = f"<b>{model} - Confusion Matrix</b><br><sub>{normalized}Matthews Correlation Coefficient (MCC)={mcc:.3f}</sub>"
    # plot
    data = go.Heatmap(
        z=cm_array,
        x=x_labels,
        y=y_labels,
        xgap=2,
        ygap=2,
        showscale=False,
        colorscale=colorscale_list,
        **kwargs,
    )
    annotations = []

    for real, row in enumerate(cm_array):
        for pred, value in enumerate(row):
            if real < pred:
                hovertext = "FP"
            else:
                hovertext = "FN"
            if real == pred == 1:
                hovertext = "TP"
            elif real == pred:
                # both 0
                hovertext = "TN"
            if cm_array.shape[0] > 2:
                hovertext = None
            if light_scale:
                text_color = "black" if value > max / 2 else "white"
            else:
                text_color = "black" if value < max / 2 else "white"
            annotations.append(
                {
                    "x": x_labels[pred],
                    "y": y_labels[real],
                    "font": {
                        "color": text_color,
                        "size": 24,
                    },
                    "text": str(value),
                    "xref": "x1",
                    "yref": "y1",
                    "hovertext": hovertext,
                    "showarrow": False,
                }
            )
    layout = {
        "title": title,
        "xaxis": {"title": "Predicted value"},
        "yaxis": {"title": "Real value"},
        "annotations": annotations,
    }
    fig = go.Figure(data=data, layout=layout)

    if extended:
        return fig, df
    return fig


def describe(X, colorscale=None, template=None, transpose=False, **kwargs):
    """Dataframe description table.

    This is equivalent to pandas `df.describe()`, with extra quantiles and non numerical feature
    stats, such as top and frequency.

    Args:
        X (dataframe or array): tabular data
        colorscale (str or list): plotly named colorscale (`blues`, `burgyl_r`...) or 2d list mapping
        template (str): template name to use - uses heatmap `colorscale`, not table colors to provide alternating colors
        transpose (bool): columns become rows, rows become columns
        **kwargs: any Plotly kwargs for `go.Figure`

    Returns:
        Figure (table)
    """
    if type(X) is pd.DataFrame:
        df = X
    elif type(X) is pd.Series:
        df = X.to_frame()
    else:
        df = pd.DataFrame(X)

    try:
        stats = df.describe(
            percentiles=[0.01, 0.25, 0.5, 0.75, 0.99],
            include="all",
            datetime_is_numeric=True,
        ).T
    except TypeError:  # pandas 2.x
        stats = df.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99], include="all").T
    stats.rename(
        columns={"25%": "25% (Q1)", "50%": "50% (median)", "75%": "75% (Q3)"},
    )
    stats = stats.fillna("")
    stats.index.name = "variable"
    if transpose:
        stats = stats.T
    title = f"<b>Statistics</b><br><sub>Dimensions: {df.shape}</sub>"
    tab = table(
        stats.reset_index(),
        title,
        format=None,
        colorscale=colorscale,
        template=template,
        **kwargs,
    )
    return tab


def prediction_table(model, y, y_pred, colorscale=None, template=None, **kwargs):
    """Real vs Prediction table.

    Renders the true label alongside the predicted label, marking each row as
    a match (✔️) or mismatch (❌) as a plotly table.

    Args:
        model: scikit-learn model (displayed in title)
        y (series or array): usually, the target column for classification
        y_pred (series or array): predicted values
        colorscale (str or list): plotly named colorscale (`blues`, `burgyl_r`...) or 2d list mapping
        template (str): template name to use - uses heatmap `colorscale`, not table colors to provide alternating colors
        **kwargs: any Plotly kwargs for go.Table

    Returns:
        Figure (table)
    """
    if type(y) is pd.DataFrame:
        df = y
    elif type(y) is pd.Series:
        df = y.to_frame()
    else:
        df = pd.DataFrame(y)
    name = str(df.columns.values[0])
    df = df.reset_index()
    df2 = pd.DataFrame(y_pred)
    df = pd.concat([df, df2], axis=1, ignore_index=True)
    df = df.drop(0, axis=1)  # removing "index"
    df.columns = [name + " (real)", name + " (pred)"]
    df["match"] = df[name + " (real)"] == df[name + " (pred)"]
    df["match"] = df["match"].replace({True: "✔️", False: "❌"})
    tab = table(
        df,
        title=f"<b>{model} - Real vs Predicted table</b>",
        colorscale=colorscale,
        template=template,
        named_index=False,
        **kwargs,
    )
    return tab


def table(
    df,
    title=None,
    format=None,
    colorscale=None,
    template=None,
    named_index=True,
    **kwargs,
):
    """Build generic plotly table.

    Args:
        df (dataframe): tabular data
        title (str): title for the table. Can use <b></b>, <sub></sub>, <br> etc. Font size is defined by the template.
        colorscale (str or list): plotly named colorscale (`blues`, `burgyl_r`...) or 2d list mapping
        template (str): template name to use - uses heatmap `colorscale`, not table colors to provide alternating colors
        **kwargs: any Plotly kwargs for `go.Figure`

    Returns:
        Figure (table)
    """
    if type(df) is pd.Series:
        df = df.to_frame()
    elif type(df) is not pd.DataFrame:
        df = pd.DataFrame(df)

    if len(df.columns) == 1:
        named_index = False
    colorscale_list = heatmap_colorscale(colorscale, template)

    # plot
    header_color = colorscale_list[3][1]
    index_color = colorscale_list[2][1]
    row_even_color = colorscale_list[1][1]
    row_odd_color = colorscale_list[0][1]
    row_text_color = complementary_hex_color(row_even_color)

    if named_index:
        row_fill_color = [
            index_color,
            [
                row_odd_color,
                row_even_color,
            ]
            * int((df.shape[0] / 2) + 1),
        ]
        font_size = [14] + [13] * (len(df.columns) - 1)
    else:
        row_fill_color = [
            [
                row_odd_color,
                row_even_color,
            ]
            * int((df.shape[0] / 2) + 1)
        ]
        font_size = [13] * len(df.columns)
    data = [
        go.Table(
            header=dict(
                values=[f"<b>{col}</b>" for col in df.columns.values],
                line_color="black",
                fill_color=[header_color],
                align=["left", "center"],
                font=dict(color="white", size=14),
            ),
            cells=dict(
                values=[df[col] for col in df.columns.values],
                # line_color='darkslategray',
                fill_color=row_fill_color,
                align=["left", "center"],
                font=dict(color=row_text_color, size=font_size),
                format=format,
            ),
        )
    ]
    layout = {
        "title": title,
    }

    fig = go.Figure(data=data, layout=layout, **kwargs)
    return fig


if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from classgraphic.metrics import hover

    random_state = 42
    np.random.seed(random_state)
    pio.templates.default = "dion"

    # binary classification
    X, y = make_classification(n_samples=500, random_state=random_state)

    # train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.5, random_state=42
    )

    model = LogisticRegression()
    model.fit(X_train, y_train)
    y_score = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    # CMPT
    cmpt = comparison_table(model, None, X_test, y_test, y_pred, None, y_score, None)
    cmpt.show(post_script=[hover])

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

    # passing no models, but predict and probabilities of both models
    fig = comparison_table(
        m_a,
        m_b,
        X_te,
        y_te,
    )
    fig.show(post_script=[hover])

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

    fig = comparison_table(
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
    fig.show(post_script=[hover])

    # CT
    ct = classification_table(model, y_test, y_pred)
    ct.show()

    # CM
    fig = confusion_matrix_table(model, y_test, y_pred)
    fig.show()

    fig = confusion_matrix_table(
        model, y_test, y_pred, normalize="true", template="plotly_dark"
    )
    fig.show()

    fig = confusion_matrix_table(
        model, y_test, y_pred, normalize="pred", colorscale="burgyl_r"
    )
    fig.show()

    fig = confusion_matrix_table(
        model, y_test, y_pred, normalize="all", colorscale="blues"
    )
    fig.show()

    df = px.data.iris()

    X = df.drop(columns=["species", "species_id"])
    y = df["species"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.6, random_state=random_state
    )

    # dataframe stats
    tab = describe(df)
    tab.show()

    # Fit the model
    lr_model = LogisticRegression(max_iter=200)
    lr_model.fit(X_train, y_train)
    y_probs = lr_model.predict_proba(X_test)
    y_pred = lr_model.predict(X_test)

    # class imbalance
    tab = class_imbalance_table(y_train)
    tab.show()

    table(y_test, title="y_test").show()
    table(y_pred, title="y_pred").show()
    # predictions
    tab = prediction_table(lr_model, y_test, y_pred)
    tab.show()

    # CT
    tab, cl_df = classification_table(lr_model, y_test, y_pred, extended=True)
    tab.show()
    print(cl_df)

    # CM
    tab, cm_df = confusion_matrix_table(
        lr_model, y_test, y_pred, extended=True, template="plotly_white"
    )
    tab.show()
    print(cm_df)

    #
    from sklearn.datasets import load_digits

    digits = load_digits()
    X, y = digits.data, digits.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.5, random_state=42
    )

    tab = class_imbalance_table(y_train, y_test, template="plotly_dark")
    tab.show()
