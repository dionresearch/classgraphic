"""Tests for classgraphic.common: shared table/viz helpers."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from classgraphic.common import (
    complementary_hex_color,
    get_labels,
    heatmap_colorscale,
    light_theme,
    missing_matrix,
    table_template,
    value_count,
)

# --- complementary_hex_color ------------------------------------------------


def test_complementary_hex_color_from_hex():
    # #000000 -> #FFFFFF
    assert complementary_hex_color("#000000") == "#FFFFFF"
    # #FFFFFF -> #000000
    assert complementary_hex_color("#FFFFFF") == "#000000"


def test_complementary_hex_color_value():
    # red -> cyan
    assert complementary_hex_color("#FF0000") == "#00FFFF"


def test_complementary_hex_color_case_insensitive():
    # lowercase input yields the same uppercase hex result
    assert complementary_hex_color("#ff0000") == "#00FFFF"


def test_complementary_hex_color_from_rgb():
    assert complementary_hex_color("rgb(0, 0, 0)") == "#FFFFFF"
    assert complementary_hex_color("rgb(255,255,255)") == "#000000"


def test_complementary_hex_color_from_rgb_value():
    # complement of each channel: 255 - 111, 255 - 222, 255 - 123
    assert complementary_hex_color("rgb(111,222,123)") == "#902184"


def test_complementary_hex_color_format():
    result = complementary_hex_color("#112233")
    assert isinstance(result, str)
    assert result.startswith("#")
    assert len(result) == 7


# --- get_labels ------------------------------------------------------------


@pytest.fixture
def binary_model():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 0, 1, 1])
    return LogisticRegression().fit(X, y)


def test_get_labels_as_str_default(binary_model):
    y = pd.Series([0, 0, 1, 1])
    labels = get_labels(binary_model, y)
    assert isinstance(labels, list)
    assert all(isinstance(v, str) for v in labels)
    assert labels == ["0", "1"]


def test_get_labels_as_str_sorted():
    X = np.arange(10).reshape(5, 2)
    y = np.array([1, 3, 5, 7, 9])
    model = LogisticRegression().fit(X, y)
    labels = get_labels(model, pd.Series(y))
    assert labels == ["1", "3", "5", "7", "9"]


def test_get_labels_as_dataframe(binary_model):
    y = pd.Series([0, 0, 1, 1])
    onehot = get_labels(binary_model, y, as_str=False)
    assert isinstance(onehot, pd.DataFrame)
    # columns are the raw class values (not yet cast to str)
    assert list(onehot.columns) == [0, 1]
    # one-hot columns sum to the number of samples
    assert int(onehot.sum().sum()) == len(y)


def test_get_labels_as_dataframe_columns_are_types():
    X = np.arange(10).reshape(5, 2)
    y = np.array([1, 3, 5, 7, 9])
    model = LogisticRegression().fit(X, y)
    onehot = get_labels(model, pd.Series(y), as_str=False)
    # when as_str=False, columns keep their native dtype
    assert list(onehot.columns) == [1, 3, 5, 7, 9]


# --- heatmap_colorscale ----------------------------------------------------


def test_heatmap_colorscale_named():
    cs = heatmap_colorscale(colorscale="blues")
    assert isinstance(cs, list)
    assert len(cs) >= 4
    # each entry maps a 0-1 position to an rgb/hex color
    assert all(len(entry) == 2 for entry in cs)


def test_heatmap_colorscale_list():
    custom = [[0.0, "black"], [0.25, "gray"], [0.5, "yellow"], [1.0, "white"]]
    cs = heatmap_colorscale(colorscale=custom)
    assert cs == custom


def test_heatmap_colorscale_too_short_raises():
    with pytest.raises(ValueError):
        heatmap_colorscale(colorscale=[[0.0, "black"], [1.0, "white"]])


def test_heatmap_colorscale_from_template():
    cs = heatmap_colorscale(template="plotly_dark")
    # returned from pio template as a sequence of (position, color) entries
    assert len(cs) >= 4
    assert all(len(entry) == 2 for entry in cs)


def test_heatmap_colorscale_default_template():
    cs = heatmap_colorscale()
    assert len(cs) >= 4
    assert all(len(entry) == 2 for entry in cs)


def test_heatmap_colorscale_invalid_template_raises():
    with pytest.raises(Exception):
        heatmap_colorscale(colorscale=None, template="not_a_real_template")


# --- light_theme -----------------------------------------------------------


def test_light_theme_light_last_color():
    cs = [[0.0, "#000000"], [1.0, "#FFFFFF"]]
    assert light_theme(cs) is True


def test_light_theme_dark_last_color():
    cs = [[0.0, "#000000"], [1.0, "#404040"]]
    assert light_theme(cs) is False


def test_light_theme_hex_input():
    assert light_theme([[0.0, "#000000"], [1.0, "#FFFFFF"]]) is True


def test_light_theme_rgb_input():
    assert light_theme([[0.0, "rgb(0,0,0)"], [1.0, "rgb(255,255,255)"]]) is True


def test_light_theme_unrecognized_format():
    assert light_theme([[0.0, "foo"], [1.0, "bar"]]) is False


# --- missing_matrix --------------------------------------------------------


def test_missing_matrix_dataframe():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, 5.0, 6.0]})
    result = missing_matrix(df)
    assert isinstance(result, pd.DataFrame)
    assert result.shape == df.shape
    assert bool(result.loc[0, "a"]) is False
    assert bool(result.loc[1, "a"]) is True
    assert bool(result.loc[0, "b"]) is True


def test_missing_matrix_numpy():
    X = np.array([[1.0, 2.0], [np.nan, 4.0]])
    result = missing_matrix(X)
    assert isinstance(result, np.ndarray)
    assert bool(result[0, 0]) is False
    assert bool(result[1, 0]) is True


def test_missing_matrix_no_missing():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    result = missing_matrix(df)
    # no missing values -> any missing cell would be True; there should be none
    assert not bool(np.any(result.values))


# --- table_template --------------------------------------------------------


def test_table_template_default():
    template = table_template()
    assert isinstance(template, str)
    assert len(template) > 0


def test_table_template_valid():
    assert table_template("plotly_dark") == "plotly_dark"


def test_table_template_invalid():
    with pytest.raises(ValueError):
        table_template("potly_dark")


def test_table_template_matches_plotly_default():
    import plotly.io as pio

    assert table_template() == pio.templates.default


# --- value_count -----------------------------------------------------------


def test_value_count_from_array():
    y = [1, 0, 1, 2, 1, 0]
    counts = value_count(y)
    assert counts == {"0": [2], "1": [3], "2": [1]}


def test_value_count_from_series():
    counts = value_count(pd.Series(["a", "b", "a"]))
    assert counts == {"a": [2], "b": [1]}


def test_value_count_returns_dict():
    counts = value_count([1, 2, 2, 3, 3, 3])
    assert isinstance(counts, dict)
    # each value is a single-element list holding the count
    assert counts == {"1": [1], "2": [2], "3": [3]}
    # totals add up to the number of entries
    assert sum(v[0] for v in counts.values()) == 6


def test_value_count_casts_to_str():
    counts = value_count([1, "1"])
    assert counts == {"1": [2]}
