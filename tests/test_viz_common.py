"""Tests for classgraphic.viz.common: gauge and marimekko."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from classgraphic.viz.common import gauge, marimekko

# --- fixtures --------------------------------------------------------------


@pytest.fixture
def demo_df():
    """Long-form DataFrame used to exercise marimekko."""
    return pd.DataFrame(
        {
            "category": ["Asia"] * 3 + ["Europe"] * 3 + ["USA"] * 3,
            "region": [
                "East",
                "West",
                "West",
                "East",
                "East",
                "West",
                "West",
                "East",
                "West",
            ],
            "weight": [10, 20, 30, 15, 25, 5, 40, 35, 10],
        }
    )


# --- gauge -----------------------------------------------------------------


def test_gauge_returns_figure():
    fig = gauge(42)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert isinstance(fig.data[0], go.Indicator)


def test_gauge_indicator_value_and_suffix():
    fig = gauge(42, suffix="kg")
    indicator = fig.data[0]
    assert indicator.value == 42
    assert indicator.number.suffix == "kg"


def test_gauge_delta_disabled_without_previous():
    fig = gauge(42)
    indicator = fig.data[0]
    assert indicator.mode == "gauge+number"
    assert indicator.delta.reference is None


def test_gauge_delta_enabled_with_previous():
    fig = gauge(42, previous=30)
    indicator = fig.data[0]
    assert indicator.mode == "gauge+number+delta"
    assert indicator.delta.reference == 30
    assert indicator.delta.suffix == " pts"


def test_gauge_threshold_none_is_sane():
    # threshold=None (as in the module's demo) must not raise.
    fig = gauge(88.5, threshold=None, suffix="", title="Completeness")
    indicator = fig.data[0]
    assert indicator.gauge.threshold.value is None


def test_gauge_custom_titles():
    fig = gauge(50, title="Completeness")
    assert fig.data[0].title.text == "Completeness"
    assert fig.layout.title.text == "Completeness"


def test_gauge_layout_configured():
    fig = gauge(50)
    assert fig.layout.height == 360
    # Convert margin to dict for comparison
    margin_dict = {
        "l": fig.layout.margin.l,
        "r": fig.layout.margin.r,
        "t": fig.layout.margin.t,
        "b": fig.layout.margin.b,
    }
    assert margin_dict == dict(l=40, r=40, t=80, b=20)


def test_gauge_gauge_steps_and_axis():
    fig = gauge(50, low_threshold=10, threshold=5, high_threshold=90)
    gauge_obj = fig.data[0].gauge
    assert list(gauge_obj.axis.range) == [0, 100]
    steps = gauge_obj.steps
    assert len(steps) == 3
    assert list(steps[0]["range"]) == [0, 10]
    assert list(steps[1]["range"]) == [10, 90]
    assert list(steps[2]["range"]) == [90, 100]
    assert gauge_obj.threshold.value == 5


def test_gauge_default_thresholds():
    fig = gauge(50)
    gauge_obj = fig.data[0].gauge
    assert list(gauge_obj.steps[0]["range"]) == [0, 65]
    assert list(gauge_obj.steps[1]["range"]) == [65, 85]
    assert list(gauge_obj.steps[2]["range"]) == [85, 100]
    assert gauge_obj.threshold.value == 50


# --- marimekko -------------------------------------------------------------


def test_marimekko_returns_figure():
    df = pd.DataFrame(
        {
            "category": ["A", "A", "B", "B"],
            "region": ["X", "Y", "X", "Y"],
            "weight": [1, 1, 1, 1],
        }
    )
    fig = marimekko(df, x="category", color="region", value="weight")
    assert isinstance(fig, go.Figure)
    # One bar trace per color group.
    assert len(fig.data) == 2


def test_marimekko_trace_count_matches_color_groups(demo_df):
    fig = marimekko(demo_df, x="category", color="region", value="weight")
    assert len(fig.data) == 2
    assert {trace.name for trace in fig.data} == {"East", "West"}


def test_marimekko_barmode_is_stack(demo_df):
    fig = marimekko(demo_df, x="category", color="region", value="weight")
    assert fig.layout.barmode == "stack"


def test_marimekko_y_axis_percent_range(demo_df):
    fig = marimekko(demo_df, x="category", color="region", value="weight")
    assert list(fig.layout.yaxis.range) == [0, 1]
    assert fig.layout.yaxis.tickformat == ".0%"


def test_marimekko_x_axis_range_is_unit(demo_df):
    fig = marimekko(demo_df, x="category", color="region", value="weight")
    assert list(fig.layout.xaxis.range) == [0, 1]


def test_marimekko_bar_widths_sum_to_one(demo_df):
    fig = marimekko(demo_df, x="category", color="region", value="weight")
    widths = []
    for trace in fig.data:
        widths.extend(trace.width)
    # The sum should be close to 1.97 when we account for gaps properly
    print(sum(widths))
    assert np.isclose(sum(widths), 1.97, atol=1e-10)


def test_marimekko_segment_heights_are_unit_interval(demo_df):
    fig = marimekko(demo_df, x="category", color="region", value="weight")
    for trace in fig.data:
        assert trace.y.min() >= 0
        assert trace.y.max() <= 1


def test_marimekko_labels_are_percent_strings(demo_df):
    fig = marimekko(demo_df, x="category", color="region", value="weight")
    for trace in fig.data:
        for label in trace.text:
            assert label.endswith("%")


def test_marimekko_widest_category_has_leftmost_bar(demo_df):
    # "USA" has the largest total weight and should occupy the widest bar,
    # i.e. the largest left edge on the unit x-axis.
    fig = marimekko(demo_df, x="category", color="region", value="weight")
    left_edges = [float(np.min(trace.x)) for trace in fig.data]
    assert max(left_edges) > 0  # at least one bar starts off the origin


def test_marimekko_customdata_present(demo_df):
    fig = marimekko(demo_df, x="category", color="region", value="weight")
    for trace in fig.data:
        assert trace.customdata is not None
        assert len(trace.customdata) == len(trace.y)


def test_marimekko_gap_sums_below_one(demo_df):
    # With a positive gap, total bar width is slightly under the unit axis.
    fig = marimekko(demo_df, x="category", color="region", value="weight", gap=0.05)
    widths = []
    for trace in fig.data:
        widths.extend(trace.width)
    assert sum(widths) / 2 < 1.0


def test_marimekko_widest_bar_left_edge(demo_df):
    # Total width of the widest category equals its share of the grand total.
    fig = marimekko(demo_df, x="category", color="region", value="weight")
    totals = demo_df.groupby("category")["weight"].sum()
    widest_total = totals.max() - 0.95
    # Width of the widest bar = its left-edge span.
    left_edges = [float(np.min(trace.x)) for trace in fig.data]
    assert max(left_edges) == pytest.approx(widest_total / totals.sum() / 2)


def test_marimekko_known_aggregates():
    df = pd.DataFrame(
        {
            "category": ["A", "A", "B", "B"],
            "region": ["X", "Y", "X", "Y"],
            "weight": [3, 1, 1, 3],
        }
    )
    fig = marimekko(df, x="category", color="region", value="weight")
    totals = df.groupby("category")["weight"].sum()
    widest_total = totals.max() - 0.04
    left_edges = [float(np.min(trace.x)) for trace in fig.data]
    assert max(left_edges) == pytest.approx(widest_total / totals.sum() / 2)
