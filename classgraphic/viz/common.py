"""Common UI elements."""

import pandas as pd
import plotly.graph_objects as go

from classgraphic.template import colorway


def gauge(
    value,
    previous=None,
    suffix="%",
    low_threshold=65,
    threshold=50,
    high_threshold=85,
    title="",
):
    """Build a Plotly gauge chart showing a single value.

    Displays the value on a 0-100 gauge with color-coded steps for
    low/medium/high ranges and an optional threshold marker. When
    ``previous`` is provided, the figure also shows the delta between the
    current value and the previous one.

    Args:
        value: The current value to display on the gauge.
        previous: Reference value used to compute the delta. When ``None``
            (the default), no delta is shown.
        suffix: Suffix appended to the displayed number and tick labels.
        low_threshold: Upper bound of the lowest (worst) gauge band.
        threshold: Position of the red threshold marker line.
        high_threshold: Upper bound of the highest (best) gauge band.
        title: Title caption shown above the gauge.

    Returns:
        go.Figure: The configured gauge figure.
    """
    mode = "gauge+number+delta"
    if previous is None:
        mode = "gauge+number"
    fig = go.Figure(
        go.Indicator(
            mode=mode,
            value=value,
            number=dict(suffix=suffix, font_color=colorway[0]),
            delta=dict(reference=previous, suffix=" pts"),
            title=dict(text=title),
            gauge=dict(
                axis=dict(range=[0, 100], ticksuffix=suffix),
                bar=dict(color=colorway[0], thickness=0.3),
                steps=[
                    dict(range=(0, low_threshold), color=colorway[6]),
                    dict(range=(low_threshold, high_threshold), color=colorway[7]),
                    dict(range=(high_threshold, 100), color=colorway[5]),
                ],
                threshold=dict(
                    value=threshold, thickness=0.75, line=dict(color="red", width=2)
                ),
            ),
        )
    )
    fig.update_layout(height=360, margin=dict(l=40, r=40, t=80, b=20), title=title)
    return fig


def marimekko(df, x, color, value, gap=0.005):
    """Build a Plotly marimekko or Mosaic plot.

    The chart produces stacked bars whose widths represent each x category's
    share of the grand total, while each bar's segments show the relative
    share of the color groups within that category. Wider bars are drawn
    first. Percent labels are added to each segment.

    Args:
        df: DataFrame with long-form data.
        x: Column name used for the categorical x-axis (bar width).
        color: Column name used to color the segments within each bar.
        value: Column name with the numeric values to aggregate.
        gap: Horizontal gap ratio between bars (0-1). Defaults to 0.005.

    Returns:
        go.Figure: The configured marimekko figure.
    """
    # Create pivot table and sort by total weight (widest first)
    t = df.pivot_table(
        index=x, columns=color, values=value, aggfunc="sum", fill_value=0
    )
    t = t.loc[t.sum(axis=1).sort_values(ascending=False).index]  # widest bar first

    # Calculate bar widths as proportions of total
    grand_total = t.values.sum()
    widths = t.sum(axis=1) / grand_total  # bar width = share of the grand total

    # Calculate left edges for each bar
    lefts = widths.cumsum() - widths  # left edge of each bar

    # Calculate segment heights (shares within each category)
    shares = t.div(t.sum(axis=1), axis=0)  # segment height = share within the bar

    fig = go.Figure()

    # Add bars for each color group
    for c in t.columns:
        # Create bar positions and widths that account for gaps
        # The x values should be the center of each bar
        # The width is the full bar width minus gap
        bar_widths = widths - gap
        bar_centers = lefts + bar_widths / 2

        fig.add_bar(
            name=c,
            x=bar_centers,
            width=bar_widths,
            offset=0,
            y=shares[c],
            text=[f"{s:.0%}" for s in shares[c]],
            customdata=list(zip(t.index, t[c])),
            hovertemplate=f"%{{customdata[0]}}, {c}: %{{customdata[1]:,}} (%{{y:.0%}})<extra></extra>",
        )

    fig.update_layout(
        barmode="stack", bargap=0, uniformtext=dict(minsize=10, mode="hide")
    )
    fig.update_xaxes(
        range=[0, 1],
        tickvals=lefts + (widths - gap) / 2,
        ticktext=[f"{i}<br>{w:.0%}" for i, w in widths.items()],
    )
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    return fig


if __name__ == "__main__":
    demo = pd.DataFrame(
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

    fig = gauge(88.5, threshold=None, suffix="", title="Completeness")
    fig.show()

    fig = marimekko(demo, x="category", color="region", value="weight", gap=0.001)
    fig.show()
