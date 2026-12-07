"""template.py.

Various templates in `plotly` format.
"""

import plotly.graph_objects as go
import plotly.io as pio
import plotly.express as px

#: Logo template
DION_LOGO = go.layout.Template(
    layout_images=[
        dict(
            visible=True,
            source="http://dionresearch.com/img/dion_research_logo_small_transparent.png",
            layer="below",
            sizex=0.7,
            sizey=0.7,
            xref="paper",
            yref="paper",
            sizing="contain",
            opacity=0.1,
            x=0.5,
            y=0.9,
            xanchor="center",
            yanchor="top",
            name="logo",
        )
    ]
)

#: Hide Legend
HIDE_LEGEND = go.layout.Template(layout_showlegend=False)

#: sequential colorscale
seq_colorscale = [
    [0.0, "rgb(242,248,248)"],
    [0.125, "rgb(216,234,234)"],
    [0.25, "rgb(189,224,223)"],
    [0.375, "rgb(158,206,205)"],
    [0.5, "rgb(120,188,187)"],  # Dion Research base cyan color
    [0.625, "rgb(87,159,158)"],
    [0.75, "rgb(60,124,123)"],
    [0.875, "rgb(36,88,87)"],
    [1.0, "rgb(16,54,53)"],
]

colorway = [
    "#101950",  # dark midnight blue
    "#0D9AF6",  # bright blue
    "#EF3415",  # bright orange
    "#78BCBB",  # cyan teal
    "#874344",  # muted coral
    "#D4FCF3",  # light aqua cyan
    "#FCD4DD",  # pastel pink
    "#FBBD96",  # peach
]

alt_colorway = [
    "#78BCBB",
    "#D4FCF3",
    "#EF3415",
    "#F6690D",
    "#FBBD96",
    "#FE9309",
    "#FECB52",
    "#101950",
]

#: Dion Research blue gradient template
DION_TEMPLATE = {
    "data": {
        "heatmap": [
            {
                "colorbar": {"outlinewidth": 0, "ticks": ""},
                "colorscale": seq_colorscale,
                "type": "heatmap",
            }
        ],
        "histogram": [
            {
                "marker": {"colorbar": {"outlinewidth": 0, "ticks": ""}},
                "type": "histogram",
            }
        ],
        "pie": [{"automargin": True, "type": "pie"}],
        "table": [
            {
                "cells": {
                    "fill": {"color": seq_colorscale[0][1]},
                    "line": {"color": "black"},
                },
                "header": {
                    "fill": {"color": seq_colorscale[3][1]},
                    "line": {"color": "black"},
                },
                "type": "table",
            }
        ],
    },
    "layout": {
        "colorscale": {
            "sequential": seq_colorscale,
        },
        "colorway": colorway,
        "font": {"color": seq_colorscale[-1][1]},
        "title": {"x": 0.05},
        "title_font_size": 24,
        "margin": {"t": 140, "b": 40},
    },
}

pio.templates["dion_logo"] = go.layout.Template(DION_LOGO)
pio.templates["dion"] = go.layout.Template(DION_TEMPLATE)
pio.templates["hide_legend"] = go.layout.Template(HIDE_LEGEND)


def set_default_template(template="dion"):
    """set_default_template.

    Args:
        template (str): template to use for all charts. Defaults to `DEFAULT_TEMPLATE`.
    """
    pio.templates.default = template
