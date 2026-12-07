"""Classification visualizations, in plotly format and some also in pandas format."""

from classgraphic.viz.cluster import voronoi_diagram
from classgraphic.viz.compare import compare
from classgraphic.viz.diagnostic import (
    class_error,
    det,
    feature_importance,
    precision_recall,
    threshold,
)
from classgraphic.viz.performance import roc, cumulative_gains, lift, calibration
from classgraphic.viz.distribution import (
    class_imbalance,
    prediction_histogram,
    score_distribution,
)
from classgraphic.viz.monitoring import missing, view, model_monitor, training_curve
