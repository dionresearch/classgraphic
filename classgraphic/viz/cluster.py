"""Cluster related functions."""

import numpy as np
import pandas as pd
import scipy as sp
from plotly import express as px, graph_objects as go


def voronoi_diagram(
    centroid_source,
    data=None,
    labels=None,
    plot_voronoi=True,
    plot_delauney=False,
    **kwargs,
):
    """Plot a 2D voronoi diagram.

    Args:
        centroid_source: either a fitted clustering alrorithm with cluster_centers_, or cluster center coordinates
        data: optional, original data (X) used for calculating the clusters
        labels: labels (y) for the clusters
        plot_voronoi: if False, will not plot boundaries, aka Voronoi tessalation
        plot_delauney: if True, plots Delauney triangulation
        **kwargs: for now, passed to initial scatter plot

    Returns:
        Plotly figure
    """
    try:
        centers = centroid_source.cluster_centers_
    except AttributeError:
        centers = centroid_source
    voronoi = sp.spatial.Voronoi(centers)
    if plot_delauney:
        triangles = sp.spatial.Delaunay(centers)

    voronoi_points = pd.DataFrame(voronoi.points)
    voronoi_points["type"] = "centroids"
    voronoi_vertices = pd.DataFrame(voronoi.vertices)
    voronoi_vertices["type"] = "vertices"
    if data is not None:
        data_points = pd.DataFrame(data)
        data_points["type"] = "data"
        voronoi_df = pd.concat([data_points, voronoi_vertices, voronoi_points], axis=0)
    else:
        voronoi_df = pd.concat([voronoi_vertices, voronoi_points], axis=0)

    center = voronoi.points.mean(axis=0)
    ptp_bound = np.ptp(voronoi.points)

    # Voronoi
    finite_segments = []
    infinite_segments = []
    # This loop is borrowed from scipy.spatial.voronoi_plot_2d, which is matplotlib
    # oriented. This is further massaged to use plotly.
    for pointidx, simplex in zip(voronoi.ridge_points, voronoi.ridge_vertices):
        simplex = np.asarray(simplex)
        if np.all(simplex >= 0):
            finite_segments.append(voronoi.vertices[simplex])
        else:
            i = simplex[simplex >= 0][0]  # finite end Voronoi vertex

            t = voronoi.points[pointidx[1]] - voronoi.points[pointidx[0]]  # tangent
            t /= np.linalg.norm(t)
            n = np.array([-t[1], t[0]])  # normal

            midpoint = voronoi.points[pointidx].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, n)) * n
            if voronoi.furthest_site:
                direction = -direction
            far_point = voronoi.vertices[i] + direction * ptp_bound.max()
            infinite_segments.append([voronoi.vertices[i], far_point])

    if data is not None and labels is not None:
        fig = px.scatter(
            data_points, x=0, y=1, color="type", hover_name=labels, **kwargs
        )
        fig.add_trace(
            go.Scatter(
                x=voronoi_vertices[0],
                y=voronoi_vertices[1],
                mode="markers",
                name="vertices",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=voronoi_points[0],
                y=voronoi_points[1],
                mode="markers",
                marker_symbol="x",
                name="centroids",
            )
        )
    else:
        fig = px.scatter(voronoi_df, x=0, y=1, color="type")

    for plot in fig.data:
        if plot["name"] == "vertices":
            vertices_color = plot.marker.color
        elif plot["name"] == "centroids":
            centroids_color = plot.marker.color

    if plot_delauney:
        first = True
        for triangleidx in triangles.simplices:
            x, y = zip(triangles.points[triangleidx].T)
            fig.add_trace(
                go.Scatter(
                    x=x[0],
                    y=y[0],
                    mode="lines+markers",
                    line_color="red",
                    marker_color=centroids_color,
                    name="delauney",
                    legendgroup="delauney",
                    showlegend=first,
                )
            )
            first = False

    if plot_voronoi:
        first = True
        for line in finite_segments:
            x, y = zip(*line)
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines+markers",
                    line_color="black",
                    marker_color=vertices_color,
                    name="boundary",
                    legendgroup="boundary",
                    showlegend=first,
                )
            )
            first = False
        for line in infinite_segments:
            x, y = zip(*line)
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines+markers",
                    line_color="black",
                    marker_color=vertices_color,
                    name="boundary",
                    legendgroup="boundary",
                    showlegend=first,
                )
            )
    return fig


if __name__ == "__main__":
    from sklearn.datasets import make_blobs
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from classgraphic.template import set_default_template

    set_default_template("dion")

    random_state = 0
    np.random.seed(random_state)

    # Clustering
    X, y, centers = make_blobs(
        n_samples=300, n_features=2, centers=9, return_centers=True
    )
    fig = voronoi_diagram(centers, X, y)
    fig.show()

    X, y, centers = make_blobs(
        n_samples=144, n_features=2, centers=12, return_centers=True
    )
    fig = voronoi_diagram(centers, plot_voronoi=False, plot_delauney=True)
    fig.show()
