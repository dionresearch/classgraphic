"""Tests for classgraphic.viz.cluster: voronoi_diagram."""

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans

from classgraphic.viz.cluster import voronoi_diagram


@pytest.fixture
def centers_df():
    # non-collinear quad: a valid Voronoi diagram needs points not on a line
    return pd.DataFrame([[0.0, 0.0], [6.0, 2.0], [2.0, 5.0], [5.0, 5.0]])


@pytest.fixture
def data_labels():
    rng = np.random.RandomState(0)
    data = pd.DataFrame(rng.rand(20, 2))
    labels = pd.Series(rng.randint(0, 3, size=20))
    return data, labels


# --- helpers ---------------------------------------------------------------


def _count(fig, name):
    return sum(1 for t in fig.data if t.name == name)


def _has(fig, name):
    return _count(fig, name) > 0


def _trace(fig, name):
    return next(t for t in fig.data if t.name == name)


# --- defaults --------------------------------------------------------------


def test_voronoi_basic(centers_df):
    fig = voronoi_diagram(centers_df)
    assert _has(fig, "vertices")
    assert _has(fig, "centroids")
    assert _has(fig, "boundary")


def test_voronoi_boundaries_present(centers_df):
    fig = voronoi_diagram(centers_df)
    boundary_traces = [t for t in fig.data if t.name == "boundary"]
    assert len(boundary_traces) >= 1
    assert all(t.mode == "lines+markers" for t in boundary_traces)
    assert all(t.line.color == "black" for t in boundary_traces)


def test_voronoi_centroids_and_vertices(centers_df):
    fig = voronoi_diagram(centers_df)
    centroids = _trace(fig, "centroids")
    vertices = _trace(fig, "vertices")
    assert centroids.mode == "markers"
    assert vertices.mode == "markers"
    assert len(centroids.x) == 4  # one centroid per input point
    assert len(vertices.x) > 0  # number of vertices depends on the convex hull


# --- delauney --------------------------------------------------------------


def test_voronoi_delauney(centers_df):
    fig = voronoi_diagram(centers_df, plot_delauney=True)
    assert _has(fig, "delauney")
    delauney_traces = [t for t in fig.data if t.name == "delauney"]
    assert all(t.mode == "lines+markers" for t in delauney_traces)
    assert all(t.line.color == "red" for t in delauney_traces)


# --- toggles ---------------------------------------------------------------


def test_voronoi_without_boundaries(centers_df):
    fig = voronoi_diagram(centers_df, plot_voronoi=False)
    assert _count(fig, "boundary") == 0


def test_voronoi_with_delauney_and_boundaries(centers_df):
    fig = voronoi_diagram(centers_df, plot_voronoi=True, plot_delauney=True)
    assert _has(fig, "boundary")
    assert _has(fig, "delauney")


# --- data and labels -------------------------------------------------------


def test_voronoi_with_data(centers_df, data_labels):
    data, labels = data_labels
    fig = voronoi_diagram(centers_df, data=data, labels=labels)
    assert _has(fig, "data")
    assert _has(fig, "centroids")
    assert _has(fig, "vertices")


def test_voronoi_data_points_only(centers_df, data_labels):
    data, _ = data_labels
    fig = voronoi_diagram(centers_df, data=data)
    data_traces = [t for t in fig.data if t.name == "data"]
    assert len(data_traces) == 1
    assert len(data_traces[0].x) == 20


def test_voronoi_without_labels(centers_df, data_labels):
    data, _ = data_labels
    # labels is optional when data is provided
    fig = voronoi_diagram(centers_df, data=data)
    assert _has(fig, "data")


def test_voronoi_labels_length_mismatch(centers_df, data_labels):
    data, _ = data_labels
    bad_labels = pd.Series([0, 1, 2])  # len 3 != 20
    with pytest.raises(ValueError):
        voronoi_diagram(centers_df, data=data, labels=bad_labels)


# --- input shapes ----------------------------------------------------------


def test_voronoi_from_dataframe(centers_df):
    fig = voronoi_diagram(centers_df)
    assert _has(fig, "centroids")
    assert _has(fig, "vertices")


def test_voronoi_from_numpy(centers_df):
    centers = centers_df.to_numpy()
    fig = voronoi_diagram(centers)
    assert _has(fig, "centroids")
    assert len(_trace(fig, "centroids").x) == 4


def test_voronoi_from_sklearn_model(data_labels):
    data, _ = data_labels
    model = KMeans(n_clusters=3, random_state=0).fit(data)
    fig = voronoi_diagram(model)
    assert _has(fig, "centroids")
    assert _has(fig, "vertices")


def test_voronoi_from_sklearn_model_with_data(data_labels):
    data, labels = data_labels
    model = KMeans(n_clusters=3, random_state=0).fit(data)
    fig = voronoi_diagram(model, data=data, labels=labels)
    assert _has(fig, "data")
    assert _has(fig, "centroids")
