"""Compare nominal tile searches against Orion's dense implementations."""

import networkx as nx
import numpy as np
import pytest
from scipy.spatial import distance

from ashlar import spatial


def check_neighbors(positions, radius):
    d = distance.squareform(distance.pdist(positions, metric="cityblock"))
    expected = nx.from_edgelist(zip(*np.nonzero((d > 0) & (d < radius))))
    actual = nx.from_edgelist(spatial.neighbor_edges(positions, radius))
    for graph in (expected, actual):
        graph.add_nodes_from(range(len(positions)))
    assert list(actual) == list(expected)
    for node in expected:
        assert list(actual[node]) == list(expected[node])


def check_nearest(reference, positions):
    expected = distance.cdist(reference, positions).argmin(axis=0)
    np.testing.assert_array_equal(spatial.nearest_indices(reference, positions), expected)


def test_neighbor_boundaries():
    positions = np.array([[0, 0], [0, 0], [3, 2], [3, 1.99], [-1, 0], [30, 40]])
    for n in (0, 1, 2, len(positions)):
        check_neighbors(positions[:n], 5)


def test_reference_ties_and_empty_inputs():
    reference = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1], [1, 1]])
    check_nearest(reference, [[0, 0], [0, -1], [1, 1]])
    check_nearest(reference[:1], [[0, 0], [1, 1]])
    check_nearest(reference, reference[:0])
    with pytest.raises(ValueError, match="without reference"):
        spatial.nearest_indices(reference[:0], reference)


def test_irregular_positions():
    rng = np.random.default_rng(11)
    reference = rng.normal(size=(150, 2))
    check_neighbors(reference, 0.75)
    check_nearest(reference, rng.normal(size=(240, 2)))


def test_nonfinite_positions():
    reference = np.array([[1, 0], [np.nan, 2], [0, 0], [np.inf, 2]])
    check_neighbors(reference, 2)
    check_nearest(reference, [[0, 0], [1, 1]])
    check_nearest(reference[:1], reference)
    check_nearest(reference[:1], reference[[1, 3]])


@pytest.mark.parametrize("nonfinite", [False, True])
def test_bounded_fallback(monkeypatch, nonfinite):
    grid = np.indices((10, 10), dtype=float).reshape(2, -1).T
    queries = grid + 0.5
    if nonfinite:
        grid[0, 0] = np.nan
    expected = distance.cdist(grid, queries).argmin(axis=0)
    cdist = distance.cdist

    def bounded(a, b):
        assert len(a) <= 32
        return cdist(a, b)

    monkeypatch.setattr(distance, "cdist", bounded)
    np.testing.assert_array_equal(spatial.nearest_indices(grid, queries), expected)
