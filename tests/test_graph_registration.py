"""Registration graph equivalence and floating-point regressions."""

from types import SimpleNamespace

import networkx as nx
import numpy as np

from ashlar import reg, utils


def test_center_preserves_ties_and_irregular_components():
    # The central pair is [7, 2]. Taking min(centers) would change the root.
    assert reg._graph_center(nx.path_graph([9, 7, 2, 1])) == 7
    assert reg._graph_center(nx.empty_graph(1)) == 0
    rng = np.random.default_rng(42)
    for _ in range(12):
        graph = nx.grid_2d_graph(7, 9)
        graph.remove_edges_from([e for e in graph.edges if rng.random() < 0.3])
        for component in nx.connected_components(graph):
            cc = graph.subgraph(component)
            assert reg._graph_center(cc) == nx.center(cc)[0]


def test_spanning_tree_and_shifts_match_original(monkeypatch):
    # Equal path weights and nonuniform shifts make the edge tie order matter.
    graph = nx.convert_node_labels_to_integers(nx.grid_2d_graph(4, 6))
    graph.add_node(24)
    positions = np.arange(50, dtype=float).reshape(25, 2)
    metadata = SimpleNamespace(positions=positions, pixel_size=1)
    aligner = reg.EdgeAligner(SimpleNamespace(metadata=metadata))
    aligner._neighbors_graph = graph
    aligner._cache = {
        (i, j): (np.array([i % 3, j % 2]), 1.0) for i, j in graph.edges
    }

    def solve():
        aligner.build_spanning_tree()
        aligner.calculate_positions()
        return list(aligner.spanning_tree.edges), aligner.positions

    edges, coords = solve()
    monkeypatch.setattr(reg, "_graph_center", lambda cc: nx.center(cc)[0])
    old_edges, old_coords = solve()
    assert edges == old_edges
    np.testing.assert_array_equal(coords, old_coords)


def test_perfect_overlap_costs_are_nonnegative():
    rng = np.random.default_rng(123)
    for _ in range(12):
        tile = rng.integers(0, 65535, (64, 32), dtype=np.uint16)
        shift, error = utils.register(tile, tile, sigma=1)
        np.testing.assert_array_equal(shift, [0, 0])
        assert 0 <= error < 1e-5
        assert 0 <= utils.nccw(tile, tile, sigma=1) < 1e-5
    blank = np.zeros_like(tile)
    assert np.isinf(utils.nccw(blank, blank, sigma=1))


def test_negative_roundoff_in_cached_edge():
    # Reproduce a float32 correlation just above one in an old cache.
    positions = np.array([[0, 0], [0, 32], [0, 64]])
    metadata = SimpleNamespace(positions=positions, pixel_size=1)
    aligner = reg.EdgeAligner(SimpleNamespace(metadata=metadata))
    aligner._neighbors_graph = nx.path_graph(3)
    aligner._cache = {
        (0, 1): (np.zeros(2), -np.finfo(np.float32).eps),
        (1, 2): (np.zeros(2), np.inf),
    }
    aligner.build_spanning_tree()
    aligner.calculate_positions()
    assert list(aligner.spanning_tree.edges) == [(0, 1)]
    np.testing.assert_array_equal(aligner.positions, positions)
