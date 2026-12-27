"""Spatial searches for nominal tile positions."""

import numpy as np
from scipy.spatial import cKDTree, distance


def neighbor_edges(positions, max_distance):
    """Yield unique Manhattan neighbors in the original row-major order."""
    positions = np.asarray(positions, dtype=float)
    if len(positions) < 2:
        return
    # Tiles without finite coordinates have no edges in the dense graph.
    indices = np.flatnonzero(np.isfinite(positions).all(axis=1))
    tree = cKDTree(positions[indices])
    pairs = tree.sparse_distance_matrix(
        tree, max_distance, p=1, output_type="ndarray"
    )
    # Exclude coincident tiles and the inclusive upper bound of the query.
    i, j, d = pairs["i"], pairs["j"], pairs["v"]
    keep = (i < j) & (d > 0) & (d < max_distance)
    i, j = indices[i[keep]], indices[j[keep]]
    # NetworkX insertion order affects tie breaking in the spanning tree.
    order = np.lexsort((j, i))
    yield from zip(i[order], j[order])


def nearest_indices(reference, positions):
    """Match each position to its nearest reference, preferring lower indices."""
    reference = np.asarray(reference, dtype=float)
    positions = np.asarray(positions, dtype=float)
    if not len(reference):
        raise ValueError("Cannot match tiles without reference positions")
    result = np.empty(len(positions), dtype=np.intp)
    if not len(positions):
        return result
    # cKDTree rejects non-finite coordinates. Keep the original cdist
    # semantics for those rows and for ties, where tree order is unstable.
    fallback = np.ones(len(positions), dtype=bool)
    if np.isfinite(reference).all():
        rows = np.flatnonzero(np.isfinite(positions).all(axis=1))
        distances, indices = cKDTree(reference).query(positions[rows], k=2)
        result[rows] = indices[:, 0]
        fallback[rows] = distances[:, 0] == distances[:, 1]
    # Bound temporary memory even for an entire grid of half-tile offsets.
    pending = np.flatnonzero(fallback)
    for start in range(0, len(pending), 32):
        rows = pending[start:start + 32]
        result[rows] = distance.cdist(positions[rows], reference).argmin(axis=1)
    return result
