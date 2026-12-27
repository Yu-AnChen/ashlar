"""Compare reference-cycle registration with two ASHLAR checkouts (Linux).

Use the same environment and CPU affinity in fresh processes. Set BENCH to this
script's absolute path and repeat each measurement three times. Add --graph to
each command with a different reference file for the 1,024-tile graph test.

    PYTHONPATH=/path/to/base python "$BENCH" --save base.npz
    PYTHONPATH=/path/to/pr python "$BENCH" --reference base.npz
    PYTHONPATH=/path/to/pr python "$BENCH" --registration-cache-mb 32 --reference base.npz

Add --registration-cache-dir /path/to/scratch to the last command to test spillover.

The image benchmark uses a fixed error threshold, matching registrations
with 12.5% tile overlap and up to two pixels of jitter on each axis. Peak
RSS includes the JVM and synthetic source. Reads count requests to the
in-memory reader. Storage latency and assembly are excluded.
"""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from ashlar import reg


class GridReader:
    """Overlapping uint16 fields with a fixed sensor pattern and stage jitter."""

    def __init__(self, graph):
        side = 32 if graph else 14
        self.size = 768
        self.grid = np.array(list(np.ndindex(side, side))) * (self.size * 7 // 8)
        rng = np.random.default_rng(21)
        positions = self.grid.astype(float)
        self.reads = 0
        if not graph:
            positions += rng.integers(-2, 3, self.grid.shape)
            extent = self.grid.max() + self.size
            self.source = rng.integers(20, 45000, (extent, extent), dtype=np.uint16)
            self.noise = rng.integers(0, 500, (self.size, self.size), dtype=np.uint16)
        self.metadata = SimpleNamespace(
            positions=positions, origin=positions.min(axis=0), pixel_size=0.5,
            size=np.array([self.size, self.size]), num_images=len(self.grid),
            num_channels=1, pixel_dtype=np.uint16,
        )

    def read(self, series, c):
        self.reads += 1
        y, x = self.grid[series]
        return self.source[y:y + self.size, x:x + self.size] + self.noise


def measure(args):
    reader = GridReader(args.graph)
    options = {}
    if args.registration_cache_mb is not None:
        options["registration_cache_mb"] = args.registration_cache_mb
    if args.registration_cache_dir is not None:
        options["registration_cache_dir"] = args.registration_cache_dir
    aligner = reg.EdgeAligner(reader, max_error=0.9, filter_sigma=1, **options)
    if args.graph:
        # Unit edge errors intentionally exercise shortest-path ties. Include
        # both center searches, tree construction and shift propagation.
        aligner._cache = {
            tuple(sorted(edge)): (np.zeros(2), 1.0)
            for edge in aligner.neighbors_graph.edges
        }
        start = perf_counter()
        aligner.build_spanning_tree()
        aligner.calculate_positions()
    else:
        start = perf_counter()
        with redirect_stdout(sys.stderr):
            aligner.run()
    elapsed = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    result = dict(
        positions=aligner.positions, shifts=aligner.shifts,
        neighbors=np.array(list(aligner.neighbors_graph.edges)),
        tree=np.array(list(aligner.spanning_tree.edges)),
    )
    if not args.graph:
        result["errors"] = aligner.all_errors
        np.testing.assert_array_equal(aligner.positions, reader.grid)
    if args.save:
        np.savez(args.save, **result)
    if args.reference:
        with np.load(args.reference) as expected:
            assert set(result) == set(expected.files)
            for key, value in result.items():
                np.testing.assert_array_equal(value, expected[key], err_msg=key)
    metrics = dict(
        seconds=elapsed, peak_rss_mib=rss, reads=reader.reads,
        tiles=len(reader.grid), edges=len(result["neighbors"]),
    )
    print(json.dumps(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--registration-cache-mb", type=int)
    parser.add_argument("--registration-cache-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", type=Path)
    mode.add_argument("--reference", type=Path)
    measure(parser.parse_args())
