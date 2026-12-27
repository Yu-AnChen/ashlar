"""Bounded, ordered assembly of TIFF tile rows."""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

from . import utils


def memory_budget():
    """Use at most 1 GiB and a quarter of available host/container RAM."""
    limits = [4 * 1024**3]
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
    except (OSError, ValueError):
        pass
    for limit, usage in [
        ("memory.max", "memory.current"),
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
    ]:
        root = Path("/sys/fs/cgroup")
        try:
            limits.append(int((root / limit).read_text()) - int((root / usage).read_text()))
        except (OSError, ValueError):
            pass
    return max(1, min(limits) // 4)


def _regions(mosaic, placements, rows, cols):
    """Index field intersections once, preserving field order in every region.

    Regions are full-width bands or, for a very small budget, sections of
    one TIFF tile row. Output coordinates determine traversal even for flips.
    """
    h, w = mosaic.shape
    regions = {
        (y, x): ((min(rows, h - y), min(cols, w - x)), [])
        for y in range(0, h, rows) for x in range(0, w, cols)
    }
    for si, (ys, xs), src, shift, mixed, _ in placements:
        y0, y1 = (h - ys.stop, h - ys.start) if mosaic.flip_mosaic_y else (ys.start, ys.stop)
        x0, x1 = (w - xs.stop, w - xs.start) if mosaic.flip_mosaic_x else (xs.start, xs.stop)
        for y in range(y0 // rows * rows, y1, rows):
            for x in range(x0 // cols * cols, x1, cols):
                (rh, rw), fields = regions[y, x]
                top = h - y - rh if mosaic.flip_mosaic_y else y
                left = w - x - rw if mosaic.flip_mosaic_x else x
                a, b = max(ys.start, top), min(ys.stop, top + rh)
                c, d = max(xs.start, left), min(xs.stop, left + rw)
                dst = np.s_[a - top:b - top, c - left:d - left]
                crop = np.s_[a - ys.start:b - ys.start, c - xs.start:d - xs.start]
                fields.append((si, dst, src, shift, mixed, crop))
    return regions.values()


def _field_reader(mosaic, placements, regions, capacity):
    """Reuse shifted fields shared by adjacent bands, without pinning a slide."""
    counts = Counter(field[0] for _, fields in regions for field in fields)
    shared = {
        si: (src, t, Lock()) for si, _, src, t, _, _ in placements if counts[si] > 1
    }

    @lru_cache(maxsize=capacity)
    def cached(channel, si):
        src, t, _ = shared[si]
        # Detach cropped views from their (potentially much larger) parents.
        return mosaic._read_field(channel, si, src, t).copy()

    def read(channel, si, src, t):
        if si not in shared:
            return mosaic._read_field(channel, si, src, t)
        # Adjacent regions may request the same field concurrently.
        with shared[si][2]:
            return cached(channel, si)

    return read


def stream_mosaic(mosaic, tile, workers, memory, do_mask, verbose):
    """Submit only a rolling window of regions, then drain in TIFF order."""
    h, w = mosaic.shape
    itemsize = np.dtype(mosaic.dtype).itemsize
    cpu_count = utils.cpu_count()
    if not len(mosaic.channels):
        return
    workers = min(workers, cpu_count, len(mosaic.channels))
    placements = list(mosaic._placements(do_mask))
    # Prepare lazy reader geometry on the main thread.
    mosaic._validity()
    mosaic._feather()
    shared = None
    read = mosaic._read_field
    if h * w * (4 + workers * itemsize) <= memory:
        # Small fields share a single dense geometry map across all channels.
        shared = mosaic._blend_weights(np.zeros((h, w), np.float32), placements)
        regions = [((h, w), placements)]
        rows, cols = h, w
    else:
        # Large fields compute weights locally. No slide-sized weight map or
        # pixel store. One output tile plus float32 weights is the minimum.
        row_bytes = min(tile, h) * w * (4 + itemsize)
        field_bytes = int(np.prod(mosaic.aligner.metadata.size)) * itemsize
        cache_size = max(0, min(memory // 3, memory - row_bytes)) // field_bytes
        memory -= cache_size * field_bytes
        # Prefer complete rows to narrower strips that duplicate field reads.
        workers = min(workers, max(1, memory // row_bytes))
        pixels = memory // (workers * (4 + itemsize))
        cols = min(w, max(1, pixels // (min(tile, h) * tile)) * tile)
        if pixels >= min(tile, h) * w:
            cols = w
        rows = min(h, max(1, pixels // (cols * tile)) * tile)
        regions = _regions(mosaic, placements, rows, cols)
        if cache_size:
            read = _field_reader(mosaic, placements, regions, cache_size)

    def render(channel, region):
        shape, fields = region
        weights = shared
        if weights is None:
            weights = mosaic._blend_weights(np.zeros(shape, np.float32), fields)
        out = np.zeros(shape, mosaic.dtype)
        mosaic._render(channel, out, fields, weights, read=read)
        if mosaic.flip_mosaic_y:
            out = out[::-1]
        if mosaic.flip_mosaic_x:
            out = out[:, ::-1]
        return out

    if verbose:
        print(f"Streaming {rows} x {cols} regions with {workers} worker(s)", flush=True)
    jobs = ((c, region) for c in mosaic.channels for region in regions)
    with ThreadPoolExecutor(
        max_workers=workers,
        initializer=utils.limit_dip_threads,
        initargs=(max(1, cpu_count // workers),),
    ) as pool:
        pending = deque()
        for _ in range(workers):
            pending.append(pool.submit(render, *next(jobs)))
        while pending:
            block = pending.popleft().result()
            for y in range(0, block.shape[0], tile):
                for x in range(0, block.shape[1], tile):
                    # Do not let queued TIFF compression retain a whole band.
                    yield block[y:y + tile, x:x + tile].copy()
            del block
            job = next(jobs, None)
            if job is not None:
                pending.append(pool.submit(render, *job))
