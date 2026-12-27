"""Stream successive tiled pyramid levels without decoding the output TIFF."""

import io
import tempfile
from contextlib import ExitStack

import numpy as np

from . import utils


class PyramidSpool:
    """Stage reduced tiles in channel order, in RAM or on local scratch.

    The TIFF writer consumes one complete level before starting the next. Save
    each unpadded tile at the next resolution as it passes through the writer.
    Since tile boundaries align with reduction blocks, only the image edges
    need padding, exactly as in the original pyramid downsampling.
    """

    def __init__(
        self, level_shapes, tile_size, dtype, scale, temp_dir, memory_bytes, num_channels
    ):
        if scale < 2 or tile_size % scale:
            raise ValueError("scale must divide the pyramid tile size")
        self.shapes = level_shapes
        self.tile_size = tile_size
        self.scale = scale
        self.dtype = np.dtype(dtype)
        self.channels = num_channels
        self.temp_dir = temp_dir
        pixels = sum(h * w for h, w in level_shapes[1:]) * num_channels
        size = pixels * self.dtype.itemsize
        # Leave headroom for BytesIO's growth policy.
        self.in_memory = size + size // 8 <= memory_bytes
        self._files = ExitStack()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return self._files.__exit__(*exc)

    def capture(self, tiles, level=0):
        """Pass tiles through, writing their reductions sequentially."""
        if level + 1 == len(self.shapes):
            yield from tiles
            return
        if self.in_memory:
            dest = io.BytesIO()
        else:
            dest = tempfile.TemporaryFile(dir=self.temp_dir)
        self._files.callback(dest.close)  # Also close on interrupted writes.
        self._next = dest
        for tile in tiles:
            dest.write(utils.cv2_downscale_local_mean(tile, self.scale))
            yield tile

    def tiles(self, level):
        """Emit one level in TIFF order and stage the next smaller one."""
        with self._next as source:
            yield from self.capture(self._read(source, level), level)

    def _read(self, source, level):
        # Each TIFF tile combines scale x scale smaller tiles. A packed row
        # of these smaller tiles occupies row_height * image_width samples.
        # Compute offsets directly, without a whole image or row in memory.
        h, w = self.shapes[level]
        step = self.tile_size // self.scale
        for c in range(self.channels):
            for y in range(0, h, self.tile_size):
                for x in range(0, w, self.tile_size):
                    th, tw = min(self.tile_size, h - y), min(self.tile_size, w - x)
                    tile = np.empty((th, tw), dtype=self.dtype)
                    for dy in range(0, th, step):
                        rh = min(step, th - dy)
                        for dx in range(0, tw, step):
                            block = tile[dy:dy + step, dx:dx + step]
                            offset = (c * h + y + dy) * w + (x + dx) * rh
                            source.seek(offset * self.dtype.itemsize)
                            data = np.frombuffer(source.read(block.nbytes), self.dtype)
                            block[:] = data.reshape(block.shape)
                    yield tile
