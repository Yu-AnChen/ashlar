import numpy as np
import pytest

from ashlar import pyramid, utils


def tiles(image, step):
    for plane in image:
        for y in range(0, plane.shape[0], step):
            for x in range(0, plane.shape[1], step):
                yield plane[y:y + step, x:x + step].copy()


@pytest.mark.parametrize(
    "shape, scale",
    [((95, 137), 2), ((128, 64), 2), ((1, 73), 2), ((97, 1), 2), ((5, 9), 2),
     ((137, 259), 4)],
)
@pytest.mark.parametrize("budget", [0, 1 << 20])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_stream_pyramid(tmp_path, shape, scale, budget, dtype):
    rng = np.random.default_rng(42)
    image = rng.integers(0, np.iinfo(dtype).max, size=(3, *shape), dtype=dtype)
    levels = [image]
    while max(levels[-1].shape[1:]) > 16:
        planes = [utils.cv2_downscale_local_mean(p, scale) for p in levels[-1]]
        levels.append(np.stack(planes))
    shapes = [a.shape[1:] for a in levels]
    with pyramid.PyramidSpool(shapes, 16, dtype, scale, tmp_path, budget, 3) as spool:
        assert spool.in_memory == (budget > 0 or len(levels) == 1)
        for i, expected in enumerate(levels):
            actual = spool.capture(tiles(image, 16)) if not i else spool.tiles(i)
            for ref in tiles(expected, 16):
                tile = next(actual)
                assert tile.flags.c_contiguous and tile.dtype == dtype
                np.testing.assert_array_equal(tile, ref)
            assert next(actual, None) is None
    assert not list(tmp_path.iterdir())


def test_cleanup_after_interruption(tmp_path):
    with pytest.raises(RuntimeError, match="interrupted"):
        shapes = [(16, 16), (8, 8)]
        with pyramid.PyramidSpool(shapes, 16, np.uint16, 2, tmp_path, 0, 1) as spool:
            capture = spool.capture([np.ones((16, 16), np.uint16)])
            next(capture)
            raise RuntimeError("interrupted")
    assert spool._next.closed
    assert not list(tmp_path.iterdir())
