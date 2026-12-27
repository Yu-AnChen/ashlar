"""Compare the ordered OME-TIFF writer with direct whole-plane assembly."""
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from ashlar import reg, utils


def make_mosaic(positions, pixels, shape, **kwargs):
    metadata = SimpleNamespace(
        size=np.array(pixels.shape[-2:]), num_channels=pixels.shape[1],
        pixel_dtype=pixels.dtype.type, pixel_size=0.5,
    )
    reader = SimpleNamespace(read=lambda series, c: pixels[series, c])
    aligner = SimpleNamespace(
        reader=reader, metadata=metadata, positions=np.asarray(positions)
    )
    return reg.Mosaic(aligner, shape, **kwargs)


def cycles():
    # Out-of-order fields, partial coverage and overlaps across TIFF tile rows.
    positions = [(991, 937), (478.5, 101.3), (426, 108), (-7, 1145), (680, 0)]
    rng = np.random.default_rng(13)
    for i, blend in enumerate(("average", "winner")):
        pixels = rng.integers(
            100, 30000, (len(positions), 2, 132, 104), dtype=np.uint16
        )
        m = make_mosaic(
            positions, pixels, (1181, 1175), channels=[1, 0] if i == 0 else [1],
            blend=blend, flip_mosaic_x=True, flip_mosaic_y=(i == 0),
        )
        masks = {
            str(j): np.ones(field.shape[-2:], bool) for j, field in enumerate(pixels)
        }
        masks["1"][:, :27] = False
        masks["4"][:] = False
        m.aligner.reader.tile_mask = masks
        # Supply deterministic masks and calibration without image files or QC plots.
        m.make_tissue_mask = lambda qc_dir: None
        m.do_correction = True
        m.ffp = np.array([0.8, 1.2])[:, None, None]
        m.dfp = np.array([0.01, 0.02])[:, None, None]
        yield m


@pytest.mark.parametrize("memory_mb", [1, 128])
def test_ordered_assembly_and_pyramid(tmp_path, memory_mb):
    expected = np.stack([
        m.assemble_channel(c, do_mask=True) for m in cycles() for c in m.channels
    ])
    output = tmp_path / "cycles.ome.tif"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    writer = reg.PyramidWriter(
        list(cycles()), output, n_jobs=2, tile_size=128, peak_size=128,
        do_mask_tissue=True, assembly_memory_mb=memory_mb, temp_dir=scratch,
    )
    writer.run()
    assert not list(scratch.iterdir())
    with tifffile.TiffFile(output) as tif:
        assert tif.is_ome and tif.is_bigtiff
        assert len(tif.series[0].levels) == writer.num_levels
        for i, level in enumerate(tif.series[0].levels):
            if i:
                expected = np.stack([
                    utils.cv2_downscale_local_mean(p, 2) for p in expected
                ])
            assert level.dtype == expected.dtype
            np.testing.assert_array_equal(level.asarray(), expected)


def test_worker_error_cleans_scratch(tmp_path):
    def fail(series, c):
        raise RuntimeError("failed tile read")

    mosaics = list(cycles())
    mosaics[-1].aligner.reader.read = fail
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    existing = tmp_path / "failed.ome.tif"
    existing.write_bytes(b"previous output")
    writer = reg.PyramidWriter(
        mosaics, existing, n_jobs=2, tile_size=128,
        peak_size=128, assembly_memory_mb=1, temp_dir=scratch,
    )
    with pytest.raises(RuntimeError, match="failed tile read"):
        writer.run()
    assert existing.read_bytes() == b"previous output"
    assert set(tmp_path.iterdir()) == {scratch, existing}
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_saturated_overlap_does_not_wrap(dtype):
    maximum = np.iinfo(dtype).max
    pixels = np.full((2, 1, 16, 16), maximum, dtype)
    m = make_mosaic([(0, 0), (0, 15)], pixels, (16, 31))
    # Each contribution to column 15 rounds up from half the maximum.
    np.testing.assert_array_equal(m.assemble_channel(0), maximum)


@pytest.mark.parametrize("shape", [(65536, 65536), (65535, 14309), (32789, 65537)])
def test_pyramid_read_size_at_power_of_two_boundary(shape):
    writer = reg.PyramidWriter([SimpleNamespace(shape=shape)], "unused.ome.tif")
    # First downsample must never request an entire 8 GiB channel.
    assert writer.tile_shapes[1] == (1024, 1024)


def test_crossing_fields_are_reused(tmp_path):
    # Both fields span multiple output bands. Retain each corrected field
    # until its remaining pixels are consumed instead of repeating the read.
    pixels = np.ones((2, 2, 192, 128), np.uint16)
    m = make_mosaic([(185, 40), (310, 80)], pixels, (1536, 512))
    reads = []
    def read(series, c):
        reads.append((series, c))
        return pixels[series, c]
    m.aligner.reader.read = read
    writer = reg.PyramidWriter(
        [m], tmp_path / "reuse.ome.tif", tile_size=128,
        n_jobs=2, assembly_memory_mb=1,
    )
    writer.run()
    assert sorted(reads) == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_tiny_budget_splits_wide_rows_and_preserves_flips(tmp_path):
    rng = np.random.default_rng(9)
    pixels = rng.integers(0, 65535, (2, 2, 170, 180), dtype=np.uint16)
    mosaic = make_mosaic(
        [(140.4, 602), (200, 743)], pixels, (537, 1507),
        flip_mosaic_y=True, flip_mosaic_x=True,
    )
    output = tmp_path / "wide.ome.tif"
    writer = reg.PyramidWriter(
        [mosaic], output, tile_size=256, peak_size=256,
        n_jobs=2, assembly_memory_mb=1,
    )
    writer.run()
    expected = np.stack([mosaic.assemble_channel(i) for i in mosaic.channels])
    np.testing.assert_array_equal(tifffile.imread(output), expected)


def test_compatibility_pyramid(tmp_path):
    # Scale 3 does not divide the tile side, so reduce over original TIFF
    # windows instead of downsampling independently across tile boundaries.
    rng = np.random.default_rng(5)
    pixels = rng.integers(0, 50000, (1, 2, 167, 192), dtype=np.uint16)
    mosaic = make_mosaic([(0, 0)], pixels, pixels.shape[-2:])
    output = tmp_path / "scale3.ome.tif"
    writer = reg.PyramidWriter(
        [mosaic], output, tile_size=32, peak_size=32,
        scale=3, parallel_assemble=False,
    )
    writer.run()
    expected = pixels[0]
    with tifffile.TiffFile(output) as tif:
        for level in tif.series[0].levels:
            np.testing.assert_array_equal(level.asarray(), expected)
            expected = np.stack([utils.cv2_downscale_local_mean(p, 3) for p in expected])


def test_invalid_budget(tmp_path):
    with pytest.raises(ValueError, match="assembly_memory_mb"):
        reg.PyramidWriter(list(cycles()), tmp_path / "x.ome.tif", assembly_memory_mb=0)
