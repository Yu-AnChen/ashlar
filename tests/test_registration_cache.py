"""Registration cache behavior, serialization and CLI plumbing."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from ashlar import reg


class Reader:
    def __init__(self, shape=(512, 512)):
        self.calls = Counter()
        self.shape = shape

    def read(self, series, c):
        self.calls[series, c] += 1
        return np.full(self.shape, series + 10 * c, dtype=np.uint16)


def test_lru_counts_bytes_and_only_caches_registration_channel():
    reader = Reader()
    cache = reg.CachingReader(reader, 1, registration_cache_mb=1)
    for i in (0, 1, 0, 2):
        assert cache.read(i, 1)[0, 0] == i + 10
    assert list(cache._cache) == [0, 2]
    assert cache._cache_bytes == 1024**2
    cache.read(1, 1)
    cache.read(2, 0)
    cache.read(2, 0)
    assert reader.calls[0, 1] == 1
    assert reader.calls[1, 1] == reader.calls[2, 0] == 2
    assert list(cache._cache) == [2, 1]
    cache.clear_cache()
    assert cache._cache_bytes == 0 and not cache._cache


@pytest.mark.parametrize("mb", [0, 1])
def test_disabled_or_oversized_tiles(mb):
    cache = reg.CachingReader(Reader((768, 768)), 0, mb)
    for _ in range(2):
        cache.read(1, 0)
    assert cache.reader.calls[1, 0] == 2
    assert not cache._cache and cache._spill is None


@pytest.mark.parametrize("mb", [0, 1])
def test_optional_spill_and_pickle(tmp_path, mb):
    cache = reg.CachingReader(Reader(), 0, mb, tmp_path)
    for i in [0, 1, 2, 0, 2, 1, 0, 2, 1]:
        np.testing.assert_array_equal(cache.read(i, 0), i)
        assert cache._cache_bytes <= mb * 1024**2
    assert sum(cache.reader.calls.values()) == 3
    assert cache._spill.seek(0, 2) <= 3 * 512 * 512 * 2
    cache.thumbnail = np.ones((4, 4))
    data = pickle.dumps(cache)
    assert len(data) < 4096
    restored = pickle.loads(data)
    assert not restored._cache and restored._spill is None
    assert restored._directory is None and restored._limit == cache._limit
    np.testing.assert_array_equal(restored.thumbnail, cache.thumbnail)
    np.testing.assert_array_equal(restored.read(0, 0), 0)
    f = cache._spill
    cache.clear_cache()
    assert f.closed and not list(tmp_path.iterdir())
    cache.read(1, 0)
    assert cache.reader.calls[1, 0] == 2
    cache.clear_cache()


def test_registration_failure_releases_scratch(monkeypatch, tmp_path):
    reader = Reader()
    reader.metadata = SimpleNamespace(pixel_size=1)
    aligner = reg.EdgeAligner(reader, registration_cache_mb=0, registration_cache_dir=tmp_path)

    def fail():
        aligner.reader.read(0, 0)
        assert aligner.reader._spill is not None
        raise RuntimeError("interrupted")

    monkeypatch.setattr(aligner, "make_thumbnail", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        aligner.run()
    assert aligner.reader._spill is None and not list(tmp_path.iterdir())


def test_legacy_alignment():
    cache = reg.CachingReader.__new__(reg.CachingReader)
    cache.__setstate__(dict(reader=Reader(), channel=0, _cache={}))
    cache.read(1, 0)
    cache.read(1, 0)
    assert cache.reader.calls[1, 0] == 1
    assert cache._limit == 2048 * 1024**2


def test_parallel_eviction(tmp_path):
    cache = reg.CachingReader(Reader((256, 256)), 0, 1, tmp_path)
    order = list(range(20)) * 4
    with ThreadPoolExecutor(4) as pool:
        for i, img in zip(order, pool.map(lambda t: cache.read(t, 0), order)):
            np.testing.assert_array_equal(img, i)
    assert cache._cache_bytes == sum(v.nbytes for v in cache._cache.values()) <= 1024**2
    cache.clear_cache()


def test_spatial_order_preserves_registration_on_shuffled_fields(tmp_path):
    rng = np.random.default_rng(3)
    coords = rng.permutation(np.array(list(np.ndindex(4, 5))) * 96)
    pixels = rng.integers(0, 48000, size=(450, 550), dtype=np.uint16)

    class Fields:
        metadata = SimpleNamespace(
            num_images=len(coords), size=np.array([128, 128]), positions=coords.astype(float),
            pixel_size=0.5, pixel_dtype=np.uint16,
        )

        def read(self, series, c):
            y, x = coords[series]
            return pixels[y:y + 128, x:x + 128].copy()

    def fit(mb):
        aligner = reg.EdgeAligner(
            Fields(), do_make_thumbnail=False, registration_cache_mb=mb,
            registration_cache_dir=tmp_path, filter_sigma=1,
        )
        aligner.run()
        aligner.reader.clear_cache()
        return aligner

    a, b = fit(4), fit(0)
    assert list(a._cache) == list(b._cache)
    assert list(a.spanning_tree.edges) == list(b.spanning_tree.edges)
    np.testing.assert_array_equal(a.errors_negative_sampled, b.errors_negative_sampled)
    np.testing.assert_array_equal(a.all_errors, b.all_errors)
    np.testing.assert_array_equal(a.positions, b.positions)


def test_cli_cache_args(monkeypatch, tmp_path):
    from ashlar.rc import orion
    captured = {}
    monkeypatch.setattr(orion, "run_orion", lambda **kw: captured.update(kw))
    argv = ["rcashlar-orion", "slide.ome.tif"]
    orion.main(argv)
    assert captured["registration_cache_mb"] == 2048
    assert captured["registration_cache_dir"] is None
    orion.main(argv + ["--registration-cache-mb", "0", "--registration-cache-dir", str(tmp_path)])
    assert captured["registration_cache_mb"] == 0
    assert captured["registration_cache_dir"] == tmp_path
    with pytest.raises(SystemExit, match="2"):
        orion.main(argv + ["--registration-cache-mb", "-1"])
