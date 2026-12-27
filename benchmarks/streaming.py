"""Time Orion assembly and pyramid writing on a fixed synthetic slide (Linux).

Run in an empty scratch directory. Set BENCH to this script's absolute path.
Use separate processes so peak RSS includes a fresh Python and Bio-Formats JVM.
Repeat the last three commands, keeping the same CPU allocation and dependencies.
The timer covers writer.run() only. Scratch reports sampled temporary file sizes
every 50 ms, excluding the final TIFF. Validation runs after recording peak RSS.

    python "$BENCH" --generate
    PYTHONPATH=/path/to/base python "$BENCH" base.ome.tif
    PYTHONPATH=/path/to/pr python "$BENCH" auto.ome.tif --reference base.ome.tif
    PYTHONPATH=/path/to/pr python "$BENCH" band.ome.tif --reference base.ome.tif --assembly-memory-mb 8
"""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import threading
from time import perf_counter
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import tifffile


SOURCE = Path("synthetic-20ch.ome.tif")
SIZE, CHANNELS, STEP = 512, 20, 461
POSITIONS = np.array(list(np.ndindex((5, 5)))) * STEP
SHAPE = tuple(POSITIONS.max(axis=0) + SIZE)


def generate():
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(8)
    gains = np.linspace(0.5, 8, CHANNELS)[:, None, None]
    with tifffile.TiffWriter(SOURCE, ome=True, bigtiff=True) as tif:
        for y, x in POSITIONS:
            field = rng.uniform(0, 80, (SIZE, SIZE)).astype("f")
            field.flat[rng.integers(SIZE**2, size=500)] = rng.uniform(10000, 90000, 500)
            pixels = rng.poisson(gaussian_filter(field, 3) * gains + 60)
            metadata = dict(
                axes="CYX", PhysicalSizeX=0.5, PhysicalSizeY=0.5,
                Plane=dict(PositionX=[x * 0.5] * CHANNELS, PositionY=[y * 0.5] * CHANNELS),
            )
            tif.write(
                pixels.astype("uint16"), photometric="minisblack",
                metadata=metadata, compression="zlib", predictor=True,
            )


def compare(reference, output):
    def pixels(tif):
        return ET.fromstring(tif.ome_metadata).find(".//{*}Pixels").attrib

    def layout(level):
        p = level.pages[0]
        return (level.shape, level.dtype, level.axes, p.tilewidth, p.tilelength,
                p.compression, p.predictor, p.subfiletype)

    count = 0
    with tifffile.TiffFile(reference) as ref, tifffile.TiffFile(output) as out:
        assert ref.is_bigtiff and out.is_bigtiff and pixels(ref) == pixels(out)
        a, b = ref.series[0].levels, out.series[0].levels
        assert len(a) == len(b) == 3
        for left, right in zip(a, b):
            assert layout(left) == layout(right)
            assert len(left.pages) == len(right.pages) == CHANNELS
            for p, q in zip(left.pages, right.pages):
                np.testing.assert_array_equal(p.asarray(), q.asarray())
                count += p.size
    return count


def scratch_bytes(scratch):
    """Logical bytes in scratch, including open unnamed TemporaryFiles."""
    size = sum(p.stat().st_size for p in scratch.rglob("*") if p.is_file())
    seen = set()
    prefix = str(scratch.resolve()) + "/"
    for fd in Path("/proc/self/fd").iterdir():
        try:
            target = os.readlink(fd)
            if target.startswith(prefix) and target.endswith(" (deleted)"):
                stat = fd.stat()
                key = (stat.st_dev, stat.st_ino)
                if key not in seen:
                    seen.add(key)
                    size += stat.st_size
        except FileNotFoundError:
            pass  # descriptor closed during sampling
    return size


def measure(args, scratch):
    from ashlar import reg
    from ashlar.ometiff import OmeTiffReader

    reader = OmeTiffReader(str(SOURCE.resolve()))
    reader.read(0, 0)  # warm metadata and codecs outside the timed region
    aligner = SimpleNamespace(metadata=reader.metadata, reader=reader, positions=POSITIONS)
    kwargs = {}
    if args.assembly_memory_mb is not None:
        kwargs["assembly_memory_mb"] = args.assembly_memory_mb
    writer = reg.PyramidWriter(
        [reg.Mosaic(aligner, shape=SHAPE)], args.output,
        temp_dir=scratch, n_jobs=2, **kwargs,
    )
    stop = threading.Event()
    peak = 0

    def sample():
        nonlocal peak
        while not stop.wait(0.05):
            try:
                peak = max(peak, scratch_bytes(scratch))
            except FileNotFoundError:
                pass  # writer released a temporary file during sampling

    monitor = threading.Thread(target=sample)
    monitor.start()
    try:
        start = perf_counter()
        writer.run()
        seconds = perf_counter() - start
    finally:
        stop.set()
        monitor.join()
    return dict(
        seconds=seconds,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        sampled_scratch_mib=peak / 2**20,
        output_mib=args.output.stat().st_size / 2**20,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--assembly-memory-mb", type=int)
    args = parser.parse_args()
    if args.generate:
        generate()
    elif args.output is None:
        parser.error("provide an output filename or --generate")
    elif args.output.resolve() == SOURCE.resolve() or (
        args.reference and args.output.resolve() == args.reference.resolve()
    ):
        parser.error("use an output distinct from the source and reference")
    else:
        with tempfile.TemporaryDirectory(dir=".") as tmp, redirect_stdout(sys.stderr):
            result = measure(args, Path(tmp))
        if args.reference:
            result["matched_pixels"] = compare(args.reference, args.output)
        print(json.dumps(result))
