import argparse
import datetime
import pathlib
import pickle
import sys
import time

import lxml.etree
import matplotlib.pyplot as plt
import numpy as np
import ome_types
import tifffile
from ome_types import _conversion

from .. import __version__ as VERSION
from .. import reg, utils
from . import align_cycles, run


# ---------------------------------------------------------------------------- #
#                              single-command func                             #
# ---------------------------------------------------------------------------- #
def run_orion(
    paths: list[str | pathlib.Path],
    output_path: str | pathlib.Path = None,
    channel: int = 0,
    max_shift: float = 30,
    filter_sigma: float = 1.0,
    output_channels: list[int] | None = None,
    alpha: float = 0.01,
    max_error: float | None = None,
    n_jobs: int = 10,
    no_mask_background: bool = False,
    ffp_paths: list[str | pathlib.Path] | None = None,
    dfp_paths: list[str | pathlib.Path] | None = None,
    only_qc: bool = False,
    flip_x: bool = False,
    flip_y: bool = False,
    flip_mosaic_x: bool = False,
    flip_mosaic_y: bool = False,
    temp_dir: str | pathlib.Path | None = None,
    registration_cache_mb: int = reg.DEFAULT_REGISTRATION_CACHE_MB,
    registration_cache_dir: str | pathlib.Path | None = None,
):

    start = int(time.perf_counter())

    paths = [pathlib.Path(pp) for pp in paths]
    for pp in paths:
        assert pp.exists(), f"{pp} does not exist"
    output_path = pathlib.Path(output_path)

    assert output_path.name.endswith(".ome.tif")
    output_path.parent.mkdir(exist_ok=True, parents=True)

    # Pickles and QC plots live in a folder next to the output image.
    qc_dir = output_path.parent / "ashlar-qc"
    qc_dir.mkdir(exist_ok=True, parents=True)

    ref, *movings = paths

    c1e = run.stitch(
        path=ref.parent,
        raw_endwith=ref.name,
        channel=channel,
        max_shift=max_shift,
        alpha=alpha,
        max_error=max_error,
        filter_sigma=filter_sigma,
        registration_cache_mb=registration_cache_mb,
        registration_cache_dir=registration_cache_dir,
        qc_dir=qc_dir,
        flip_x=flip_x,
        flip_y=flip_y,
        is_cli=False,
    )

    aligners = [c1e]

    try:
        for mm in movings:
            raw = mm.absolute()

            pickle_path = qc_dir / f"{raw.stem}.ashlar.pkl"

            c2r = run._build_reader(str(raw))
            run._apply_position_flip(c2r, raw.name, flip_x=flip_x, flip_y=flip_y)
            c21l = align_cycles.process_rotated_reader(
                c2r, c1e, channel=channel, max_shift=max_shift, filter_sigma=filter_sigma
            )

            reg.plot_layer_quality(
                c21l,
                img=utils.visualize_image(c21l.reader.thumbnail),
                im_kwargs=dict(interpolation="nearest"),
            )
            fig = plt.gcf()
            fig.suptitle(raw.name)
            fig.set_size_inches(fig.get_size_inches() * 2)
            fig.tight_layout()
            fig.savefig(qc_dir / f"{raw.stem}.ashlarqc.pdf", bbox_inches="tight")
            plt.close("all")

            with open(pickle_path, "wb") as f:
                pickle.dump(c21l, f)

            aligners.append(c21l)
    finally:
        # Raw registration pixels must never bypass illumination correction.
        c1e.reader.clear_cache()
        c1e.reader.channel = -1  # Don't refill the cache during tissue masking.

    if only_qc:
        print("\n--only-qc set; skipping mosaic generation.", flush=True)
        print("QC plots and pickles written to:", qc_dir, flush=True)
        return

    mosaic_shape = c1e.mosaic_shape
    # Illumination correction is applied at assembly time (alignment ran on raw
    # pixels). Profiles are per-cycle, parallel to `paths`/`aligners`.
    ffp_list = run._expand_profiles(ffp_paths, len(aligners))
    dfp_list = run._expand_profiles(dfp_paths, len(aligners))
    mosaics = []
    for aa, ffp_p, dfp_p in zip(aligners, ffp_list, dfp_list):
        run._apply_illumination(aa, ffp_path=ffp_p, dfp_path=dfp_p)
        mosaics.append(
            reg.Mosaic(
                aa,
                shape=mosaic_shape,
                verbose=False,
                channels=output_channels,
                flip_mosaic_x=flip_mosaic_x,
                flip_mosaic_y=flip_mosaic_y,
            )
        )

    start_mosaic = int(time.perf_counter())

    do_mask_tissue = not no_mask_background
    writer = reg.PyramidWriter(
        mosaics,
        output_path,
        parallel_assemble=True,
        do_mask_tissue=do_mask_tissue,
        n_jobs=n_jobs,
        verbose=True,
        temp_dir=temp_dir,
    )
    writer.run()

    # ----------------------------- add channel name ----------------------------- #
    # Channel naming is Orion-specific (reads names from `.pysed.ome.tif`
    # sidecar metadata). Skip it for any other input format rather than failing.
    channel_names = [_channel_name_from_tif(pp) for pp in paths]

    if all(nn is not None for nn in channel_names):
        names = []
        for nn in channel_names:
            if output_channels is None:
                names.extend(nn)
                continue
            names.extend(list(np.asarray(nn)[output_channels]))

        _add_channel_name(output_path, names)
    else:
        print("\nNon-Orion input(s); skipping channel naming.", flush=True)

    end = int(time.perf_counter())
    print("\nelapsed (mosaic):", datetime.timedelta(seconds=end - start_mosaic), flush=True)
    print("elapsed (total):", datetime.timedelta(seconds=end - start), flush=True)
    return


def _channel_name_from_tif(img_path):
    img_path = pathlib.Path(img_path)
    if not img_path.name.endswith(".pysed.ome.tif"):
        return None

    xml = _conversion.tiff2xml(img_path)
    root = lxml.etree.fromstring(xml)
    image_el = root.find("{*}Image")

    if image_el is None:
        return

    ome_image = ome_types.from_xml(lxml.etree.tostring(image_el))
    return [cc.name for cc in ome_image.pixels.channels]


def _add_channel_name(tiff_path, channel_names):
    ome = ome_types.from_tiff(tiff_path)
    n_channels = len(ome.images[0].pixels.channels)
    n_names = len(channel_names)
    assert n_channels == n_names, (
        f"Number of channels ({n_channels}) in '{tiff_path}' does not match number of channel names ({n_names})."
    )

    for channel, name in zip(ome.images[0].pixels.channels, channel_names):
        channel.name = name

    tifffile.tiffcomment(tiff_path, ome.to_xml().encode())
    return


def main(argv=sys.argv):
    parser = argparse.ArgumentParser(
        description="Align and assemble Orion images",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {VERSION}",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=pathlib.Path,
        help="Input file paths (one or more).",
    )
    parser.add_argument(
        "--output-channels",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of channels to include in the output file.",
    )
    parser.add_argument(
        "-c",
        "--align-channel",
        dest="channel",
        type=int,
        default=0,
        help="Channel index to process.",
    )
    parser.add_argument(
        "-m",
        "--maximum-shift",
        dest="max_shift",
        type=float,
        default=30.0,
        help="Maximum allowed shift.",
    )
    parser.add_argument(
        "--filter-sigma",
        type=float,
        default=1.0,
        help="Gaussian filter sigma.",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_path",
        type=pathlib.Path,
        default=None,
        help="Path to save output results. Required if multiple inputs.",
    )
    parser.add_argument(
        "--stitch-alpha",
        dest="alpha",
        type=float,
        default=0.01,
        help="Alpha parameter.",
    )
    parser.add_argument(
        "--registration-cache-mb",
        type=int,
        default=reg.DEFAULT_REGISTRATION_CACHE_MB,
        help="MiB for decoded reference-channel tiles. Use 0 to disable RAM caching.",
    )
    parser.add_argument(
        "--registration-cache-dir",
        type=pathlib.Path,
        help="Optional local SSD directory for evicted registration tiles.",
    )
    parser.add_argument(
        "--maximum-error",
        dest="max_error",
        type=float,
        default=None,
        help="Maximum error tolerance.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=10,
        help="Number of parallel jobs.",
    )
    parser.add_argument(
        "--no-mask-background",
        action="store_true",
        help="Do not automatically mask out background region",
    )
    parser.add_argument(
        "--ffp",
        type=pathlib.Path,
        nargs="+",
        default=None,
        help=(
            "Flat-field illumination profile(s), applied at assembly. Provide"
            " one profile (used for all cycles) or one per input file."
        ),
    )
    parser.add_argument(
        "--dfp",
        type=pathlib.Path,
        nargs="+",
        default=None,
        help=(
            "Dark-field illumination profile(s), applied at assembly. Provide"
            " one profile (used for all cycles) or one per input file."
        ),
    )
    parser.add_argument(
        "--only-qc",
        action="store_true",
        help="Run alignment and write QC plots/pickles only; skip mosaic generation.",
    )
    parser.add_argument(
        "--flip-x",
        default=False,
        action="store_true",
        help="Flip tile positions left-to-right",
    )
    parser.add_argument(
        "--flip-y",
        default=False,
        action="store_true",
        help="Flip tile positions top-to-bottom",
    )
    parser.add_argument(
        "--flip-mosaic-x",
        default=False,
        action="store_true",
        help="Flip output image left-to-right",
    )
    parser.add_argument(
        "--flip-mosaic-y",
        default=False,
        action="store_true",
        help="Flip output image top-to-bottom",
    )
    parser.add_argument(
        "--temp-dir",
        type=pathlib.Path,
        default=None,
        help=(
            "Parent directory for the intermediate zarr written during assembly."
            " Defaults to $ASHLAR_TMPDIR, else the output file's directory. Point"
            " at fast local scratch (e.g. an SSD) when the output is on slow or"
            " cloud-synced storage."
        ),
    )
    # Accepted for `ashlar` command-line compatibility. These either match
    # orion's fixed behavior (--pyramid is always on, -q is honored implicitly)
    # or name capabilities the orion CLI does not implement; the latter raise a
    # clear error below if set to a non-default value.
    parser.add_argument("--pyramid", default=False, action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("-q", "--quiet", default=False, action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("-f", "--filename-format", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--tile-size", type=int, default=1024, help=argparse.SUPPRESS)
    parser.add_argument("--barrel-correction", type=float, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--plates", default=False, action="store_true", help=argparse.SUPPRESS)

    args = parser.parse_args(argv[1:])

    if args.registration_cache_mb < 0:
        parser.error("--registration-cache-mb must be nonnegative")
    unsupported = []
    if args.filename_format is not None:
        unsupported.append("-f/--filename-format (plain-TIFF series output)")
    if args.tile_size != 1024:
        unsupported.append("--tile-size")
    if args.barrel_correction != 0:
        unsupported.append("--barrel-correction")
    if args.plates:
        unsupported.append("--plates")
    if unsupported:
        parser.error(
            "The orion CLI does not support: " + ", ".join(unsupported)
        )

    # Handle output path logic
    if len(args.paths) > 1 and args.output_path is None:
        parser.error(
            "When providing multiple input files, you must specify --output-path."
        )
    elif len(args.paths) == 1 and args.output_path is None:
        # Auto-generate output path: <input>-orion.ome.tif
        input_file = args.paths[0]
        args.output_path = input_file.with_name(input_file.stem + "-orion.ome.tif")

    run_orion(
        paths=args.paths,
        output_path=args.output_path,
        channel=args.channel,
        max_shift=args.max_shift,
        filter_sigma=args.filter_sigma,
        output_channels=args.output_channels,
        alpha=args.alpha,
        max_error=args.max_error,
        registration_cache_mb=args.registration_cache_mb,
        registration_cache_dir=args.registration_cache_dir,
        n_jobs=args.n_jobs,
        no_mask_background=args.no_mask_background,
        ffp_paths=args.ffp,
        dfp_paths=args.dfp,
        only_qc=args.only_qc,
        flip_x=args.flip_x,
        flip_y=args.flip_y,
        flip_mosaic_x=args.flip_mosaic_x,
        flip_mosaic_y=args.flip_mosaic_y,
        temp_dir=args.temp_dir,
    )


if __name__ == "__main__":
    sys.exit(main())
