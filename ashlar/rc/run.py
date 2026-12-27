import pathlib
import pickle
import sys

import matplotlib.pyplot as plt
import tifffile

from .. import reg, utils
from ..ometiff import OmeTiffReader
from .. import __version__ as VERSION
from . import align_cycles, ome_metadata, preproc_reader


def _build_reader(path):
    if str(path).endswith(('.ome.tif', '.ome.tiff')):
        return OmeTiffReader(str(path))
    return reg.BioformatsReader(str(path))


def _apply_position_flip(reader, raw_name, flip_x=False, flip_y=False):
    """Flip tile positions in place (positions are ordered ``[y, x]``).

    Non-rcpnl inputs get an implicit y-flip (the longstanding Orion default);
    the explicit ``flip_x``/``flip_y`` flags compose on top of that baseline, so
    a bare run leaves current Orion output unchanged.
    """
    sy, sx = 1, 1
    if "rcpnl" not in str(raw_name):
        sy = -1
    if flip_y:
        sy *= -1
    if flip_x:
        sx *= -1
    if (sy, sx) == (1, 1):
        return
    # Trigger lazy position init before mutating the backing array.
    _ = reader.metadata.positions
    reader.metadata._positions *= [sy, sx]


def _apply_illumination(aligner, ffp_path=None, dfp_path=None):
    """Splice an IlluminationReader above the base reader in the chain.

    Alignment runs on raw pixels; this inserts dark/flat-field correction just
    above the base reader (i.e. beneath any PreprocReader rotation/crop) so the
    profiles match the raw, full-frame tile geometry at assembly time.
    """
    if ffp_path is None and dfp_path is None:
        return
    # Walk down the wrapper chain (CachingReader/PreprocReader/...) to the base
    # reader and the wrapper that holds it.
    parent = None
    reader = aligner.reader
    while hasattr(reader, "reader"):
        parent, reader = reader, reader.reader
    illum = reg.IlluminationReader(reader, ffp_path=ffp_path, dfp_path=dfp_path)
    if parent is None:
        aligner.reader = illum
    else:
        parent.reader = illum


def _expand_profiles(profiles, n):
    """Normalize a profile-path argument to a list of length ``n``.

    Accepts None (-> all None), a single path (broadcast to every cycle), or a
    per-cycle list, mirroring ashlar's --ffp/--dfp semantics.
    """
    if profiles is None:
        return [None] * n
    if isinstance(profiles, (str, pathlib.Path)):
        profiles = [profiles]
    profiles = list(profiles)
    if len(profiles) == 1:
        return profiles * n
    if len(profiles) != n:
        raise ValueError(
            f"Expected 1 or {n} illumination profiles, got {len(profiles)}"
        )
    return profiles


def stitch(
    path: str | pathlib.Path,
    raw_endwith: str = "pysed.ome.tif",
    channel: int = 0,
    max_shift: float = 30,
    alpha: float = 0.01,
    max_error: float | None = None,
    filter_sigma: float = 1.0,
    qc_dir: str | pathlib.Path | None = None,
    flip_x: bool = False,
    flip_y: bool = False,
    is_cli: bool = True,
    registration_cache_mb: int = reg.DEFAULT_REGISTRATION_CACHE_MB,
    registration_cache_dir: str | pathlib.Path | None = None,
):
    path = pathlib.Path(path).absolute()
    raws = sorted(path.glob(f"*{raw_endwith}"))
    assert len(raws) == 1
    raw = raws[0]

    # Pickle and QC plots default to the scan dir (`path`); callers such as the
    # orion pipeline redirect them to a dedicated folder via `qc_dir`.
    qc_dir = path if qc_dir is None else pathlib.Path(qc_dir)
    qc_dir.mkdir(parents=True, exist_ok=True)
    output_path = qc_dir / f"{raw.stem}.ashlar.pkl"

    c1r = _build_reader(raw)
    _apply_position_flip(c1r, raw_endwith, flip_x=flip_x, flip_y=flip_y)
    c1e = reg.EdgeAligner(
        c1r,
        verbose=True,
        channel=channel,
        max_shift=max_shift,
        alpha=alpha,
        max_error=max_error,
        registration_cache_mb=registration_cache_mb,
        registration_cache_dir=registration_cache_dir,
        filter_sigma=filter_sigma,
    )
    c1e.run()

    reg.plot_edge_quality(
        c1e,
        img=utils.visualize_image(c1e.reader.thumbnail),
        im_kwargs=dict(interpolation="nearest"),
    )
    fig = plt.gcf()
    fig.suptitle(path.name, color="white")
    fig.set_size_inches(fig.get_size_inches() * 4)
    fig.tight_layout()
    fig.savefig(qc_dir / f"{raw.stem}.ashlarqc.pdf", bbox_inches="tight")
    plt.close(fig)

    reg.plot_edge_scatter(c1e)
    fig = plt.gcf()
    fig.suptitle(path.name)
    fig.set_size_inches(fig.get_size_inches() * 2)
    fig.tight_layout()
    fig.savefig(qc_dir / f"{raw.stem}.ashlarqcsctr.pdf", bbox_inches="tight")
    plt.close(fig)

    with open(output_path, "wb") as f:
        pickle.dump(c1e, f)

    if is_cli:
        c1e.reader.clear_cache()
        return 0
    return c1e


def register(
    ref_path: str | pathlib.Path,
    moving_path: str | pathlib.Path,
    raw_endwith: str = "pysed.ome.tif",
    channel_ref: int | None = None,
    channel_moving: int | None = None,
    max_shift: float = 30,
    filter_sigma: float = 1.0,
    is_cli: bool = True,
):
    ref_path = pathlib.Path(ref_path).absolute()
    moving_path = pathlib.Path(moving_path).absolute()
    c1e = _load_ashlar_pkl(ref_path)

    if isinstance(c1e, reg.LayerAligner):
        ref_edgealigner_path = _get_ref_path(c1e)
        ref_edgealigner_path = pathlib.Path(ref_edgealigner_path).parent
        reg.warn_data(
            "\n\n"
            f"Image in {ref_path} was aligned to {ref_edgealigner_path}.\n"
            f"Using {ref_path} as reference propogates errors.\n"
            f"Consider using {ref_edgealigner_path} as reference instead.\n"
        )
        c1e.lr = c1e.reference_aligner.lr
    if channel_ref is not None:
        c1e.channel = channel_ref

    raws = sorted(moving_path.glob(f"*{raw_endwith}"))
    assert len(raws) == 1
    raw = raws[0]

    output_path = moving_path / f"{raw.stem}.ashlar.pkl"

    c2r = _build_reader(raw)
    if "rcpnl" not in raw_endwith:
        _ = c2r.metadata.positions
        c2r.metadata._positions *= [-1, 1]
    c21l = align_cycles.process_rotated_reader(
        c2r, c1e, channel=channel_moving, max_shift=max_shift, filter_sigma=filter_sigma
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
    fig.savefig(moving_path / f"{raw.stem}.ashlarqc.pdf", bbox_inches="tight")
    plt.close("all")

    with open(output_path, "wb") as f:
        pickle.dump(c21l, f)

    if is_cli:
        return 0
    return c21l


def assemble(
    path: str | pathlib.Path,
    output_path: str | pathlib.Path = None,
    channels: list[int] | None = None,
    ffp_path: str | pathlib.Path | None = None,
    dfp_path: str | pathlib.Path | None = None,
    temp_dir: str | pathlib.Path | None = None,
    is_cli: bool = True,
):
    path = pathlib.Path(path).absolute()
    aligner = _load_ashlar_pkl(path)
    if output_path is None:
        output_path = path / f"{aligner.from_pickle.stem}.ome.tif"
    else:
        output_path = _custom_output_path(output_path)
    _apply_illumination(aligner, ffp_path=ffp_path, dfp_path=dfp_path)
    mosaic = reg.Mosaic(
        aligner, shape=aligner.mosaic_shape, verbose=False, channels=channels
    )
    writer = reg.PyramidWriter(
        [mosaic], output_path, parallel_assemble=True, verbose=True,
        temp_dir=temp_dir,
    )
    writer.run()

    ref_path = _get_ref_path(aligner)
    ome = ome_metadata._assemble_metadata(
        ref_path, _get_aligner_reader_path(aligner), output_path, channels
    )
    tifffile.tiffcomment(output_path, ome.to_xml().encode())
    if is_cli:
        return 0
    return output_path


def _load_ashlar_pkl(path):
    ashlar_pkls = sorted(path.glob("*.ashlar.pkl"))
    if len(ashlar_pkls) == 0:
        raise FileNotFoundError(
            f"Scan {path} has not been stitched or registered. "
            f"Run stitch/register command first."
        )
    with open(ashlar_pkls[-1], "rb") as f:
        aligner = pickle.load(f)
    aligner.from_pickle = ashlar_pkls[-1]
    raw_path = None
    reader = aligner.reader
    if isinstance(reader, reg.CachingReader):
        reader = reader.reader
    if isinstance(reader, preproc_reader.PreprocReader):
        reader = reader.reader
    if not isinstance(reader, reg.BioformatsReader):
        raise NotImplementedError
    raw_path = pathlib.Path(reader.path)
    alt_raw_path = path / raw_path.name
    if not raw_path.exists():
        print(f"{raw_path} does not exist.")
        if not alt_raw_path.exists():
            print(f"{alt_raw_path} does not exist.")
            raise FileNotFoundError
        reader.path = str(alt_raw_path)
    return aligner


def _custom_output_path(output_path):
    output_path = pathlib.Path(output_path)
    assert output_path.name.endswith(
        ".ome.tif"
    ), f"`output_path` must be a file path ends with .ome.tif; not {output_path}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _get_ref_path(aligner):
    if not isinstance(aligner, reg.LayerAligner):
        return None
    ref = aligner.reference_aligner
    if isinstance(ref.reader, reg.CachingReader):
        return ref.reader.reader.path
    return ref.reader.path


def _get_aligner_reader_path(aligner):
    if not isinstance(aligner, (reg.EdgeAligner, reg.LayerAligner)):
        return
    reader = aligner.reader
    if isinstance(reader, reg.CachingReader):
        return reader.reader.path
    return reader.path


def print_version():
    print(VERSION)
    return 0


def main():
    def combine_cycles():
        return

    if len(sys.argv) > 1:
        if sys.argv[1] == "combine":
            from .combine import combine_cycles

    import fire

    fire.Fire(
        {
            "stitch": stitch,
            "register": register,
            "assemble": assemble,
            "combine": combine_cycles,
            "version": print_version,
        }
    )


if __name__ == "__main__":
    sys.exit(main())
