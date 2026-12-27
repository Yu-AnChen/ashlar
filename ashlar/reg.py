import sys
import os
import math
import shutil
import tempfile
import threading
import warnings
import xml.etree.ElementTree
import pathlib
from collections import OrderedDict
import jnius_config
import numpy as np
import scipy.fft
import skimage.util
import skimage.util.dtype
import skimage.io
import skimage.exposure
import sklearn.linear_model
import networkx as nx
import tifffile
import matplotlib.pyplot as plt
import matplotlib.cm as mcm
import matplotlib.patches as mpatches
import matplotlib.patheffects as mpatheffects
import zarr
from . import utils
from . import thumbnail
from . import transform
from .spatial import neighbor_edges, nearest_indices
from . import __version__ as _version


if not jnius_config.vm_running:
    pkg_root = pathlib.Path(__file__).parent.resolve()
    bf_jar_path = pkg_root / 'jars' / 'bioformats_package.jar'
    if not bf_jar_path.exists():
        raise RuntimeError("bioformats_package.jar missing from distribution"
                           " (expected it at %s)" % bf_jar_path)
    jnius_config.add_classpath(str(bf_jar_path))
    # These settings constrain the memory used by BioFormats to near the minimum
    # possible working set without requiring the choice of a max heap size.
    jnius_config.add_options("-Xms10m", "-XX:+UseSerialGC")

import jnius

JBoolean = jnius.autoclass('java.lang.Boolean')
DebugTools = jnius.autoclass('loci.common.DebugTools')
IFormatReader = jnius.autoclass('loci.formats.IFormatReader')
MetadataRetrieve = jnius.autoclass('ome.xml.meta.MetadataRetrieve')
ServiceFactory = jnius.autoclass('loci.common.services.ServiceFactory')
OMEXMLService = jnius.autoclass('loci.formats.services.OMEXMLService')
ChannelSeparator = jnius.autoclass('loci.formats.ChannelSeparator')
DynamicMetadataOptions = jnius.autoclass('loci.formats.in.DynamicMetadataOptions')
UNITS = jnius.autoclass('ome.units.UNITS')
DebugTools.setRootLevel("ERROR")


# TODO:
# - Write tables with summary information about alignments.


class Metadata(object):

    @property
    def _num_images(self):
        raise NotImplementedError

    @property
    def num_channels(self):
        raise NotImplementedError

    @property
    def pixel_size(self):
        raise NotImplementedError

    @property
    def pixel_dtype(self):
        raise NotImplementedError

    def tile_position(self, i):
        raise NotImplementedError

    def tile_size(self, i):
        raise NotImplementedError

    @property
    def grid_dimensions(self):
        pos = self.positions
        shape = np.array([len(set(pos[:, d])) for d in range(2)])
        if np.prod(shape) != self.num_images:
            raise ValueError("Series positions do not form a grid")
        return shape

    @property
    def num_images(self):
        return self._num_images

    @property
    def positions(self):
        if not hasattr(self, '_positions'):
            self._positions = np.vstack([
                self.tile_position(i) for i in range(self._num_images)
            ])
        return self._positions

    @property
    def size(self):
        if not hasattr(self, '_size'):
            s0 = self.tile_size(0)
            image_ids = range(1, self._num_images)
            if any(any(self.tile_size(i) != s0) for i in image_ids):
                raise ValueError("Image series must all have the same dimensions")
            self._size = s0
        return self._size

    @property
    def centers(self):
        return self.positions + self.size / 2

    @property
    def origin(self):
        return self.positions.min(axis=0)


class PlateMetadata(Metadata):

    def __init__(self):
        super(PlateMetadata, self).__init__()
        self.set_active_plate_well(None, None)

    @property
    def num_plates(self):
        raise NotImplementedError

    @property
    def num_wells(self):
        raise NotImplementedError

    @property
    def plate_well_series(self):
        raise NotImplementedError

    def plate_name(self, i):
        raise NotImplementedError

    def well_name(self, plate, i):
        raise NotImplementedError

    def set_active_plate_well(self, plate, well):
        if (plate is None) ^ (well is None):
            raise ValueError("plate and well must be both set or both None")
        self.active_plate = plate
        self.active_well = well

    @property
    def active_series(self):
        if self.active_plate is None:
            return range(self._num_images)
        else:
            return self.plate_well_series[self.active_plate][self.active_well]

    @property
    def plate_names(self):
        if not hasattr(self, '_plate_names'):
            self._plate_names = [
                self.plate_name(i) for i in range(self.num_plates)
            ]
        return self._plate_names

    @property
    def well_names(self):
        if not hasattr(self, '_well_names'):
            self._well_names = [
                [self.well_name(p, i) for i in range(num_plate_wells)]
                for p, num_plate_wells in enumerate(self.num_wells)
            ]
        return self._well_names

    @Metadata.num_images.getter
    def num_images(self):
        return len(self.active_series)

    @Metadata.positions.getter
    def positions(self):
        return Metadata.positions.fget(self)[self.active_series]

    # FIXME Metadata.grid_dimensions should be overriden here or removed.


class Reader(object):

    def read(self, series, c):
        raise NotImplementedError


class PlateReader(Reader):
    # No API here, just a way to signal that a subclass's metadata class
    # inherits from PlateMetadata. This is probably a sign that the
    # architectural split between Metadata and Reader should be reconsidered.
    pass


class BioformatsMetadata(PlateMetadata):

    _pixel_dtypes = {
        'uint8': np.dtype(np.uint8),
        'uint16': np.dtype(np.uint16),
    }

    _ome_dtypes = {v: k for k, v in _pixel_dtypes.items()}

    def __init__(self, path):
        super(BioformatsMetadata, self).__init__()
        self.path = path
        self._init_metadata()

    def __getstate__(self):
        state = self.__dict__.copy()
        del state['_reader'], state['_metadata'], state['_omexml_root']
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._init_metadata()

    def _init_metadata(self):

        factory = ServiceFactory()
        service = jnius.cast(OMEXMLService, factory.getInstance(OMEXMLService))
        metadata = service.createOMEXMLMetadata()
        self._reader = ChannelSeparator()
        self._reader.setMetadataStore(metadata)
        self._reader.setFlattenedResolutions(False)
        # For multi-scene .CZI files, we need raw tiles instead of the
        # auto-stitched mosaic and we don't want labels or overview images
        options = DynamicMetadataOptions()
        options.setBoolean('zeissczi.autostitch', JBoolean(False))
        options.setBoolean('zeissczi.attachments', JBoolean(False))
        self._reader.setMetadataOptions(options)
        self._reader.setId(self.path)

        xml_content = service.getOMEXML(metadata)
        self._metadata = jnius.cast(MetadataRetrieve, metadata)
        self._omexml_root = xml.etree.ElementTree.fromstring(xml_content)
        self.format_name = self._reader.getFormat()

    @property
    def _num_images(self):
        count = self._metadata.imageCount
        # Skip final overview slide in Metamorph Slide Scan data if present.
        if (self.format_name == 'Metamorph STK'
            and 'overview' in self._metadata.getImageName(count - 1).lower()):
            count -= 1
        return count

    @property
    def num_channels(self):
        return self._metadata.getChannelCount(0)

    @property
    def num_plates(self):
        return self._metadata.getPlateCount()

    @property
    def num_wells(self):
        return [self._metadata.getWellCount(i) for i in range(self.num_plates)]

    @property
    def plate_well_series(self):
        if not hasattr(self, '_plate_well_series'):
            # FIXME Store slice objects to save resources where possible.
            self._plate_well_series = [
                [
                    [
                        self._metadata.getWellSampleIndex(p, w, s).value
                        for s in range(self._metadata.getWellSampleCount(p, w))
                    ]
                    for w in range(num_wells)
                ]
                for p, num_wells in enumerate(self.num_wells)
            ]
        return self._plate_well_series

    @property
    def pixel_size(self):
        values = []
        for dim in ('Y', 'X'):
            method = getattr(self._metadata, 'getPixelsPhysicalSize%s' % dim)
            v_units = method(0)
            if v_units is None:
                warn_data(
                    "Pixel size undefined; falling back to 1.0 \u00b5m."
                )
                value = 1.0
            else:
                value = v_units.value(UNITS.MICROMETER).doubleValue()
            values.append(value)
        values = tuple(values)
        if not np.isclose(values[0], values[1], rtol=1e-4, atol=0):
            raise Exception(f"Can't handle non-square pixels {values[::-1]}")
        if values[0] != values[1]:
            warn_data(
                f"Pixel size is slightly non-square {values[::-1]}. Using"
                f" {values[1]} for both dimensions."
            )
        return values[1]

    @property
    def pixel_dtype(self):
        return self._pixel_dtypes[self._metadata.getPixelsType(0).value]

    def plate_name(self, i):
        return self._metadata.getPlateName(i)

    @property
    def well_naming(self):
        if not hasattr(self, '_well_naming'):
            _well_naming = []
            for p in range(self.num_plates):
                row_nc = self._metadata.getPlateRowNamingConvention(p)
                column_nc = self._metadata.getPlateColumnNamingConvention(p)
                if row_nc is not None:
                    row_nc = row_nc.value
                else:
                    row_nc = 'letter'
                if column_nc is not None:
                    column_nc = column_nc.value
                else:
                    column_nc = 'number'
                if row_nc not in ('letter', 'number') or column_nc != 'number':
                    raise RuntimeError(
                        "Can't handle well naming convention row={} column={}"
                        .format(row_nc, column_nc)
                    )
                _well_naming.append([row_nc, column_nc])
            self._well_naming = _well_naming
        return self._well_naming

    def well_name(self, plate, i):
        row = self._metadata.getWellRow(plate, i).value
        column = self._metadata.getWellColumn(plate, i).value
        row_nc, column_nc = self.well_naming[plate]
        # FIXME Support formatting with 384/1536-well plates.
        assert row_nc in ('letter', 'number')
        assert column_nc == 'number'
        if row_nc == 'number':
            row_fmt = '{:02}'.format(row + 1)
        else:
            row_fmt = chr(ord('A') + row)
        column_fmt = '{:02}'.format(column + 1)
        return row_fmt + column_fmt

    def tile_position(self, i):
        planeCount = self._metadata.getPlaneCount(i)
        values = []
        for dim in ('Y', 'X'):
            method = getattr(self._metadata, 'getPlanePosition%s' % dim)
            # FIXME verify all planes have the same X,Y position.
            if planeCount > 0:
                # Returns None if planePositionX/Y not defined.
                v_units = method(i, 0)
            else:
                # Simple file formats don't have planes at all.
                v_units = None
            if v_units is None:
                warn_data(
                    "Stage coordinates undefined; falling back to (0, 0)."
                )
                values = [0.0, 0.0]
                break
            else:
                v = v_units.value(UNITS.MICROMETER)
                if v is None:
                    # Conversion failed, which usually happens when the unit is
                    # "reference frame". Proceed as if it's actually microns but
                    # emit a warning.
                    warn_data(
                        "Stage coordinates' measurement unit is undefined;"
                        " assuming \u00b5m."
                    )
                    v = v_units.value()
                value = v.doubleValue()
            values.append(value)
        position_microns = np.array(values, dtype=float)
        # Flip the y-axis of the stage coordinate system to align it with the
        # image coordinate system, as seems to be required for most formats.
        # Skip this for any formats known not to require it.
        if self.format_name not in (
            "InCell 1000/2000", # As of Bioformats 6.4.0
        ):
            position_microns *= [-1, 1]
        position_pixels = position_microns / self.pixel_size
        return position_pixels

    def tile_size(self, i):
        values = []
        for dim in ('Y', 'X'):
            method = getattr(self._metadata, 'getPixelsSize%s' % dim)
            v = method(i).value
            values.append(v)
        return np.array(values, dtype=int)


class BioformatsReader(PlateReader):

    # Shared across ALL instances on purpose: BioFormats' Java readers rely on
    # shared JVM/global state and are not safe for concurrent access even across
    # separate reader instances, so all pixel reads are serialized process-wide.
    # A per-instance lock is insufficient -- e.g. a multi-cycle assembly reads
    # from one BioformatsReader per cycle in parallel threads, which would race.
    # OmeTiffReader overrides read() with thread-local tifffile handles and does
    # not use this lock, so the common OME-TIFF path stays fully parallel.
    _read_lock = threading.Lock()

    def __init__(self, path, plate=None, well=None):
        self.path = path
        self.metadata = BioformatsMetadata(self.path)
        self.metadata.set_active_plate_well(plate, well)
        self._lock = BioformatsReader._read_lock

    def __getstate__(self):
        state = self.__dict__.copy()
        del state['_lock']
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = BioformatsReader._read_lock

    def read(self, series, c):
        with self._lock:
            self.metadata._reader.setSeries(self.metadata.active_series[series])
            index = self.metadata._reader.getIndex(0, c, 0)
            byte_array = self.metadata._reader.openBytes(index)
            dtype = self.metadata.pixel_dtype
            shape = self.metadata.tile_size(series)
            # Materialize the Java buffer into a private array while still holding
            # the lock: BioFormats readers may return a reference to an internal
            # plane buffer that the next openBytes() call overwrites, so under
            # parallel assembly the .tostring() copy must complete before another
            # thread can read, or tiles get each other's pixels (non-deterministic
            # "misplaced" tiles).
            img = np.frombuffer(byte_array.tostring(), dtype=dtype).reshape(shape)
        return img


class BarrelCorrectionReader(Reader):
    """Wraps a reader to correct barrel/pincushion image distortion."""

    def __init__(self, reader, k):
        self.reader = reader
        self.k = k

    @property
    def metadata(self):
        return self.reader.metadata

    def read(self, series, c):
        img = self.reader.read(series, c)
        img = transform.barrel_correction(img, self.k)
        img = utils.dtype_convert(img, self.metadata.pixel_dtype)
        return img


def load_illumination_profile(
    path, num_channels, img_size, profile_type, barrel_correction=None
):
    """Load, normalize, and validate an illumination profile.

    Parameters
    ----------
    path : str
        Path to the image being loaded.
    num_channels : int
        Expected number of channels in the profile image.
    img_size : tuple
        Shape of a 2D image in (row, column).
    profile_type : str
        Type of profile, only accepts 'dark' and 'flat'.
    barrel_correction : float, optional
        If set, apply barrel/pincushion correction to the profile so it matches
        barrel-corrected image data.

    Returns
    ----------
    ndarray
        Image as numpy array in the (channel, row, column) arrangement.
        If ``path`` is ``None``, return an array in (channel, 1, 1) shape.
        The values in the array are 0 and 1 for dark- and flat-field profile, respectively.
    """
    assert profile_type in ('dark', 'flat'), "profile_type must be either 'dark' or 'flat'."
    if path is None:
        profile_shape = (num_channels, 1, 1)
        return (
            np.zeros(profile_shape)
                if profile_type == 'dark'
                else np.ones(profile_shape)
        )

    expected_ndim = 2 if num_channels == 1 else 3
    profile = skimage.io.imread(path)
    if profile.ndim != expected_ndim:
        raise ValueError(
            'Expect dimensionality is {} for {}-field profile but {} has {} dimensions.'.format(
                expected_ndim, profile_type, path, profile.ndim
            )
        )

    profile = np.atleast_3d(profile)
    # skimage.io.imread convert images with 3 and 4 channels into (Y, X, C) shape,
    # but as (C, Y, X) for images with other channel numbers. We normalize
    # image-shape to (C, Y, X) regardless of the number of channels in the image.
    if num_channels in (1, 3, 4):
        profile = np.moveaxis(profile, 2, 0)
    if profile.shape != (num_channels,) + img_size:
        raise ValueError(
            '{}-field profile shape {} does not match target image shape {}.'.format(
                profile_type.capitalize(), profile.shape, img_size
            )
        )

    if barrel_correction:
        cval = 0 if profile_type == "dark" else 1
        for cimg in profile:
            cimg[:] = transform.barrel_correction(
                cimg, barrel_correction, cval=cval
            )

    return profile


class IlluminationReader(Reader):
    """Wraps a reader to apply dark/flat-field illumination correction.

    Correction is applied in the raw image frame -- i.e. beneath any geometric
    preprocessing layered on top -- so the profiles must match the wrapped
    reader's (uncropped, unrotated) tile geometry.
    """

    def __init__(self, reader, ffp_path=None, dfp_path=None):
        self.reader = reader
        num_channels = reader.metadata.num_channels
        img_size = tuple(reader.metadata.size)
        self.dfp = load_illumination_profile(
            dfp_path, num_channels, img_size, 'dark'
        )
        self.ffp = load_illumination_profile(
            ffp_path, num_channels, img_size, 'flat'
        )
        # FIXME This assumes integer dtypes. Do we need to support floats?
        self.dfp = self.dfp / np.iinfo(reader.metadata.pixel_dtype).max

    @property
    def metadata(self):
        return self.reader.metadata

    @property
    def path(self):
        return self.reader.path

    def read(self, series, c):
        img = self.reader.read(series, c)
        img = skimage.util.img_as_float(img, force_copy=True)
        img -= self.dfp[c, ...]
        img /= self.ffp[c, ...]
        img.clip(0, 1, out=img)
        return utils.dtype_convert(img, self.metadata.pixel_dtype)


DEFAULT_REGISTRATION_CACHE_MB = 2048


class CachingReader(Reader):
    """Byte-bounded LRU of decoded reference-channel fields.

    A local directory enables an optional second tier for evicted tiles.
    Only live registration data belong here. Pickles never store pixels,
    open files, locks or paths to local scratch.
    """

    def __init__(self, reader, channel, registration_cache_mb=DEFAULT_REGISTRATION_CACHE_MB,
                 registration_cache_dir=None):
        if registration_cache_mb < 0:
            raise ValueError("registration_cache_mb must be nonnegative")
        self.reader = reader
        self.channel = channel
        self._limit = int(registration_cache_mb * 1024**2)
        self._directory = registration_cache_dir
        self._init_cache()

    def _init_cache(self):
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self._lock = threading.Lock()
        self._spill = None
        self._offsets = {}

    def clear_cache(self):
        with self._lock:
            self._cache.clear()
            self._cache_bytes = 0
            self._offsets.clear()
            if self._spill is not None:
                self._spill.close()
                self._spill = None

    def __getstate__(self):
        state = self.__dict__.copy()
        for name in ("_cache", "_cache_bytes", "_lock", "_spill", "_offsets", "_directory"):
            state.pop(name, None)
        # Older ASHLAR versions expect this key when reading a saved alignment.
        state["_cache"] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._limit = state.get("_limit", DEFAULT_REGISTRATION_CACHE_MB * 1024**2)
        self._directory = None
        self._init_cache()

    @property
    def metadata(self):
        return self.reader.metadata

    def _spill_once(self, series, img):
        if self._directory is None or series in self._offsets:
            return
        if self._spill is None:
            pathlib.Path(self._directory).mkdir(parents=True, exist_ok=True)
            self._spill = tempfile.TemporaryFile(dir=self._directory)
        offset = self._spill.seek(0, os.SEEK_END)
        self._spill.write(np.ascontiguousarray(img))
        self._offsets[series] = offset, img.shape, img.dtype

    def read(self, series, c):
        if c != self.channel or (self._limit == 0 and self._directory is None):
            return self.reader.read(series, c)
        with self._lock:
            if series in self._cache:
                self._cache.move_to_end(series)
                return self._cache[series]
            img = None
            if series in self._offsets:
                offset, shape, dtype = self._offsets[series]
                img = np.empty(shape, dtype)
                self._spill.seek(offset)
                if self._spill.readinto(img) != img.nbytes:
                    raise IOError("Incomplete registration cache read")

        # Keep decoding outside the lock so different fields can be read
        # concurrently by LayerAligner. Recheck before accounting a racing hit.
        if img is None:
            img = self.reader.read(series, c)
        with self._lock:
            if series in self._cache:
                self._cache.move_to_end(series)
                return self._cache[series]
            if img.nbytes > self._limit or not img.nbytes:
                self._spill_once(series, img)
                return img
            while self._cache_bytes + img.nbytes > self._limit:
                old, evicted = self._cache.popitem(last=False)
                self._cache_bytes -= evicted.nbytes
                self._spill_once(old, evicted)
            # Do not retain a large array through a small crop/view.
            self._cache[series] = img if img.flags.owndata else img.copy()
            self._cache_bytes += img.nbytes
        return img


def _graph_center(graph):
    """Exact, unweighted center with the original graph-order tie break."""
    centers = set(nx.center(graph, usebounds=True))
    return next(node for node in graph if node in centers)


# TileStatistics = collections.namedtuple(
#     'TileStatistics',
#     'scan tile x_original y_original x y shift_x shift_y error'
# )


@property
def neighbors_graph(aligner):
    """Return graph of neighboring (overlapping) tiles.

    Tiles are considered neighbors if the 'city block' distance between them
    is less than the largest tile dimension.

    """
    # FIXME: This should properly test for overlap, possibly via
    # intersection of bounding rectangles.
    if not hasattr(aligner, '_neighbors_graph'):
        max_distance = aligner.metadata.size.max() + 1
        edges = neighbor_edges(aligner.metadata.positions, max_distance)
        graph = nx.from_edgelist(edges)
        graph.add_nodes_from(range(aligner.metadata.num_images))
        aligner._neighbors_graph = graph
    return aligner._neighbors_graph


class EdgeAligner(object):

    def __init__(
        self, reader, channel=0, max_shift=15, alpha=0.01, max_error=None,
        randomize=False, filter_sigma=0.0, do_make_thumbnail=True, verbose=False,
        registration_cache_mb=DEFAULT_REGISTRATION_CACHE_MB, registration_cache_dir=None,
    ):
        self.channel = channel
        self.reader = CachingReader(
            reader, self.channel, registration_cache_mb, registration_cache_dir
        )
        self.verbose = verbose
        # Unit is micrometers.
        self.max_shift = max_shift
        self.max_shift_pixels = self.max_shift / self.metadata.pixel_size
        self.alpha = alpha
        self.max_error = max_error
        self.randomize = randomize
        self.filter_sigma = filter_sigma
        self.do_make_thumbnail = do_make_thumbnail
        self._cache = {}
        self.errors_negative_sampled = np.empty(0)

    neighbors_graph = neighbors_graph

    def run(self):
        try:
            self.make_thumbnail()
            self.check_overlaps()
            self.compute_threshold()
            self.register_all()
            self.build_spanning_tree()
            self.calculate_positions()
            self.fit_model()
        except BaseException:
            # A retained traceback can otherwise keep the scratch file open.
            if isinstance(self.reader, CachingReader):
                self.reader.clear_cache()
            raise

    def make_thumbnail(self):
        if not self.do_make_thumbnail:
            return
        self.reader.thumbnail_scale = thumbnail.calculate_scale(self.reader)
        self.reader.thumbnail = thumbnail.make_thumbnail(
            self.reader, channel=self.channel, scale=self.reader.thumbnail_scale
        )

    def check_overlaps(self):
        # This might be better addressed by removing the +1 from the
        # neighbors_graph max_distance calculation and ensuring the graph is
        # fully connected.
        pos = self.metadata.positions
        overlaps = np.array([
            self.metadata.size - abs(pos[t1] - pos[t2])
            for t1, t2 in self.neighbors_graph.edges
        ])
        failures = np.any(overlaps < 1, axis=1) if len(overlaps) else []
        if len(failures) and all(failures):
            warn_data("No tiles overlap, attempting alignment anyway.")
        elif any(failures):
            warn_data("Some neighboring tiles have zero overlap.")

    def compute_threshold(self):
        if self.max_error is not None:
            if self.verbose:
                print("    using explicit error threshold", flush=True)
            return
        # Compute error threshold for rejecting aligments. We generate a
        # distribution of error scores for many known non-overlapping image
        # regions and take a certain percentile as the maximum allowable error.
        # The percentile becomes our accepted false-positive ratio.
        edges = self.neighbors_graph.edges
        num_tiles = self.metadata.num_images
        # If not enough tiles overlap to matter, skip this whole thing.
        if len(edges) <= 1:
            self.max_error = np.inf
            return
        widths = np.array([
            self.intersection(t1, t2).shape.min()
            for t1, t2 in edges
        ])
        w = widths.max()
        max_offset = self.metadata.size[0] - w
        # Number of possible pairs minus number of actual neighbor pairs.
        num_distant_pairs = num_tiles * (num_tiles - 1) // 2 - len(edges)
        # Reduce permutation count for small datasets -- there are fewer
        # possible truly distinct strips with fewer tiles. The calculation here
        # is just a heuristic, not rigorously derived.
        n = 1000 if num_distant_pairs > 8 else (num_distant_pairs + 1) * 10
        pairs = np.empty((n, 2), dtype=int)
        offsets = np.empty((n, 2), dtype=int)
        # Generate n random non-overlapping image strips. Strips are always
        # horizontal, across the entire image width.
        max_tries = 100
        if self.randomize is False:
            random_state = np.random.RandomState(0)
        else:
            random_state = np.random.RandomState()
        for i in range(n):
            # Limit tries to avoid infinite loop in pathological cases.
            for current_try in range(max_tries):
                t1, t2 = random_state.randint(self.metadata.num_images, size=2)
                o1, o2 = random_state.randint(max_offset, size=2)
                # Check for non-overlapping strips and abort the retry loop.
                if t1 != t2 and (t1, t2) not in edges:
                    # Different, non-neighboring tiles -- always OK.
                    break
                elif t1 == t2 and abs(o1 - o2) > w:
                    # Same tile OK if strips don't overlap within the image.
                    break
                elif (t1, t2) in edges:
                    # Neighbors OK if either strip is entirely outside the
                    # expected overlap region (based on nominal positions).
                    its = self.intersection(t1, t2, np.repeat(w, 2))
                    ioff1, ioff2 = its.offsets[:, 0]
                    if (
                        its.shape[0] > its.shape[1]
                        or o1 < ioff1 - w or o1 > ioff1 + w
                        or o2 < ioff2 - w or o2 > ioff2 + w
                    ):
                        break
            else:
                # Retries exhausted. This should be very rare.
                warn_data(
                    "Could not find non-overlapping strips in {max_tries} tries"
                )
            pairs[i] = t1, t2
            offsets[i] = o1, o2
        errors = np.empty(n)
        for i, ((t1, t2), (offset1, offset2)) in enumerate(zip(pairs, offsets)):
            if self.verbose and (i % 10 == 9 or i == n - 1):
                sys.stdout.write(
                    '\r    quantifying alignment error %d/%d' % (i + 1, n)
                )
                sys.stdout.flush()
            img1 = self.reader.read(t1, self.channel)[offset1:offset1+w, :]
            img2 = self.reader.read(t2, self.channel)[offset2:offset2+w, :]
            _, errors[i] = utils.register(img1, img2, self.filter_sigma, upsample=1)
        if self.verbose:
            print(flush=True)
        self.errors_negative_sampled = errors
        self.max_error = np.percentile(errors, self.alpha * 100)

    def register_all(self):
        edges = list(self.neighbors_graph.edges)
        n = len(edges)
        order = range(n)
        # With a limited cache and non-raster acquisition order, visit nearby
        # fields together. Restore insertion order for error arrays, graph
        # construction and equal-cost path selection.
        reorder = (
            n and not self._cache and isinstance(self.reader, CachingReader)
            and np.prod(self.metadata.size) * np.dtype(self.metadata.pixel_dtype).itemsize
            * self.metadata.num_images > self.reader._limit
        )
        if reorder:
            positions = self.metadata.positions
            anchors = np.minimum(positions[[a for a, b in edges]],
                                 positions[[b for a, b in edges]])
            rows = np.rint((anchors[:, 0] - anchors[:, 0].min()) / self.metadata.size[0])
            order = np.lexsort((anchors[:, 1], rows))
        for i, index in enumerate(order, 1):
            t1, t2 = edges[index]
            if self.verbose:
                sys.stdout.write('\r    aligning edge %d/%d' % (i, n))
                sys.stdout.flush()
            self.register_pair(t1, t2)
        if reorder:
            keys = (tuple(sorted(edge)) for edge in edges)
            self._cache = {key: self._cache[key] for key in keys}
        if self.verbose:
            print(flush=True)
        self.all_errors = np.array([x[1] for x in self._cache.values()])
        # Set error values above the threshold to infinity.
        for k, v in self._cache.items():
            if v[1] > self.max_error or any(np.abs(v[0]) > self.max_shift_pixels):
                self._cache[k] = (v[0], np.inf)

    def build_spanning_tree(self):
        # Note that this may be disconnected, so it's technically a forest.
        g = nx.Graph()
        g.add_nodes_from(self.neighbors_graph)
        g.add_weighted_edges_from(
            # Old pickles may contain tiny negative roundoff errors.
            (t1, t2, max(0, error))
            for (t1, t2), (_, error) in self._cache.items()
            if np.isfinite(error)
        )
        spanning_tree = nx.Graph()
        spanning_tree.add_nodes_from(g)
        for c in nx.connected_components(g):
            cc = g.subgraph(c)
            center = _graph_center(cc)
            paths = nx.single_source_dijkstra_path(cc, center).values()
            for path in paths:
                nx.add_path(spanning_tree, path)
        self.spanning_tree = spanning_tree

    def calculate_positions(self):
        shifts = {}
        for c in nx.connected_components(self.spanning_tree):
            cc = self.spanning_tree.subgraph(c)
            center = _graph_center(cc)
            shifts[center] = np.array([0, 0])
            for edge in nx.traversal.bfs_edges(cc, center):
                source, dest = edge
                if source not in shifts:
                    source, dest = dest, source
                shift = self.register_pair(source, dest)[0]
                shifts[dest] = shifts[source] + shift
        if shifts:
            self.shifts = np.array([s for _, s in sorted(shifts.items())])
            self.positions = self.metadata.positions + self.shifts
        else:
            # TODO: fill in shifts and positions with 0x2 arrays
            raise NotImplementedError("No images")

    def fit_model(self):
        components = sorted(
            nx.connected_components(self.spanning_tree),
            key=len, reverse=True
        )
        # Fit LR model on positions of largest connected component.
        cc0 = list(components[0])
        self.lr = sklearn.linear_model.LinearRegression()
        self.lr.fit(self.metadata.positions[cc0], self.positions[cc0])
        # Fix up degenerate transform matrix. This happens when the spanning
        # tree is completely edgeless or cc0's metadata positions fall in a
        # straight line. In this case we fall back to the identity transform.
        if np.linalg.det(self.lr.coef_) < 1e-3:
            # FIXME We should probably exit here, not just warn. We may provide
            # an option to force it anyway.
            warn_data(
                "Could not align enough edges, proceeding anyway with original"
                " stage positions."
            )
            self.lr.coef_ = np.diag(np.ones(2))
            self.lr.intercept_ = np.zeros(2)
        # Adjust position of remaining components so their centroids match
        # the predictions of the model.
        for cc in components[1:]:
            nodes = list(cc)
            centroid_m = np.mean(self.metadata.positions[nodes], axis=0)
            centroid_f = np.mean(self.positions[nodes], axis=0)
            shift = self.lr.predict([centroid_m])[0] - centroid_f
            self.positions[nodes] += shift
        # Adjust positions and model intercept to put origin at 0,0.
        self.origin = self.positions.min(axis=0)
        self.positions -= self.origin
        self.lr.intercept_ -= self.origin
        self.centers = self.positions + self.metadata.size / 2


    def register_pair(self, t1, t2):
        """Return relative shift between images and the alignment error."""
        key = tuple(sorted((t1, t2)))
        try:
            shift, error = self._cache[key]
        except KeyError:
            # We test a series of increasing overlap window sizes to help avoid
            # missing alignments when the stage position error is large relative
            # to the tile overlap. Simply using a large overlap in all cases
            # limits the maximum achievable correlation thus increasing the
            # error metric, leading to worse overall results. The window size
            # starts at the nominal size and doubles until it's at least 10% of
            # the tile size. If the nominal overlap is already 10% or greater,
            # we only use that one size.
            smin = self.intersection(key[0], key[1]).shape
            smax = np.round(self.metadata.size * 0.1)
            sizes = [smin]
            while any(sizes[-1] < smax):
                sizes.append(sizes[-1] * 2)
            results = [self._register(key[0], key[1], s) for s in sizes]
            # Use the shift from the window size that gave the lowest error.
            shift, _ = min(results, key=lambda r: r[1])
            # Extract the images from the nominal overlap window but with the
            # shift applied to the second tile's position, and compute the error
            # metric on these images. This should be even lower than the error
            # computed above.
            _, o1, o2 = self.overlap(key[0], key[1], shift=shift)
            error = utils.nccw(o1, o2, self.filter_sigma)
            self._cache[key] = (shift, error)
        if t1 > t2:
            shift = -shift
        # Return copy of shift to prevent corruption of cached values.
        return shift.copy(), error

    def _register(self, t1, t2, min_size=0):
        its, img1, img2 = self.overlap(t1, t2, min_size)
        # Account for padding, flipping the sign depending on the direction
        # between the tiles.
        p1, p2 = self.metadata.positions[[t1, t2]]
        sx = 1 if p1[1] >= p2[1] else -1
        sy = 1 if p1[0] >= p2[0] else -1
        padding = its.padding * [sy, sx]
        shift, error = utils.register(img1, img2, self.filter_sigma)
        shift += padding
        return shift, error

    def intersection(self, t1, t2, min_size=0, shift=None):
        corners1 = self.metadata.positions[[t1, t2]]
        if shift is not None:
            corners1[1] += shift
        corners2 = corners1 + self.metadata.size
        return Intersection(corners1, corners2, min_size)

    def crop(self, tile, offset, shape):
        img = self.reader.read(series=tile, c=self.channel)
        return utils.crop(img, offset, shape)

    def overlap(self, t1, t2, min_size=0, shift=None):
        its = self.intersection(t1, t2, min_size, shift)
        img1 = self.crop(t1, its.offsets[0], its.shape)
        img2 = self.crop(t2, its.offsets[1], its.shape)
        return its, img1, img2

    @property
    def best_edge(self):
        ordered_keys = sorted(self._cache, key=lambda k: self._cache[k][1])
        return ordered_keys[0]

    @property
    def metadata(self):
        return self.reader.metadata

    @property
    def mosaic_shape(self):
        upper_corners = self.positions + self.metadata.size
        max_dimensions = upper_corners.max(axis=0)
        return tuple(map(int, np.ceil(max_dimensions)))

    def debug(self, t1, t2, min_size=0):
        shift, _ = self._register(t1, t2, min_size)
        its, o1, o2 = self.overlap(t1, t2, min_size)
        w1 = utils.window(utils.whiten(o1, self.filter_sigma))
        w2 = utils.window(utils.whiten(o2, self.filter_sigma))
        corr = scipy.fft.fftshift(np.abs(scipy.fft.ifft2(
            scipy.fft.fft2(w1) * scipy.fft.fft2(w2).conj()
        )))
        corr /= (np.linalg.norm(w1) * np.linalg.norm(w2))
        stack = np.vstack
        rows, cols = 3, 1
        if corr.shape[0] > corr.shape[1]:
            stack = np.hstack
            rows, cols = cols, rows
        plt.figure()
        plt.subplot(rows, cols, 1)
        plt.imshow(stack([o1, o2]))
        ax = plt.subplot(rows, cols, 2)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.imshow(stack([w1, w2]).real)
        ax = plt.subplot(rows, cols, 3)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.imshow(corr, vmin=np.exp(-10))
        cbar = plt.colorbar()
        cbar.ax.yaxis.set_major_locator(
            plt.FixedLocator(cbar.mappable.get_clim())
        )
        cbar.ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, pos: "{:.2f}".format(-np.log(x)))
        )
        origin = np.array(corr.shape) // 2
        plt.plot(origin[1], origin[0], 'r+')
        # FIXME This is wrong when t1 > t2.
        shift += origin + its.padding
        plt.plot(shift[1], shift[0], 'rx')
        plt.tight_layout()


def _fit_similarity(src, dst):
    """Least-squares 2D similarity transform mapping ``src`` to ``dst``.

    Returns ``(M, t)`` where ``M`` is a 2x2 scaled-rotation matrix and ``t`` a
    length-2 translation, such that ``dst ~= src @ M.T + t``. The closed form
    is coordinate-order agnostic, so it works directly in (row, col).
    """
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    sbar = src.mean(axis=0)
    dbar = dst.mean(axis=0)
    s = src - sbar
    d = dst - dbar
    denom = (s ** 2).sum()
    if denom == 0:
        return np.eye(2), dbar - sbar
    a = (s * d).sum() / denom
    b = (s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]).sum() / denom
    M = np.array([[a, -b], [b, a]])
    t = dbar - M @ sbar
    return M, t


class LayerAligner(object):

    # Gate for folding a per-reload rotation into tile placement
    # (constrain_positions): require at least this many kept tiles for a stable
    # fit, and a rotation of at least this magnitude (degrees) to act on -- below
    # either, placement stays identical to the reference-model + translation
    # baseline.
    _min_kept_for_rotation = 10
    _rotation_tol = 0.01

    # Thread pool size for register_all when num_workers is left unset. Each
    # register() is dominated by numpy/scipy FFTs and image reads, both of which
    # release the GIL, so threads give real parallelism without forking workers.
    # Kept small: a tile registration holds several full-tile arrays plus FFT
    # working buffers, and the reads behind it don't scale past a few threads
    # anyway (BioformatsReader serializes on a process-wide lock, and a warm
    # CachingReader is memory-bound).
    _default_num_workers = 4

    def __init__(self, reader, reference_aligner, channel=None, max_shift=15,
                 filter_sigma=0.0, verbose=False, num_workers=None):
        self.reader = reader
        self.reference_aligner = reference_aligner
        if channel is None:
            channel = reference_aligner.channel
        self.channel = channel
        # Unit is micrometers.
        self.max_shift = max_shift
        self.max_shift_pixels = self.max_shift / self.metadata.pixel_size
        self.filter_sigma = filter_sigma
        self.verbose = verbose
        self.num_workers = num_workers
        # FIXME Still a bit muddled here on the use of metadata positions vs.
        # corrected positions from the reference aligner. We probably want to
        # use metadata positions to find the cycle-to-cycle tile
        # correspondences, but the corrected positions for computing our
        # corrected positions.

    neighbors_graph = neighbors_graph

    def run(self):
        self.make_thumbnail()
        self.coarse_align()
        self.register_all()
        self.calculate_positions()

    def make_thumbnail(self):
        self.reader.thumbnail_scale = self.reference_aligner.reader.thumbnail_scale
        self.reader.thumbnail = thumbnail.make_thumbnail(
            self.reader,
            channel=self.channel,
            scale=self.reference_aligner.reader.thumbnail_scale,
        )

    def coarse_align(self):
        self.cycle_offset = thumbnail.calculate_cycle_offset(
            self.reference_aligner.reader,
            self.reader,
            scale=self.reference_aligner.reader.thumbnail_scale,
        )
        self.corrected_nominal_positions = self.metadata.positions + self.cycle_offset
        reference_positions = self.reference_aligner.metadata.positions
        self.reference_idx = nearest_indices(
            reference_positions, self.corrected_nominal_positions
        )
        self.reference_positions = reference_positions[self.reference_idx]
        self.reference_aligner_positions = self.reference_aligner.positions[self.reference_idx]

    def register_all(self):
        from concurrent.futures import ThreadPoolExecutor

        n = self.metadata.num_images
        self.shifts = np.empty((n, 2))
        self.errors = np.empty(n)
        self.shifts_bg = np.empty((n, 2))
        num_workers = self.num_workers
        if num_workers is None:
            num_workers = self._default_num_workers
        num_workers = max(1, min(n, utils.cpu_count(), num_workers))
        done = 0
        lock = threading.Lock()

        def work(i):
            nonlocal done
            shift, error, bg_shift = self.register(i)
            # Each task owns index i alone, so these writes into the
            # pre-allocated arrays need no synchronization and the result is
            # identical to the sequential order.
            self.shifts[i] = shift
            self.errors[i] = error
            self.shifts_bg[i] = bg_shift
            if self.verbose:
                with lock:
                    done += 1
                    # Tiles finish out of order, so this counts completions
                    # rather than naming the tile being worked on.
                    sys.stdout.write("\r    aligning tile %d/%d" % (done, n))
                    sys.stdout.flush()

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            # list() forces the lazy map so a worker exception propagates here.
            list(executor.map(work, range(n)))
        if self.verbose:
            print(flush=True)

    def calculate_positions(self):
        self.positions = (
            self.corrected_nominal_positions
            + self.shifts
            + self.reference_aligner_positions
            - self.reference_positions
        )
        # Positions implied by the sigma=0 detection shifts, used only for the
        # camera-background discard in constrain_positions. Identical to
        # self.positions when filter_sigma == 0.
        self.bg_positions = (
            self.corrected_nominal_positions
            + self.shifts_bg
            + self.reference_aligner_positions
            - self.reference_positions
        )
        self.constrain_positions()
        self.centers = self.positions + self.metadata.size / 2

    def constrain_positions(self):
        position_diffs = np.absolute(
            self.positions - self.reference_aligner_positions
        )
        # Round the diffs to one decimal point because the subpixel shifts are
        # calculated by 10x upsampling and thus only accurate to that level.
        position_diffs = np.rint(position_diffs * 10) / 10
        # This should only happen when registering the same cycles/files
        if np.all(position_diffs == 0):
            self.discard = np.full(len(position_diffs), False)
            self.offset = 0
            self.residual_rotation = 0.0
            self.shifts_residual = np.zeros_like(self.shifts)
            return
        # Discard camera background registration which will shift target
        # positions to reference aligner positions, due to strong
        # self-correlation of the sensor dark current pattern which dominates in
        # low-signal images. Detected from the sigma=0 registration
        # (self.bg_positions): a sigma>0 filter suppresses the fixed pattern so
        # the main registration no longer locks onto it. Identical to
        # position_diffs when filter_sigma == 0.
        bg_diffs = np.rint(
            np.absolute(self.bg_positions - self.reference_aligner_positions) * 10
        ) / 10
        discard = (bg_diffs == 0).all(axis=1)
        # Discard any tile registration that error is infinite
        discard |= np.isinf(self.errors)
        # Take the median of registered shifts to determine the offset
        # (translation) from the reference image to this one.
        if discard.all():
            offset = 0
        else:
            offset = np.nan_to_num(np.median(self.shifts[~discard], axis=0))
        # Here we assume the fitted linear model from the reference image is
        # still appropriate, apart from the extra offset we just computed.
        predictions = self.reference_aligner.lr.predict(self.corrected_nominal_positions)
        # Discard any tile registration that's too far from the linear model,
        # replacing it with the relevant model prediction.
        distance = np.linalg.norm(self.positions - predictions - offset, axis=1)
        max_dist = self.max_shift_pixels
        extremes = distance > max_dist
        # Recalculate the mean shift, also ignoring the extreme values.
        discard |= extremes
        keep = ~discard
        # Baseline placement = the reference cycle's stage-distortion model (a
        # shared, instrument-level property, fit robustly from the whole
        # reference stitch) plus this cycle's translation. This is the original
        # placement model.
        self.offset = (
            0 if discard.all()
            else np.nan_to_num(np.mean(self.shifts[keep], axis=0))
        )
        self.residual_rotation = 0.0
        model = predictions + self.offset
        # Slide reloading adds a rigid rotation the reference model can't contain;
        # it appears as a residual swirl in the kept tiles (tangential shift
        # growing with distance from center). Fit that per-reload rotation (+ a
        # tiny isotropic scale + translation) on top of the reference baseline
        # and, only if it's beyond fit noise, fold it into the model so the
        # rotation is carried to the discarded/model-filled tiles too. With no
        # rotation (or too few kept tiles) this leaves the original baseline
        # untouched -- a strict no-op.
        #
        # Sign convention (verified end-to-end on real data by sweeping the
        # applied angle and reading this value back): the fit maps predictions ->
        # positions, so residual_rotation == true_cycle_rotation minus whatever
        # rotation was already applied upstream (e.g. rc.align_cycles' "refined
        # cycle rotation"). Hence residual with the SAME sign as the applied
        # correction means it was UNDER-corrected (more rotation still needed in
        # that direction); the OPPOSITE sign means it was over-corrected. It is
        # NOT the over-rotation -- a small residual of either sign just means the
        # upstream correction nearly hit the true cycle rotation.
        if keep.sum() >= self._min_kept_for_rotation:
            M, t = _fit_similarity(predictions[keep], self.positions[keep])
            rotation = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
            if abs(rotation) >= self._rotation_tol:
                self.residual_rotation = rotation
                model = predictions @ M.T + t
                # The extremes test above used a rotation-free model, so it
                # discarded tiles that were only "far" because of this rotation
                # (tangential shift ~ angle * radius), which max_shift can exceed
                # near the edges. Re-admit those whose residual from the rotation
                # model is now within range so they keep their measured position;
                # genuine outliers (large residual under any model) stay out.
                discard &= ~(
                    extremes
                    & (np.linalg.norm(self.positions - model, axis=1) <= max_dist)
                )
                # Re-fit on the recovered inliers so the model -- and thus the
                # reported rotation and the outlier fills -- uses the full lever
                # arm, not just the central tiles that survived the rotation-free
                # gate.
                keep = ~discard
                M, t = _fit_similarity(predictions[keep], self.positions[keep])
                self.residual_rotation = float(
                    np.degrees(np.arctan2(M[1, 0], M[0, 0]))
                )
                model = predictions @ M.T + t
        self.discard = discard
        # Discarded tiles take the model position; kept tiles keep their measured
        # position (== model + a small, swirl-free local residual).
        self.shifts_residual = self.positions - model
        self.positions[discard] = model[discard]

    def register(self, t):
        """Return relative shift, alignment error, and a sigma=0 detection shift.

        The sigma=0 shift is used by constrain_positions to detect camera
        dark-current background registration. A sigma>0 filter suppresses the
        fixed pattern so the main registration no longer locks onto it; we
        register the same overlap a second time at sigma=0 purely for detection.
        """
        its, ref_img, img = self.overlap(t)
        if np.any(np.array(its.shape) == 0):
            return (0, 0), np.inf, (0, 0)
        shift, error = utils.register(ref_img, img, self.filter_sigma)
        # Add back in the fractional position difference that overlap() loses.
        shift = tuple(shift + its.offset_diff_frac)
        if self.filter_sigma == 0:
            bg_shift = shift
        else:
            bg_shift, _ = utils.register(ref_img, img, 0)
            bg_shift = tuple(bg_shift + its.offset_diff_frac)
        # We don't use padding and thus can skip the math to account for it.
        assert (its.padding == 0).all(), "Unexpected non-zero padding"
        return shift, error, bg_shift

    def intersection(self, t):
        corners1 = np.vstack([self.reference_positions[t],
                              self.corrected_nominal_positions[t]])
        corners2 = corners1 + self.reader.metadata.size
        its = Intersection(corners1, corners2)
        its.shape = its.shape // 32 * 32
        return its

    def overlap(self, t):
        its = self.intersection(t)
        ref_t = self.reference_idx[t]
        img1 = self.reference_aligner.reader.read(
            series=ref_t, c=self.reference_aligner.channel
        )
        img2 = self.reader.read(series=t, c=self.channel)
        # crop rounds the offsets to the nearest pixel, so the returned images
        # are not located at these precise locations.
        # Intersection.offset_diff_frac contains the difference.
        ov1 = utils.crop(img1, its.offsets[0], its.shape)
        ov2 = utils.crop(img2, its.offsets[1], its.shape)
        return its, ov1, ov2

    @property
    def metadata(self):
        return self.reader.metadata

    def debug(self, t):
        shift, _, _ = self.register(t)
        its, o1, o2 = self.overlap(t)
        w1 = utils.window(utils.whiten(o1, self.filter_sigma))
        w2 = utils.window(utils.whiten(o2, self.filter_sigma))
        corr = scipy.fft.fftshift(np.abs(scipy.fft.ifft2(
            scipy.fft.fft2(w1) * scipy.fft.fft2(w2).conj()
        )))
        plt.figure()
        plt.subplot(1, 3, 1)
        plt.imshow(np.vstack([o1, o2]))
        ax = plt.subplot(1, 3, 2)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.imshow(np.vstack([w1, w2]).real)
        ax = plt.subplot(1, 3, 3)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.imshow(corr)
        origin = np.array(corr.shape) // 2
        plt.plot(origin[1], origin[0], 'r+')
        shift += origin - its.offset_diff_frac
        plt.plot(shift[1], shift[0], 'rx')
        plt.tight_layout()


class Intersection(object):

    def __init__(self, corners1, corners2, min_size=0):
        if np.isscalar(min_size):
            min_size = np.repeat(min_size, 2)
        self._calculate(corners1, corners2, min_size)

    def _calculate(self, corners1, corners2, min_size):
        max_shape = (corners2 - corners1).max(axis=0)
        min_size = min_size.clip(1, max_shape)
        position = corners1.max(axis=0)
        initial_shape = np.floor(corners2.min(axis=0) - position).astype(int)
        clipped_shape = np.maximum(initial_shape, min_size)
        self.shape = np.ceil(clipped_shape).astype(int)
        self.padding = self.shape - initial_shape
        self.offsets = np.maximum(position - corners1 - self.padding, 0)
        offset_diff = self.offsets[1] - self.offsets[0]
        self.offset_diff_frac = offset_diff - offset_diff.round()

    def __repr__(self):
        s = 'shape: {0.shape}\npadding: {0.padding}\noffsets:\n{0.offsets}'
        return s.format(self)


class Mosaic(object):
    def __init__(
        self,
        aligner,
        shape,
        channels=None,
        ffp_path=None,
        dfp_path=None,
        flip_mosaic_x=False,
        flip_mosaic_y=False,
        barrel_correction=None,
        blend="average",
        verbose=False,
    ):
        self.aligner = aligner
        self.shape = tuple(shape)
        self.channels = self._sanitize_channels(channels)
        self.flip_mosaic_x = flip_mosaic_x
        self.flip_mosaic_y = flip_mosaic_y
        self.barrel_correction = barrel_correction
        assert blend in ("average", "winner"), f"unknown blend mode: {blend}"
        self.blend = blend
        self.dtype = aligner.metadata.pixel_dtype
        self._load_correction_profiles(dfp_path, ffp_path)
        self.verbose = verbose
        self._reduced = None

    def _sanitize_channels(self, channels):
        all_channels = range(self.aligner.metadata.num_channels)
        if channels is None:
            channels = all_channels
        invalid_channels = sorted(set(channels) - set(all_channels))
        if invalid_channels:
            raise ValueError("invalid channels: %s" % invalid_channels)
        return channels

    def _load_single_profile(self, path, num_channels, img_size, profile_type):
        return load_illumination_profile(
            path, num_channels, img_size, profile_type,
            barrel_correction=self.barrel_correction,
        )

    def _load_correction_profiles(self, dfp_path, ffp_path):
        if dfp_path is None and ffp_path is None:
            self.do_correction = False
        else:
            num_channels = self.aligner.metadata.num_channels
            img_size = tuple(self.aligner.metadata.size)
            self.dfp = self._load_single_profile(dfp_path, num_channels, img_size, 'dark')
            self.ffp = self._load_single_profile(ffp_path, num_channels, img_size, 'flat')

            # FIXME This assumes integer dtypes. Do we need to support floats?
            self.dfp /= np.iinfo(self.dtype).max
            self.do_correction = True

    def make_tissue_mask(self, qc_dir=None):
        from .tissue_mask import make_reader_mask

        p_final = self.aligner.positions
        reader = self.aligner.reader
        p_ori = np.array(reader.metadata.positions)

        reader.metadata._position = p_final
        if isinstance(reader, CachingReader):
            fname = pathlib.Path(reader.reader.path).name
        else:
            fname = pathlib.Path(reader.path).name
        
        reader.tile_mask = make_reader_mask(reader, plot=True, figure_title=fname)
        reader.metadata._position = p_ori

        fig = plt.gcf()
        if qc_dir is not None:
            out_dir = pathlib.Path(qc_dir)
            fig.savefig(out_dir / (fname.replace(".", "-") + "-tissue-mask.jpg"))
        plt.close(fig)
        

    def _validity(self):
        """Per-tile geometric validity (1=data, fractional/0 at rotation/barrel
        border). Shared across channels; ones when the reader does no geometry."""
        if getattr(self, "_validity_map", None) is None:
            reader = self.aligner.reader
            while isinstance(reader, CachingReader):
                reader = reader.reader
            if hasattr(reader, "validity_mask"):
                self._validity_map = reader.validity_mask().astype(np.float32)
            else:
                self._validity_map = np.ones(
                    tuple(self.aligner.metadata.size), np.float32
                )
        return self._validity_map

    def _plan(self, position):
        """(mosaic_slice, img_slice, subpixel_translation) for placing a tile."""
        p = utils.calculate_mosaic_position(
            np.around(position, 1), self.aligner.metadata.size, self.shape
        )
        if p["mosaic"] is None:
            return None
        (r0, r1), (c0, c1) = p["mosaic"]
        (a0, a1), (b0, b1) = p["img"]
        return (
            (slice(r0, r1), slice(c0, c1)),
            (slice(a0, a1), slice(b0, b1)),
            p["translation"],
        )

    def _tile_mask(self, si, do_mask):
        return self.aligner.reader.tile_mask[str(si)] if do_mask else None

    def _feather(self):
        """Tile feather weight (cached; geometry-only, shared across channels)."""
        if getattr(self, "_feather_map", None) is None:
            self._feather_map = utils.feather_weight(tuple(self.aligner.metadata.size))
        return self._feather_map

    def build_blend(self, do_mask=False):
        """Geometry-only weight reduction over all tiles, shared across channels.

        ``_reduced`` is wsum=Σ f·v (average) or wmax=max f·v (winner) -- f the
        feather, v the validity (× tissue mask when do_mask). Computed once per
        mosaic (no pixel reads) and reused by every channel.

        Accumulates straight into an in-RAM zstd-compressed, chunked zarr so the
        dense mosaic-sized float32 weight map (~GBs) is never materialized; it is
        a smooth field (~80% single-coverage) that compresses ~6x. Reads in
        assemble_channel are tile-sized.
        """
        if self._reduced is not None:
            return
        from numcodecs import Blosc

        f = self._feather()
        v = self._validity()
        chunks = tuple(int(min(1024, s)) for s in self.shape)
        reduced = zarr.zeros(
            self.shape,
            chunks=chunks,
            dtype=np.float32,
            compressor=Blosc(cname="zstd", clevel=5, shuffle=Blosc.SHUFFLE),
            store=zarr.storage.MemoryStore(),
        )
        for si, position in enumerate(self.aligner.positions):
            plan = self._plan(position)
            if plan is None:
                continue
            msl, isl, t = plan
            w = f * v
            tm = self._tile_mask(si, do_mask)
            if tm is not None:
                w = w * tm
            w = w[isl]
            if t[0] != 0:
                w = w[1:]
            if t[1] != 0:
                w = w[:, 1:]
            if self.blend == "winner":
                reduced[msl] = np.maximum(np.asarray(reduced[msl]), w)
            else:
                reduced[msl] = np.asarray(reduced[msl]) + w
        self._reduced = reduced

    def assemble_channel(self, channel, out=None, verbose=None, do_mask=False):
        if verbose is None:
            verbose = self.verbose
        num_tiles = len(self.aligner.positions)
        if out is None:
            out = np.zeros(self.shape, self.dtype)
        elif out.shape != self.shape:
            raise ValueError(
                f"out array shape {out.shape} does not match Mosaic shape {self.shape}"
            )
        # Geometric weighted-accumulation blend. The shared weight reduction
        # (_reduced) is geometry-only; per channel we splat each tile's
        # feather-weighted (premultiplied) contribution and normalize by it.
        self.build_blend(do_mask)
        winner = self.blend == "winner"
        f = self._feather()
        # validity is only needed per-channel for the winner score; for average
        # it enters solely via the precomputed wsum in build_blend.
        v = self._validity() if winner else None
        for si, position in enumerate(self.aligner.positions):
            if verbose:
                sys.stdout.write(f"\r        merging tile {si + 1}/{num_tiles}")
                sys.stdout.flush()
            plan = self._plan(position)
            if plan is None:
                continue
            msl, isl, t = plan
            tm = self._tile_mask(si, do_mask)
            if tm is not None and not np.any(tm):
                continue
            # average -> numerator = feather(× tissue); winner -> score = feather·validity(× tissue)
            score = (f * v) if winner else f
            if tm is not None:
                score = score * tm
            img = self.aligner.reader.read(c=channel, series=si)
            img = self.correct_illumination(img, channel)
            img = img[isl]
            score = score[isl]
            if not np.all(t == 0):
                img = utils.subpixel_shift(img, t)
                if t[0] != 0:
                    img = img[1:]
                    score = score[1:]
                if t[1] != 0:
                    img = img[:, 1:]
                    score = score[:, 1:]
            if np.issubdtype(img.dtype, np.floating):
                np.clip(img, 0, 1, img)
            img = utils.dtype_convert(img, self.dtype)
            red = np.asarray(self._reduced[msl])
            dst = np.asarray(out[msl])
            if winner:
                win = score >= red - 1e-6
                dst[win] = img[win]
            else:
                dst = dst + np.round(score / np.maximum(red, 1e-9) * img).astype(
                    self.dtype
                )
            out[msl] = dst
        # Memory-conserving axis flips, done one row-block at a time. `out` may
        # be a zarr array (parallel assemble writes to a temp zarr): operating
        # per chunk-band rather than per row avoids reading-modifying-writing
        # each compressed chunk ~chunk_height times (~1000x faster on real
        # mosaics), and reversing in NumPy sidesteps zarr's lack of negative-step
        # slicing. NumPy returns views, so copy blocks to avoid aliasing.
        n = len(out)
        chunks = getattr(out, "chunks", None)
        block = chunks[0] if chunks else 4096
        if self.flip_mosaic_x:
            for r in range(0, n, block):
                out[r:r + block] = np.array(out[r:r + block])[:, ::-1]
        if self.flip_mosaic_y:
            half = n // 2
            for r in range(0, half, block):
                top = slice(r, min(r + block, half))
                bot = slice(n - top.stop, n - top.start)
                t = np.array(out[top])
                b = np.array(out[bot])
                out[top] = b[::-1]
                out[bot] = t[::-1]
        if verbose:
            print(flush=True)
        return out

    def correct_illumination(self, img, channel):
        if self.do_correction:
            img = skimage.util.img_as_float(img, force_copy=True)
            img -= self.dfp[channel, ...]
            img /= self.ffp[channel, ...]
            img.clip(0, 1, out=img)
        return img


def _open_zarr_readonly(store):
    """Open a tifffile zarr *array* store read-only, across zarr v2 and v3.

    ``tifffile.aszarr(..., level=, squeeze=False)`` yields a single array store.
    Use ``open_array`` rather than ``open``: zarr v3's ``open`` assumes group
    semantics and raises GroupNotFoundError on these array stores, whereas
    ``open_array`` auto-detects the store's zarr format (tifffile emits v2 on
    older zarr, v3 on newer) and works on both v2 and v3.
    """
    return zarr.open_array(store, mode="r")


class PyramidWriter:
    def __init__(
        self,
        mosaics,
        path,
        scale=2,
        tile_size=1024,
        peak_size=1024,
        parallel_assemble=True,
        do_mask_tissue=False,
        n_jobs=None,
        verbose=False,
        temp_dir=None,
    ):
        if any(m.shape != mosaics[0].shape for m in mosaics[1:]):
            raise ValueError("mosaics must all have the same shape")
        if tile_size % 16 != 0:
            raise ValueError("tile_size must be a multiple of 16")
        self.mosaics = mosaics
        self.path = path
        self.scale = scale
        self.tile_size = tile_size
        self.peak_size = peak_size
        self.parallel_assemble = parallel_assemble
        self.do_mask_tissue = do_mask_tissue
        self.n_jobs = n_jobs
        self.verbose = verbose
        # Parent dir for the scratch zarr written during parallel assembly.
        # Precedence (resolved in assemble_all): this arg, then $ASHLAR_TMPDIR,
        # then the output file's parent dir.
        self.temp_dir = temp_dir

    @property
    def ref_mosaic(self):
        "The reference mosaic."
        return self.mosaics[0]

    @property
    def base_shape(self):
        "Shape of the base level."
        return self.ref_mosaic.shape

    @property
    def num_channels(self):
        return sum(len(m.channels) for m in self.mosaics)

    @property
    def num_levels(self):
        "Number of levels."
        factor = max(self.base_shape) / self.peak_size
        return max(math.ceil(math.log(factor, self.scale)) + 1, 1)

    @property
    def level_shapes(self):
        "Shape of all levels."
        factors = self.scale ** np.arange(self.num_levels)
        shapes = np.ceil(np.array(self.base_shape) / factors[:, None])
        return [tuple(map(int, s)) for s in shapes]

    @property
    def level_full_shapes(self):
        "Shape of all levels, including channel dimension."
        return [(self.num_channels, *shape) for shape in self.level_shapes]

    @property
    def tile_shapes(self):
        "Tile shape of all levels."
        level_shapes = np.array(self.level_shapes)
        # The last level where we want to use the standard square tile size.
        tip_level = np.argmax(np.all(level_shapes < self.tile_size, axis=1))
        tile_shapes = [
            (self.tile_size, self.tile_size) if i <= tip_level else None
            for i in range(len(level_shapes))
        ]
        return tile_shapes

    def assemble_all(self):
        from concurrent.futures import ThreadPoolExecutor

        # Scratch zarr parent: explicit temp_dir, else $ASHLAR_TMPDIR, else the
        # output's parent dir (keeps the historical default and guarantees space
        # on the same volume as the multi-GB output).
        parent = pathlib.Path(
            self.temp_dir
            or os.environ.get("ASHLAR_TMPDIR")
            or pathlib.Path(self.path).parent
        )
        parent.mkdir(parents=True, exist_ok=True)
        utils.warn_if_slow_dir(parent)
        # Unique scratch dir so concurrent runs writing the same output don't
        # collide; removed in run()'s finally block.
        self._zarr_tmpdir = pathlib.Path(tempfile.mkdtemp(
            prefix=f"{pathlib.Path(self.path).stem}-", suffix=".zarr", dir=parent
        ))

        tasks = []
        # One zarr array per (cycle, channel), created with the version-stable
        # top-level zarr.open_array (avoids zarr-v2-only Group.create_groups /
        # Group.zeros). Keep handles in a nested dict for base_tiles().
        self._zarr_arrays = {}
        dtype = self.ref_mosaic.aligner.metadata.pixel_dtype
        for mi, mosaic in enumerate(self.mosaics):
            if self.do_mask_tissue:
                mosaic.make_tissue_mask(qc_dir=pathlib.Path(self.path).parent)
            if isinstance(mosaic.aligner.reader, CachingReader):
                mosaic.aligner.reader.clear_cache()
                mosaic.aligner.reader.channel = -1
            self._zarr_arrays[mi] = {}
            # Build the shared, geometry-only blend weights once per mosaic so the
            # parallel per-channel splats below just reuse them (no reads here).
            mosaic.build_blend(self.do_mask_tissue)
            for channel in mosaic.channels:
                arr = zarr.open_array(
                    str(self._zarr_tmpdir / str(mi) / str(channel)),
                    mode="w",
                    shape=self.base_shape,
                    dtype=dtype,
                    chunks=self.tile_shapes[0],
                )
                self._zarr_arrays[mi][channel] = arr
                tasks.append((mosaic.assemble_channel, channel, arr))
        cpu_count = utils.cpu_count()
        if self.n_jobs is None:
            self.n_jobs = cpu_count
        n_jobs = min(len(tasks), cpu_count, self.n_jobs)
        verboses = np.full(len(tasks), fill_value=False)
        verboses[::n_jobs] = True
        # Split the cores among the channel threads for DIPlib's (OpenMP)
        # subpixel_shift. Its default of all cores *per thread* oversubscribes
        # the machine n_jobs-fold, while a flat 1 idles cores with few channels.
        dip_threads = max(1, cpu_count // n_jobs)
        print(
            f"Generating mosaics in parallel ({n_jobs} threads,"
            f" {dip_threads} DIPlib threads each)", flush=True
        )

        with ThreadPoolExecutor(
            max_workers=n_jobs,
            initializer=utils.limit_dip_threads,
            initargs=(dip_threads,),
        ) as executor:
            futures = [
                executor.submit(
                    m_func,
                    channel,
                    out=out_zarr,
                    verbose=v,
                    do_mask=self.do_mask_tissue,
                )
                for (m_func, channel, out_zarr), v in zip(tasks, verboses)
            ]
            _ = [ff.result() for ff in futures]

    def base_tiles(self):
        h, w = self.base_shape
        th, tw = self.tile_shapes[0]
        for mi, mosaic in enumerate(self.mosaics):
            if self.verbose:
                print(f"Cycle {mi}:", flush=True)
            for channel in mosaic.channels:
                if self.verbose:
                    print(f"    Channel {channel}:", flush=True)
                if self.parallel_assemble:
                    img = self._zarr_arrays[mi][channel]
                    if self.verbose:
                        print("        Reading from zarr", flush=True)
                else:
                    img = mosaic.assemble_channel(channel)
                for y in range(0, h, th):
                    for x in range(0, w, tw):
                        # Returning a copy makes the array contiguous, avoiding
                        # a severely unoptimized code path in ndarray.tofile.
                        yield img[y:y+th, x:x+tw].copy()
                # Allow img to be freed immediately to avoid keeping it in
                # memory while the next loop iteration calls assemble_channel.
                img = None

    def subres_tiles(self, level):
        assert level >= 1
        num_channels, h, w = self.level_full_shapes[level]
        tshape = self.tile_shapes[level] or (h, w)
        with tifffile.TiffFile(self.path) as tiff:
            zimg = _open_zarr_readonly(
                tiff.aszarr(series=0, level=level-1, squeeze=False)
            )
            for c in range(num_channels):
                if self.verbose:
                    sys.stdout.write(
                        f"\r        processing channel {c + 1}/{num_channels}"
                    )
                    sys.stdout.flush()
                th = tshape[0] * self.scale
                tw = tshape[1] * self.scale
                for y in range(0, zimg.shape[1], th):
                    for x in range(0, zimg.shape[2], tw):
                        a = zimg[c, y:y+th, x:x+tw, 0]
                        a = utils.cv2_downscale_local_mean(a, self.scale)
                        yield a

    def run(self):
        dtype = self.ref_mosaic.aligner.metadata.pixel_dtype
        pixel_size = self.ref_mosaic.aligner.metadata.pixel_size
        resolution_cm = 10000 / pixel_size
        software = f"Ashlar v{_version}"
        metadata = {
            "Creator": software,
            "Pixels": {
                "PhysicalSizeX": pixel_size, "PhysicalSizeXUnit": "\u00b5m",
                "PhysicalSizeY": pixel_size, "PhysicalSizeYUnit": "\u00b5m"
            },
        }
        try:
            if self.parallel_assemble and (not hasattr(self, '_zarr_arrays')):
                self.assemble_all()
            with tifffile.TiffWriter(self.path, ome=True, bigtiff=True) as tiff:
                tiff.write(
                    data=self.base_tiles(),
                    metadata=metadata,
                    software=software.encode("utf-8"),
                    shape=self.level_full_shapes[0],
                    subifds=int(self.num_levels - 1),
                    dtype=dtype,
                    tile=self.tile_shapes[0],
                    resolution=(resolution_cm, resolution_cm),
                    resolutionunit="CENTIMETER",
                    # FIXME Propagate this from input files (especially RGB).
                    photometric="minisblack",
                    compression="adobe_deflate",
                    predictor=True,
                )
                if self.verbose:
                    print("Generating pyramid", flush=True)
                for level, (shape, tile_shape) in enumerate(
                    zip(self.level_full_shapes[1:], self.tile_shapes[1:]), 1
                ):
                    if self.verbose:
                        print(f"    Level {level} ({shape[2]} x {shape[1]})", flush=True)
                    tiff.write(
                        data=self.subres_tiles(level),
                        shape=shape,
                        subfiletype=1,
                        dtype=dtype,
                        tile=tile_shape,
                        compression="adobe_deflate",
                        predictor=True,
                    )
                    if self.verbose:
                        print(flush=True)
        finally:
            # Always remove the scratch zarr, even on error/interrupt. rmtree is
            # version-agnostic (avoids zarr-v2-only store.rmdir()).
            tmpdir = getattr(self, "_zarr_tmpdir", None)
            if tmpdir is not None:
                shutil.rmtree(tmpdir, ignore_errors=True)
                self._zarr_tmpdir = None


class TiffListWriter:

    def __init__(self, mosaics, path_format, verbose=False):
        if any(m.shape != mosaics[0].shape for m in mosaics[1:]):
            raise ValueError("mosaics must all have the same shape")
        self.mosaics = mosaics
        self.path_format = path_format
        self.verbose = verbose

    def run(self):
        pixel_size = self.mosaics[0].aligner.metadata.pixel_size
        resolution_cm = 10000 / pixel_size
        software = f"Ashlar v{_version}"
        used_paths = set()
        for mi, mosaic in enumerate(self.mosaics):
            if self.verbose:
                print(f"Cycle {mi}:", flush=True)
            for ci, channel in enumerate(mosaic.channels):
                if self.verbose:
                    print(f"    Channel {channel}:", flush=True)
                path = self.path_format.format(cycle=mi, channel=channel)
                # FIXME: We would ideally report this and exit immediately
                # rather than warn after all the alignment has been done, but
                # that will require some refactoring to open each input file
                # right away to discover channel counts.
                if path in used_paths:
                    warn_data(
                        f"Output path collision -- overwriting {path} (please"
                        " include both {cycle} and {channel} placeholders in"
                        " the output path, or use the .ome.tif extension to"
                        " write all channels to one file)"
                    )
                used_paths.add(path)
                img = mosaic.assemble_channel(channel)
                with tifffile.TiffWriter(path, bigtiff=True) as tiff:
                    tiff.write(
                        data=img,
                        software=software.encode("utf-8"),
                        resolution=(resolution_cm, resolution_cm, "centimeter"),
                        # FIXME Propagate this from input files (especially RGB).
                        photometric="minisblack",
                    )
                # Allow img to be freed.
                img = None


class Warning(UserWarning):
    """Warnings about ashlar operation."""
    pass


class DataWarning(Warning):
    """Warnings about the content of user-provided image data."""
    pass


def warn_data(message):
    warnings.warn(message, DataWarning)


def plot_edge_shifts(aligner, img=None, bounds=True, im_kwargs=None):
    if im_kwargs is None:
        im_kwargs = {}
    fig = plt.figure()
    ax = plt.gca()
    draw_mosaic_image(ax, aligner, img, **im_kwargs)
    h, w = aligner.reader.metadata.size
    if bounds:
        # Bounding boxes denoting new tile positions.
        for xy in np.fliplr(aligner.positions):
            rect = mpatches.Rectangle(xy, w, h, color='black', fill=False,
                                      lw=0.5)
            ax.add_patch(rect)
    # Compute per-edge relative shifts from tile positions.
    edges = np.array(list(aligner.spanning_tree.edges))
    dist = aligner.metadata.positions - aligner.positions
    shifts = dist[edges[:, 0]] - dist[edges[:, 1]]
    shift_distances = np.linalg.norm(shifts, axis=1)
    # Spanning tree with nodes at new tile positions, edges colored by shift
    # distance (brighter = farther).
    nx.draw(
        aligner.spanning_tree, ax=ax, with_labels=True,
        pos=np.fliplr(aligner.centers), edge_color=shift_distances,
        edge_cmap=plt.get_cmap('Blues_r'), width=2, node_size=100, font_size=6
    )
    fig.set_facecolor('black')


def plot_edge_quality(
    aligner, img=None, show_tree=True, pos='metadata', im_kwargs=None, nx_kwargs=None
):
    if pos == 'metadata':
        centers = aligner.metadata.centers - aligner.metadata.origin
    elif pos == 'aligner':
        centers = aligner.centers
    else:
        raise ValueError("pos must be either 'metadata' or 'aligner'")
    if im_kwargs is None:
        im_kwargs = {}
    if nx_kwargs is None:
        nx_kwargs = {}
    final_nx_kwargs = dict(width=2, node_size=100, font_size=6)
    final_nx_kwargs.update(nx_kwargs)
    if show_tree:
        nrows, ncols = 1, 2
        if aligner.mosaic_shape[1] * 2 / aligner.mosaic_shape[0] > 2 * 4 / 3:
            nrows, ncols = ncols, nrows
    else:
        nrows, ncols = 1, 1
    fig = plt.figure()
    ax = plt.subplot(nrows, ncols, 1)
    draw_mosaic_image(ax, aligner, img, **im_kwargs)
    error = np.array([aligner._cache[tuple(sorted(e))][1]
                      for e in aligner.neighbors_graph.edges])
    # Manually center and scale data to 0-1, except infinity which is set to -1.
    # This lets us use the purple-green diverging color map to color the graph
    # edges and cause the "infinity" edges to disappear into the background
    # (which is itself purple).
    infs = error == np.inf
    error[infs] = -1
    if not infs.all():
        error_f = error[~infs]
        emin = np.min(error_f)
        emax = np.max(error_f)
        if emin == emax:
            # Always true when there's only one edge. Otherwise it's unlikely
            # but theoretically possible.
            erange = 1
        else:
            erange = emax - emin
        error[~infs] = (error_f - emin) / erange
    # Neighbor graph colored by edge alignment quality (brighter = better).
    nx.draw(
        aligner.neighbors_graph, ax=ax, with_labels=True,
        pos=np.fliplr(centers), edge_color=error, edge_vmin=-1, edge_vmax=1,
        edge_cmap=plt.get_cmap('PRGn'), **final_nx_kwargs
    )
    if show_tree:
        ax = plt.subplot(nrows, ncols, 2)
        draw_mosaic_image(ax, aligner, img, **im_kwargs)
        # Spanning tree with nodes at original tile positions.
        nx.draw(
            aligner.spanning_tree, ax=ax, with_labels=True,
            pos=np.fliplr(centers), edge_color='royalblue',
            **final_nx_kwargs
        )
    fig.set_facecolor('black')


def plot_edge_scatter(aligner, annotate=True):
    import seaborn as sns
    xdata = np.clip(aligner.all_errors, 0, 10)
    ydata = np.clip(
        [np.linalg.norm(v[0]) for v in aligner._cache.values()], 0.01, np.inf
    )
    pdata = np.clip(aligner.errors_negative_sampled, 0, 10)
    g = sns.JointGrid(x=xdata, y=ydata)
    g.plot_joint(sns.scatterplot, alpha=0.5)
    _, xbins = np.histogram(np.hstack([xdata, pdata]), bins=40)
    sns.histplot(
        xdata, ax=g.ax_marg_x, kde=False, bins=xbins, stat='density',
        element='step'
    )
    sns.histplot(
        pdata, ax=g.ax_marg_x, kde=False, bins=xbins, stat='density',
        element='step', fill=False, color='orange'
    )
    g.ax_joint.axvline(aligner.max_error, c='k', ls=':')
    g.ax_joint.axhline(aligner.max_shift_pixels, c='k', ls=':')
    g.ax_joint.set_yscale('log')
    g.set_axis_labels('error', 'shift')
    if annotate:
        for pair, x, y in zip(aligner.neighbors_graph.edges, xdata, ydata):
            g.ax_joint.annotate(str(pair), (x, y), alpha=0.1)
    plt.tight_layout()


def plot_layer_shifts(aligner, img=None, im_kwargs=None):
    if im_kwargs is None:
        im_kwargs = {}
    fig = plt.figure()
    ax = plt.gca()
    draw_mosaic_image(ax, aligner, img, **im_kwargs)
    h, w = aligner.metadata.size
    # Bounding boxes denoting new tile positions.
    for xy in np.fliplr(aligner.positions):
        rect = mpatches.Rectangle(xy, w, h, color='black', fill=False, lw=0.5)
        ax.add_patch(rect)
    # Neighbor graph with edges hidden, i.e. just show nodes.
    nx.draw(
        aligner.neighbors_graph, ax=ax, with_labels=True,
        pos=np.fliplr(aligner.centers), edge_color='none',
        node_size=100, font_size=6
    )
    fig.set_facecolor('black')


def plot_layer_quality(
    aligner, img=None, scale=1.0, artist='patches', annotate=True,
    show_residual=True, im_kwargs=None
):
    if im_kwargs is None:
        im_kwargs = {}
    fig = plt.figure()
    ax = plt.gca()
    draw_mosaic_image(ax, aligner, img, **im_kwargs)

    h, w = aligner.metadata.size
    # Prefer the swirl-free local residual (the global rotation/scale/translation
    # is folded into the position model) so the arrows show genuine per-tile
    # registration error rather than coherent residual rotation.
    if show_residual and hasattr(aligner, 'shifts_residual'):
        shifts = aligner.shifts_residual
    else:
        shifts = aligner.shifts
    positions, centers = aligner.positions, aligner.centers

    if scale != 1.0:
        h, w, positions, centers, shifts = [
            scale * i for i in [h, w, positions, centers, shifts]
        ]

    # Bounding boxes denoting new tile positions.
    ales = aligner.errors
    errors = np.clip(
        ales, 0, np.nanmax(ales[np.isfinite(ales)]) + 2
    )
    color_index = skimage.exposure.rescale_intensity(
        errors, out_range=np.uint8
    ).astype(np.uint8)
    color_map = mcm.magma_r
    for xy, c_idx in zip(np.fliplr(positions), color_index):
        rect = mpatches.Rectangle(
            xy, w, h, color=color_map(c_idx), fill=False, lw=0.5
        )
        ax.add_patch(rect)
    
    # Annotate tile numbering.
    if annotate:
        for idx, (x, y) in enumerate(np.fliplr(positions)):
            text = plt.annotate(str(idx), (x+0.1*w, y+0.9*h), alpha=0.7)
            # Add outline to text for better contrast in different background color.
            text_outline = mpatheffects.Stroke(linewidth=1, foreground='#AAA')
            text.set_path_effects(
                [text_outline, mpatheffects.Normal()]
            )

    if artist == 'quiver':
        ax.quiver(
            *centers.T[::-1], *shifts.T[::-1], aligner.discard,
            units='dots', width=2, scale=1, scale_units='xy', angles='xy',
            cmap='Greys'
        )
    if artist == 'patches':
        for xy, dxy, is_discarded in zip(
            np.fliplr(centers), np.fliplr(shifts), aligner.discard
        ):
            arrow = mpatches.FancyArrowPatch(
                xy, np.array(xy) + np.array(dxy), 
                arrowstyle='->', color='0' if is_discarded else '1',
                mutation_scale=8,
                )
            ax.add_patch(arrow)
    ax.axis('off')
    if getattr(aligner, 'residual_rotation', None):
        ax.set_title(
            f"residual rotation = {aligner.residual_rotation:+.4f}°"
        )


def draw_mosaic_image(ax, aligner, img, **kwargs):
    if img is None:
        img = [[0]]
    r0, c0 = aligner.positions.min(axis=0)
    r1, c1 = aligner.positions.max(axis=0) + aligner.metadata.size
    ax.imshow(img, extent=(c0-0.5, c1-0.5, r1-0.5, r0-0.5), **kwargs)
