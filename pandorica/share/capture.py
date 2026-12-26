# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
What a stitch run reads of its sections, kept for the case bundle.

:class:`ReadRecorder` is installed with :func:`pandorica.io.volume.recording`; every section
volume the run then opens comes back as a :class:`RecordingVolume`, which reads exactly what
the plain reader reads and reports the planes to the recorder. Outside the export the planes
go once into ``volumes/<section>/read_d<d>``; during the export they pass to the taps.

The export calls :class:`ShareHooks` (through its own guard, as it calls the seam keeper):
``plan`` before it writes the volume, with the export's geometry (:class:`ExportGeometry`)
and the stitched graph; the planner (:func:`end_boxes`, :func:`seam_end_boxes`,
:func:`source_footprint`, :func:`apply_budget`) chooses the full-resolution boxes and the
taps that cut them from the slices the export reads anyway (:class:`QuarterTap`,
:class:`FullTap`); ``keep_density`` keeps each block the clean-up's density step reads.

Sharing never fails a run: an exception in a recorder callback or a hook turns sharing off
with one warning, removes the partial bundle and lets the run go on.
"""

from __future__ import annotations

import io
import itertools
import json
import os
import shutil
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import wraps

import numpy as np

from pandorica.share.errors import MissingBundleData
from pandorica.share.store import CHUNKS_FULL, CHUNKS_PLANE

AMIRA_STUB_MAX = 32 * 1024  # the most header bytes the Amira reader looks at

# The full-resolution boxes, of four kinds, dropped in this order when they do not all fit: 1 around
# every microtubule end; near a seam, 2 around an end without a join and 3 around an end of a
# possible join; 4 what the density step reads.
END_ACROSS_A = 500.0  # kind 1: ±this across every microtubule end
END_BEYOND_SLICES = 10  # kind 1: and this many slices past the end, away from its face
SEAM_DISTANCE_A = 1000.0  # kinds 2, 3: unconnected ends this near a seam (in z)
SEAM_RADIUS_A = 1000.0  # kinds 2, 3: ±this across
SEAM_DEPTH_A = 1500.0  # kinds 2, 3: and at least ±this in depth
SEAM_SMOOTH_A = 250.0  # kinds 2, 3: widened by this for the clean-up's seam smoothing
FOOTPRINT_SPARE_VOXELS = 2  # a source footprint's margin past the samples it can read
# Before the export, the output drive must hold the planned pieces plus this much.
FREE_SPACE_SPARE_BYTES = 1_000_000_000
FORM_LIMIT_GB = 10  # the upload form takes at most this much a file
BOXES_SHARE = 0.5  # the full-resolution boxes hold at most this share of the volumes (the terms)
QUARTER = 4  # the quarter array averages blocks of this many voxels a side


def _plain(value):
    """``value`` as JSON-safe plain Python."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return str(value)


def header_attributes(reader) -> dict:
    """The header of a volume as JSON-safe values.

    ``shape`` is the full-resolution shape: a decimated reader is opened again at downscale 1
    (the header only) to read it from the file.
    """
    full = reader
    if getattr(reader, "downscale", 1) != 1:
        full = type(reader)(reader.path, 1)
    out = {
        "format": reader.format,
        "dtype": np.dtype(reader.dtype).str,
        "shape": _plain(getattr(full, "dims", None) or full.shape),
        "pixel_size": _plain(reader.pixel_size),
        "origin": _plain(reader.origin),
    }
    for name in ("dims", "spacing", "imod_origin", "tilt_angles", "flipped_rows", "physical_size"):
        if hasattr(reader, name):
            out[name] = _plain(getattr(reader, name))
    return out


def header_stub(path, reader) -> bytes:
    """The file's own header bytes and nothing else: Amira, up to the data (at most 32 KB);
    MRC, 1024 bytes plus the extended header; TIFF, nothing."""
    if reader.format == "tiff":
        return b""
    n = int(reader._offset)
    if reader.format == "amira":
        n = min(n, AMIRA_STUB_MAX)
    with open(path, "rb") as f:
        return f.read(n)


class RecordingVolume:
    """A volume reader that reports what it reads to a recorder; all else is the reader's."""

    def __init__(self, reader, path, downscale, recorder):
        self._reader = reader
        self._path = path
        self._downscale = downscale
        self._recorder = recorder

    def __getattr__(self, name):
        # only called for names not found normally; with no reader yet (copy, unpickle) the
        # lookup of ``_reader`` itself must not come back here
        if name == "_reader" or "_reader" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self._reader, name)

    def __len__(self) -> int:
        return len(self._reader)

    def __repr__(self) -> str:
        return f"RecordingVolume({self._reader!r})"

    def __array__(self, dtype=None, copy=None):
        arr = self[:]
        return arr if dtype is None else arr.astype(dtype, copy=False)

    def __getitem__(self, key):
        out = self._reader[key]
        try:
            n = self._reader.shape[0]
            if isinstance(key, slice):
                ks = range(*key.indices(n))
                planes = out
            else:
                k = int(key) + (n if int(key) < 0 else 0)
                ks = range(k, k + 1)
                planes = out[None]
            self._recorder.on_read(self._path, self._downscale, ks, planes)
        except Exception as e:  # noqa: BLE001 - the read has succeeded; sharing must not fail it
            self._recorder.fail(e)
        return out


def _guarded(method):
    """A recorder callback that never raises: a failure turns sharing off."""

    @wraps(method)
    def run(self, *args, **kwargs):
        if self.failed:
            return None
        try:
            return method(self, *args, **kwargs)
        except Exception as e:  # noqa: BLE001 - sharing must never fail a run
            self.fail(e)
            return None

    return run


class ReadRecorder:
    """
    Keeps what the run reads of its sections.

    :param writer: the :class:`~pandorica.share.bundle.BundleWriter`.
    :param section_of_path: section name of each volume file the run reads; a file not in it
        is not recorded.
    :param warn: called with the one warning when sharing fails.

    ``phase`` is ``"image"`` (planes are stored) or ``"export"`` (planes go to ``taps``, each
    with ``planes(section, downscale, ks, planes)``, and are not stored). A section in
    ``resampled`` is read on another grid than its file's (``Section.resample``): its planes
    are stored, as the replay resamples them again, but the export's taps, which follow the
    stitch's grid, do not get them. A section in ``flipped`` (name: pivot) is read with its
    contrast mirrored (``Section.contrast_pivot``): the planes the image steps read are stored
    as the file holds them (the replay finds the flip again from them), while the export's
    planes reach the taps flipped, as the stitch reads them. So the bundle's full-resolution
    boxes of such a section hold flipped values: they are read through
    :func:`~pandorica.share.stitched.bundle_source`, never through the section's own view.
    ``headers`` holds the
    header attributes of each file at its first open; ``seconds`` the time spent opening and
    storing (the taps count their own).
    """

    def __init__(self, writer, section_of_path: dict[str, str], warn=print):
        self.writer = writer
        self.section_of_path = dict(section_of_path)
        self._by_abs = {os.path.abspath(p): s for p, s in section_of_path.items()}
        self.warn = warn
        self.phase = "image"
        self.taps: list = []
        self.resampled: set[str] = set()
        self.flipped: dict[str, float] = {}
        self.headers: dict[str, dict] = {}
        self.failed = False
        self.seconds = 0.0
        self._arrays: dict[tuple[str, int], object] = {}
        self._stored: dict[tuple[str, int], set[int]] = {}
        self._shapes: dict[tuple[str, int], tuple] = {}

    def fail(self, error: BaseException) -> None:
        """Turn sharing off: the partial bundle removed, then one warning. Never raises: a
        warning that cannot be written (the drive is full for the log too) is left out."""
        if self.failed:
            return
        self.failed = True
        with suppress(Exception):
            self.writer.abort()
        with suppress(Exception):
            self.warn(f"the case bundle was left out: {type(error).__name__}: {error}")

    def section(self, path) -> str | None:
        return self._by_abs.get(os.path.abspath(path))

    def wrap(self, path, downscale, reader):
        """What ``open_volume_file`` returns: the reader, wrapped when ``path`` is a section."""
        if self.failed or self.section(path) is None:
            return reader
        self.on_open(path, downscale, reader)
        return RecordingVolume(reader, path, downscale, self)

    @_guarded
    def on_open(self, path, downscale, reader) -> None:
        t = time.perf_counter()
        try:
            section = self.section(path)
            shape = (tuple(reader.shape), np.dtype(reader.dtype))
            self._shapes[(section, int(downscale))] = shape
            if path not in self.headers:
                self.headers[path] = header_attributes(reader)
        finally:
            self.seconds += time.perf_counter() - t

    @_guarded
    def on_read(self, path, downscale, ks, planes) -> None:
        section = self.section(path)
        d = int(downscale)
        if self.phase == "export":
            if section in self.resampled:
                return
            if section in self.flipped:
                from pandorica.stitch.contrast import flip_values

                planes = flip_values(planes, self.flipped[section])
            for tap in self.taps:
                tap.planes(section, d, ks, planes)
            return
        t = time.perf_counter()
        try:
            self._store(section, d, ks, planes)
        finally:
            self.seconds += time.perf_counter() - t

    def _store(self, section: str, d: int, ks, planes) -> None:
        key = (section, d)
        if key not in self._arrays:
            shape, dtype = self._shapes[key]
            self._arrays[key] = self.writer.array(
                f"volumes/{section}/read_d{d}",
                shape,
                CHUNKS_PLANE,
                dtype,
                {"kind": "read", "section": section, "downscale": d},
            )
            self._stored[key] = set()
        stored = self._stored[key]
        for k, plane in zip(ks, planes, strict=True):
            if k not in stored:
                self._arrays[key].write_region((k, 0, 0), np.asarray(plane)[None])
                stored.add(k)


# --------------------------------------------------------------------------- #
# The export's geometry
# --------------------------------------------------------------------------- #
GEOMETRY_JSON = "geometry/export.json"
GEOMETRY_FIELDS = "geometry/fields.npz"
_GEOMETRY_FORMAT = 1
_VOLUME_TYPES = ("|u1", "|i1", "<u2", "<i2", "<f2", "<f4")
_POSE_KEYS = ("Angle", "Tx", "Ty", "Scale", "L00", "L01", "L10", "L11")


def _gb(n: float) -> str:
    """Bytes as gigabytes for a note: ``8`` for 8e9 bytes, ``0.3`` for 3e8."""
    return f"{n / 1e9:.1f}".rstrip("0").rstrip(".")


def _add(writer, name: str, data: bytes, kind: str) -> None:
    """An entry of the bundle, counted under ``kind`` in its sizes."""
    writer.add_bytes(name, data)
    writer.size_by_kind[kind] = writer.size_by_kind.get(kind, 0) + len(data)


def _number(value, what: str, kind=float):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not ok or not np.isfinite(value):
        raise ValueError(f"{GEOMETRY_JSON}: {what} must be a number")
    return kind(value)


def _count(value, what: str, least: int = 0) -> int:
    """A whole number of at least ``least`` (a size, a count, a spacing)."""
    n = _number(value, what, int)
    if n != value or n < least:
        raise ValueError(f"{GEOMETRY_JSON}: {what} must be a whole number of at least {least}")
    return n


def _pose(d, what: str):
    from pandorica.stitch.transform.solver import Pose

    if not isinstance(d, dict) or set(d) != set(_POSE_KEYS):
        raise ValueError(f"{GEOMETRY_JSON}: {what} must be a pose ({', '.join(_POSE_KEYS)})")
    return Pose.from_dict({k: _number(d[k], what) for k in _POSE_KEYS})


@dataclass
class ExportGeometry:
    """
    How the export placed each section in the stitched volume, exactly as it applied it: what
    the stitched-box builder needs to rebuild a box of the stitched volume bit for bit.

    :param px: the export's pixel size (Å; the full-resolution one times ``downscale``).
    :param downscale: the volumes' decimation.
    :param hc, wc: the canvas: the stitched volume's rows and columns.
    :param offset: the canvas offset ``(ox, oy)`` in pixels.
    :param n_slices: each section's slice count as read (0 for a section without a volume).
    :param section_hw: each section's ``(rows, columns)`` as read (``(0, 0)`` without one).
    :param frames: each section's pixel pose onto the canvas (the export's ``_frame_off(i)``),
        as the export's :class:`~pandorica.stitch.transform.solver.Pose`.
    :param coarse_px: the node grid's spacing (``warp_coarse_px``).
    :param fields: per cut ``k``, the warp field at the grid nodes as the export evaluated it
        (``[n_y, n_x, 2]``, canvas pixels, in section ``k``'s frame), or ``None``.
    :param dtype: the stitched volume's type (``numpy.dtype.str``, little-endian).
    :param device: ``"cpu"``, or the graphics device the export warped on.
    :param inverses: each frame's inverse as the export computes it (``invert_pose``); made
        from ``frames`` when not given.
    :param z_origin: each section volume's z origin (Å) in its graph's frame.
    :param names: the section names.
    """

    px: float
    downscale: int
    hc: int
    wc: int
    offset: tuple
    n_slices: list
    section_hw: list
    frames: list
    coarse_px: int
    fields: list
    dtype: str
    device: str
    inverses: list = field(default_factory=list)
    z_origin: list = field(default_factory=list)
    names: list = field(default_factory=list)

    def __post_init__(self):
        from pandorica.stitch.transform.solver import invert_pose

        n = len(self.frames)
        self.px, self.downscale = float(self.px), int(self.downscale)
        self.hc, self.wc, self.coarse_px = int(self.hc), int(self.wc), int(self.coarse_px)
        self.offset = tuple(float(v) for v in self.offset)
        self.n_slices = [int(v) for v in self.n_slices]
        self.section_hw = [tuple(int(v) for v in hw) for hw in self.section_hw]
        self.frames = list(self.frames)
        self.fields = list(self.fields)
        self.inverses = list(self.inverses) or [invert_pose(f) for f in self.frames]
        self.z_origin = [float(v) for v in self.z_origin] or [0.0] * n
        self.names = [str(v) for v in self.names] or [f"section{i:02d}" for i in range(n)]
        per_section = (self.n_slices, self.section_hw, self.inverses, self.z_origin, self.names)
        if any(len(v) != n for v in per_section) or len(self.fields) != max(n - 1, 0):
            raise ValueError("the export geometry needs one entry per section (fields: per cut)")
        if len(self.offset) != 2 or self.px <= 0 or self.downscale < 1:
            raise ValueError("the export geometry's offset, pixel size or downscale is wrong")
        self._grid = None
        self._reach: dict[int, tuple[np.ndarray, float] | None] = {}

    @property
    def z0(self) -> list[int]:
        """The stitched volume's first slice of each section."""
        return [int(v) for v in np.cumsum([0, *self.n_slices[:-1]])] if self.n_slices else []

    @property
    def full_z(self) -> int:
        return int(sum(self.n_slices))

    def grid(self):
        """The export's canvas node grid (``_CanvasGrid``), made once."""
        if self._grid is None:
            from pandorica.stitch.stitch import _CanvasGrid

            self._grid = _CanvasGrid((self.hc, self.wc), self.coarse_px)
        return self._grid

    def to_dict(self) -> dict:
        return {
            "format": _GEOMETRY_FORMAT,
            "px": self.px,
            "downscale": self.downscale,
            "hc": self.hc,
            "wc": self.wc,
            "offset": list(self.offset),
            "n_slices": list(self.n_slices),
            "section_hw": [list(hw) for hw in self.section_hw],
            "frames": [p.to_dict() for p in self.frames],
            "inverses": [p.to_dict() for p in self.inverses],
            "coarse_px": self.coarse_px,
            "fields": [f is not None for f in self.fields],
            "dtype": self.dtype,
            "device": self.device,
            "z_origin": list(self.z_origin),
            "names": list(self.names),
        }

    def save(self, writer) -> None:
        """``geometry/export.json`` (exact: JSON keeps every float) and ``geometry/fields.npz``
        (the node fields, as they are)."""
        text = json.dumps(self.to_dict(), indent=1).encode("utf-8")
        buf = io.BytesIO()
        np.savez(buf, **{f"field_{k}": f for k, f in enumerate(self.fields) if f is not None})
        _add(writer, GEOMETRY_JSON, text, "geometry")
        _add(writer, GEOMETRY_FIELDS, buf.getvalue(), "geometry")

    @classmethod
    def load(cls, bundle) -> ExportGeometry:
        """The geometry a bundle holds, checked before it is trusted."""
        d = json.loads(bundle.read_bytes(GEOMETRY_JSON))
        if not isinstance(d, dict) or d.get("format") != _GEOMETRY_FORMAT:
            raise ValueError(f"{GEOMETRY_JSON} is not of format {_GEOMETRY_FORMAT}")
        lists = ("offset", "n_slices", "section_hw", "frames", "inverses", "fields")
        if not all(isinstance(d.get(k), list) for k in (*lists, "z_origin", "names")):
            raise ValueError(f"{GEOMETRY_JSON}: a list is missing")
        if d.get("dtype") not in _VOLUME_TYPES or not isinstance(d.get("device"), str):
            raise ValueError(f"{GEOMETRY_JSON}: the volume type or device is not allowed")
        hw = []
        for v in d["section_hw"]:
            if not isinstance(v, list) or len(v) != 2:
                raise ValueError(f"{GEOMETRY_JSON}: section_hw holds (rows, columns)")
            hw.append(tuple(_count(x, "section_hw") for x in v))
        geometry = cls(
            px=_number(d.get("px"), "px"),
            downscale=_count(d.get("downscale"), "downscale", least=1),
            hc=_count(d.get("hc"), "hc", least=1),
            wc=_count(d.get("wc"), "wc", least=1),
            offset=[_number(v, "offset") for v in d["offset"]],
            n_slices=[_count(v, "n_slices") for v in d["n_slices"]],
            section_hw=hw,
            frames=[_pose(p, "a frame") for p in d["frames"]],
            # 0 is the export's own warp at every pixel (--warp-coarse-px 0)
            coarse_px=_count(d.get("coarse_px"), "coarse_px"),
            fields=[None] * len(d["fields"]),
            dtype=d["dtype"],
            device=d["device"],
            inverses=[_pose(p, "an inverse frame") for p in d["inverses"]],
            z_origin=[_number(v, "z_origin") for v in d["z_origin"]],
            names=[str(v) for v in d["names"]],
        )
        with np.load(io.BytesIO(bundle.read_bytes(GEOMETRY_FIELDS)), allow_pickle=False) as npz:
            want = (*geometry.grid().shape, 2)
            for k, present in enumerate(d["fields"]):
                if present is not True:
                    continue
                if f"field_{k}" not in npz.files:
                    raise MissingBundleData(
                        f"{GEOMETRY_FIELDS} lacks field_{k}, which {GEOMETRY_JSON} lists"
                    )
                f = npz[f"field_{k}"]
                if f.shape != want or f.dtype.kind != "f":
                    raise ValueError(f"{GEOMETRY_FIELDS}: field {k} is not a {want} float field")
                geometry.fields[k] = f
        return geometry


# --------------------------------------------------------------------------- #
# The full-resolution boxes
# --------------------------------------------------------------------------- #
def _face_reach(geometry: ExportGeometry, i: int):
    """Section ``i``'s largest warp at each node: ``[n_y, n_x, 2]`` of the larger ``|dx|`` and
    ``|dy|`` its two faces carry (each ½ of its cut's field), and the largest of all; ``None``
    without a warp. A slice's field blends the two faces, so it never moves more."""
    if i not in geometry._reach:
        f = geometry.fields
        faces = [0.5 * np.abs(f[k]) for k in (i - 1, i) if 0 <= k < len(f) and f[k] is not None]
        if not faces:
            geometry._reach[i] = None
        else:
            m = np.maximum.reduce(faces)
            geometry._reach[i] = (m, float(m.max()))
    return geometry._reach[i]


def _warp_reach(geometry, i, inv, x0, x1, y0, y1) -> tuple[float, float]:
    """How far (section pixels, in x and y) the warp can move the samples of the canvas
    rectangle ``[x0, x1] x [y0, y1]`` of section ``i``: the largest node displacement of every
    grid cell the rectangle touches, through the inverse pose's linear part.

    The export samples at ``inv(y - E(y))`` with ``E(y) = D(y - E(y))``: ``E`` takes ``D`` up
    to ``max |D|`` away, so the rectangle is widened by that before its cells are taken."""
    reach = _face_reach(geometry, i)
    if reach is None:
        return 0.0, 0.0
    m, largest = reach
    grid = geometry.grid()
    g = largest + 1.0
    n_y, n_x = grid.shape
    ix0 = int(np.clip(np.floor((x0 - g) / grid.x_step), 0, n_x - 1))
    ix1 = int(np.clip(np.ceil((x1 + g) / grid.x_step), 0, n_x - 1))
    iy0 = int(np.clip(np.floor((y0 - g) / grid.y_step), 0, n_y - 1))
    iy1 = int(np.clip(np.ceil((y1 + g) / grid.y_step), 0, n_y - 1))
    cells = m[iy0 : iy1 + 1, ix0 : ix1 + 1]
    mx, my = float(cells[..., 0].max()), float(cells[..., 1].max())
    L = np.abs(inv.matrix)
    return L[0, 0] * mx + L[0, 1] * my, L[1, 0] * mx + L[1, 1] * my


def source_footprint(
    geometry: ExportGeometry, lo_zyx, hi_zyx
) -> list[tuple[int, tuple[int, int, int], tuple[int, int, int]]]:
    """
    The boxes of the sections a box of the stitched volume is made from.

    For each section whose slices the box ``[lo, hi)`` (stitched voxels ``z, y, x``) covers:
    the box's corners through the section's inverse frame pose, widened by the largest warp
    displacement at the grid nodes inside (:func:`_warp_reach`) and by
    :data:`FOOTPRINT_SPARE_VOXELS`, cut to the section's slices and clipped to its frame.

    :return: ``(section index, lo, hi)`` per section, full-resolution voxels of the section
        (``z, y, x``, ``hi`` one past); none for a box outside the canvas.
    """
    lo = np.maximum(np.asarray(lo_zyx, dtype=np.int64), 0)
    hi = np.minimum(np.asarray(hi_zyx, dtype=np.int64), [geometry.full_z, geometry.hc, geometry.wc])
    if np.any(hi <= lo):
        return []
    x0, x1, y0, y1 = float(lo[2]), float(hi[2] - 1), float(lo[1]), float(hi[1] - 1)
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]])
    spare = FOOTPRINT_SPARE_VOXELS
    out = []
    for i, (z0, nz) in enumerate(zip(geometry.z0, geometry.n_slices, strict=True)):
        a, b = max(int(lo[0]), z0), min(int(hi[0]), z0 + nz)
        if a >= b:
            continue
        h, w = geometry.section_hw[i]
        inv = geometry.inverses[i]
        src = inv.apply(corners)
        rx, ry = _warp_reach(geometry, i, inv, x0, x1, y0, y1)
        sx0 = max(int(np.floor(src[:, 0].min() - rx)) - spare, 0)
        sx1 = min(int(np.ceil(src[:, 0].max() + rx)) + 1 + spare, w)
        sy0 = max(int(np.floor(src[:, 1].min() - ry)) - spare, 0)
        sy1 = min(int(np.ceil(src[:, 1].max() + ry)) + 1 + spare, h)
        if sx1 > sx0 and sy1 > sy0:
            out.append((i, (a - z0, sy0, sx0), (b - z0, sy1, sx1)))
    return out


def end_boxes(
    section_coords,
    face_lo_z: float,
    face_hi_z: float,
    px: float,
    origin=(0.0, 0.0, 0.0),
    *,
    across_A: float = END_ACROSS_A,
    beyond_slices: int = END_BEYOND_SLICES,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    The every-end boxes (kind 1) of one section: for both ends of every microtubule, from the
    end to the nearer face of the section and ``beyond_slices`` past the end, ``±across_A``
    across.

    :param section_coords: ``[n, 4]`` rows ``id, x, y, z`` (Å) in the section's frame; the
        rows of one id in path order.
    :param face_lo_z / face_hi_z: z (Å, same frame) of the section's first and last slice.
    :param px: the voxel size (Å).
    :param origin: ``(x, y, z)`` Å of voxel ``(0, 0, 0)``.
    :return: ``(lo, hi)`` voxels ``z, y, x`` (``hi`` one past), not clipped to the section.
    """
    from pandorica.stitch.geometry import id_groups

    coords = np.asarray(section_coords, dtype=float)
    if coords.ndim != 2 or not len(coords):
        return []
    o = np.asarray(origin, dtype=float)
    lo_face = (float(face_lo_z) - o[2]) / px
    hi_face = (float(face_hi_z) - o[2]) / px
    r = across_A / px
    boxes = []
    for rows in id_groups(coords[:, 0]):
        for row in (rows[0], rows[-1]):
            x, y, z = (coords[row, 1:4] - o) / px
            if z - lo_face <= hi_face - z:
                za, zb = lo_face, z + beyond_slices
            else:
                za, zb = z - beyond_slices, hi_face
            lo = np.floor([za, y - r, x - r]).astype(np.int64)
            hi = np.ceil([zb, y + r, x + r]).astype(np.int64) + 1
            boxes.append((lo, hi))
    return boxes


def _segments(rows: np.ndarray):
    """The edges of a graph as the Amira writer makes them from ``[id, x, y, z]`` rows: ids
    of one point dropped, then one edge per run of equal ids. ``(rows kept, starts, stops)``,
    starts and stops counted in the rows kept."""
    ids = rows[:, 0]
    uniq, counts = np.unique(ids, return_counts=True)
    kept = np.flatnonzero(np.isin(ids, uniq[counts > 1]))
    change = np.flatnonzero(np.diff(ids[kept])) + 1
    return kept, np.concatenate([[0], change]), np.concatenate([change, [len(kept)]])


def find_seams(stitched_rows, section_of_row) -> list[tuple[float, int, int]]:
    """
    The seams of a stitched graph: between consecutive sections holding points, the midpoint
    of the lower one's highest point and the upper one's lowest (32-bit z, as written).

    :return: ``(z Å, lower section, upper section)`` per seam.
    """
    rows = np.asarray(stitched_rows, dtype=float)
    if not len(rows):
        return []
    kept, _, _ = _segments(rows)
    z = rows[kept, 3].astype(np.float32)
    sec = np.asarray(section_of_row).astype(np.int64)[kept]
    present = np.unique(sec)
    return [
        (float((z[sec == a].max() + z[sec == b].min()) / 2), int(a), int(b))
        for a, b in itertools.pairwise(present)
    ]


def seam_end_boxes(
    stitched_rows,
    seams_z,
    px: float,
    *,
    distance_A: float = SEAM_DISTANCE_A,
    radius_A: float = SEAM_RADIUS_A,
    depth_A: float = SEAM_DEPTH_A,
    widen_A: float = SEAM_SMOOTH_A,
    by_seam: bool = False,
    only=None,
):
    """
    The unconnected seam-end boxes (kinds 2 and 3), in the stitched volume: one around every
    vertex of degree 1 within ``distance_A`` (in z) of its nearest seam.

    The vertices are the first and last point of every edge as the Amira writer writes the
    rows (:func:`_segments`), in 32 bits. A box has its centre rounded to a
    voxel, half widths ``ceil([max(radius, depth), radius, radius] / px)``, ``hi`` one past;
    each half width is widened by ``widen_A`` for the seam smoothing.

    :param stitched_rows: ``[n, 4]`` rows ``id, x, y, z`` (Å) of the stitched graph, voxel
        ``(0, 0, 0)`` at the origin.
    :param seams_z: z (Å) of each seam (:func:`find_seams`).
    :param only: ``[n]`` bool: only the ends at these rows; ``None`` takes every one.
    :return: ``[(lo, hi)]`` voxels ``z, y, x``, seam by seam; with ``by_seam`` a dict seam
        index -> its boxes.
    """
    rows = np.asarray(stitched_rows, dtype=float)
    seams = np.asarray(seams_z, dtype=float)
    out: dict[int, list] = {}
    if len(rows) and len(seams):
        kept, starts, stops = _segments(rows)
        half_A = np.array([max(radius_A, depth_A), radius_A, radius_A]) + widen_A
        half = np.ceil(half_A / px).astype(np.int64)
        for a, b in zip(starts, stops, strict=True):
            for row in (kept[a], kept[b - 1]):
                if only is not None and not only[row]:
                    continue
                xyz = rows[row, 1:4].astype(np.float32).astype(float)  # the vertex as written
                j = int(np.argmin(np.abs(xyz[2] - seams)))
                if abs(xyz[2] - seams[j]) > distance_A:
                    continue
                centre = np.round(xyz[::-1] / px).astype(np.int64)
                out.setdefault(j, []).append((centre - half, centre + half + 1))
    if by_seam:
        return dict(sorted(out.items()))
    return [box for j in sorted(out) for box in out[j]]


# --------------------------------------------------------------------------- #
# The plan and its size limit
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PlannedBox:
    """One full-resolution box to keep: ``kind`` 1 (every end), 2 (an end at a cut without a
    join), 3 (one with a possible join) or 4 (density footprint); ``group`` the section (kind 1)
    or the cut (kinds 2 and 3) it is dropped with; ``lo``, ``hi`` voxels of ``section``;
    ``label`` names the group in notes."""

    kind: int
    group: int
    section: int
    lo: tuple
    hi: tuple
    label: str = ""


@dataclass
class SharePlan:
    """The image pieces the export's taps keep, and their size in whole chunks.

    :param shapes: each section's shape as the export reads it (the ``full`` array's, at
        downscale 1).
    :param quarter_shapes: each section's ``quarter`` array shape (``(0, 0, 0)``: none).
    :param itemsize: bytes per voxel of the input's type.
    """

    names: list
    shapes: list
    quarter_shapes: list
    itemsize: int
    boxes: list
    quarter: bool

    def chunks(self) -> dict[int, set[tuple[int, int, int]]]:
        """The ``full`` chunks (``CHUNKS_FULL``) each section's boxes touch."""
        out: dict[int, set] = {}
        for b in self.boxes:
            touched = _box_chunks(self, b)
            if touched:
                out.setdefault(b.section, set()).update(touched)
        return out

    def chunk_bytes(self) -> int:
        """The bytes of one ``full`` chunk."""
        return int(np.prod(CHUNKS_FULL)) * self.itemsize

    def full_bytes(self) -> int:
        return sum(len(c) for c in self.chunks().values()) * self.chunk_bytes()

    def quarter_bytes(self) -> int:
        if not self.quarter:
            return 0
        per = int(np.prod(CHUNKS_PLANE)) * self.itemsize
        return sum(
            int(np.prod([-(-n // c) for n, c in zip(shape, CHUNKS_PLANE, strict=True)])) * per
            for shape in self.quarter_shapes
            if min(shape) > 0
        )

    def nbytes(self) -> int:
        return self.full_bytes() + self.quarter_bytes()


def _box_chunks(plan: SharePlan, b: PlannedBox) -> list[tuple[int, int, int]]:
    """The ``full`` chunks one box touches, clipped to its section's shape."""
    lo = np.maximum(np.asarray(b.lo, dtype=np.int64), 0)
    hi = np.minimum(np.asarray(b.hi, dtype=np.int64), plan.shapes[b.section])
    if np.any(hi <= lo):
        return []
    ranges = [
        range(int(a) // c, (int(z) - 1) // c + 1)
        for a, z, c in zip(lo, hi, CHUNKS_FULL, strict=True)
    ]
    return list(itertools.product(*ranges))


_DROPPED = {
    1: "every-end boxes of {label} left out: {reason}",
    2: "boxes of the ends without a join at {label} left out: {reason}",
    3: "boxes of the ends with a possible join at {label} left out: {reason}",
    4: "density footprints left out: {reason}",
}


def apply_budget(
    plan: SharePlan,
    fixed_bytes: int,
    budget: int,
    reason: str | None = None,
    over: str | None = None,
) -> tuple[SharePlan, list[str]]:
    """
    Drop pieces until ``fixed_bytes`` (what is never dropped) plus the plan fit ``budget``:
    the every-end boxes (kind 1) section by section, the most crowded first; then, cut by cut from
    the last, the boxes of the ends without a join (kind 2) and after all of those the ends with
    a possible join (kind 3); then the density footprints (kind 4); then ``quarter``. Still over:
    the plan stays, with a note that the upload form takes at most 10 GB a file (or ``over``).

    :param reason: why a piece is dropped, for its note (default: the budget).
    :return: the plan kept and one note per drop.
    """
    reason = reason or f"the bundle would pass its budget of {_gb(budget)} GB"
    crowd: dict[int, int] = {}
    for b in plan.boxes:
        if b.kind == 1:
            crowd[b.group] = crowd.get(b.group, 0) + 1
    steps: list[tuple[int | str, int | None]] = [
        (1, g) for g in sorted(crowd, key=lambda g: (-crowd[g], g))
    ]
    for kind in (2, 3):
        cuts = {b.group for b in plan.boxes if b.kind == kind}
        steps += [(kind, g) for g in sorted(cuts, reverse=True)]
    if any(b.kind == 4 for b in plan.boxes):
        steps.append((4, None))
    if plan.quarter:
        steps.append(("quarter", None))

    def step_of(b) -> tuple:
        return (b.kind, None if b.kind == 4 else b.group)

    # Each box's chunks once: how many kept steps touch each (section, chunk), and the chunks
    # of each step; a step dropped frees the chunks no other kept step touches.
    touched: dict[tuple, set] = {}
    for b in plan.boxes:
        touched.setdefault(step_of(b), set()).update((b.section, c) for c in _box_chunks(plan, b))
    users: dict[tuple, int] = {}
    for chunks in touched.values():
        for c in chunks:
            users[c] = users.get(c, 0) + 1
    n_chunks, per = len(users), plan.chunk_bytes()
    quarter_bytes = plan.quarter_bytes()
    quarter, gone = plan.quarter, set()
    notes: list[str] = []
    for kind, group in steps:
        if fixed_bytes + n_chunks * per + (quarter_bytes if quarter else 0) <= budget:
            break
        if kind == "quarter":
            quarter = False
            notes.append(f"quarter left out: {reason}")
            continue
        step = (kind, group)
        label = next(b.label for b in plan.boxes if step_of(b) == step)
        gone.add(step)
        for c in touched.get(step, ()):
            users[c] -= 1
            if users[c] == 0:
                n_chunks -= 1
        notes.append(_DROPPED[kind].format(label=label, reason=reason))
    plan = replace(plan, boxes=[b for b in plan.boxes if step_of(b) not in gone], quarter=quarter)
    total = fixed_bytes + n_chunks * per + (quarter_bytes if quarter else 0)  # plan.nbytes()
    if total > budget:
        notes.append(
            over
            or (
                f"the bundle is about {_gb(total)} GB, more than its budget of {_gb(budget)} GB; "
                f"the upload form takes at most {FORM_LIMIT_GB} GB a file"
            )
        )
    return plan, notes


def keep_to_share(plan: SharePlan) -> tuple[SharePlan, list[str]]:
    """The plan with full-resolution boxes of at most :data:`BOXES_SHARE` of the volumes, as the
    sharing terms say (:mod:`.terms`): dropped in :func:`apply_budget`'s order, one note each."""
    volume = plan.itemsize * sum(int(np.prod(s, dtype=np.int64)) for s in plan.shapes)
    boxes, notes = apply_budget(
        replace(plan, quarter=False),
        0,
        int(volume * BOXES_SHARE),
        f"the full-resolution boxes would hold more than {BOXES_SHARE:.0%} of the volume",
    )
    return replace(boxes, quarter=plan.quarter), notes


# --------------------------------------------------------------------------- #
# The taps on the export's reads
# --------------------------------------------------------------------------- #
def _round_to(values: np.ndarray, dtype) -> np.ndarray:
    """Means back to the input's type: integers rounded to the nearest (half to even)."""
    dt = np.dtype(dtype)
    if dt.kind in "iu":
        info = np.iinfo(dt)
        return np.clip(np.rint(values), info.min, info.max).astype(dt)
    return values.astype(dt)


def _in_order(seen: dict, section: str, k: int) -> bool:
    """True for the next slice of ``section``; False for one already passed (a read again);
    a slice past the next raises, as the tap could not fill what it skipped."""
    expected = seen.get(section, 0)
    if k < expected:
        return False
    if k > expected:
        raise ValueError(
            f"{section}: slice {k} came before slice {expected} (the export reads every slice "
            "in order)"
        )
    seen[section] = k + 1
    return True


class QuarterTap:
    """
    The ``quarter`` array of each section: the section averaged over blocks of 4 x 4 x 4
    voxels (at the edges, over the voxels there), rounded back to the input's type; chunks
    ``(1, 256, 256)``.

    The slices come in order from the export; one sum of each block row is held, so memory
    holds less than 4 slices of a section. At ``--downscale d`` (``d`` divides 4) the
    decimated slices are averaged over blocks of ``4 / d`` to the same quarter grid.

    :param sections: section name -> (shape as read, the input's type).
    """

    def __init__(self, writer, sections: dict, downscale: int = 1):
        d = int(downscale)
        if d < 1 or QUARTER % d:
            raise ValueError(f"the quarter grid needs a downscale dividing {QUARTER}, not {d}")
        self.writer = writer
        self.downscale = d
        self.factor = QUARTER // d
        self.sections = {
            str(name): (tuple(int(v) for v in shape), np.dtype(dt))
            for name, (shape, dt) in sections.items()
        }
        self.arrays: dict[str, object] = {}
        self.seconds = 0.0
        self._next: dict[str, int] = {}
        self._sum: dict[str, np.ndarray] = {}
        self._planes: dict[str, int] = {}

    def _array(self, section: str):
        if section not in self.arrays:
            shape, dtype = self.sections[section]
            f = self.factor
            self.arrays[section] = self.writer.array(
                f"volumes/{section}/quarter",
                tuple(-(-n // f) for n in shape),
                CHUNKS_PLANE,
                dtype,
                {
                    "kind": "quarter",
                    "section": section,
                    "block": QUARTER,
                    "from_downscale": self.downscale,
                },
            )
        return self.arrays[section]

    def planes(self, section, downscale, ks, planes) -> None:
        if section not in self.sections or int(downscale) != self.downscale:
            return
        t = time.perf_counter()
        try:
            (nz, ny, nx), _ = self.sections[section]
            f = self.factor
            qy, qx = -(-ny // f), -(-nx // f)
            for k, plane in zip(ks, planes, strict=True):
                if not _in_order(self._next, section, int(k)):
                    continue
                p = np.zeros((qy * f, qx * f))
                p[:ny, :nx] = plane
                row = p.reshape(qy, f, qx, f).sum(axis=(1, 3))
                held = self._sum.get(section)
                self._sum[section] = row if held is None else held + row
                self._planes[section] = self._planes.get(section, 0) + 1
                if (int(k) + 1) % f == 0 or int(k) == nz - 1:
                    self._flush(section, int(k) // f)
        finally:
            self.seconds += time.perf_counter() - t

    def _flush(self, section: str, iz: int) -> None:
        (_, ny, nx), dtype = self.sections[section]
        f = self.factor
        cy = np.minimum(f, ny - f * np.arange(-(-ny // f)))
        cx = np.minimum(f, nx - f * np.arange(-(-nx // f)))
        mean = self._sum.pop(section) / (self._planes.pop(section) * cy[:, None] * cx[None, :])
        self._array(section).write_region((iz, 0, 0), _round_to(mean, dtype)[None])

    def finish(self) -> None:
        """A section the export left before its last slice keeps the block rows complete; each
        section that did not get all its slices (or none) is named in a note."""
        for section, ((nz, _, _), _) in self.sections.items():
            self._sum.pop(section, None)
            self._planes.pop(section, None)
            seen = self._next.get(section, 0)
            if seen == 0:
                self.writer.note(f"quarter of {section}: the export read none of its slices")
            elif seen < nz:
                self.writer.note(f"quarter of {section}: the export stopped after slice {seen - 1}")


class FullTap:
    """
    The ``full`` array of each section: the planned chunks (``(16, 64, 64)``) cut from the
    full-resolution slices the export reads. A chunk is written when its last slice has
    passed (a section's last chunks, partial in z, at its last slice), padded with 0 past the
    section's edges; only the chunks in progress are held, at most 16 slices of each.

    :param chunks_by_section: section name -> chunk indices ``(iz, iy, ix)`` to keep.
    :param shapes: section name -> full-resolution shape.
    :param dtype: the input's type.
    """

    def __init__(self, writer, chunks_by_section: dict, shapes: dict, dtype):
        self.writer = writer
        self.dtype = np.dtype(dtype)
        self.shapes = {str(s): tuple(int(v) for v in shapes[s]) for s in chunks_by_section}
        self._rows: dict[str, dict[int, list[tuple[int, int]]]] = {}
        for s, chunks in chunks_by_section.items():
            rows: dict[int, list] = {}
            for iz, iy, ix in chunks:
                rows.setdefault(int(iz), []).append((int(iy), int(ix)))
            self._rows[str(s)] = {iz: sorted(v) for iz, v in rows.items()}
        self.arrays: dict[str, object] = {}
        self.seconds = 0.0
        self._next: dict[str, int] = {}
        self._held: dict[str, tuple[int, dict]] = {}

    @property
    def held_bytes(self) -> int:
        return sum(b.nbytes for _, bufs in self._held.values() for b in bufs.values())

    def _array(self, section: str):
        if section not in self.arrays:
            self.arrays[section] = self.writer.array(
                f"volumes/{section}/full",
                self.shapes[section],
                CHUNKS_FULL,
                self.dtype,
                {"kind": "full", "section": section},
            )
        return self.arrays[section]

    def planes(self, section, downscale, ks, planes) -> None:
        if int(downscale) != 1 or section not in self._rows:
            return
        t = time.perf_counter()
        try:
            nz = self.shapes[section][0]
            cz, cy, cx = CHUNKS_FULL
            rows = self._rows[section]
            arr = self._array(section)
            for k, plane in zip(ks, planes, strict=True):
                k = int(k)
                if not _in_order(self._next, section, k):
                    continue
                iz = k // cz
                wanted = rows.get(iz)
                if not wanted:
                    continue
                held = self._held.get(section)
                if held is None or held[0] != iz:
                    held = (iz, {c: np.zeros(CHUNKS_FULL, self.dtype) for c in wanted})
                    self._held[section] = held
                for (iy, ix), buf in held[1].items():
                    part = plane[iy * cy : (iy + 1) * cy, ix * cx : (ix + 1) * cx]
                    buf[k - iz * cz, : part.shape[0], : part.shape[1]] = part
                if k == min((iz + 1) * cz, nz) - 1:  # the row's last slice
                    for (iy, ix), buf in held[1].items():
                        arr.write_chunk((iz, iy, ix), buf)
                    del self._held[section]
        finally:
            self.seconds += time.perf_counter() - t

    def finish(self) -> None:
        """Planned chunks whose slices did not all come (the export stopped, or never read the
        section) are left out, each section's with a note."""
        cz = CHUNKS_FULL[0]
        for section, rows in self._rows.items():
            seen = self._next.get(section, 0)
            nz = self.shapes[section][0]
            missing = sorted(iz for iz in rows if min((iz + 1) * cz, nz) > seen)
            if not missing:
                continue
            n = sum(len(rows[iz]) for iz in missing)
            if seen == 0:
                self.writer.note(
                    f"full of {section}: {n} planned chunk(s) left out, the export read none of "
                    "its slices"
                )
            else:
                self.writer.note(
                    f"full of {section}: {n} planned chunk(s) in chunk row(s) "
                    f"{', '.join(map(str, missing))} left out, the export stopped after slice "
                    f"{seen - 1}"
                )
        self._held.clear()


# --------------------------------------------------------------------------- #
# The export's hooks
# --------------------------------------------------------------------------- #
class ShareHooks:
    """
    What the export calls for the case bundle (through its own guard: an exception turns
    sharing off with the recorder's one warning and aborts the bundle).

    :param writer: the :class:`~pandorica.share.bundle.BundleWriter`.
    :param recorder: the run's :class:`ReadRecorder`; its sections are named as the
        dataset's, so the taps find them.
    :param warn: receives the notes of pieces dropped for the size limit (default the
        recorder's ``warn``).

    ``planned`` is the plan after the size limit; ``seconds`` the time spent in the hooks and
    the taps.
    """

    def __init__(self, writer, recorder: ReadRecorder, warn=None):
        self.writer = writer
        self.recorder = recorder
        self._warn = warn if warn is not None else recorder.warn
        self.planned: SharePlan | None = None
        self.geometry: ExportGeometry | None = None
        self.seconds = 0.0
        self._density: set[tuple] = set()
        self._density_list: list[dict] = []

    @property
    def enabled(self) -> bool:
        return not self.recorder.failed

    @property
    def warned(self) -> bool:
        """The one warning was given: sharing is off."""
        return self.recorder.failed

    def fail(self, error: BaseException) -> None:
        self.recorder.fail(error)

    def plan(
        self,
        merged_rows,
        section_of_row,
        geometry,
        density_boxes,
        section_coords=None,
        possible_ends=None,
    ):
        """
        Before the export writes the volume: keep its geometry, plan the full-resolution
        boxes, fit them to the size limit and the free space, and put the taps on the reads.

        :param merged_rows: ``[n, 4]`` stitched rows (Å), the chains before the end steps.
        :param section_of_row: the section of each row.
        :param geometry: the :class:`ExportGeometry`.
        :param density_boxes: the boxes ``(lo, hi)`` of the stitched volume the density step
            will read.
        :param section_coords: each section's ``[n, 4]`` rows in its own frame (kind 1).
        :param possible_ends: ``[n]`` bool, the rows of ``merged_rows`` that are an end of a
            possible join (kind 3); ``None``: none is.
        """
        from pandorica.share.bundle import BUNDLE_BUDGET_BYTES

        w = self.writer
        self.geometry = geometry
        geometry.save(w)
        d = geometry.downscale
        names = geometry.names
        n = len(names)
        shapes = [(geometry.n_slices[i], *geometry.section_hw[i]) for i in range(n)]
        quarter = QUARTER % d == 0
        f = QUARTER // d if quarter else 1
        quarter_shapes = [
            tuple(-(-v // f) for v in shape) if shape[0] else (0, 0, 0) for shape in shapes
        ]
        if not quarter:
            w.note(f"quarter left out: the run used --downscale {d}, which does not divide 4")
        elif d != 1:
            w.note(f"quarter averaged from the slices the export read at --downscale {d}")
        if d == 1:
            boxes = self._boxes(
                merged_rows, section_of_row, geometry, density_boxes, section_coords, possible_ends
            )
        else:
            boxes = []
            w.note(f"full-resolution boxes left out: the run used --downscale {d}")
        plan = SharePlan(
            list(names), shapes, quarter_shapes, np.dtype(geometry.dtype).itemsize, boxes, quarter
        )
        stitched = (geometry.full_z, geometry.hc, geometry.wc)
        density_bytes = plan.itemsize * sum(
            int(np.prod(np.clip(np.minimum(hi, stitched) - np.maximum(lo, 0), 0, None)))
            for lo, hi in density_boxes
        )
        plan, as_promised = keep_to_share(plan)
        for note in as_promised:  # as the terms say: nothing the user has to look at
            w.note(note)
        plan, notes = apply_budget(plan, w.nbytes + density_bytes, BUNDLE_BUDGET_BYTES)
        volume_bytes = int(np.prod(stitched, dtype=np.int64)) * np.dtype(geometry.dtype).itemsize
        plan, more = self._fit_free_space(plan, volume_bytes, density_bytes)
        if plan is None:  # sharing is off: no room even for what cannot be left out
            return
        notes += more
        for note in notes:
            w.note(note)
            self._warn(note)
        self.planned = plan
        w.manifest["full_boxes"] = {
            name: sum(1 for b in plan.boxes if b.kind == kind)
            for kind, name in (
                (1, "every_end"),
                (2, "seam_ends"),
                (3, "possible_ends"),
                (4, "density"),
            )
        }
        taps: list = []
        if plan.quarter:
            imaged = {names[i]: (shapes[i], geometry.dtype) for i in range(n) if shapes[i][0]}
            taps.append(QuarterTap(w, imaged, downscale=d))
        chunks = plan.chunks()
        if chunks:
            taps.append(
                FullTap(
                    w,
                    {names[i]: c for i, c in chunks.items()},
                    {names[i]: shapes[i] for i in chunks},
                    geometry.dtype,
                )
            )
        self.recorder.taps = taps

    def _fit_free_space(self, plan: SharePlan, volume_bytes: int, kept_bytes: int):
        """
        Fit the plan to the output drive's free space, which must hold the stitched volume
        still to be written, the bundle's pieces and :data:`FREE_SPACE_SPARE_BYTES` (for the
        graphs, the record and the pieces too small to plan, such as the Amira copy of an
        IMOD graph). The pieces drop in :func:`apply_budget`'s order. When the volume alone
        does not fit, every piece is dropped with one note: the run may fail on its own, and
        the bundle then holds what cannot be left out. When even that does not fit, sharing
        turns off with its one warning, so it never fills the drive.

        :param kept_bytes: the pieces that cannot be left out (the density step's blocks).
        :return: ``(plan, notes)``; ``(None, [])`` when sharing turned off.
        """
        free = shutil.disk_usage(self.writer.path.parent).free
        spare = FREE_SPACE_SPARE_BYTES
        if free >= volume_bytes + kept_bytes + spare + plan.nbytes():
            return plan, []
        where = f"only {_gb(free)} GB free on the output drive"
        if free < volume_bytes:
            if free < kept_bytes + spare:
                self.fail(
                    OSError(
                        f"{where}, less than the stitched volume needs ({_gb(volume_bytes)} GB) "
                        f"and too little for the pieces of the bundle that cannot be left out "
                        f"({_gb(kept_bytes)} GB) and {_gb(spare)} GB to spare"
                    )
                )
                return None, []
            had = plan.boxes or plan.quarter
            plan = replace(plan, boxes=[], quarter=False)
            note = (
                "every image piece left out (every-end, seam-end and density boxes, quarter): "
                f"{where}, less than the stitched volume needs ({_gb(volume_bytes)} GB)"
            )
            return plan, [note] if had else []
        reason = f"{where} for the stitched volume ({_gb(volume_bytes)} GB) and the bundle"
        plan, notes = apply_budget(plan, volume_bytes + kept_bytes + spare, free, reason)
        if free < volume_bytes + kept_bytes + spare + plan.nbytes():
            self.fail(
                OSError(
                    f"{where}: not enough for the stitched volume ({_gb(volume_bytes)} GB), the "
                    f"pieces of the bundle that cannot be left out ({_gb(kept_bytes)} GB) and "
                    f"{_gb(spare)} GB to spare"
                )
            )
            return None, []
        return plan, notes

    @staticmethod
    def _boxes(
        merged_rows, section_of_row, geometry, density_boxes, section_coords, possible_ends
    ) -> list:
        names, px = geometry.names, geometry.px
        boxes: list[PlannedBox] = []
        for i, coords in enumerate(section_coords or []):
            nz = geometry.n_slices[i]
            if not nz or coords is None or not len(coords):
                continue
            # The export puts a section's pixel (x, y) at its graph's (x, y) / px: only z has
            # an origin.
            oz = geometry.z_origin[i]
            for lo, hi in end_boxes(coords, oz, oz + (nz - 1) * px, px, (0.0, 0.0, oz)):
                boxes.append(
                    PlannedBox(1, i, i, tuple(map(int, lo)), tuple(map(int, hi)), names[i])
                )
        seams = find_seams(merged_rows, section_of_row)
        possible = np.zeros(len(merged_rows), dtype=bool)
        if possible_ends is not None:
            possible |= np.asarray(possible_ends, dtype=bool)
        for kind, ends in ((2, ~possible), (3, possible)):
            found = seam_end_boxes(
                merged_rows, [z for z, _, _ in seams], px, by_seam=True, only=ends
            )
            for j, seam_boxes in found.items():
                _, a, b = seams[j]
                label = f"the cut between {names[a]} and {names[b]}"
                for lo, hi in seam_boxes:
                    for i, slo, shi in source_footprint(geometry, lo, hi):
                        boxes.append(PlannedBox(kind, j, i, slo, shi, label))
        for lo, hi in density_boxes:
            for i, slo, shi in source_footprint(geometry, lo, hi):
                boxes.append(PlannedBox(4, 0, i, slo, shi, "the density step"))
        return boxes

    def reading_export(self, on: bool) -> None:
        """The export starts (``True``) or ends (``False``) reading the sections to write the
        volume: their slices go to the taps, not to ``read_d<d>``."""
        rec = self.recorder
        if on:
            rec.phase = "export"
            return
        rec.phase = "image"
        taps, rec.taps = rec.taps, []
        for tap in taps:
            tap.finish()
            self.seconds += tap.seconds

    def keep_density(self, lo, block) -> None:
        """A block the density step read (``KeptCrops.crop``, kept or read back), keyed by its
        clipped box: ``stitched/density/<n>.npy``, listed in the manifest."""
        block = np.asarray(block)
        lo = tuple(int(v) for v in np.asarray(lo).ravel())
        key = (lo, tuple(block.shape))
        if key in self._density:
            return
        buf = io.BytesIO()
        np.save(buf, np.ascontiguousarray(block), allow_pickle=False)
        name = f"stitched/density/{len(self._density_list):05d}.npy"
        _add(self.writer, name, buf.getvalue(), "density")
        self._density.add(key)
        self._density_list.append({"name": name, "lo": list(lo), "shape": list(block.shape)})
        self.writer.manifest["density_blocks"] = self._density_list

    def keep_amira_graph(self, graph) -> None:
        """For an IMOD stack: ``run/stitched_spatialGraph.am``, the stitched graph written by the
        export's Amira writer as it would write it (``SectionIdx`` and the other fields)."""
        from pandorica.io.amira import write_spatial_graph

        with tempfile.TemporaryDirectory(prefix="pandorica-share-") as tmp:
            path = os.path.join(tmp, "stitched_spatialGraph.am")
            write_spatial_graph(path, graph, binary=True)
            self.writer.add_file("run/stitched_spatialGraph.am", path)
