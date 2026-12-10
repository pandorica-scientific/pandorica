# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
IMOD binary models (``.mod``): reading, writing, and placing their points in the stitcher's
frame.

The layout follows IMOD's ``binspec`` (Version 1, Revision 2; IMOD 5.1): big-endian; an
8-byte ID ``IMODV1.2``; a 232-byte model header; then chunks, each starting with a 4-byte
ID. ``OBJT`` (176 bytes), ``CONT`` (16 bytes plus 12 bytes per point) and ``MESH``
(16 bytes plus vertices and indices) carry no size field; every other chunk is followed by
its size and can be skipped; ``IEOF`` ends the file. ``MINX`` (72 bytes) records the image
the model was last saved on.

Model coordinates are image index coordinates of the volume the model was drawn on: X and Y
run from 0 to N (pixel ``i`` spans ``[i, i + 1)``), Z from -0.5 to N - 0.5 (slice ``k`` at
``z = k``) when header flag bit 10 is set.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from os import path as _osp
from typing import List, Optional, Tuple

import numpy as np

from pandorica.io._raw import f32

_HEADER = struct.Struct(">128s3iiI4i3f3f3iiifii3f")  # 232 bytes
_OBJT = struct.Struct(">64s16IiIii3fi8Bii")  # 176 bytes
_CONT = struct.Struct(">iIii")  # 16 bytes
_MESH = struct.Struct(">iiIhh")  # 16 bytes
_MINX = struct.Struct(">18f")  # 72 bytes

# Model header flag bits (numbered from 0).
FLAG_Z_FROM_MINUS_HALF = 1 << 10
FLAG_TILT_OK = 1 << 15
FLAG_FLIPPED = 1 << 16
# Object and contour flag bits.
OBJ_OPEN = 1 << 3
OBJ_SCATTERED = 1 << 9
CONT_WILD = 1 << 4


class ImodFormatError(ValueError):
    """An IMOD model that cannot be read, or cannot be placed on its volume correctly."""


@dataclass
class ImodContour:
    points: np.ndarray  # [P, 3] model coordinates (x, y, z)
    flags: int = 0


@dataclass
class ImodObject:
    name: str
    flags: int
    contours: List[ImodContour] = field(default_factory=list)

    @property
    def is_open(self) -> bool:
        return bool(self.flags & OBJ_OPEN)

    @property
    def is_scattered(self) -> bool:
        return bool(self.flags & OBJ_SCATTERED)

    @property
    def kind(self) -> str:
        return "scattered" if self.is_scattered else ("open" if self.is_open else "closed")


@dataclass
class ImodMinx:
    """Model-to-image transformation (``MINX``): old and current scale, translation and
    rotation, each ``(x, y, z)``. Scale is the image's pixel spacing, translation its origin
    (IMOD's sign), rotation its tilt angles (degrees)."""

    oscale: np.ndarray
    otrans: np.ndarray
    orot: np.ndarray
    cscale: np.ndarray
    ctrans: np.ndarray
    crot: np.ndarray


@dataclass
class ImodModel:
    name: str
    xmax: int
    ymax: int
    zmax: int
    flags: int
    pixsize: float
    units: int
    objects: List[ImodObject]
    minx: Optional[ImodMinx] = None
    source: str = ""  # the file name it was read from, for messages


def _text(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("latin-1").strip()


class _Reader:
    def __init__(self, data: bytes, name: str):
        self.data, self.pos, self.name = data, 0, name

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise ImodFormatError(f"{self.name}: the file ends inside a chunk (damaged or cut)")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out


def read_imod_model(path: str) -> ImodModel:
    """Read an IMOD binary model.

    :raises ImodFormatError: not an ``IMODV1.2`` file, a file that ends before ``IEOF``, or
        a contour or mesh before its object.
    """
    name = _osp.basename(path)
    with open(path, "rb") as f:
        r = _Reader(f.read(), name)
    if r.data[:8] != b"IMODV1.2":
        raise ImodFormatError(f"{name}: not an IMOD binary model (expected 'IMODV1.2')")
    r.pos = 8
    h = _HEADER.unpack(r.take(_HEADER.size))
    model = ImodModel(
        name=_text(h[0]),
        xmax=h[1],
        ymax=h[2],
        zmax=h[3],
        flags=h[5],
        pixsize=f32(h[21]),
        units=h[22],
        objects=[],
        source=name,
    )
    n_objects = h[4]
    while True:
        cid = r.take(4)
        if cid == b"IEOF":
            break
        if cid == b"OBJT":
            o = _OBJT.unpack(r.take(_OBJT.size))
            model.objects.append(ImodObject(name=_text(o[0]), flags=o[18]))
        elif cid == b"CONT":
            psize, cflags, _time, _surf = _CONT.unpack(r.take(_CONT.size))
            pts = np.frombuffer(r.take(12 * max(psize, 0)), dtype=">f4").reshape(-1, 3)
            if not model.objects:
                raise ImodFormatError(f"{name}: a contour before any object")
            model.objects[-1].contours.append(ImodContour(pts.astype(np.float64), cflags))
        elif cid == b"MESH":
            vsize, lsize, _flag, _t, _s = _MESH.unpack(r.take(_MESH.size))
            r.take(12 * max(vsize, 0) + 4 * max(lsize, 0))
        else:
            (size,) = struct.unpack(">i", r.take(4))
            body = r.take(max(size, 0))
            if cid == b"MINX" and size == _MINX.size:
                v = np.array([f32(x) for x in _MINX.unpack(body)]).reshape(6, 3)
                model.minx = ImodMinx(*v)
    if len(model.objects) != n_objects:
        raise ImodFormatError(
            f"{name}: header says {n_objects} objects, the file holds {len(model.objects)}"
        )
    return model


def write_imod_model(
    p: str,
    coords_A: np.ndarray,
    pixel_size_A: float,
    size_xyz: Tuple[int, int, int],
    *,
    name: str = "microtubules",
) -> None:
    """Write ``[N, 4]`` ``[id, x, y, z]`` points (Å) as an IMOD model of open contours.

    One object of open contours, one contour per id, in the order the ids first appear;
    rows of one id must be contiguous and ordered along the filament. Points go into the
    pixel frame of the volume they belong to: ``x / px + 0.5``, ``y / px + 0.5``,
    ``z / px``, so 3dmod shows them on the voxels they were on. The header gives the pixel
    size in Å and the volume size ``size_xyz`` = ``(nx, ny, nz)``; ``MINX`` records an image
    with that spacing, origin 0 and no rotation.
    """
    px = float(pixel_size_A)
    c = np.asarray(coords_A, dtype=float)
    ids, first = np.unique(c[:, 0], return_index=True) if len(c) else ([], [])
    contours = []
    for cid in np.asarray(ids)[np.argsort(first)]:
        sel = c[c[:, 0] == cid, 1:4]
        contours.append(
            np.column_stack([sel[:, 0] / px + 0.5, sel[:, 1] / px + 0.5, sel[:, 2] / px])
        )
    # The header flags of a model IMOD's point2model writes (bits 9-13 and 15, see
    # tests/data/imod/on_full.mod), less bit 11. IMOD's imodinfo and model2point read the
    # result (tests/test_io_imod.py).
    flags = (1 << 9) | FLAG_Z_FROM_MINUS_HALF | (1 << 12) | (1 << 13) | FLAG_TILT_OK
    nx, ny, nz = (int(v) for v in size_xyz)
    out = bytearray(b"IMODV1.2")
    out += _HEADER.pack(
        b"pandorica stitched model".ljust(128, b"\0"),
        nx,
        ny,
        nz,
        1,
        flags,
        1,  # drawmode
        1,  # mousemode
        0,  # blacklevel
        255,  # whitelevel
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
        0,  # current object, contour, point
        0,
        0,
        3,  # res
        128,  # thresh
        px,
        -10,  # units: Å
        0,
        0.0,
        0.0,
        0.0,
    )
    out += b"OBJT" + _OBJT.pack(
        name.encode("latin-1")[:63].ljust(64, b"\0"),
        *([0] * 16),
        len(contours),
        OBJ_OPEN,
        0,  # axis
        1,  # drawmode
        0.0,
        1.0,
        0.0,  # green
        0,  # pdrawsize
        1,  # symbol
        3,  # symsize
        1,  # linewidth2
        1,  # linewidth
        0,
        0,
        0,
        0,
        0,  # meshsize
        0,  # surfsize
    )
    for pts in contours:
        out += b"CONT" + _CONT.pack(len(pts), CONT_WILD, 0, 0)
        out += np.ascontiguousarray(pts, dtype=">f4").tobytes()
    s3 = [px, px, px]
    out += b"MINX" + struct.pack(">i", _MINX.size)
    out += _MINX.pack(*s3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, *s3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    out += b"IEOF"
    with open(p, "wb") as f:
        f.write(bytes(out))


# --------------------------------------------------------------------------- #
# the stitcher's frame
# --------------------------------------------------------------------------- #
UNIT_TO_A = {-12: 0.01, -10: 1.0, -9: 10.0, -6: 1e4, -3: 1e7, -2: 1e8, 1: 1e10, 3: 1e13}

_FIX = "convert it with IMOD: `imodtrans -i {vol} {mod} converted.mod`, then use converted.mod"


def index_from_model(points: np.ndarray) -> np.ndarray:
    """Voxel-centre indices ``(x, y, z)`` of model points: ``x - 0.5``, ``y - 0.5``, ``z``.

    In a model, pixel ``i`` spans ``[i, i + 1)`` in X and Y, and slice ``k`` sits at
    ``z = k`` (checked against IMOD's own painting of points, ``imodmop``).
    """
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    return p - np.array([0.5, 0.5, 0.0])


def _object_list(model: ImodModel) -> str:
    return "; ".join(
        f"{i} '{o.name}' ({o.kind}, {len(o.contours)} contours)"
        for i, o in enumerate(model.objects, start=1)
    )


def microtubule_contours(model: ImodModel, objects=None) -> List[np.ndarray]:
    """The model-coordinate points of each microtubule: one contour of an open, not
    scattered object with at least two points.

    :param objects: object numbers to read (from 1, as 3dmod shows them); ``None`` reads
        every open object.
    :raises ImodFormatError: an object number the model does not have.
    """
    if objects is None:
        chosen = model.objects
    else:
        missing = [k for k in objects if not 1 <= int(k) <= len(model.objects)]
        if missing:
            raise ImodFormatError(
                f"{model.source or model.name or 'model'}: no object "
                f"{', '.join(map(str, missing))}; "
                f"the model has: {_object_list(model) or 'no objects'}"
            )
        chosen = [model.objects[int(k) - 1] for k in objects]
    return [
        c.points
        for o in chosen
        if o.is_open and not o.is_scattered
        for c in o.contours
        if len(c.points) >= 2
    ]


def model_points_A(model: ImodModel, pixel_size_A: float, objects=None) -> np.ndarray:
    """``[N, 4]`` ``[id, x, y, z]`` points in Å: voxel-centre index × ``pixel_size_A``.

    Ids count microtubules from 0 in contour order (see :func:`microtubule_contours`).
    """
    rows = [
        np.column_stack([np.full(len(pts), k, float), index_from_model(pts) * pixel_size_A])
        for k, pts in enumerate(microtubule_contours(model, objects))
    ]
    return np.vstack(rows) if rows else np.empty((0, 4))


def model_pixel_size_A(model: ImodModel) -> Optional[float]:
    """The pixel size a model records, in Å: the header's ``pixsize`` in its ``units`` when
    those are not pixels, else the ``MINX`` spacing in X. ``None`` when it is missing or a
    placeholder (IMOD writes 1.0 for an image without calibration)."""
    from pandorica.io._raw import is_placeholder

    px = None
    if model.units != 0 and model.units in UNIT_TO_A:
        px = model.pixsize * UNIT_TO_A[model.units]
    elif model.minx is not None:
        px = float(model.minx.cscale[0])
    return None if is_placeholder(px) else float(px)


def check_model_frame(model: ImodModel, model_path: str, fix: Optional[str] = None) -> None:
    """Refuse a model whose points are not stored in its image's index frame: the old Z
    convention (header flag bit 10 missing) or the Y/Z-flipped view (flag bit 16).

    :param fix: what to tell the user for a flipped model; default the ``imodtrans`` command
        that stores it unflipped.
    :raises ImodFormatError: naming the file and the fix.
    """
    mod = _osp.basename(model_path)
    if not model.flags & FLAG_Z_FROM_MINUS_HALF:
        raise ImodFormatError(
            f"{mod}: an IMOD model in the old Z convention (header flag bit 10 not set); "
            "open it in 3dmod and save it again"
        )
    if model.flags & FLAG_FLIPPED:
        raise ImodFormatError(
            f"{mod}: the model was saved on a Y/Z-flipped view of its volume; "
            + (fix or f"store it unflipped with IMOD: `imodtrans -Y -T {model_path} unflipped.mod`")
        )


def check_model_on_volume(
    model: ImodModel, vol, model_path: str, volume_path: str, objects=None
) -> List[str]:
    """Check that ``model`` was drawn on ``vol`` (an MRC or TIFF volume) as it is stored.

    The stitcher does not convert models between image frames; IMOD does
    (``imodtrans -i``). The model is refused when its Z convention is the old one (header
    flag bit 10 missing), when it was saved in the Y/Z-flipped view, when its ``MINX``
    record shows another image than ``vol`` (a subvolume offset of more than 0.01 voxel, a
    rotation more than 0.01° from the volume's tilt angles, or a pixel spacing more than 1%
    off, unless either spacing is a placeholder), or when any microtubule point lies more
    than one voxel outside the volume in X or Y, or beyond a Z face by more than a quarter of
    the volume's thickness (points beyond a Z face by less are kept, with a note).

    :param vol: the volume, with ``dims``, ``spacing``, ``imod_origin`` and ``tilt_angles``.
    :return: notes for the log.
    :raises ImodFormatError: naming the files and, where IMOD can convert the model, the
        ``imodtrans`` command.
    """
    from pandorica.io._raw import is_placeholder

    mod, img = _osp.basename(model_path), _osp.basename(volume_path)
    fix = _FIX.format(vol=volume_path, mod=model_path)
    notes: List[str] = []
    check_model_frame(model, model_path, f"to use it with {img}, {fix}")
    mx = model.minx
    if mx is not None:
        ms, vs = float(mx.cscale[0]), float(vol.spacing[0])
        if not (is_placeholder(ms) or is_placeholder(vs)) and abs(ms - vs) > 0.01 * vs:
            raise ImodFormatError(
                f"{mod} was drawn on an image with {ms:g} Å pixels, {img} has {vs:g} Å pixels "
                f"(binned or scaled copy?); {fix}"
            )
        if model.flags & FLAG_TILT_OK:
            if np.any(np.abs(mx.crot - np.asarray(vol.tilt_angles, float)) > 0.01):
                raise ImodFormatError(
                    f"{mod} was drawn on a volume rotated by {np.round(mx.crot, 2).tolist()}°, "
                    f"{img} is rotated by {list(vol.tilt_angles)}°; {fix}"
                )
        else:
            notes.append(f"{mod}: the model does not record tilt angles; rotation not compared")
        scale = np.where(np.abs(mx.cscale) > 0, mx.cscale, 1.0)
        start = (np.asarray(vol.imod_origin, float) - mx.ctrans) / scale
        if np.any(np.abs(start) > 0.01):
            raise ImodFormatError(
                f"{mod} was drawn on another part of the image than {img} (offset "
                f"{np.round(start, 2).tolist()} voxels in x, y, z); {fix}"
            )
    pts = microtubule_contours(model, objects)
    if pts:
        from pandorica.io.volume import points_outside

        nz, ny, nx = vol.dims
        n_out, n_beyond, over = points_outside(index_from_model(np.vstack(pts)), vol.dims)
        n_all = sum(len(p) for p in pts)
        if n_out:
            raise ImodFormatError(
                f"{mod}: {n_out} of {n_all} points lie outside {img} ({nx} x {ny} x {nz}); "
                f"was the model drawn on another image? {fix}"
            )
        if n_beyond:
            notes.append(
                f"{mod}: {n_beyond} of {n_all} points lie beyond the Z faces of {img} "
                f"(up to {over:.1f} slices); kept"
            )
    return notes
