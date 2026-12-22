# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
MRC volumes (``.mrc``, ``.rec``): a slab-by-slab reader and a streamed writer.

Conventions follow IMOD's description of the format (``mrc_format.txt``, IMOD 5.1). The
reader started as a port of tardis_em's ``load_mrc_file`` and fixes what that reader got
wrong: the data start at byte ``1024 + next`` (the extended header's length), not at the end
of the file; the byte order comes from the machine stamp; the pixel spacing is
``cell / grid`` (``xlen / mx``), not ``xlen / nx``; the axis order is read, not guessed;
IMOD's signed-byte flag decides how 8-bit data are read; and every damaged or unsupported
file stops with an error instead of being read as far as it goes.

A volume is placed in its index frame (voxel ``i`` at ``i × pixel size``, origin 0). The
header origin is kept, in IMOD's sign, only to check IMOD models drawn on the volume.
"""

from __future__ import annotations

import struct
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from os import path as _osp

import numpy as np

from pandorica.io._raw import PartialFileWriter, RawVolume, copy_slab_files, f32, is_placeholder

IMOD_STAMP = 1146047817  # "IMOD" stamp at byte 152: the file was written by IMOD

# Data modes read, as stored types (byte order added from the header).
_MODE_TYPES = {0: "u1", 1: "i2", 2: "f4", 6: "u2", 12: "f2"}
_REFUSED_MODES = {
    3: "complex 16-bit integers",
    4: "complex 32-bit floats",
    16: "colour (RGB)",
    101: "packed 4-bit",
}
_KNOWN_MODES = set(_MODE_TYPES) | set(_REFUSED_MODES)


class MrcFormatError(ValueError):
    """An MRC file that cannot be read correctly."""


@dataclass(frozen=True)
class MrcHeader:
    """The MRC header fields the reader uses (byte offsets in ``mrc_format.txt``)."""

    nx: int
    ny: int
    nz: int
    mode: int
    mx: int
    my: int
    mz: int
    cell: tuple[float, float, float]
    axes: tuple[int, int, int]
    amin: float
    amax: float
    amean: float
    next: int
    ext_type: bytes
    nversion: int
    imod_stamp: int
    imod_flags: int
    tilt_current: tuple[float, float, float]
    origin_stored: tuple[float, float, float]
    byte_order: str


def _fields(raw: bytes, bo: str) -> dict:
    nx, ny, nz, mode = struct.unpack_from(bo + "4i", raw, 0)
    mx, my, mz = struct.unpack_from(bo + "3i", raw, 28)
    cell = struct.unpack_from(bo + "3f", raw, 40)
    axes = struct.unpack_from(bo + "3i", raw, 64)
    amin, amax, amean = struct.unpack_from(bo + "3f", raw, 76)
    (nxt,) = struct.unpack_from(bo + "i", raw, 92)
    (nversion,) = struct.unpack_from(bo + "i", raw, 108)
    imod_stamp, imod_flags = struct.unpack_from(bo + "2i", raw, 152)
    tilt = struct.unpack_from(bo + "3f", raw, 184)
    if raw[208:212] == b"MAP ":
        origin = struct.unpack_from(bo + "3f", raw, 196)
    else:  # old-style header: zorg, xorg, yorg at 208, 212, 216
        zorg, xorg, yorg = struct.unpack_from(bo + "3f", raw, 208)
        origin = (xorg, yorg, zorg)
    return {
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "mode": mode,
        "mx": mx,
        "my": my,
        "mz": mz,
        "cell": tuple(f32(c) for c in cell),
        "axes": tuple(axes),
        "amin": float(amin),
        "amax": float(amax),
        "amean": float(amean),
        "next": nxt,
        "ext_type": bytes(raw[104:108]),
        "nversion": nversion,
        "imod_stamp": imod_stamp,
        "imod_flags": imod_flags,
        "tilt_current": tuple(f32(t) for t in tilt),
        "origin_stored": tuple(f32(o) for o in origin),
        "byte_order": bo,
    }


def _plausible(f: dict, size: int) -> bool:
    """Do the sizes and mode read in one byte order make sense for a file of ``size`` bytes?"""
    if f["mode"] not in _KNOWN_MODES or min(f["nx"], f["ny"], f["nz"]) <= 0 or f["next"] < 0:
        return False
    return 1024 + f["next"] <= size


_ITEM_BYTES = {0: 1, 1: 2, 2: 4, 3: 4, 4: 8, 6: 2, 12: 2, 16: 3}


def _data_fits(f: dict, size: int) -> bool:
    """Does the data block the header describes fit a file of ``size`` bytes? Used only to
    tell the byte order of a file without a known machine stamp: an 8-bit mode reads as 0
    in both orders, but swapped sizes describe far more data than the file holds."""
    if f["mode"] == 101 or (f["mode"] == 0 and f["imod_flags"] & 16):  # 4-bit, packed
        row = (f["nx"] + 1) // 2
    else:
        row = f["nx"] * _ITEM_BYTES[f["mode"]]
    return 1024 + f["next"] + row * f["ny"] * f["nz"] <= size


def read_mrc_header(path: str) -> MrcHeader:
    """Read and check the header of an MRC file.

    The byte order comes from the machine stamp at offset 212 (counted from 0): ``44 44`` or
    ``44 41`` is little-endian, ``11 11`` big-endian. With any other stamp both orders are
    tried, and the one whose mode and sizes make sense, with the data fitting the file, is
    used.

    :raises MrcFormatError: a file shorter than a header, or a header that makes sense in
        neither byte order (or, with an unknown stamp, in both).
    """
    name = _osp.basename(path)
    size = _osp.getsize(path)
    with open(path, "rb") as fh:
        raw = fh.read(1024)
    if len(raw) < 1024:
        raise MrcFormatError(f"{name}: {len(raw)} bytes, shorter than an MRC header (1024)")
    stamp = raw[212:214]
    if raw[208:212] == b"MAP " and stamp in (b"\x44\x44", b"\x44\x41"):
        orders = ["<"]
    elif raw[208:212] == b"MAP " and stamp == b"\x11\x11":
        orders = [">"]
    else:
        orders = [
            bo
            for bo in ("<", ">")
            if _plausible(_fields(raw, bo), size) and _data_fits(_fields(raw, bo), size)
        ]
        if len(orders) != 1:
            raise MrcFormatError(
                f"{name}: not a readable MRC file (the byte order cannot be told from the "
                f"machine stamp {raw[212:216].hex(' ')} or from the sizes); if IMOD opens it, "
                f"rewrite it with a stamp: `newstack {name} fixed.mrc`"
            )
    f = _fields(raw, orders[0])
    if not _plausible(f, size) and f["mode"] in _KNOWN_MODES:
        raise MrcFormatError(
            f"{name}: header sizes {f['nx']} x {f['ny']} x {f['nz']} with an extended header "
            f"of {f['next']} bytes do not fit a file of {size} bytes"
        )
    return MrcHeader(**f)


def _check_supported(h: MrcHeader, name: str) -> tuple[int, int, int]:
    if h.mode in _REFUSED_MODES:
        raise MrcFormatError(
            f"{name}: MRC mode {h.mode} ({_REFUSED_MODES[h.mode]}) is not supported; "
            "modes 0, 1, 2, 6 and 12 are"
        )
    if h.mode not in _MODE_TYPES:
        raise MrcFormatError(f"{name}: unknown MRC mode {h.mode}")
    if h.mode == 0 and h.imod_stamp == IMOD_STAMP and h.imod_flags & 16:
        raise MrcFormatError(f"{name}: packed 4-bit data (two values per byte) are not supported")
    axes = (1, 2, 3) if h.axes == (0, 0, 0) else h.axes
    if axes != (1, 2, 3):
        raise MrcFormatError(
            f"{name}: axis order (mapc, mapr, maps) = {h.axes} is not supported; only "
            "1, 2, 3 (x fastest, then y, then z) is. Rewrite the file with IMOD "
            "(for example `newstack in.mrc out.mrc`)"
        )
    return axes


def _signed_bytes(h: MrcHeader) -> bool:
    """IMOD's rule: with the IMOD stamp, bit 0 of ``imodFlags``; without it, ``amin < 0``."""
    if h.mode != 0:
        return False
    if h.imod_stamp == IMOD_STAMP:
        return bool(h.imod_flags & 1)
    return h.amin < 0


def _rows_inverted(h: MrcHeader) -> bool:
    """IMOD 5.1 reverses rows of FEI files (extended header ``FEI*``, no IMOD stamp, and a
    valid MRC2014 version number)."""
    return (
        h.ext_type.startswith(b"FEI")
        and h.imod_stamp != IMOD_STAMP
        and 20140 <= h.nversion < 10 * (date.today().year + 2)
    )


class LazyMrcVolume(RawVolume):
    """
    A read-only ``[Z, Y, X]`` view of an MRC volume that reads only the slices asked for.

    Same interface as :class:`pandorica.io.amira.LazyAmiraVolume`. Signed bytes come out as
    ``uint8`` shifted by 128 (as IMOD reads them); other modes keep their type, in this
    machine's byte order.

    Attributes besides the volume interface: ``header`` (:class:`MrcHeader`), ``dims``
    (full-resolution ``(nz, ny, nx)``), ``spacing`` (Å per voxel in x, y, z from the header,
    placeholders included), ``pixel_size`` (``spacing[0]``, or ``None`` when the header has
    no calibration), ``origin`` (zeros: the index frame), ``imod_origin`` (the header origin
    in IMOD's sign, Å), ``tilt_angles`` (current tilt angles, degrees) and ``flipped_rows``.

    :param path: the ``.mrc`` / ``.rec`` file.
    :param downscale: integer decimation step for all three axes (``>= 1``).
    :raises MrcFormatError: an unsupported or damaged file, on opening.
    """

    format = "mrc"

    def __init__(self, path: str, downscale: int = 1):
        name = _osp.basename(path)
        h = read_mrc_header(path)
        _check_supported(h, name)
        self.header = h
        self.flipped_rows = _rows_inverted(h)
        signed = _signed_bytes(h)
        stored = ("i1" if signed else "u1") if h.mode == 0 else _MODE_TYPES[h.mode]
        super().__init__(
            path,
            1024 + h.next,
            (h.nz, h.ny, h.nx),
            np.dtype(h.byte_order + stored),
            downscale=downscale,
            flip_rows=self.flipped_rows,
            shift_signed_bytes=signed,
            error=MrcFormatError,
        )
        self.dims = (h.nz, h.ny, h.nx)
        grid = (h.mx, h.my, h.mz)
        self.spacing = tuple(c / m if m > 0 else 0.0 for c, m in zip(h.cell, grid, strict=True))
        self.pixel_size: float | None = (
            None if is_placeholder(self.spacing[0]) else float(self.spacing[0])
        )
        self.origin = np.zeros(3)
        sign = -1.0 if (h.imod_stamp == IMOD_STAMP and h.imod_flags & 4) else 1.0
        self.imod_origin = tuple(sign * o for o in h.origin_stored)
        self.tilt_angles = h.tilt_current
        self._warn(name)

    def _warn(self, name: str) -> None:
        nz, ny, _nx = self.dims
        if ny < nz:
            warnings.warn(
                f"{name}: Y size {ny} is smaller than Z size {nz}; the volume may be stored "
                "with Y as the beam axis (rotate it with IMOD: `clip rotx in.mrc out.mrc`)",
                stacklevel=3,
            )
        sx, sy, sz = self.spacing
        if any(is_placeholder(s) for s in self.spacing):
            return  # an axis without a calibration is taken as x's by whoever reads it
        if any(abs(s - sx) > 0.01 * sx for s in (sy, sz)):
            warnings.warn(
                f"{name}: voxel spacing differs between axes ({sx:g}, {sy:g}, {sz:g} Å in x, "
                "y, z); its pixel size is taken from x",
                stacklevel=3,
            )


# --------------------------------------------------------------------------- #
# writer
# --------------------------------------------------------------------------- #
_WRITE_MODES = {
    np.dtype("u1"): 0,
    np.dtype("<i2"): 1,
    np.dtype("<f4"): 2,
    np.dtype("<u2"): 6,
    np.dtype("<f2"): 12,
}


def _write_mode(dtype) -> int:
    dt = np.dtype(dtype).newbyteorder("<")
    if dt not in _WRITE_MODES:
        raise ValueError(
            f"MRC volumes are written as uint8, int16, uint16, float32 or float16, "
            f"not {np.dtype(dtype)}"
        )
    return _WRITE_MODES[dt]


def _header_bytes(
    shape: tuple[int, int, int],
    mode: int,
    pixel_size_A: float,
    stats: tuple[float, float, float, float],
    label: str,
) -> bytes:
    nz, ny, nx = shape
    amin, amax, amean, rms = stats
    h = bytearray(1024)
    struct.pack_into("<4i", h, 0, nx, ny, nz, mode)
    struct.pack_into("<3i", h, 28, nx, ny, nz)
    struct.pack_into(
        "<6f", h, 40, nx * pixel_size_A, ny * pixel_size_A, nz * pixel_size_A, 90.0, 90.0, 90.0
    )
    struct.pack_into("<3i", h, 64, 1, 2, 3)
    struct.pack_into("<3f", h, 76, amin, amax, amean)
    struct.pack_into("<2i", h, 88, 0, 0)  # space group 0 (image stack), no extended header
    struct.pack_into("<i", h, 108, 20140)
    struct.pack_into("<2i", h, 152, IMOD_STAMP, 1 if mode == 0 else 0)  # bit 0: signed bytes
    struct.pack_into("<3f", h, 196, 0.0, 0.0, 0.0)
    h[208:212] = b"MAP "
    h[212:216] = b"\x44\x44\x00\x00"
    struct.pack_into("<f", h, 216, rms)
    struct.pack_into("<i", h, 220, 1)
    h[224:304] = label.encode("ascii", "replace")[:80].ljust(80)
    return bytes(h)


class MrcVolumeWriter(PartialFileWriter):
    """A little-endian MRC volume, as IMOD writes them, written as its slices come.

    :meth:`write` takes raw C-order little-endian bytes of ``dtype`` in Z order. The mode
    follows ``dtype`` (``uint8`` 0, ``int16`` 1, ``float32`` 2, ``uint16`` 6, ``float16``
    12). 8-bit data are stored as signed bytes (value − 128) with IMOD's signed-byte flag, as
    IMOD 5.1 writes them, so IMOD reads back the same 0–255 values. The minimum, maximum, mean
    and standard deviation of the stored values are gathered while writing, in pieces of
    1 MiB counted from the start of each slab (:meth:`end_slab` marks a slab's end), and the
    header is rewritten at the end. The file is ``path`` only once all of ``shape`` came (see
    :class:`~pandorica.io._raw.PartialFileWriter`).

    :param label: text for the first header label, after ``pandorica <version>``.
    """

    def __init__(
        self,
        path: str,
        shape: tuple[int, int, int],
        pixel_size_A: float,
        *,
        dtype,
        label: str | None = None,
    ):
        from pandorica._version import version

        self._mode = _write_mode(dtype)
        self._stored = np.dtype("i1") if self._mode == 0 else np.dtype(dtype).newbyteorder("<")
        self._text = f"pandorica {version}" + (f": {label}" if label else "")
        self._shape = tuple(int(v) for v in shape)
        self._px = pixel_size_A
        # Pieces as 1.11.0 read them back from its slab files, so the float64 sums, and the
        # header, come out the same.
        self._piece = (1 << 20) - ((1 << 20) % self._stored.itemsize)
        self._left = b""  # the start of a piece, carried to the next write
        self._n = 0
        self._lo, self._hi, self._total, self._total_sq = np.inf, -np.inf, 0.0, 0.0
        nz, ny, nx = self._shape
        super().__init__(path, nz * ny * nx * self._stored.itemsize)

    def _begin(self, f) -> None:
        f.write(bytes(1024))

    def _data(self, view: memoryview) -> None:
        at = 0
        if self._left:
            at = self._piece - len(self._left)
            self._left += bytes(view[:at])
            if len(self._left) < self._piece:
                return
            self._add_piece(self._left)
            self._left = b""
        while len(view) - at >= self._piece:
            self._add_piece(view[at : at + self._piece])
            at += self._piece
        if at < len(view):
            self._left = bytes(view[at:])

    def _slab_end(self) -> None:
        if self._left:
            self._add_piece(self._left)
            self._left = b""

    def _add_piece(self, buf) -> None:
        if self._mode == 0:  # unsigned 0..255 -> signed -128..127
            buf = (np.frombuffer(buf, dtype=np.uint8) ^ np.uint8(0x80)).tobytes()
        vals = np.frombuffer(buf, dtype=self._stored).astype(np.float64)
        if vals.size:
            self._lo, self._hi = min(self._lo, vals.min()), max(self._hi, vals.max())
            self._total += vals.sum()
            self._total_sq += np.square(vals).sum()
            self._n += vals.size
        self._f.write(buf)

    def _finish(self, f) -> None:
        n = self._n
        mean = self._total / n if n else 0.0
        rms = float(np.sqrt(max(self._total_sq / n - mean * mean, 0.0))) if n else 0.0
        f.seek(0)
        f.write(
            _header_bytes(
                self._shape, self._mode, self._px, (self._lo, self._hi, mean, rms), self._text
            )
        )


def write_mrc_volume_streamed(
    p: str,
    slabs: Iterable[str],
    shape: tuple[int, int, int],
    pixel_size_A: float,
    *,
    dtype,
    label: str | None = None,
) -> None:
    """Write a little-endian MRC volume by concatenating raw slabs, as IMOD writes them.

    Each path in ``slabs`` is a raw C-order little-endian dump of ``dtype`` holding a
    contiguous block of Z-slices; concatenated in order they form the ``(nz, ny, nx)``
    volume. Peak memory is one 1 MiB chunk. See :class:`MrcVolumeWriter` for the mode, the
    8-bit storage and the header statistics; slabs that do not hold exactly the volume's
    bytes raise ``ValueError``.

    :param label: text for the first header label, after ``pandorica <version>``.
    """
    with MrcVolumeWriter(p, shape, pixel_size_A, dtype=dtype, label=label) as w:
        copy_slab_files(slabs, w)
