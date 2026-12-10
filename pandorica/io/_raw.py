# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Slab-by-slab volume views shared by the format readers.

:class:`ZIndexedVolume` is the interface the stitcher reads volumes through: ``vol[k]``
(one Z index), ``vol[a:b:s]`` (a Z slice), ``len(vol)``, ``vol.shape``, ``vol.dtype`` and
``np.asarray(vol)``. Only the slices asked for are read, so a caller that walks a volume
slab by slab never holds a multi-GB volume. :class:`RawVolume` implements it for a raw
C-order lattice stored at a byte offset in a file (binary Amira lattices, MRC files).

Arrays always come out in this machine's byte order, whatever the file's.
"""

from __future__ import annotations

from os import path as _osp
from typing import Optional, Tuple, Type

import numpy as np

# Pixel sizes below this (Å) are placeholders, not calibrations: IMOD writes 1.0 Å when a
# file has no calibration, and binning such a file gives 2.0 Å. The stitcher's matching works
# in fixed lengths in Å, so a placeholder taken for a pixel size would wreck it.
PLACEHOLDER_PX_A = 2.5


def is_placeholder(px: Optional[float]) -> bool:
    """True when ``px`` (Å) is missing, not positive, or below :data:`PLACEHOLDER_PX_A`."""
    return px is None or not np.isfinite(px) or px < PLACEHOLDER_PX_A


def f32(x: float) -> float:
    """A value read from a 32-bit float header field, as the shortest decimal that stores to
    the same 32-bit number: a cell of 2048 x 23.2 Å reads as 47513.6, not 47513.6015625.

    So a pixel size written as 23.2 Å reads back as 23.2 Å, as the decimal text of an Amira
    header gives it, and the same data stitch the same in either format.
    """
    return float(str(np.float32(x)))


class ZIndexedVolume:
    """A read-only ``[Z, Y, X]`` volume read by Z index or Z slice.

    Subclasses set ``path``, ``format``, ``downscale``, ``shape`` (after decimation) and
    ``dtype`` (native), and implement :meth:`_read`. ``downscale`` decimates all three axes:
    Z indices count decimated slices.
    """

    ndim = 3
    path: str
    format: str
    downscale: int
    shape: Tuple[int, int, int]
    dtype: np.dtype

    def __len__(self) -> int:
        return self.shape[0]

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self.path!r}, downscale={self.downscale}, "
            f"shape={self.shape}, dtype={self.dtype})"
        )

    def __getitem__(self, key) -> np.ndarray:
        n = self.shape[0]
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            k = int(key) + (n if int(key) < 0 else 0)
            if not 0 <= k < n:
                raise IndexError(f"slice {int(key)} out of range for a volume of {n} slices")
            return self._read(range(k, k + 1))[0]
        if isinstance(key, slice):
            return self._read(range(*key.indices(n)))
        raise TypeError(
            f"{type(self).__name__} takes one Z index or one Z slice, not {type(key).__name__}"
        )

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        arr = self[:]
        return arr if dtype is None else arr.astype(dtype, copy=False)

    def _read(self, ks: range) -> np.ndarray:  # pragma: no cover - abstract
        """Decimated slices ``ks`` as one ``[len(ks), Y', X']`` native-order array."""
        raise NotImplementedError


def _check_downscale(downscale) -> int:
    d = int(downscale)
    if d < 1:
        raise ValueError(f"downscale must be >= 1, got {downscale!r}")
    return d


class RawVolume(ZIndexedVolume):
    """A raw C-order ``[Z, Y, X]`` lattice at byte ``offset`` of a file, read slab by slab.

    :param path: the file.
    :param offset: byte offset of the first voxel.
    :param dims: ``(nz, ny, nx)`` of the full-resolution lattice.
    :param file_dtype: the stored data type, with its byte order (``>u2`` for big-endian).
    :param downscale: integer decimation step for all three axes (``>= 1``).
    :param flip_rows: reverse each slice in Y (for files stored top row first). The full
        slice is reversed before it is decimated, so the volume keeps its alignment.
    :param shift_signed_bytes: stored signed bytes come out as ``uint8`` shifted by 128.
    :param error: exception class raised for a file shorter than its header says.
    :raises error: on opening, when the file holds fewer voxels than ``dims`` says.
    """

    format = "raw"

    def __init__(
        self,
        path: str,
        offset: int,
        dims: Tuple[int, int, int],
        file_dtype,
        *,
        downscale: int = 1,
        flip_rows: bool = False,
        shift_signed_bytes: bool = False,
        error: Type[Exception] = ValueError,
    ):
        d = _check_downscale(downscale)
        self.path = path
        self.downscale = d
        self._dims = tuple(int(n) for n in dims)
        self._file_dtype = np.dtype(file_dtype)
        self._offset = int(offset)
        self._flip = bool(flip_rows)
        self._shift = bool(shift_signed_bytes)
        self._error = error
        if self._shift:
            self.dtype = np.dtype(np.uint8)
        else:
            self.dtype = self._file_dtype.newbyteorder("=")
        self.shape = tuple(-(-n // d) for n in self._dims)
        self._check_size()

    def _check_size(self) -> None:
        nz, ny, nx = self._dims
        voxels = nz * ny * nx
        have = (_osp.getsize(self.path) - self._offset) // self._file_dtype.itemsize
        if have < voxels:
            raise self._error(
                f"{_osp.basename(self.path)}: lattice has {max(have, 0)} voxels, "
                f"expected {voxels}"
            )

    def _read(self, ks: range) -> np.ndarray:
        nz, ny, nx = self._dims
        d = self.downscale
        plane = ny * nx
        step_bytes = plane * self._file_dtype.itemsize
        with open(self.path, "rb") as f:
            if d == 1 and ks.step == 1 and len(ks) > 0:
                # One contiguous run of slices: a single read.
                f.seek(self._offset + ks.start * step_bytes)
                out = np.fromfile(f, dtype=self._file_dtype, count=len(ks) * plane)
                if out.size != len(ks) * plane:
                    self._short(ks.stop - 1)
                out = out.reshape(len(ks), ny, nx)
                if self._flip:
                    out = out[:, ::-1, :]
            else:
                out = np.empty((len(ks), self.shape[1], self.shape[2]), self._file_dtype)
                for i, k in enumerate(ks):
                    f.seek(self._offset + k * d * step_bytes)
                    raw = np.fromfile(f, dtype=self._file_dtype, count=plane)
                    if raw.size != plane:
                        self._short(k)
                    sl = raw.reshape(ny, nx)
                    if self._flip:
                        sl = sl[::-1, :]
                    out[i] = sl[::d, ::d]
        return self._native(out)

    def _native(self, out: np.ndarray) -> np.ndarray:
        """Stored values to the output type: native byte order, signed bytes shifted."""
        if self._shift:
            # Wrap to uint8, then shift by 128: -128 -> 0, 127 -> 255.
            u = np.ascontiguousarray(out).view(np.uint8)
            np.add(u, 128, out=u, casting="unsafe")
            return u
        if not self._file_dtype.isnative:
            return np.ascontiguousarray(out).astype(self.dtype)
        return np.ascontiguousarray(out) if self._flip else out

    def _short(self, k: int) -> None:
        raise self._error(
            f"{_osp.basename(self.path)}: file changed since it was opened "
            f"(slice {k} is cut short)"
        )
