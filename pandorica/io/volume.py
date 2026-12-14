# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Open a volume by its file type: Amira (``.am``), MRC (``.mrc``, ``.rec``) or a TIFF stack
(``.tif``, ``.tiff``).

Every reader returns a lazy ``[Z, Y, X]`` volume with the same interface (Z index or Z slice
reads only those slices; ``shape``, ``dtype``, ``pixel_size``, ``origin``, ``format``), so
the stitcher reads all three the same way.
"""

from __future__ import annotations

from contextlib import contextmanager
from os.path import splitext

import numpy as np

from pandorica.io._raw import PLACEHOLDER_PX_A, is_placeholder  # noqa: F401 (re-exported)

VOLUME_EXTS = {".am": "amira", ".mrc": "mrc", ".rec": "mrc", ".tif": "tiff", ".tiff": "tiff"}


def volume_format(path: str) -> str:
    """``"amira"``, ``"mrc"`` or ``"tiff"`` from the file extension (any letter case).

    :raises ValueError: an extension that is not a volume type the stitcher reads.
    """
    ext = splitext(path)[1].lower()
    if ext not in VOLUME_EXTS:
        raise ValueError(
            f"{path}: '{ext[1:] or path}' is not a volume type pandorica reads "
            f"({', '.join(sorted(VOLUME_EXTS))})"
        )
    return VOLUME_EXTS[ext]


_recorder = None  # the ReadRecorder of ``pandorica stitch --share``, while one is installed
_overlay = None  # a resolver ``(path, downscale) -> volume | None`` asked before the file


@contextmanager
def recording(recorder):
    """Install ``recorder``: ``open_volume_file`` then gives its ``wrap(path, downscale,
    reader)`` the reader it opened and returns what that returns.

    :raises RuntimeError: when a recorder is already installed.
    """
    global _recorder
    if _recorder is not None:
        raise RuntimeError("a read recorder is already installed")
    _recorder = recorder
    try:
        yield recorder
    finally:
        _recorder = None


@contextmanager
def volume_overlay(resolver):
    """Install ``resolver(path, downscale)``: ``open_volume_file`` asks it first and returns
    its answer unless that is ``None``.

    :raises RuntimeError: when an overlay is already installed.
    """
    global _overlay
    if _overlay is not None:
        raise RuntimeError("a volume overlay is already installed")
    _overlay = resolver
    try:
        yield resolver
    finally:
        _overlay = None


def _open_reader(path: str, downscale: int):
    fmt = volume_format(path)
    if fmt == "amira":
        from pandorica.io.amira import LazyAmiraVolume

        return LazyAmiraVolume(path, downscale=downscale)
    if fmt == "mrc":
        from pandorica.io.mrc import LazyMrcVolume

        return LazyMrcVolume(path, downscale=downscale)
    from pandorica.io.tiff import LazyTiffVolume

    return LazyTiffVolume(path, downscale=downscale)


def open_volume_file(path: str, downscale: int = 1):
    """The lazy volume of ``path``, chosen by its extension; reads the header only.

    While a volume overlay is installed it is asked first; while a read recorder is
    installed, a file it knows is returned wrapped so that its reads are reported.
    """
    if _overlay is not None:
        found = _overlay(path, downscale)
        if found is not None:
            return found
    reader = _open_reader(path, downscale)
    if _recorder is not None:
        return _recorder.wrap(path, downscale, reader)
    return reader


# A graph may run past its volume's top and bottom faces: tracing often continues into the
# section beyond a trimmed volume (the curated stacks do so by 2-11 slices of about 80). In X
# and Y the volume bounds the graph.
Z_BEYOND_FRACTION = 0.25


def points_outside(idx, dims) -> tuple[int, int, float]:
    """How graph points (voxel-centre indices ``(x, y, z)``) sit against a volume of
    ``dims = (nz, ny, nx)``.

    :return: ``(n_outside, n_beyond_z, slices_beyond)``: points more than one voxel outside
        in X or Y or more than a quarter of the thickness beyond a Z face (a graph in
        another frame); points beyond a Z face by more than one voxel but within that
        quarter; and the largest Z overshoot in slices.
    """
    idx = np.asarray(idx, dtype=float).reshape(-1, 3)
    nz, ny, nx = (int(n) for n in dims)
    xy_out = np.any((idx[:, :2] < -1.0) | (idx[:, :2] > [nx, ny]), axis=1)
    z = idx[:, 2]
    over = np.maximum(-z, z - (nz - 1))  # slices beyond the nearest face (< 0: inside)
    far = over > max(1.0, Z_BEYOND_FRACTION * nz)
    beyond = (over > 1.0) & ~far
    n_out = int(np.count_nonzero(xy_out | far))
    return n_out, int(np.count_nonzero(beyond & ~xy_out)), float(over.max(initial=0.0))
