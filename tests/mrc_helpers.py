# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Build MRC files for tests, field by field, at the offsets of IMOD's ``mrc_format.txt``."""

import struct

import numpy as np

IMOD_STAMP = 1146047817
_MODES = {"u1": 0, "i1": 0, "i2": 1, "f4": 2, "u2": 6, "f2": 12}


def make_mrc(
    path,
    data,
    *,
    mode=None,
    byte_order="<",
    stamp=None,
    cell=None,
    grid=None,
    axes=(1, 2, 3),
    ext=b"",
    ext_type=b"",
    nversion=20140,
    imod=True,
    imod_flags=0,
    origin=(0.0, 0.0, 0.0),
    tilt=(0.0, 0.0, 0.0),
    amin=None,
    truncate=0,
    store_rows_reversed=False,
):
    """Write ``data`` (``[Z, Y, X]``) as an MRC file and return its path as a string.

    ``mode`` defaults from the data type; ``cell`` defaults to size × 10 Å; ``stamp`` to the
    machine stamp of ``byte_order``. ``store_rows_reversed`` writes each slice top row first,
    as FEI software does. ``truncate`` drops that many bytes from the end.
    """
    data = np.asarray(data)
    nz, ny, nx = data.shape
    if mode is None:
        mode = _MODES[data.dtype.str[1:]]
    grid = grid or (nx, ny, nz)
    cell = cell or (nx * 10.0, ny * 10.0, nz * 10.0)
    if stamp is None:
        stamp = b"\x44\x44\x00\x00" if byte_order == "<" else b"\x11\x11\x00\x00"
    if amin is None:
        amin = float(data.min()) if data.size else 0.0
    bo = byte_order
    h = bytearray(1024)
    struct.pack_into(bo + "4i", h, 0, nx, ny, nz, mode)
    struct.pack_into(bo + "3i", h, 28, *grid)
    struct.pack_into(bo + "6f", h, 40, *cell, 90.0, 90.0, 90.0)
    struct.pack_into(bo + "3i", h, 64, *axes)
    struct.pack_into(bo + "3f", h, 76, amin, float(data.max()), float(data.mean()))
    struct.pack_into(bo + "2i", h, 88, 0, len(ext))
    h[104:108] = ext_type.ljust(4, b"\0")[:4]
    struct.pack_into(bo + "i", h, 108, nversion)
    if imod:
        struct.pack_into(bo + "2i", h, 152, IMOD_STAMP, imod_flags)
    struct.pack_into(bo + "3f", h, 184, *tilt)
    struct.pack_into(bo + "3f", h, 196, *origin)
    h[208:212] = b"MAP "
    h[212:216] = stamp
    struct.pack_into(bo + "i", h, 220, 1)
    h[224:240] = b"made by a test".ljust(16)
    body_t = data.dtype.newbyteorder(bo)
    body = data[:, ::-1, :] if store_rows_reversed else data
    raw = bytes(h) + ext + np.ascontiguousarray(body.astype(body_t)).tobytes()
    if truncate:
        raw = raw[:-truncate]
    with open(path, "wb") as f:
        f.write(raw)
    return str(path)
