# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Multi-page TIFF stacks read slab by slab with OpenCV, the same way up as IMOD shows them."""

import struct

from itertools import pairwise

import cv2
import numpy as np
import pytest

from pandorica.io.tiff import LazyTiffVolume, TiffFormatError
from tests.imod_helpers import needs_imod, run_imod


def _pages(dt, shape=(5, 7, 6)):
    dt = np.dtype(dt)
    n = int(np.prod(shape))
    if dt.kind == "f":
        return np.linspace(-500.5, 500.25, n).astype(dt).reshape(shape)
    info = np.iinfo(dt)
    return np.linspace(info.min, info.max, n).astype(dt).reshape(shape)


def _tif(path, pages):
    assert cv2.imwritemulti(str(path), list(pages))
    return str(path)


def _tif_with_description(path, pages, description):
    """A minimal uncompressed 8-bit TIFF whose first directory carries ``description``."""
    nz, ny, nx = pages.shape
    desc = description.encode("ascii") + b"\0"
    out = bytearray(b"II*\0" + struct.pack("<I", 0))
    offsets = []
    for z in range(nz):
        offsets.append(len(out))
        out += pages[z].astype(np.uint8).tobytes()
    desc_off = len(out)
    out += desc
    if len(out) % 2:
        out += b"\0"
    ifd_offsets = []
    for z in range(nz):
        tags = [
            (256, 3, 1, nx),
            (257, 3, 1, ny),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
        ]
        if z == 0:
            tags.append((270, 2, len(desc), desc_off))
        tags += [
            (273, 4, 1, offsets[z]),
            (277, 3, 1, 1),
            (278, 3, 1, ny),
            (279, 4, 1, nx * ny),
        ]
        ifd_offsets.append(len(out))
        out += struct.pack("<H", len(tags))
        for tag, typ, count, value in tags:
            if typ == 3:
                out += struct.pack("<HHIHH", tag, typ, count, value, 0)
            else:
                out += struct.pack("<HHII", tag, typ, count, value)
        out += struct.pack("<I", 0)  # next directory, patched below
    struct.pack_into("<I", out, 4, ifd_offsets[0])
    for a, b in pairwise(ifd_offsets):
        n_tags = struct.unpack_from("<H", out, a)[0]
        struct.pack_into("<I", out, a + 2 + 12 * n_tags, b)
    with open(path, "wb") as f:
        f.write(out)
    return str(path)


@pytest.mark.parametrize("dt", ["u1", "u2", "i2", "f4"])
def test_type_kept(tmp_path, dt):
    pages = _pages(dt)
    v = LazyTiffVolume(_tif(tmp_path / "s.tif", pages))
    assert v.format == "tiff"
    assert v.dtype == np.dtype(dt)
    np.testing.assert_array_equal(v[:], pages[:, ::-1, :])


def test_rows_reversed_like_imod(tmp_path):
    pages = np.zeros((3, 6, 8), np.uint8)
    pages[:, 0, 2] = 200  # first stored row
    v = LazyTiffVolume(_tif(tmp_path / "s.tif", pages))
    assert v[0][5, 2] == 200  # IMOD puts the first stored row at y = ny - 1


def test_int8_shifted(tmp_path):
    pages = _pages("i1")
    v = LazyTiffVolume(_tif(tmp_path / "s.tif", pages))
    assert v.dtype == np.uint8
    np.testing.assert_array_equal(v[:], (pages.astype(np.int16) + 128)[:, ::-1, :])


@pytest.mark.parametrize("dt,name", [("i4", "int32"), ("f8", "float64")])
def test_refuses_other_types(tmp_path, dt, name):
    with pytest.raises(TiffFormatError, match=name):
        LazyTiffVolume(_tif(tmp_path / "s.tif", _pages(dt)))


def test_refuses_colour_pages(tmp_path):
    rgb = np.zeros((2, 4, 6, 3), np.uint8)
    with pytest.raises(TiffFormatError, match="channel"):
        LazyTiffVolume(_tif(tmp_path / "s.tif", rgb))


def test_refuses_single_page(tmp_path):
    with pytest.raises(TiffFormatError, match="one page"):
        LazyTiffVolume(_tif(tmp_path / "s.tif", _pages("u1", shape=(1, 4, 6))))


def test_refuses_imagej_images_mismatch(tmp_path):
    pages = _pages("u1", shape=(2, 4, 6))
    p = _tif_with_description(tmp_path / "s.tif", pages, "ImageJ=1.54f\nimages=40\nslices=40\n")
    with pytest.raises(TiffFormatError, match="40"):
        LazyTiffVolume(p)


def test_imagej_images_match_accepted(tmp_path):
    pages = _pages("u1", shape=(2, 4, 6))
    p = _tif_with_description(tmp_path / "s.tif", pages, "ImageJ=1.54f\nimages=2\nslices=2\n")
    np.testing.assert_array_equal(LazyTiffVolume(p)[:], pages[:, ::-1, :])


def test_page_ranges_and_downscale(tmp_path):
    pages = _pages("u2", shape=(7, 9, 10))
    p = _tif(tmp_path / "s.tif", pages)
    flipped = pages[:, ::-1, :]
    v = LazyTiffVolume(p)
    np.testing.assert_array_equal(v[1:4], flipped[1:4])
    np.testing.assert_array_equal(v[2], flipped[2])
    np.testing.assert_array_equal(v[::3], flipped[::3])
    assert v.dims == (7, 9, 10) and v.shape == (7, 9, 10)
    d2 = LazyTiffVolume(p, downscale=2)
    assert d2.shape == (4, 5, 5)
    np.testing.assert_array_equal(d2[:], flipped[::2, ::2, ::2])


def test_no_calibration(tmp_path):
    v = LazyTiffVolume(_tif(tmp_path / "s.tif", _pages("u1")))
    assert v.pixel_size is None
    assert v.spacing == (1.0, 1.0, 1.0)
    np.testing.assert_array_equal(v.origin, np.zeros(3))
    assert v.imod_origin == (0.0, 0.0, 0.0) and v.tilt_angles == (0.0, 0.0, 0.0)


@needs_imod
def test_same_way_up_as_tif2mrc(tmp_path):
    from pandorica.io.mrc import LazyMrcVolume

    pages = _pages("u1", shape=(3, 6, 8))
    t = _tif(tmp_path / "s.tif", pages)
    m = str(tmp_path / "s.mrc")
    run_imod("tif2mrc", t, m)
    np.testing.assert_array_equal(LazyTiffVolume(t)[:], LazyMrcVolume(m)[:])
