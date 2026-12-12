# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Opening a volume by file type, and a section's volume read through it."""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from pandorica.io.amira import LazyAmiraVolume, write_amira_volume_streamed
from pandorica.io.mrc import LazyMrcVolume
from pandorica.io.tiff import LazyTiffVolume
from pandorica.io.volume import is_placeholder, open_volume_file, volume_format
from pandorica.stitch.dataset import Section
from tests.mrc_helpers import make_mrc


def _data(shape=(5, 7, 9)):
    return (np.arange(np.prod(shape)) % 251).astype(np.uint8).reshape(shape)


def _amira(path, data, px=10.0):
    raw = str(path) + ".raw"
    Path(raw).write_bytes(data.tobytes())
    tmp = str(path) + ".tmp.am"  # the writer wants a lower-case .am name
    write_amira_volume_streamed(tmp, [raw], data.shape, px)
    os.replace(tmp, str(path))
    return str(path)


def _tif(path, data):
    assert cv2.imwritemulti(str(path), list(data))
    return str(path)


def _section(path, **kw):
    return Section(
        name="s", index=0, image_path=path, coord_path=None, coords=np.empty((0, 4)), **kw
    )


@pytest.mark.parametrize(
    "name,cls,fmt",
    [
        ("v.am", LazyAmiraVolume, "amira"),
        ("v.mrc", LazyMrcVolume, "mrc"),
        ("v.rec", LazyMrcVolume, "mrc"),
        ("v.tif", LazyTiffVolume, "tiff"),
        ("v.tiff", LazyTiffVolume, "tiff"),
        ("SEC01.MRC", LazyMrcVolume, "mrc"),
        ("SEC01.TIF", LazyTiffVolume, "tiff"),
        ("SEC01.AM", LazyAmiraVolume, "amira"),
    ],
)
def test_dispatch_by_extension(tmp_path, name, cls, fmt):
    p = tmp_path / name
    ext = name.lower().rsplit(".", 1)[1]
    if ext == "am":
        _amira(p, _data())
    elif ext in ("mrc", "rec"):
        make_mrc(p, _data())
    else:
        _tif(p, _data())
    assert volume_format(str(p)) == fmt
    v = open_volume_file(str(p))
    assert isinstance(v, cls) and v.format == fmt


def test_unknown_extension(tmp_path):
    with pytest.raises(ValueError, match="png"):
        volume_format(str(tmp_path / "v.png"))


def test_is_placeholder():
    assert is_placeholder(None) and is_placeholder(0.0) and is_placeholder(-3.0)
    assert is_placeholder(1.0) and is_placeholder(2.0) and is_placeholder(float("nan"))
    assert not is_placeholder(2.5) and not is_placeholder(15.0)


def test_section_open_volume_mrc_sets_pixel_size(tmp_path):
    p = make_mrc(tmp_path / "v.mrc", _data(), cell=(9 * 15.0, 7 * 15.0, 5 * 15.0))
    s = _section(p)
    v = s.open_volume(downscale=2)
    assert v.shape == (3, 4, 5)
    assert s.pixel_size == pytest.approx(30.0)
    np.testing.assert_array_equal(s.origin, np.zeros(3))


def test_section_tiff_needs_pixel_size(tmp_path):
    s = _section(_tif(tmp_path / "v.tif", _data()))
    with pytest.raises(ValueError, match="--pixel-size"):
        s.open_volume()


def test_section_placeholder_mrc_needs_pixel_size(tmp_path):
    s = _section(make_mrc(tmp_path / "v.mrc", _data(), cell=(9.0, 7.0, 5.0)))
    with pytest.raises(ValueError, match="--pixel-size"):
        s.load_volume()


def test_section_uses_resolved_pixel_size(tmp_path):
    s = _section(_tif(tmp_path / "v.tif", _data()), pixel_size_full=8.0)
    s.open_volume()
    assert s.pixel_size == pytest.approx(8.0)
    s2 = _section(_tif(tmp_path / "w.tif", _data()), pixel_size_full=8.0)
    s2.open_volume(downscale=3)
    assert s2.pixel_size == pytest.approx(24.0)


def test_amira_section_as_before(tmp_path):
    s = _section(_amira(tmp_path / "v.am", _data(), px=12.0))
    s.open_volume()
    assert s.pixel_size == pytest.approx(12.0)


@pytest.mark.parametrize("fmt", ["am", "mrc", "tif"])
@pytest.mark.parametrize("d", [1, 2])
def test_load_volume_equals_open_volume(tmp_path, fmt, d):
    data = _data()
    p = tmp_path / f"v.{fmt}"
    if fmt == "am":
        _amira(p, data)
    elif fmt == "mrc":
        make_mrc(p, data)
    else:
        _tif(p, data)
    a = _section(str(p), pixel_size_full=10.0 if fmt == "tif" else None)
    b = _section(str(p), pixel_size_full=10.0 if fmt == "tif" else None)
    whole = a.load_volume(downscale=d)
    lazy = b.open_volume(downscale=d)
    np.testing.assert_array_equal(whole, np.asarray(lazy))
    assert a.pixel_size == pytest.approx(b.pixel_size)
