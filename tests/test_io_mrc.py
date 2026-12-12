# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""MRC reading and writing, with the conventions of IMOD's ``mrc_format.txt``."""

import os
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from pandorica.io.mrc import LazyMrcVolume, MrcFormatError, read_mrc_header
from tests.imod_helpers import needs_imod, run_imod
from tests.mrc_helpers import make_mrc

FIXTURES = os.path.join(os.path.dirname(__file__), "data", "imod")


def _ramp(dt, shape=(4, 5, 6)):
    dt = np.dtype(dt)
    n = int(np.prod(shape))
    if dt.kind == "f":
        return np.linspace(-1000.5, 1000.25, n).astype(dt).reshape(shape)
    info = np.iinfo(dt)
    return np.linspace(info.min, info.max, n).astype(dt).reshape(shape)


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mode,dt", [(0, "u1"), (1, "i2"), (2, "f4"), (6, "u2"), (12, "f2")])
@pytest.mark.parametrize("bo", ["<", ">"])
def test_reads_every_mode_in_both_byte_orders(tmp_path, mode, dt, bo):
    data = _ramp(dt)
    p = make_mrc(tmp_path / "v.mrc", data, mode=mode, byte_order=bo)
    v = LazyMrcVolume(p)
    assert v.format == "mrc"
    assert v.dtype == np.dtype(dt) and v.dtype.isnative
    out = v[:]
    assert out.dtype.isnative
    np.testing.assert_array_equal(out, data)
    assert read_mrc_header(p).byte_order == bo


def test_stamp_4441_is_little_endian(tmp_path):
    data = _ramp("i2")
    p = make_mrc(tmp_path / "v.mrc", data, stamp=b"\x44\x41\x00\x00")
    np.testing.assert_array_equal(LazyMrcVolume(p)[:], data)


def test_zero_stamp_detected_by_sizes(tmp_path):
    data = _ramp("i2")
    p = make_mrc(tmp_path / "v.mrc", data, byte_order=">", stamp=b"\0\0\0\0")
    assert read_mrc_header(p).byte_order == ">"
    np.testing.assert_array_equal(LazyMrcVolume(p)[:], data)


def test_odd_extended_header_offset(tmp_path):
    data = _ramp("u2")
    p = make_mrc(tmp_path / "v.mrc", data, ext=bytes(range(131)))
    assert read_mrc_header(p).next == 131
    np.testing.assert_array_equal(LazyMrcVolume(p)[:], data)


def test_pixel_size_from_cell_over_grid(tmp_path):
    data = np.zeros((2, 3, 40), np.int16)
    p = make_mrc(tmp_path / "v.mrc", data, grid=(20, 3, 2), cell=(400.0, 30.0, 20.0))
    with pytest.warns(UserWarning, match="spacing"):
        v = LazyMrcVolume(p)
    assert v.pixel_size == pytest.approx(20.0)
    assert v.spacing == pytest.approx((20.0, 10.0, 10.0))


def test_placeholder_pixel_size_is_none(tmp_path):
    data = np.zeros((2, 3, 4), np.int16)
    p = make_mrc(tmp_path / "v.mrc", data, cell=(4.0, 3.0, 2.0))
    v = LazyMrcVolume(p)
    assert v.pixel_size is None
    assert v.spacing == pytest.approx((1.0, 1.0, 1.0))


def test_zero_grid_is_no_pixel_size(tmp_path):
    data = np.zeros((2, 3, 4), np.int16)
    p = make_mrc(tmp_path / "v.mrc", data, grid=(0, 0, 0))
    assert LazyMrcVolume(p).pixel_size is None


def test_axis_map_000_read_as_123(tmp_path):
    data = _ramp("i2")
    p = make_mrc(tmp_path / "v.mrc", data, axes=(0, 0, 0))
    np.testing.assert_array_equal(LazyMrcVolume(p)[:], data)


@pytest.mark.parametrize("axes", [(2, 1, 3), (1, -2, 3), (3, 2, 1)])
def test_refuses_other_axis_orders(tmp_path, axes):
    p = make_mrc(tmp_path / "v.mrc", _ramp("i2"), axes=axes)
    with pytest.raises(MrcFormatError, match="axis order"):
        LazyMrcVolume(p)


@pytest.mark.parametrize("mode", [3, 4, 16, 101])
def test_refuses_modes(tmp_path, mode):
    p = make_mrc(tmp_path / "v.mrc", np.zeros((2, 3, 4), np.int16), mode=mode)
    with pytest.raises(MrcFormatError, match="mode"):
        LazyMrcVolume(p)


def test_refuses_packed_4bit(tmp_path):
    p = make_mrc(tmp_path / "v.mrc", np.zeros((2, 3, 4), np.uint8), imod_flags=16)
    with pytest.raises(MrcFormatError, match="4-bit"):
        LazyMrcVolume(p)


def test_signed_bytes_by_imod_flag(tmp_path):
    stored = np.arange(-128, 128, dtype=np.int8).reshape(4, 8, 8)
    p = make_mrc(tmp_path / "v.mrc", stored, imod_flags=1)
    v = LazyMrcVolume(p)
    assert v.dtype == np.uint8
    np.testing.assert_array_equal(v[:], (stored.astype(np.int16) + 128).astype(np.uint8))


def test_unsigned_bytes_with_stamp_and_no_flag(tmp_path):
    data = np.arange(256, dtype=np.uint8).reshape(4, 8, 8)
    p = make_mrc(tmp_path / "v.mrc", data, imod_flags=0, amin=-5.0)
    np.testing.assert_array_equal(LazyMrcVolume(p)[:], data)  # the flag decides, not amin


def test_signed_bytes_by_amin_without_stamp(tmp_path):
    stored = np.arange(-128, 128, dtype=np.int8).reshape(4, 8, 8)
    p = make_mrc(tmp_path / "v.mrc", stored, imod=False, amin=-128.0)
    np.testing.assert_array_equal(LazyMrcVolume(p)[:], (stored.astype(np.int16) + 128))


def test_fei_rows_reversed_only_with_valid_nversion(tmp_path):
    data = _ramp("i2")
    kw = {"ext_type": b"FEI1", "imod": False, "store_rows_reversed": True, "ext": bytes(128)}
    p_valid = make_mrc(tmp_path / "a.mrc", data, nversion=20140, **kw)
    p_zero = make_mrc(tmp_path / "b.mrc", data, nversion=0, **kw)
    assert LazyMrcVolume(p_valid).flipped_rows
    np.testing.assert_array_equal(LazyMrcVolume(p_valid)[:], data)
    assert not LazyMrcVolume(p_zero).flipped_rows
    np.testing.assert_array_equal(LazyMrcVolume(p_zero)[:], data[:, ::-1, :])


def test_fei_with_imod_stamp_not_reversed(tmp_path):
    data = _ramp("i2")
    p = make_mrc(tmp_path / "v.mrc", data, ext_type=b"FEI1", imod=True)
    assert not LazyMrcVolume(p).flipped_rows


def test_imod_origin_sign(tmp_path):
    data = np.zeros((2, 3, 4), np.int16)
    inverted = make_mrc(tmp_path / "a.mrc", data, origin=(100.0, 50.0, 20.0), imod_flags=4)
    plain = make_mrc(tmp_path / "b.mrc", data, origin=(100.0, 50.0, 20.0), imod_flags=0)
    assert LazyMrcVolume(inverted).imod_origin == pytest.approx((-100.0, -50.0, -20.0))
    assert LazyMrcVolume(plain).imod_origin == pytest.approx((100.0, 50.0, 20.0))
    np.testing.assert_array_equal(LazyMrcVolume(inverted).origin, np.zeros(3))


def test_tilt_angles(tmp_path):
    p = make_mrc(tmp_path / "v.mrc", np.zeros((2, 3, 4), np.int16), tilt=(-90.0, 0.0, 0.0))
    assert LazyMrcVolume(p).tilt_angles == pytest.approx((-90.0, 0.0, 0.0))


def test_short_file_refused_on_opening(tmp_path):
    p = make_mrc(tmp_path / "v.mrc", _ramp("i2"), truncate=10)
    with pytest.raises(MrcFormatError, match="expected"):
        LazyMrcVolume(p)


def test_not_mrc_refused(tmp_path):
    p = tmp_path / "v.mrc"
    p.write_bytes(b"not an mrc file" * 100)
    with pytest.raises(MrcFormatError):
        LazyMrcVolume(str(p))


def test_warns_when_y_smaller_than_z(tmp_path):
    p = make_mrc(tmp_path / "v.mrc", np.zeros((20, 3, 4), np.int16))
    with pytest.warns(UserWarning, match="clip rotx"):
        v = LazyMrcVolume(p)
    assert v.shape == (20, 3, 4)


def test_warns_when_spacing_differs(tmp_path):
    data = np.zeros((4, 5, 6), np.int16)
    p = make_mrc(tmp_path / "v.mrc", data, cell=(60.0, 50.0, 80.0))
    with pytest.warns(UserWarning, match="spacing"):
        LazyMrcVolume(p)


def test_no_warning_for_plain_volume(tmp_path):
    p = make_mrc(tmp_path / "v.mrc", _ramp("i2"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LazyMrcVolume(p)


def test_slab_reads_equal_whole_read(tmp_path):
    data = _ramp("i2", shape=(7, 9, 10))
    p = make_mrc(tmp_path / "v.mrc", data)
    v = LazyMrcVolume(p)
    np.testing.assert_array_equal(v[2:5], data[2:5])
    np.testing.assert_array_equal(v[3], data[3])
    np.testing.assert_array_equal(np.asarray(v), data)
    np.testing.assert_array_equal(LazyMrcVolume(p, downscale=2)[:], data[::2, ::2, ::2])
    assert v.dims == (7, 9, 10)


def test_reads_imod_written_signed_bytes():
    p = os.path.join(FIXTURES, "pattern_tif2mrc.mrc")
    if not os.path.isfile(p):
        pytest.skip("IMOD fixtures not made yet")
    h = read_mrc_header(p)
    assert h.imod_flags & 1  # IMOD wrote signed bytes
    v = LazyMrcVolume(p)
    assert v.dtype == np.uint8
    assert v[:].min() == 0  # the pattern's 0 survives the shift (stored as -128)


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #
def _write(tmp_path, data, px=12.5, **kw):
    from pandorica.io.mrc import write_mrc_volume_streamed

    half = data.shape[0] // 2
    slabs = []
    for i, part in enumerate((data[:half], data[half:])):
        sp = tmp_path / f"slab{i}.dat"
        sp.write_bytes(np.ascontiguousarray(part.astype(part.dtype.newbyteorder("<"))).tobytes())
        slabs.append(str(sp))
    p = str(tmp_path / "out.mrc")
    write_mrc_volume_streamed(p, slabs, data.shape, px, dtype=data.dtype, **kw)
    return p


@pytest.mark.parametrize("dt", ["u1", "i2", "u2", "f4", "f2"])
def test_write_read_back(tmp_path, dt):
    data = _ramp(dt, shape=(5, 6, 7))
    p = _write(tmp_path, data)
    v = LazyMrcVolume(p)
    assert v.dtype == np.dtype(dt)
    np.testing.assert_array_equal(v[:], data)
    assert v.pixel_size == pytest.approx(12.5)
    h = read_mrc_header(p)
    assert h.byte_order == "<" and h.axes == (1, 2, 3) and h.next == 0
    assert (h.mx, h.my, h.mz) == (7, 6, 5)
    assert h.cell == pytest.approx((7 * 12.5, 6 * 12.5, 5 * 12.5))
    assert h.origin_stored == (0.0, 0.0, 0.0) and h.imod_stamp == 1146047817


def test_8bit_written_as_signed_with_flag(tmp_path):
    data = np.arange(256, dtype=np.uint8).reshape(4, 8, 8)
    p = _write(tmp_path, data)
    h = read_mrc_header(p)
    assert h.mode == 0 and h.imod_flags & 1 and h.nversion == 20140
    raw = np.fromfile(p, dtype=np.int8, offset=1024, count=1)[0]
    assert raw == -128  # value 0 stored as -128
    assert h.amin == -128.0 and h.amax == 127.0


@pytest.mark.parametrize("dt", ["i2", "f4"])
def test_header_statistics(tmp_path, dt):
    data = _ramp(dt, shape=(4, 5, 6))
    p = _write(tmp_path, data)
    h = read_mrc_header(p)
    d = data.astype(np.float64)
    assert h.amin == pytest.approx(d.min()) and h.amax == pytest.approx(d.max())
    assert h.amean == pytest.approx(d.mean(), rel=1e-5, abs=1e-3)
    import struct

    rms = struct.unpack_from("<f", Path(p).read_bytes()[:1024], 216)[0]
    assert rms == pytest.approx(d.std(), rel=1e-5)


def test_label_names_pandorica(tmp_path):
    from pandorica._version import version

    p = _write(tmp_path, _ramp("i2"), label="stitched")
    head = Path(p).read_bytes()[:1024]
    assert int.from_bytes(head[220:224], "little") == 1
    lab = head[224:304].decode("ascii")
    assert "pandorica" in lab and version in lab and "stitched" in lab


def test_write_refuses_unsupported_type(tmp_path):
    from pandorica.io.mrc import write_mrc_volume_streamed

    with pytest.raises(ValueError, match="int32"):
        write_mrc_volume_streamed(str(tmp_path / "o.mrc"), [], (1, 1, 1), 1.0, dtype=np.int32)


@needs_imod
def test_imod_agrees_with_header_and_stats(tmp_path):
    data = _ramp("i2", shape=(4, 5, 6))
    p = _write(tmp_path, data, px=12.5)
    out = run_imod("header", "-size", "-mode", "-pixel", p).split()
    assert [int(x) for x in out[:3]] == [6, 5, 4] and int(out[3]) == 1
    assert [float(x) for x in out[4:7]] == pytest.approx([12.5, 12.5, 12.5])
    stats = run_imod("clip", "stats", p)
    assert "all" in stats
    row = next(ln for ln in stats.splitlines() if ln.strip().startswith("all"))
    vals = [float(x) for x in re.sub(r"\(.*?\)", " ", row).split()[1:]]  # min max mean std
    assert vals[0] == pytest.approx(data.min()) and vals[1] == pytest.approx(data.max())
    assert vals[2] == pytest.approx(data.mean(), rel=1e-3)


def test_header_floats_read_as_short_decimals(tmp_path):
    # The cell is stored as a 32-bit float: 2048 x 23.2 Å reads back as 47513.6015625. The
    # pixel size must be 23.2 Å exactly, as an Amira header (decimal text) gives it, or a
    # stitch of the same data in MRC and in Amira can differ (a knife-edge choice flips).
    p = tmp_path / "a.mrc"
    make_mrc(
        p,
        np.zeros((2, 3, 2048), np.uint8),
        cell=(2048 * 23.2, 3 * 23.2, 2 * 23.2),
        grid=(2048, 3, 2),
        origin=(-11.6, 0.0, 46.4),
        tilt=(0.0, 0.0, 12.3),
    )
    v = LazyMrcVolume(str(p))
    assert v.pixel_size == 23.2
    assert v.spacing == (23.2, 23.2, 23.2)
    assert read_mrc_header(str(p)).origin_stored == (-11.6, 0.0, 46.4)
    assert v.tilt_angles == (0.0, 0.0, 12.3)


def test_8bit_with_zero_stamp_read(tmp_path):  # review Important 2
    data = (np.arange(4 * 5 * 6) % 251).astype(np.uint8).reshape(4, 5, 6)
    p = make_mrc(tmp_path / "v.mrc", data, stamp=b"\0\0\0\0")
    np.testing.assert_array_equal(LazyMrcVolume(p)[:], data)


def test_8bit_old_style_header_read(tmp_path):  # review Important 2
    data = (np.arange(4 * 5 * 6) % 251).astype(np.uint8).reshape(4, 5, 6)
    p = make_mrc(tmp_path / "v.mrc", data, stamp=b"\0\0\0\0")
    raw = bytearray(Path(p).read_bytes())
    raw[208:212] = b"\0\0\0\0"
    Path(p).write_bytes(bytes(raw))
    np.testing.assert_array_equal(LazyMrcVolume(p)[:], data)


def test_unreadable_byte_order_names_a_fix(tmp_path):  # review Important 2
    p = tmp_path / "v.mrc"
    Path(p).write_bytes(b"\x01" * 1100)
    with pytest.raises(MrcFormatError, match="newstack"):
        LazyMrcVolume(str(p))
