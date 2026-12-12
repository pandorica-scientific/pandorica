# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Amira volumes of every supported data type and byte order; the shared slab reader."""

import numpy as np
import pytest
from pathlib import Path

from pandorica.io._raw import RawVolume
from pandorica.io.amira import (
    AmiraFormatError,
    LazyAmiraVolume,
    read_amira_volume,
    write_amira_volume_streamed,
)

_TYPES = {"byte": "u1", "sbyte": "i1", "short": "i2", "ushort": "u2", "float": "f4"}


def _amira(
    path,
    data,
    type_name,
    *,
    banner="# AmiraMesh BINARY-LITTLE-ENDIAN 2.1",
    field="Data",
    big=False,
    extra="",
    lattice_suffix="",
):
    nz, ny, nx = data.shape
    head = (
        f"{banner}\n\n\ndefine Lattice {nx} {ny} {nz}\n\n"
        "Parameters {\n"
        f"    BoundingBox 0 {(nx - 1) * 10.0} 0 {(ny - 1) * 10.0} 0 {(nz - 1) * 10.0},\n"
        '    CoordType "uniform"\n'
        "}\n\n"
        f"{extra}"
        f"Lattice {{ {type_name} {field} }} @1{lattice_suffix}\n\n"
        "# Data section follows\n@1\n"
    )
    order = ">" if big else "<"
    body = np.ascontiguousarray(data.astype(np.dtype(order + _TYPES[type_name]))).tobytes()
    with open(path, "wb") as f:
        f.write(head.encode("latin-1") + body + b"\n")
    return str(path)


def _ramp(dt, shape=(3, 5, 6)):
    info = np.iinfo(dt) if np.dtype(dt).kind in "iu" else None
    n = int(np.prod(shape))
    if info is None:
        return np.linspace(-1000.5, 1000.25, n, dtype=dt).reshape(shape)
    return np.linspace(info.min, info.max, n).astype(dt).reshape(shape)


@pytest.mark.parametrize("type_name", ["short", "ushort", "float"])
def test_reads_16bit_and_float_little_endian(tmp_path, type_name):
    data = _ramp(_TYPES[type_name])
    v = LazyAmiraVolume(_amira(tmp_path / "v.am", data, type_name))
    assert v.dtype == np.dtype(_TYPES[type_name]) and v.dtype.isnative
    np.testing.assert_array_equal(v[:], data)
    np.testing.assert_array_equal(read_amira_volume(v.path)[0], data)


def test_reads_big_endian_short_as_native(tmp_path):
    data = _ramp("i2")
    p = _amira(tmp_path / "v.am", data, "short", banner="# AmiraMesh BINARY 2.1", big=True)
    v = LazyAmiraVolume(p)
    assert v.dtype == np.dtype("int16") and v.dtype.isnative
    np.testing.assert_array_equal(v[:], data)
    np.testing.assert_array_equal(v[1], data[1])
    np.testing.assert_array_equal(read_amira_volume(p)[0], data)


def test_reads_avizo_banner(tmp_path):
    data = _ramp("u2")
    p = _amira(tmp_path / "v.am", data, "ushort", banner="# Avizo BINARY-LITTLE-ENDIAN 2.1")
    np.testing.assert_array_equal(LazyAmiraVolume(p)[:], data)


def test_reads_avizo_big_endian(tmp_path):
    data = _ramp("f4")
    p = _amira(tmp_path / "v.am", data, "float", banner="# Avizo BINARY 2.1", big=True)
    np.testing.assert_array_equal(LazyAmiraVolume(p)[:], data)


def test_reads_field_name_other_than_data(tmp_path):
    data = _ramp("f4")
    p = _amira(tmp_path / "v.am", data, "float", field="ScalarField")
    np.testing.assert_array_equal(LazyAmiraVolume(p)[:], data)


def test_sbyte_still_shifted_to_uint8(tmp_path):
    data = _ramp("i1")
    v = LazyAmiraVolume(_amira(tmp_path / "v.am", data, "sbyte"))
    assert v.dtype == np.uint8
    np.testing.assert_array_equal(v[:], (data.astype(np.int16) + 128).astype(np.uint8))


def test_refuses_label_field(tmp_path):
    data = np.zeros((2, 3, 4), np.uint8)
    p = _amira(tmp_path / "v.am", data, "byte", field="Labels")
    with pytest.raises(AmiraFormatError, match="label"):
        LazyAmiraVolume(p)


def test_refuses_materials_block(tmp_path):
    data = np.zeros((2, 3, 4), np.uint8)
    p = _amira(tmp_path / "v.am", data, "byte", extra="Materials {\n    Exterior {\n    }\n}\n\n")
    with pytest.raises(AmiraFormatError, match="label"):
        LazyAmiraVolume(p)


def test_refuses_two_lattices(tmp_path):
    data = np.zeros((2, 3, 4), np.uint8)
    p = _amira(tmp_path / "v.am", data, "byte", extra="Lattice { float Other } @2\n")
    with pytest.raises(AmiraFormatError, match="more than one"):
        LazyAmiraVolume(p)


def test_refuses_compressed_lattice(tmp_path):
    data = np.zeros((2, 3, 4), np.uint8)
    p = _amira(tmp_path / "v.am", data, "byte", lattice_suffix="(HxZip,1234)")
    with pytest.raises(AmiraFormatError, match="compressed"):
        LazyAmiraVolume(p)


@pytest.mark.parametrize("type_name", ["int", "double"])
def test_refuses_int_and_double(tmp_path, type_name):
    p = tmp_path / "v.am"
    p.write_bytes(
        b"# AmiraMesh BINARY-LITTLE-ENDIAN 2.1\n\ndefine Lattice 2 2 2\n\n"
        + f"Lattice {{ {type_name} Data }} @1\n\n@1\n".encode()
        + bytes(64)
    )
    with pytest.raises(AmiraFormatError, match=type_name):
        LazyAmiraVolume(str(p))


def test_raw_volume_flip_rows_then_decimate(tmp_path):
    data = np.arange(4 * 7 * 6, dtype=np.uint8).reshape(4, 7, 6)  # ny = 7: not 1 mod 2
    p = tmp_path / "raw.dat"
    p.write_bytes(data.tobytes())
    v = RawVolume(str(p), 0, (4, 7, 6), np.dtype("u1"), downscale=2, flip_rows=True)
    np.testing.assert_array_equal(v[:], data[::2, ::-1, :][:, ::2, ::2])
    np.testing.assert_array_equal(v[1], data[2, ::-1, :][::2, ::2])
    full = RawVolume(str(p), 0, (4, 7, 6), np.dtype("u1"), flip_rows=True)
    np.testing.assert_array_equal(full[1:3], data[1:3, ::-1, :])


def test_raw_volume_big_endian_comes_out_native(tmp_path):
    data = _ramp("u2")
    p = tmp_path / "raw.dat"
    p.write_bytes(data.astype(">u2").tobytes())
    v = RawVolume(str(p), 0, data.shape, np.dtype(">u2"))
    assert v.dtype.isnative and v[:].dtype.isnative
    np.testing.assert_array_equal(v[:], data)


def test_raw_volume_short_file(tmp_path):
    p = tmp_path / "raw.dat"
    p.write_bytes(bytes(10))
    with pytest.raises(ValueError, match="expected"):
        RawVolume(str(p), 0, (2, 3, 4), np.dtype("u1"))


@pytest.mark.parametrize(
    "dt,name", [("u1", "byte"), ("i2", "short"), ("u2", "ushort"), ("f4", "float")]
)
def test_writer_states_type(tmp_path, dt, name):
    data = _ramp(dt)
    slab = tmp_path / "slab.dat"
    slab.write_bytes(data.astype("<" + dt).tobytes())
    p = str(tmp_path / "out.am")
    write_amira_volume_streamed(p, [str(slab)], data.shape, 10.0, dtype=np.dtype(dt))
    head = Path(p).read_bytes()[:4000].decode("latin-1")
    assert f"Lattice {{ {name} Data }} @1" in head
    assert f" {name}, uniform coordinates" in head
    v = LazyAmiraVolume(p)
    assert v.dtype == np.dtype(dt)
    np.testing.assert_array_equal(v[:], data)


def test_writer_byte_header_unchanged(tmp_path):
    data = np.zeros((2, 3, 4), np.uint8)
    slab = tmp_path / "slab.dat"
    slab.write_bytes(data.tobytes())
    p = str(tmp_path / "out.am")
    write_amira_volume_streamed(p, [str(slab)], data.shape, 10.0)
    head = Path(p).read_bytes().split(b"\n@1\n")[0].decode("utf-8").splitlines()
    head = [ln for ln in head if not ln.startswith("# pandorica v")]
    assert head == [
        "# AmiraMesh BINARY-LITTLE-ENDIAN 3.0",
        "# PANDORICA - Serial Stitcher",
        head[2],  # licence line with the current year
        "",
        "",
        "define Lattice 4 3 2",
        "",
        "Parameters {",
        "    Units {",
        '        Coordinates "\xc5"',
        "    }",
        '    DataWindow "0.000000 255.000000",',
        '    Content "4x3x2 byte, uniform coordinates",',
        "    BoundingBox 0 30.0 0 20.0 0 10.0,",
        '    CoordType "uniform"',
        "}",
        "",
        "Lattice { byte Data } @1",
        "",
        "# Data section follows",
    ]
