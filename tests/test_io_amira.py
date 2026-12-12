# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Amira file pairing (:func:`pandorica.io.amira.sort_tomogram_files`) and graph reading."""

import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from pandorica.io import amira

_LATTICE_HEAD = "# AmiraMesh BINARY-LITTLE-ENDIAN 2.1\ndefine Lattice 4 4 2\n"
_GRAPH_HEAD = (
    "# AmiraMesh BINARY-LITTLE-ENDIAN 2.1\ndefine VERTEX 2\ndefine EDGE 1\n"
    'Parameters {\n    ContentType "HxSpatialGraph"\n}\n'
)
# macOS writes an AppleDouble "._<name>" companion next to every file on
# exFAT / FAT / network drives: binary metadata, not Amira data.
_APPLEDOUBLE = b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        " + b"\x00" * 64


def _write(path, data):
    mode = "wb" if isinstance(data, bytes) else "w"
    with open(path, mode) as f:
        f.write(data)


def _name(path):
    return path and path.split("/")[-1]


@pytest.mark.parametrize("hidden_first", [True, False])
def test_appledouble_companions_are_ignored(tmp_path, monkeypatch, hidden_first):
    for sec in ("sec01", "sec02"):
        _write(tmp_path / f"{sec}.rec.am", _LATTICE_HEAD)
        _write(tmp_path / f"{sec}.rec_spatialGraph.am", _GRAPH_HEAD)
        _write(tmp_path / f"._{sec}.rec.am", _APPLEDOUBLE)
        _write(tmp_path / f"._{sec}.rec_spatialGraph.am", _APPLEDOUBLE)
    # The directory order depends on the file system; test both extremes.
    listing = sorted(os.listdir(tmp_path), key=lambda f: f.startswith(".") != hidden_first)
    monkeypatch.setattr(amira, "listdir", lambda path: list(listing))

    images, coords = amira.sort_tomogram_files(str(tmp_path))

    assert [_name(p) for p in images] == ["sec01.rec.am", "sec02.rec.am"]
    assert [_name(p) for p in coords] == [
        "sec01.rec_spatialGraph.am",
        "sec02.rec_spatialGraph.am",
    ]


def test_signalling_nan_in_an_optional_field_reads_as_nan_without_warning(tmp_path):
    # Amira marks missing values in optional point fields with signalling NaNs.
    path = str(tmp_path / "g.am")
    coords = np.array([[0, 0.0, 0.0, 0.0], [0, 10.0, 0.0, 0.0], [0, 20.0, 0.0, 0.0]])
    thickness = np.array([1.0, np.nan, 3.0])
    amira.write_spatial_graph(
        path, coords, binary=True, point_float_fields={"thickness": thickness}
    )
    raw = Path(path).read_bytes()
    quiet, signalling = np.float32(np.nan).tobytes(), np.uint32(0x7FA00000).tobytes()
    assert raw.count(quiet) == 1
    _write(path, raw.replace(quiet, signalling))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = amira.read_spatial_graph(path)
    t = g.point_float_fields["thickness"]
    assert t[0] == 1.0 and np.isnan(t[1]) and t[2] == 3.0


def test_binary_blocks_read_past_byte_and_double_fields(tmp_path):
    # A binary AmiraMesh file may declare byte, short or double fields before the int and float
    # ones; the reader must step over them, not stop at the first.
    header = (
        "# AmiraMesh BINARY-LITTLE-ENDIAN 2.1\n\n"
        "define ROWS 3\n\n"
        "ROWS { byte Flags } @1\n"
        "ROWS { double[2] Values } @2\n"
        "ROWS { ushort Codes } @3\n"
        "ROWS { int[2] Matches } @4\n\n"
        "# Data section follows\n"
    )
    flags = np.array([1, 0, 255], "<u1")
    values = np.arange(6, dtype="<f8").reshape(3, 2) / 4
    codes = np.array([7, 65535, 3], "<u2")
    matches = np.array([[0, 1], [2, 3], [4, 5]], "<i4")
    body = b"".join(
        f"@{n}\n".encode() + a.tobytes() + b"\n"
        for n, a in enumerate((flags, values, codes, matches), start=1)
    )
    p = tmp_path / "blocks.am"
    p.write_bytes(header.encode("iso-8859-1") + body)
    _, counts, _, blocks = amira._read_binary_blocks(str(p))
    assert counts["ROWS"] == 3
    assert blocks[1].ravel().tolist() == [1, 0, 255]
    assert np.allclose(blocks[2], values)
    assert blocks[3].ravel().tolist() == [7, 65535, 3]
    assert blocks[4].tolist() == matches.tolist()


def test_written_graph_does_not_depend_on_the_hash_seed(tmp_path):
    # Python orders a set differently in each process. The header must not follow that order,
    # or two identical stitches write files with different checksums.
    script = (
        "import sys\n"
        "import numpy as np\n"
        "from pandorica.io import amira\n"
        "two = np.array([0, 1])\n"
        "amira.write_spatial_graph(\n"
        "    sys.argv[1], np.array([[0, 0.0, 0.0, 0.0], [0, 1.0, 0.0, 1.0]]),\n"
        "    point_int_fields={'SectionIdx': two, 'AtJoint': two},\n"
        "    point_float_fields={'JointAngleDeg': 1.0 * two, 'JointOverallDeg': 2.0 * two},\n"
        ")\n"
    )
    written = []
    for seed in ("1", "2", "3"):
        path = tmp_path / f"seed{seed}.am"
        subprocess.run(
            [sys.executable, "-c", script, str(path)],
            check=True,
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "PYTHONHASHSEED": seed},
        )
        written.append(path.read_bytes())
    assert written[0] == written[1] == written[2]


# --------------------------------------------------------------------------- #
# binary graph encodings: AmiraMesh and Avizo banners, both byte orders
# --------------------------------------------------------------------------- #
def _three_mts():
    return np.array(
        [
            [mt, 100.0 * mt + 1.25 * k, 50.0 - 3.5 * k, 20.0 * k + 0.1 * mt]
            for mt in range(3)
            for k in range(4)
        ]
    )


def _rewrite_graph(src, dst, banner, big):
    """Copy the binary graph ``src`` to ``dst`` under another banner and byte order."""
    raw = Path(src).read_bytes()
    cut = raw.index(amira._DATA_MARKER_BIN) + len(amira._DATA_MARKER_BIN)
    head = raw[:cut].split(b"\n", 1)[1]
    _, _, _, blocks = amira._read_blocks(src)
    with open(dst, "wb") as f:
        f.write(banner.encode() + b"\n" + head)
        for n in sorted(blocks):
            arr = blocks[n]
            f.write(
                b"\n@%d\n" % n + arr.astype(arr.dtype.newbyteorder(">" if big else "<")).tobytes()
            )


@pytest.mark.parametrize(
    "banner, big",
    [
        ("# AmiraMesh BINARY 2.1", True),
        ("# Avizo BINARY-LITTLE-ENDIAN 2.1", False),
        ("# Avizo BINARY 2.1", True),
    ],
)
def test_binary_graph_encodings_read_equal(tmp_path, banner, big):
    src = str(tmp_path / "le.am")
    amira.write_spatial_graph(
        src,
        _three_mts(),
        binary=True,
        point_float_fields={"t": np.arange(12.0)},
        edge_int_fields={"k": np.array([1, 2, 3])},
    )
    dst = str(tmp_path / "other.am")
    _rewrite_graph(src, dst, banner, big)
    a, b = amira.read_spatial_graph(src), amira.read_spatial_graph(dst)
    np.testing.assert_array_equal(a.point_coordinates, b.point_coordinates)
    np.testing.assert_array_equal(a.vertices, b.vertices)
    np.testing.assert_array_equal(a.num_edge_points, b.num_edge_points)
    np.testing.assert_array_equal(a.point_float_fields["t"], b.point_float_fields["t"])
    np.testing.assert_array_equal(a.edge_int_fields["k"], b.edge_int_fields["k"])
    assert b.point_coordinates.dtype.isnative and b.edge_int_fields["k"].dtype.isnative


def test_graph_with_unknown_banner_refused(tmp_path):
    p = tmp_path / "x.am"
    p.write_bytes(b"# Something else\n\ndefine VERTEX 0\n")
    with pytest.raises(amira.AmiraFormatError, match="names no ASCII or BINARY encoding"):
        amira.read_spatial_graph(str(p))


# --------------------------------------------------------------------------- #
# binary and ASCII graphs carry the same content
# --------------------------------------------------------------------------- #
def test_binary_and_ascii_graphs_read_back_equal(tmp_path):
    coords = _three_mts()
    fields = {
        "point_int_fields": {"SectionIdx": np.repeat([0, 1, 2], 4)},
        "point_float_fields": {"JointAngleDeg": np.r_[np.nan, np.linspace(0.1, 33.3, 11)]},
        "edge_int_fields": {"NJoints": np.array([0, 2, 5])},
        "edge_float_fields": {"MaxJointAngleDeg": np.array([1.0 / 3.0, np.nan, 12.5])},
    }
    a_path, b_path = str(tmp_path / "a.am"), str(tmp_path / "b.am")
    amira.write_spatial_graph(a_path, coords, **fields)
    amira.write_spatial_graph(b_path, coords, binary=True, **fields)
    a, b = amira.read_spatial_graph(a_path), amira.read_spatial_graph(b_path)
    np.testing.assert_array_equal(a.point_coordinates, b.point_coordinates)
    np.testing.assert_array_equal(a.vertices, b.vertices)
    np.testing.assert_array_equal(a.edge_connectivity, b.edge_connectivity)
    np.testing.assert_array_equal(a.num_edge_points, b.num_edge_points)
    for kind in ("point_int_fields", "edge_int_fields"):
        assert getattr(a, kind).keys() == getattr(b, kind).keys()
        for k in getattr(a, kind):
            np.testing.assert_array_equal(getattr(a, kind)[k], getattr(b, kind)[k])
    for kind in ("point_float_fields", "edge_float_fields"):
        assert getattr(a, kind).keys() == getattr(b, kind).keys()
        for k in getattr(a, kind):
            # 32-bit floats in a binary file; assert_array_equal takes NaN as equal to NaN
            np.testing.assert_array_equal(
                getattr(a, kind)[k].astype(np.float32), getattr(b, kind)[k].astype(np.float32)
            )


def test_empty_binary_graph_reads_back_empty(tmp_path):  # Review Focus 3
    p = str(tmp_path / "e.am")
    amira.write_spatial_graph(p, np.empty((0, 4)), binary=True)
    assert amira.read_segmented_points(p).shape == (0, 4)


def test_binary_graph_layout_matches_amira(tmp_path):
    """Amira writes ``# Data section follows\\n@1\\n<data>\\n@2\\n ... <data>\\n``."""
    p = str(tmp_path / "g.am")
    amira.write_spatial_graph(p, _three_mts(), binary=True)
    raw = Path(p).read_bytes()
    assert b"# Data section follows\n@1\n" in raw and raw.endswith(b"\n")
    assert amira.read_segmented_points(p).shape == (12, 4)
