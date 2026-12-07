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
    raw = open(path, "rb").read()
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
