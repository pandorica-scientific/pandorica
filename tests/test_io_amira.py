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


# --------------------------------------------------------------------------- #
# label groups: names and colours for nodes, points and segments
# --------------------------------------------------------------------------- #
_KMT = amira.LabelGroup(
    {"Pole1": (1, (1.0, 0.0, 0.0)), "Pole2": (2, (0.0, 0.0, 0.900000035762787))},
    color=(0.8, 0.8, 0.800000011920929),
)


def _graph():
    """Three microtubules of four points; the third starts at the last node of the first."""
    g = amira.SpatialGraph.from_segmented_points(_three_mts())
    g.edge_connectivity[2, 0] = 1
    return g


def _written(tmp_path, graph, binary):
    path = str(tmp_path / "g.am")
    amira.write_spatial_graph(path, graph, binary=binary)
    header = Path(path).read_bytes().split(b"# Data section follows")[0].decode("iso-8859-1")
    return amira.read_spatial_graph(path), header


@pytest.mark.parametrize("binary", [True, False])
@pytest.mark.parametrize(
    "scope, field, values",
    [
        ("nodes", "vertex_int_fields", [0, 1, 0, 2, 0, 0]),
        ("segments", "edge_int_fields", [0, 2, 1]),
        ("points", "point_int_fields", [1, 1, 0, 0] + [0, 2, 2, 2] + [0] * 4),
    ],
)
def test_nodes_segments_and_points_can_each_have_a_label(tmp_path, binary, scope, field, values):
    plain = _graph()
    labelled = plain.with_labels("KMT", _KMT, **{scope: values})
    assert not plain.label_groups and not getattr(plain, field)  # the graph itself stays as it is
    back, header = _written(tmp_path, labelled, binary)
    every = ("vertex_int_fields", "edge_int_fields", "point_int_fields")
    assert {f: getattr(back, f)["KMT"].tolist() for f in every if getattr(back, f)} == {
        field: values
    }
    # As Amira writes a label group itself.
    block = """
    KMT {
        Pole1 {
            Color 1 0 0,
            Id 1
        }
        Pole2 {
            Color 0 0 0.900000035762787,
            Id 2
        }
        Id 0,
        Color 0.8 0.8 0.800000011920929
    }
"""
    assert header.count(block) == 1


def test_a_label_can_go_on_an_entire_segment(tmp_path):
    graph = _graph().with_labels("KMT", _KMT, segments=[1, 0, 0], whole=True)
    back, header = _written(tmp_path, graph, True)
    assert back.edge_int_fields["KMT"].tolist() == [1, 0, 0]
    assert back.point_int_fields["KMT"].tolist() == [1] * 4 + [0] * 8
    # Its two nodes, also the one that the third segment, without a label, shares.
    assert back.vertex_int_fields["KMT"].tolist() == [1, 1, 0, 0, 0, 0]
    assert header.count("\n    KMT {\n") == 1

    # A node between two labels has neither.
    graph = _graph().with_labels("KMT", _KMT, segments=[1, 0, 2], whole=True)
    assert graph.vertex_int_fields["KMT"].tolist() == [1, 0, 0, 0, 0, 2]


def test_a_graph_can_have_several_label_groups_beside_its_other_fields(tmp_path):
    graph = _graph()
    graph.edge_int_fields["NJoints"] = np.array([0, 2, 5])
    seen = amira.LabelGroup({"Seen": (7, (0.0, 1.0, 0.0))})
    graph = graph.with_labels("KMT", _KMT, segments=[1, 0, 2], nodes=[1, 1, 0, 0, 0, 2])
    graph = graph.with_labels("Review", seen, segments=[7, 0, 0])
    back, header = _written(tmp_path, graph, True)
    assert {k: v.tolist() for k, v in back.edge_int_fields.items()} == {
        "NJoints": [0, 2, 5],
        "KMT": [1, 0, 2],
        "Review": [7, 0, 0],
    }
    assert "\n    KMT {\n        Pole1 {" in header and "\n    Review {\n        Seen {" in header
    assert "\n    NJoints {\n" not in header  # numbers, not labels


@pytest.mark.parametrize(
    "labels, message",
    [
        ({}, "nodes, segments or points"),
        ({"segments": [0, 3, 0]}, "'KMT': no label has the value 3"),
        ({"segments": [0, 1]}, "'KMT': 2 labels for 3 segments"),
        ({"points": [0.5] * 12}, "'KMT': labels are whole numbers"),
        ({"points": [1] * 12, "whole": True}, "an entire segment"),
        ({"segments": [1] * 3, "nodes": [1] * 6, "whole": True}, "an entire segment"),
    ],
)
def test_labels_that_do_not_fit_are_refused(labels, message):
    with pytest.raises(ValueError, match=message):
        _graph().with_labels("KMT", _KMT, **labels)


@pytest.mark.parametrize("binary", [True, False])
def test_the_labels_a_graph_came_with_keep_their_names_and_colours(tmp_path, binary):
    """Read it, add a group, write it: what was labelled before is still named."""
    path = str(tmp_path / "in.am")
    graph = _graph().with_labels("KMT", _KMT, segments=[1, 0, 2], nodes=[0] * 5 + [1])
    amira.write_spatial_graph(path, graph, binary=binary)
    read = amira.read_spatial_graph(path)
    assert read.label_groups == {"KMT": _KMT}
    seen = amira.LabelGroup({"Seen": (1, (0.0, 1.0, 0.0))})
    back, _ = _written(tmp_path, read.with_labels("Review", seen, points=[1] * 12), binary)
    assert back.label_groups == {"KMT": _KMT, "Review": seen}
    # A group whose field is taken out goes with it.
    del read.edge_int_fields["KMT"], read.vertex_int_fields["KMT"]
    back, header = _written(tmp_path, read, binary)
    assert not back.label_groups and "KMT" not in header


def test_label_groups_as_amira_writes_them_are_read(tmp_path):
    """With labels inside labels, names with a hyphen, and colours in Amira's own code as well."""
    path = tmp_path / "g.am"
    amira.write_spatial_graph(str(path), _graph().with_labels("KMT", _KMT, segments=[1, 0, 2]))
    ours = """        Pole1 {
            Color 1 0 0,
            Id 1
        }
"""
    theirs = """        Centrosome-0 {
            Color 0.800000011920929 0.5 0,
            &Color "AAAAAwAAACYAP/AAAAAA==",
            Id 1,
            Inner {
                Color 0 1 0,
                Id 4
            }
        }
        "No value" {
            Color 0 1 0
        }
        Twice {
            Id 1
        }
        "Two words" {
            Color 1 0 .,
            Id 9
        }
        Bright {
            Color 255 0 0,
            Id 10
        }
        Large {
            Id 2147483648
        }
        Other {
            Id 5,
            Inner {
                Id 6
            }
        }
        {
            Id 7
        }
"""
    text = path.read_text(encoding="iso-8859-1")
    assert text.count(ours) == 1
    unused = "    Gone {\n        Label0 {\n            Id 1\n        }\n    }\n    KMT {\n"
    text = text.replace(ours, theirs).replace("\n    KMT {\n", f"\n{unused}")
    path.write_text(text, encoding="iso-8859-1")
    groups = amira.read_spatial_graph(str(path)).label_groups
    assert list(groups) == ["KMT"]  # a group without a field labels nothing
    group = groups["KMT"]
    assert group.color == _KMT.color
    assert group.labels == {
        "Inner": (4, (0.0, 1.0, 0.0)),
        "Centrosome-0": (1, (0.800000011920929, 0.5, 0.0)),
        "Two_words": (9, (1.0, 0.0, 0.0)),
        "Bright": (10, (1.0, 0.0, 0.0)),
        "Other_Inner": (6, (1.0, 0.0, 0.0)),
        "Other": (5, (1.0, 0.0, 0.0)),
        "_": (7, (1.0, 0.0, 0.0)),
        "Pole2": (2, (0.0, 0.0, 0.900000035762787)),
    }


def _header_with(tmp_path, block):
    """A graph with the label group KMT whose labels are the text ``block``."""
    path = tmp_path / "h.am"
    graph = _graph().with_labels("KMT", amira.LabelGroup({}), segments=[0] * 3)
    amira.write_spatial_graph(str(path), graph)
    text = path.read_text(encoding="iso-8859-1")
    assert text.count("    KMT {\n        Id 0,") == 1
    text = text.replace("    KMT {\n        Id 0,", f"{block}\n        Id 0,")
    path.write_text(text, encoding="iso-8859-1")
    return amira.read_spatial_graph(str(path)).label_groups


def test_labels_of_the_same_name_in_different_branches_all_stay(tmp_path):
    leaf = "Fibers {{\n Label0 {{\n Id {} \n }}\n }}"
    poles = "\n".join(f"Pole{i} {{\n {leaf.format(i)}\n }}" for i in (1, 2, 3))
    groups = _header_with(tmp_path, f"    KMT {{\n{poles}")
    assert sorted(v for v, _ in groups["KMT"].labels.values()) == [1, 2, 3]
    clash = "A_X {\n Id 1\n }\n X {\n Id 2\n }\n A {\n X {\n Id 4\n }\n Id 3\n }"
    groups = _header_with(tmp_path, f"    KMT {{\n{clash}")
    assert {name: v for name, (v, _) in groups["KMT"].labels.items()} == {
        "A_X": 1,
        "X": 2,
        "A_X_4": 4,
        "A": 3,
    }


def test_text_with_braces_hides_no_label_group(tmp_path):
    path = str(tmp_path / "g.am")
    graph = _graph().with_labels("KMT", _KMT, segments=[1, 0, 2])
    amira.write_spatial_graph(path, graph, history=["{", '"a": 1', "}", 'half a "quote'])
    assert amira.read_spatial_graph(path).label_groups == {"KMT": _KMT}
    state = '    History {\n        State "create {\n  set \\"a\\" {\n  done"\n    }\n    KMT {'
    assert list(_header_with(tmp_path, state)) == ["KMT"]


def test_a_label_group_without_labels_stays_one(tmp_path):
    green = amira.LabelGroup({}, color=(0.0, 1.0, 0.0))
    graph = _graph().with_labels("Empty", green, nodes=[0] * 6)
    back, header = _written(tmp_path, graph, True)
    assert back.label_groups == {"Empty": green} and "Label0" not in header


def test_the_graph_with_labels_shares_no_field_list_with_the_first():
    first = _graph()
    second = first.with_labels("KMT", _KMT, nodes=[1] * 6)
    second.edge_int_fields["N"] = np.zeros(3, int)
    assert not first.edge_int_fields and not first.label_groups


def test_a_header_that_cannot_be_written_leaves_the_file_whole(tmp_path):
    path = tmp_path / "g.am"
    amira.write_spatial_graph(str(path), _graph())
    before = path.read_bytes()
    with pytest.raises(UnicodeEncodeError):
        amira.write_spatial_graph(str(path), _graph(), history=["Mikrotubuł"])
    assert path.read_bytes() == before


def test_names_and_values_of_a_label_group_are_checked():
    graph = _graph().with_labels("KMT", _KMT, segments=[1, 0, 0])
    with pytest.raises(ValueError, match="already has a field 'KMT'"):
        graph.with_labels("KMT", _KMT, points=[1] * 12)
    graph.point_float_fields["thickness"] = np.ones(12)
    with pytest.raises(ValueError, match="already has a field 'thickness'"):
        graph.with_labels("thickness", _KMT, points=[1] * 12)
    for name in ("K-fibers", "NumEdgePoints", "Units"):
        with pytest.raises(ValueError, match=f"'{name}'"):
            graph.with_labels(name, _KMT, segments=[1, 0, 0])


_RED = (1.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "labels",
    [
        {"A b": (1, _RED)},
        {"Mikrotubuł": (1, _RED)},
        {"A": (1, _RED), "B": (1, _RED)},
        *({"A": (value, _RED)} for value in (0, -1, 1.5, True, 2**31)),
        *({"A": (1, c)} for c in ((1, 0), (1, 0, 0, 1), (255, 0, 0), (1, 0, float("nan")))),
    ],
)
def test_a_label_group_that_amira_could_not_hold_is_refused(labels):
    with pytest.raises(ValueError, match="label"):
        amira.LabelGroup(labels)


def test_the_colour_of_no_label_is_checked_too():
    with pytest.raises(ValueError, match="colour"):
        amira.LabelGroup({}, color=(0, 0, 2))
    assert amira.LabelGroup({"A": (np.int64(3), (1, 0, 0))}).labels["A"][0] == 3
