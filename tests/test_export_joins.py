# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The joins in the exported files: sure ones inside a microtubule, possible ones as labelled
segments of their own."""

import json
import re
import shutil

import numpy as np
import pytest

from pandorica.io.amira import read_spatial_graph
from pandorica.stitch.dataset import Dataset, Section, load_dataset
from pandorica.stitch.possible import microtubules_only
from pandorica.stitch.refine.settings import RefineSettings
from pandorica.stitch.stitch import export_stitched
from pandorica.stitch.transform.solver import make_pose
from tests.cut_maker import make_result

HERE = make_pose(0.0, 0.0, 0.0, 1.0)


def _piece(pid, x, z0=0.0, dx=0.0, n=12, down=False):
    """One piece 1,650 Å deep, drifting ``dx`` Å in X; traced from its top with ``down``."""
    t = np.linspace(0.0, 1.0, n)
    rows = np.column_stack([np.full(n, pid), x + dx * t, np.full(n, 5000.0), z0 + 1650.0 * t])
    return rows[::-1] if down else rows


def _stack(folder, *sections, amira=True):
    return Dataset(
        folder=str(folder),
        sections=[
            Section(f"s{i}", i, None, None, np.vstack(pieces)) for i, pieces in enumerate(sections)
        ],
    )


def _export(folder, sections, cuts, **kwargs):
    ds = _stack(folder, *sections)
    written = export_stitched(
        ds, [HERE] * len(sections), str(folder / "out"), write_volume=False, cuts=cuts, **kwargs
    )
    with open(written["record"]) as f:
        return written, read_spatial_graph(written["graph"]), json.load(f)


def _filaments(graph):
    """Per filament its points and its fields by point, in the file's order."""
    ends = np.cumsum(graph.num_edge_points)
    return [slice(b - n, b) for b, n in zip(ends, graph.num_edge_points, strict=True)]


def test_a_sure_join_is_one_filament_whatever_its_pieces_do_in_the_plane(tmp_path):
    """The pieces drift 70 Å one way and back: 180° apart seen from above, 5° in 3D."""
    sections = [[_piece(0, 5000, dx=70)], [_piece(0, 5070, dx=-70)]]
    _, graph, record = _export(tmp_path, sections, [make_result([(0, 1, 0, 0)])])
    assert len(graph.num_edge_points) == 1
    assert graph.edge_float_fields["MaxJointAngleDeg"][0] < 6
    assert record["interfaces"][0]["joins"] == [[0, 1, 0, 0]]


def test_the_filament_runs_through_the_ends_the_join_names(tmp_path):
    sections = [[_piece(0, 5000, down=True)], [_piece(4, 5000, down=True)]]
    _, graph, record = _export(tmp_path, sections, [make_result([(0, 0, 4, 1)])])
    z = graph.point_coordinates[:, 2]
    assert np.all(np.diff(z) >= 0) and z[-1] == pytest.approx(3300)
    assert record["interfaces"][0]["joins"] == [[0, 0, 4, 1]]


_LABELS = ["Possible_level_1", "Possible_level_2", "Possible_level_3"]


def _possible(graph):
    """Which segments are possible joins, by the label group."""
    return np.asarray(graph.edge_int_fields["Joins"]) > 0


def test_a_possible_join_is_a_labelled_segment_between_the_two_ends(tmp_path):
    sections = [
        [_piece(0, 1000), _piece(1, 2000)],
        [_piece(0, 1000), _piece(1, 2100, down=True)],
        [_piece(0, 1000), _piece(1, 2200)],
    ]
    reason = "another partner is nearly as good"
    cuts = [
        make_result([(0, 1, 0, 0)], [((1, 1, 1, 1), 3, reason)]),
        make_result([(0, 1, 0, 0)], [((1, 0, 1, 0), 1, reason)]),
    ]
    written, graph, record = _export(tmp_path, sections, cuts)
    assert graph.num_edge_points.tolist() == [36, 12, 12, 12, 2, 2]  # one through, three alone
    assert graph.edge_int_fields["Joins"].tolist() == [0, 0, 0, 0, 3, 1]
    assert graph.edge_int_fields["PossibleJoin"].tolist() == [0, 0, 0, 0, 1, 2]
    assert graph.edge_int_fields["ChainLength"].tolist() == [3, 1, 1, 1, 0, 0]
    # The segments run from node to node of the microtubules and add no node.
    assert graph.n_vertices == 8
    lines = graph.point_coordinates[-4:].reshape(2, 2, 3)
    np.testing.assert_array_equal(lines, graph.vertices[graph.edge_connectivity[-2:]])
    np.testing.assert_allclose(lines[:, :, 0], [[2000, 2100], [2100, 2200]], atol=0.01)
    np.testing.assert_allclose(lines[:, :, 2], [[1650, 1650], [3300, 3300]], atol=0.01)
    assert graph.point_int_fields["SectionIdx"][-4:].tolist() == [0, 1, 1, 2]

    with open(written["graph"], "rb") as f:
        header = f.read().split(b"# Data section follows")[0].decode("iso-8859-1")
    for i, name in enumerate(_LABELS, 1):
        assert re.search(
            rf"\n        {name} {{\n            Color [\d. ]+,\n            Id {i}\n", header
        )
    # As in Amira's own graphs, 0 is "no label": a microtubule, in the group's own colour.
    assert "\n        Id 0,\n        Color 0.75 0.75 0.75\n    }\n" in header
    assert sorted(p.name for p in (tmp_path / "out").glob("*.am")) == ["stitched_spatialGraph.am"]

    first, second = record["interfaces"]
    assert first["possible"] == [{"number": 1, "join": [1, 1, 1, 1], "level": 3, "reason": reason}]
    assert second["possible"][0]["number"] == 2 and first["seam"] == {"g_A": 0.0, "b": 1.0}


def test_the_microtubules_are_the_same_with_and_without_possible_joins(tmp_path):
    sections = [[_piece(0, 1000), _piece(1, 2000)], [_piece(0, 1000), _piece(1, 2100)]]
    _, plain, _ = _export(tmp_path / "a", sections, [make_result([(0, 1, 0, 0)])])
    cuts = [make_result([(0, 1, 0, 0)], [((1, 1, 1, 0), 2, "x")])]
    _, graph, _ = _export(tmp_path / "b", sections, cuts)
    assert not np.any(_possible(plain)) and _possible(graph).sum() == 1
    alone = microtubules_only(graph)
    for name in ("vertices", "edge_connectivity", "num_edge_points", "point_coordinates"):
        np.testing.assert_array_equal(getattr(alone, name), getattr(plain, name))
    for scope in ("edge_int_fields", "edge_float_fields", "point_int_fields", "point_float_fields"):
        with_it, without = getattr(alone, scope), getattr(plain, scope)
        assert with_it.keys() == without.keys()
        for name in without:
            np.testing.assert_array_equal(with_it[name], without[name])


def test_a_stitched_graph_read_as_a_section_gives_its_microtubules_only(tmp_path):
    """Two stitched parts of a stack can be stitched in their turn."""
    sections = [[_piece(0, 1000), _piece(1, 2000)], [_piece(0, 1000), _piece(1, 2100)]]
    cuts = [make_result([(0, 1, 0, 0)], [((1, 1, 1, 0), 2, "x")])]
    parts = tmp_path / "parts"
    parts.mkdir()
    for n in (1, 2):
        written, graph, _ = _export(tmp_path / str(n), sections, cuts)
        shutil.copy(written["graph"], parts / f"part{n}_spatialGraph.am")
    ds = load_dataset(str(parts))
    assert [len(np.unique(s.coords[:, 0])) for s in ds.sections] == [3, 3]
    assert (
        _possible(graph).sum() == 1
        and len(ds.sections[0].coords) == len(graph.point_coordinates) - 2
    )
    assert sum("1 possible join of an earlier stitch left out" in note for note in ds.notes) == 2


def test_the_segment_joins_the_right_microtubules_after_the_clean_up(tmp_path):
    """The clean-up removes a copy that comes before them, so ids and places differ."""
    sections = [
        [_piece(0, 1000, n=9), _piece(1, 1000), _piece(2, 5000)],
        [_piece(0, 9000), _piece(1, 5100)],
    ]
    cuts = [make_result(possible=[((2, 1, 1, 0), 2, "x")])]
    said = []
    _, graph, _ = _export(tmp_path, sections, cuts, refine=RefineSettings(), log=said.append)
    assert graph.num_edge_points.tolist()[4:] == [2]
    assert "possible joins: 1, each a segment of its own (label group Joins)" in said
    xyz = graph.point_coordinates
    np.testing.assert_allclose(xyz[-2:, 0], [5000, 5100], atol=0.01)
    assert graph.edge_int_fields["GapJoins"][-1] == 0
    # Its two points repeat the two ends, their fields included.
    starts = np.r_[0, np.cumsum(graph.num_edge_points)]
    tips = np.r_[starts[:4], starts[1:5] - 1]
    ends = [next(i for i in tips if np.all(xyz[i] == p)) for p in xyz[-2:]]
    for values in (*graph.point_int_fields.values(), *graph.point_float_fields.values()):
        assert values[-2:].tolist() == values[ends].tolist()
    assert graph.point_int_fields["PieceId"][-2:].tolist() == [2, 1]


def test_an_export_that_fails_leaves_the_earlier_run_whole(tmp_path, monkeypatch):
    """And one without removed tracks leaves none of an earlier run's."""
    sections = [[_piece(0, 1000), _piece(1, 1000)], [_piece(0, 9000)]]
    cuts = [make_result(possible=[((0, 1, 0, 0), 2, "x")])]
    _export(tmp_path, sections, cuts, refine=RefineSettings())
    names = ["stitched_spatialGraph.am", "stitched_spatialGraph_removed.am"]
    earlier = [tmp_path / "out" / name for name in names]
    earlier[1].write_bytes(b"an earlier run's")
    before = [p.read_bytes() for p in earlier]

    with monkeypatch.context() as mp:
        mp.setattr("pandorica.stitch.chain.path_order", None)
        with pytest.raises(TypeError):
            _export(tmp_path, sections, cuts)
    assert [p.read_bytes() for p in earlier] == before

    _export(tmp_path, [[_piece(0, 1000)], [_piece(0, 9000)]], [make_result()])
    assert not earlier[1].exists()


def test_a_cut_that_is_not_placed_is_recorded_so(tmp_path):
    cuts = [make_result(placed=False), make_result([(0, 1, 0, 0)])]
    _, graph, record = _export(tmp_path, [[_piece(0, 9)]] * 3, cuts)
    first, second = record["interfaces"]
    assert (first["placed"], first["chained"], first["joins"]) == (False, False, [])
    assert (second["placed"], second["chained"]) == (True, True)
    assert sorted(graph.edge_int_fields["ChainLength"].tolist()) == [1, 2]


def test_a_possible_join_on_a_removed_piece_is_listed_as_lost(tmp_path):
    """The clean-up removes a chain that lies on another; a possible join at its end goes too."""
    short = _piece(1, 1010, n=4)
    short[:, 3] = 1450 + np.linspace(0, 200, 4)
    sections = [[_piece(0, 1000), short], [_piece(0, 1000), _piece(1, 1400)]]
    sections[0].append(_piece(2, 5000))
    sections[1].append(_piece(2, 5100))
    cuts = [make_result([(0, 1, 0, 0)], [((1, 1, 1, 0), 2, "x"), ((2, 1, 2, 0), 1, "x")])]
    _, graph, record = _export(tmp_path, sections, cuts, refine=RefineSettings())
    (cut,) = record["interfaces"]
    assert [p["number"] for p in cut["possible"]] == [2] and cut["joins"] == [[0, 1, 0, 0]]
    assert record["refine"]["end"]["removed_possible"] == [[1, 0, 1, 1, 1, 0]]
    # The other one keeps its number.
    assert graph.edge_int_fields["PossibleJoin"][_possible(graph)].tolist() == [2]


def _over_a_gap():
    """A microtubule traced in sections 0 and 2 and missing in section 1, beside others."""
    many = [_piece(i, 20000 + 3000 * i) for i in range(1, 10)]
    return [[_piece(0, 1000), *many], many, [_piece(0, 1000), *many]]


@pytest.mark.parametrize(
    "sure, possible, joined",
    [
        (9, [], True),
        (7, [], False),  # few sure joins at the first cut: most of its ends are free
        (9, [((0, 1, 9, 0), 1, "x")], False),  # the end may belong to another
    ],
)
def test_joins_across_a_missing_section_need_sure_cuts_and_free_ends(
    tmp_path, sure, possible, joined
):
    through = [(i, 1, i, 0) for i in range(1, 10)]
    first = make_result(through[:sure], possible)
    if possible:
        first = make_result(through[: sure - 1], possible)
    cuts = [first, make_result(through)]
    _, _, record = _export(tmp_path, _over_a_gap(), cuts, refine=RefineSettings())
    assert bool(record["refine"]["end"]["gap_joins"]) == joined


def test_a_stub_is_kept_when_what_is_near_it_may_be_its_own_other_half(tmp_path):
    """A 200 Å stub under a cut: the clean-up takes short pieces beside another track away, but
    a possible join says that the track beside it may be the same microtubule."""
    stub = _piece(1, 5000, n=4)
    stub[:, 3] = 1450 + np.linspace(0, 200, 4)
    sections = [[_piece(0, 1000), stub], [_piece(0, 1000), _piece(1, 5000)]]
    cuts = [make_result([(0, 1, 0, 0)], [((1, 1, 1, 0), 2, "x")])]
    _, graph, record = _export(tmp_path, sections, cuts, refine=RefineSettings())
    assert len(record["interfaces"][0]["possible"]) == 1 and len(graph.num_edge_points) == 4
    (kept,) = record["refine"]["end"]["short_kept"]
    assert kept["pieces"] == [[0, 1]] and kept["possible_join"]

    cuts = [make_result([(0, 1, 0, 0)])]  # without it the stub goes, as before
    _, graph, record = _export(tmp_path, sections, cuts, refine=RefineSettings())
    assert len(graph.num_edge_points) == 2 and record["refine"]["end"]["short_kept"] == []


def test_the_log_counts_the_possible_joins_the_clean_up_took_away(tmp_path):
    sections = [[_piece(0, 1000), _piece(1, 1010, n=9)], [_piece(0, 1000), _piece(1, 1400)]]
    cuts = [make_result([(0, 1, 0, 0)], [((1, 1, 1, 0), 2, "x")])]
    said = []
    _, _, record = _export(tmp_path, sections, cuts, refine=RefineSettings(), log=said.append)
    assert len(record["refine"]["end"]["removed_possible"]) == 1
    assert any("0 between sections, 1 possible" in line for line in said)


def test_a_cut_whose_only_join_the_clean_up_took_away_is_not_chained(tmp_path):
    """Two stubs of 100 Å beside longer pieces, joined to each other and still too short."""
    a, b = _piece(1, 1100, n=3), _piece(1, 1100, n=3)
    a[:, 3], b[:, 3] = 1550 + np.linspace(0, 100, 3), np.linspace(0, 100, 3)
    sections = [[_piece(0, 1000), a], [_piece(0, 1000), b]]
    cuts = [make_result([(1, 1, 1, 0)])]
    _, graph, record = _export(tmp_path, sections, cuts, refine=RefineSettings())
    assert len(graph.num_edge_points) == 2
    (cut,) = record["interfaces"]
    assert (cut["placed"], cut["chained"], cut["joins"]) == (True, False, [])
    assert record["refine"]["end"]["removed_joins"] == [[0, 1, 1, 1, 0]]
