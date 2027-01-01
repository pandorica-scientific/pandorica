# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Tests for the end steps of the track clean-up, run by the export on the stitched graph."""

import hashlib
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from pandorica.io.amira import read_spatial_graph
from pandorica.stitch import score as sc
from pandorica.stitch.dataset import Dataset, Section
from pandorica.stitch.refine import end as en
from pandorica.stitch.refine import start as st
from pandorica.stitch.refine.geometry import arc_lengths
from pandorica.stitch.refine.settings import RefineSettings
from pandorica.stitch.stitch import export_stitched
from pandorica.stitch.transform.solver import make_pose
from tests.cut_maker import make_result
from tests.test_export_inverse import _Field

S = RefineSettings()
_IDENTITY = make_pose(0.0, 0.0, 0.0, 1.0)
REMOVED = "stitched_spatialGraph_removed.am"


def _refine_merged(merged, rows, faces, sure_cuts, s, threshold_A, **finish):
    """End steps 1–6 on a stitched graph, as the command line runs them."""
    return en.prepare_merged(merged, rows, faces, sure_cuts, s, threshold_A).finish(**finish)


def _piece(pid, *corners, step=100.0):
    """A polyline piece through ``corners`` (x, y, z in Å), a point about every ``step`` Å."""
    corners = np.asarray(corners, dtype=float)
    pts = [corners[0]]
    for a, b in pairwise(corners):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        t = np.linspace(0.0, 1.0, n + 1)[1:]
        pts.extend(a + t[:, None] * (b - a))
    pts = np.asarray(pts)
    return np.column_stack([np.full(len(pts), float(pid)), pts])


def _section(idx, *pieces, **kw):
    coords = np.vstack(pieces) if pieces else np.zeros((0, 4))
    return Section(
        name=f"sec{idx}",
        index=idx,
        image_path=None,
        coord_path=None,
        coords=coords,
        pixel_size=1.0,
        **kw,
    )


def _dataset(*sections):
    return Dataset(folder="memory", sections=list(sections))


# Eight microtubules through every section: with their joins, chains may be joined across a
# section the cut bounds. They stand far from everything else, and nothing ever changes them.
OTHERS = [(pid, 1, pid, 0) for pid in range(100, 108)]


def _add_others(ds):
    """``ds`` with the pieces of :data:`OTHERS` in each section, as deep as its own pieces."""
    for s in ds.sections:
        z0, z1 = s.coords[:, 3].min(), s.coords[:, 3].max()
        at = [(pid, 3000.0 * (pid - 100), -50000.0) for pid, *_ in OTHERS]
        s.coords = np.vstack([s.coords, *(_piece(i, (x, y, z0), (x, y, z1)) for i, x, y in at)])
    return ds


def _export(ds, out, sure, poses=None, **kw):
    """The export of ``ds`` with the joins ``sure`` (per cut, ``(lower, end, upper, end)``)."""
    return export_stitched(
        ds,
        poses or [_IDENTITY] * len(ds.sections),
        str(out),
        write_volume=False,
        cuts=[make_result(joins) for joins in sure],
        **kw,
    )


def _edges(g):
    """Row slices of each edge of a spatial graph, in edge order."""
    stops = np.cumsum(g.num_edge_points)
    return [slice(a, b) for a, b in zip(np.r_[0, stops[:-1]], stops, strict=True)]


def _own(g):
    """The places of the edges that are none of :data:`OTHERS`, in edge order."""
    return [k for k, e in enumerate(_edges(g)) if g.point_int_fields["PieceId"][e].max() < 100]


def _record(out):
    return sc.load_record(str(out))


# --------------------------------------------------------------------------- #
# Joins across one missing section
# --------------------------------------------------------------------------- #
def _gap_stack():
    """A microtubule traced in sections 0 and 2 and missing in section 1.

    Each section is 1650 Å deep. The microtubule rises 500 Å in X per 1650 Å; its piece in
    section 2 is traced downwards, so its bottom end is its last point.
    """
    a = _piece(0, (0, 0, 0), (500, 0, 1650))
    b = _piece(0, (1000, 0, 0), (1500, 0, 1650))[::-1]
    far = _piece(0, (20000, 5000, 0), (20000, 5000, 1650))
    return _add_others(_dataset(_section(0, a), _section(1, far), _section(2, b)))


def test_two_chains_across_a_missing_section_become_one(tmp_path):
    out = tmp_path / "out"
    ds = _gap_stack()
    n_a = int((ds.sections[0].coords[:, 0] == 0).sum())
    written = _export(ds, out, [OTHERS, OTHERS], refine=S)
    g = read_spatial_graph(written["graph"])
    own = _own(g)
    assert len(own) == 2  # the joined chain and section 1's piece
    assert len(g.num_edge_points) == 2 + len(OTHERS)
    sec = g.point_int_fields["SectionIdx"]
    joined = next(e for e in _edges(g) if set(sec[e].tolist()) == {0, 2})
    np.testing.assert_array_equal(g.edge_int_fields["GapJoins"][own], [1, 0])
    assert g.edge_int_fields["GapJoins"].sum() == 1 and not g.edge_int_fields["BreakJoins"].any()
    rj = g.point_int_fields["RefineJoin"]
    assert np.flatnonzero(rj).tolist() == np.flatnonzero(rj == 2).tolist()
    # The two joined points sit side by side: section 0's top end, then section 2's bottom.
    at = np.flatnonzero(rj == 2)
    assert at.tolist() == [joined.start + n_a - 1, joined.start + n_a]
    np.testing.assert_allclose(g.point_coordinates[at], [[500, 0, 1650], [1000, 0, 3300]])
    assert np.all(np.diff(g.point_coordinates[joined, 2]) > 0)  # one run, in path order
    np.testing.assert_array_equal(g.point_int_fields["AtJoint"][at], [1, 1])
    assert g.edge_int_fields["NJoints"][own].tolist() == [1, 0]
    record = _record(out)
    assert record["refine"]["end"]["gap_joins"] == [[0, 0, 1, 2, 0, 1]]
    assert record["refine"]["settings"] == S.to_dict()
    assert record["refine"]["start"] is None
    assert [cut["joins"] for cut in record["interfaces"]] == [[list(j) for j in OTHERS]] * 2
    assert not (out / REMOVED).exists()
    log = Path(written["log"]).read_text()
    assert "gap joins 1" in log


@pytest.mark.parametrize("k", [0, 1])
@pytest.mark.parametrize(
    "cut",
    [
        make_result(placed=False),
        # Placed, with one sure join too few: most of its ends are free, and two of them facing
        # each other across the missing section are often of two microtubules.
        make_result(OTHERS[1:]),
    ],
    ids=["not placed", "few sure joins"],
)
def test_an_untrusted_cut_is_not_bridged(tmp_path, k, cut):
    cuts = [make_result(OTHERS), make_result(OTHERS)]
    cuts[k] = cut
    written = export_stitched(
        _gap_stack(),
        [_IDENTITY] * 3,
        str(tmp_path / "out"),
        write_volume=False,
        cuts=cuts,
        refine=S,
    )
    g = read_spatial_graph(written["graph"])
    assert len(_own(g)) == 3
    assert not g.edge_int_fields["GapJoins"].any()
    assert _record(tmp_path / "out")["refine"]["end"]["gap_joins"] == []


# --------------------------------------------------------------------------- #
# Joins of tracing breaks inside a section, on free chain ends
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cut_piece, joined", [(2, True), (1, False)])
def test_a_break_near_a_face_is_joined_at_the_end_on_free_chain_ends(tmp_path, cut_piece, joined):
    # Section 0: piece 1 rises to 1000 Å and piece 2 goes on from 1300 Å to the top face, a
    # 300 Å break 650 Å below the face, which the start steps leave to the joins between
    # sections. When piece 2 is joined across the cut, both ends of the break are free chain
    # ends and the end steps join them. When piece 1 is joined across the cut, its top end is
    # inside a chain and nothing takes it.
    out = tmp_path / "out"
    ds = _dataset(
        _section(
            0,
            _piece(0, (0, 0, 0), (0, 0, 1650)),
            _piece(1, (5000, 0, 0), (5000, 0, 1000)),
            _piece(2, (5000, 0, 1300), (5000, 0, 1650)),
        ),
        _section(1, _piece(0, (0, 0, 0), (0, 0, 1650)), _piece(1, (5000, 0, 0), (5000, 0, 1650))),
    )
    rep = st.refine_sections(ds, S, smooth=False)
    assert rep.break_joins == []
    rep.threshold_A = 1e9  # nothing moves
    written = _export(ds, out, [[(0, 1, 0, 0), (cut_piece, 1, 1, 0)]], refine=S, refine_start=rep)
    end = _record(out)["refine"]["end"]
    assert end["break_joins"] == ([[0, 1, 1, 2, 0]] if joined else [])
    g = read_spatial_graph(written["graph"])
    rj = g.point_int_fields["RefineJoin"]
    assert int((rj == 1).sum()) == (2 if joined else 0)
    assert g.edge_int_fields["BreakJoins"].sum() == (1 if joined else 0)
    log = Path(written["log"]).read_text()
    assert f"break joins {1 if joined else 0}, gap joins 0" in log
    if joined:
        assert len(g.num_edge_points) == 2
        e = _edges(g)[int(np.argmax(g.edge_int_fields["BreakJoins"]))]
        z = g.point_coordinates[e, 2]
        assert np.all(np.diff(z) >= 0) and z[0] == 0.0  # one run up through the stack
        at = np.flatnonzero(rj == 1)
        np.testing.assert_allclose(g.point_coordinates[at, 2], [1000.0, 1300.0])
        assert at[1] == at[0] + 1


def _flat_chains(*spans):
    """One chain of 21 points along x per span ``(x0, x1)``, all in section 0: rows and facts."""
    n = 21 * len(spans)
    cid = np.repeat(np.arange(len(spans)), 21)
    x = np.concatenate([np.linspace(x0, x1, 21) for x0, x1 in spans])
    rows = en.RowInfo(section=0 * cid, piece=cid, row=np.arange(n), flags=0 * cid)
    return np.column_stack([cid, x, np.zeros(n), np.full(n, 500.0)]), rows


@pytest.mark.parametrize(
    "held, joined",
    [
        ([], True),
        ([(0, 20)], False),  # the end at the break may belong to another microtubule
        ([(0, 0)], True),  # the far end of the same chain: the break is still free
    ],
)
def test_an_end_with_a_possible_join_is_not_joined_across_a_break(held, joined):
    merged, rows = _flat_chains((0, 2000), (2300, 4300))
    run = en.prepare_merged(merged, rows, {0: (0.0, 1000.0)}, [], S, 1e9, held=held)
    _, _, report, _ = run.finish()
    assert report.break_joins == ([[0, 0, 1, 1, 0]] if joined else [])


def test_break_joins_at_the_end_follow_the_start_rule():
    # Three chains end in section 0 in a row along x, gaps 500 Å and 200 Å; chain 1 runs
    # backwards. The better join is made first; the three become one chain with the lowest
    # id, and the two pairs never close a ring.
    merged, rows = _flat_chains((0, 2000), (4500, 2500), (4700, 6700))
    out, info, report, _ = _refine_merged(merged, rows, {0: (0.0, 1000.0)}, [], S, 1e9)
    assert report.break_joins == [[0, 1, 0, 2, 0], [0, 0, 1, 1, 1]]
    assert set(out[:, 0].tolist()) == {0.0}
    assert np.all(np.diff(out[:, 1]) > 0)
    assert np.count_nonzero(info.flags & st.FLAG_BREAK_JOIN) == 4


@pytest.mark.parametrize(
    "x, z_top, bridged",
    [
        (0.0, 2000.0, False),  # along the whole step: the joins were missed, not the section
        (400.0, 2000.0, True),  # 400 Å beside the step: a neighbour, the section is missing
        (0.0, 600.0, False),  # a stub along part of the step
        (250.0, 600.0, False),  # a stub 250 Å beside part of the step
    ],
)
def test_a_gap_join_never_bridges_a_traced_piece(tmp_path, x, z_top, bridged):
    # Microtubule M is traced in sections 0 and 2, and section 1 holds piece 2 near the
    # straight step between them; N, at 8000 Å, is joined at both cuts. When any row of piece
    # 2 comes within 300 Å of the step, section 1 is not missing there and M is not bridged;
    # nothing is removed. A piece beside the bridged step is never removed for lying on the
    # step: section 1 holds no row of the bridged chain.
    out = tmp_path / "out"
    m = _piece(0, (0, 0, 0), (0, 0, 2000))
    n = _piece(1, (8000, 0, 0), (8000, 0, 2000))
    ds = _dataset(_section(0, m, n), _section(1, n, _piece(2, (x, 0, 0), (x, 0, z_top))))
    ds.sections.append(_section(2, m, n))
    joins = [(1, 1, 1, 0), *OTHERS]
    written = _export(_add_others(ds), out, [joins, joins], refine=S)
    end = _record(out)["refine"]["end"]
    assert end["gap_joins"] == ([[0, 0, 1, 2, 0, 0]] if bridged else [])
    assert end["overlaps"] == [] and end["short"] == []
    assert "removed" not in written
    g = read_spatial_graph(written["graph"])
    assert len(_own(g)) == (3 if bridged else 4)


def test_a_chain_along_a_gap_join_step_is_never_removed():
    # Chain 0 was joined across section 1: its rows are in sections 0 and 2 only. Chain 1, in
    # section 1, lies along chain 0's straight step, where nothing of chain 0 was traced.
    z = np.linspace(0.0, 2000.0, 21)
    low = np.column_stack([np.zeros(21), np.zeros(21), np.zeros(21), z])
    high = low + np.array([0.0, 0.0, 0.0, 4000.0])
    mid = np.column_stack([np.ones(11), np.zeros(11), np.zeros(11), np.linspace(2500, 3500, 11)])
    flags = np.zeros(53, dtype=int)
    flags[[20, 21]] = en.FLAG_GAP_JOIN
    rows = en.RowInfo(
        section=np.r_[np.zeros(21), np.full(21, 2), np.ones(11)].astype(int),
        piece=np.r_[np.zeros(42), np.ones(11)].astype(int),
        row=np.r_[np.arange(21), np.arange(21), np.arange(11)],
        flags=flags,
    )
    faces = {0: (0.0, 2000.0), 1: (2000.0, 4000.0), 2: (4000.0, 6000.0)}
    out, _, report, removed = _refine_merged(
        np.vstack([low, high, mid]), rows, faces, [False, False], S, 1e9
    )
    assert report.overlaps == [] and removed == []
    assert len(out) == 53


def test_a_chain_with_a_piece_in_the_missing_section_is_not_bridged(tmp_path):
    # Section 1's piece continues section 0's piece: their chain is not free at the cut.
    ds = _gap_stack()
    others = ds.sections[1].coords[ds.sections[1].coords[:, 0] >= 100]
    ds.sections[1].coords = np.vstack([_piece(0, (500, 0, 0), (700, 0, 400)), others])
    written = _export(ds, tmp_path / "out", [[(0, 1, 0, 0), *OTHERS], OTHERS], refine=S)
    g = read_spatial_graph(written["graph"])
    assert len(_own(g)) == 2
    assert not g.edge_int_fields["GapJoins"].any()


# --------------------------------------------------------------------------- #
# Short chains and chains lying on another
# --------------------------------------------------------------------------- #
def test_a_200_A_chain_beside_another_is_removed_into_the_removed_graph(tmp_path):
    # The short chain starts 100 Å beside the long one (1.14.0: removed only next to a track).
    out = tmp_path / "out"
    short = _piece(1, (100, 0, 800), (300, 0, 800))
    ds = _dataset(
        _section(0, _piece(0, (0, 0, 0), (0, 0, 1650)), short),
        _section(1, _piece(0, (0, 0, 0), (0, 0, 1650))),
    )
    written = _export(ds, out, [[(0, 1, 0, 0)]], refine=S)
    g = read_spatial_graph(written["graph"])
    assert len(g.num_edge_points) == 1
    assert written["removed"] == str(out / REMOVED)
    r = read_spatial_graph(written["removed"])
    assert r.edge_int_fields["RemovedReason"].tolist() == [en.REASON_SHORT_CHAIN]
    assert set(r.point_int_fields["SectionIdx"].tolist()) == {0}
    assert set(r.point_int_fields["PieceId"].tolist()) == {1}
    np.testing.assert_allclose(r.point_coordinates, short[:, 1:4])
    end = _record(out)["refine"]["end"]
    assert [e["pieces"] for e in end["short"]] == [[[0, 1]]]
    assert end["short"][0]["length_A"] == pytest.approx(200.0)
    assert end["short"][0]["near_A"] == pytest.approx(100.0)
    assert end["short_kept"] == []
    assert end["overlaps"] == [] and end["removed_joins"] == []
    assert "short chains 1" in Path(written["log"]).read_text()


def test_an_isolated_200_A_chain_is_kept(tmp_path):
    # The nearest track is 5000 Å away: a stub of a microtubule, kept (1.14.0).
    out = tmp_path / "out"
    short = _piece(1, (5000, 0, 800), (5200, 0, 800))
    ds = _dataset(
        _section(0, _piece(0, (0, 0, 0), (0, 0, 1650)), short),
        _section(1, _piece(0, (0, 0, 0), (0, 0, 1650))),
    )
    written = _export(ds, out, [[(0, 1, 0, 0)]], refine=S)
    g = read_spatial_graph(written["graph"])
    assert len(g.num_edge_points) == 2
    assert "removed" not in written
    end = _record(out)["refine"]["end"]
    assert end["short"] == []
    assert [e["pieces"] for e in end["short_kept"]] == [[[0, 1]]]
    assert end["short_kept"][0]["near_A"] == pytest.approx(5000.0)
    assert (
        "short chains 0 (1 kept: no track within 150 Å, or a possible join)"
        in Path(written["log"]).read_text()
    )


def test_of_two_short_chains_side_by_side_the_shorter_goes():
    # Two short chains 100 Å apart and nothing else near: the shorter is measured first and
    # removed next to the longer, which then has no neighbour and stays.
    def chain(cid, x0, length, y):
        x = np.linspace(x0, x0 + length, 5)
        return np.column_stack([np.full(5, cid), x, np.full(5, y), np.full(5, 500.0)])

    merged = np.vstack([chain(0, 0.0, 200.0, 0.0), chain(1, 0.0, 150.0, 100.0)])
    rows = en.RowInfo(
        section=np.zeros(10, dtype=int),
        piece=np.repeat([0, 1], 5),
        row=np.arange(10),
        flags=np.zeros(10, dtype=int),
    )
    out, _, report, removed = _refine_merged(merged, rows, {0: (0.0, 1000.0)}, [], S, 1e9)
    assert [e["chain"] for e in report.short] == [1]
    assert report.short[0]["near_A"] == pytest.approx(100.0)
    assert [e["chain"] for e in report.short_kept] == [0]
    assert report.short_kept[0]["near_A"] is None  # no other chain at all
    assert set(out[:, 0].tolist()) == {0.0}
    assert len(removed) == 1


def test_a_chain_lying_on_another_is_removed_with_its_join(tmp_path):
    # P runs up through both sections; Q, 50 Å beside it, is shorter and also joined.
    out = tmp_path / "out"
    ds = _dataset(
        _section(0, _piece(0, (0, 0, 0), (0, 0, 1650)), _piece(1, (50, 0, 800), (50, 0, 1650))),
        _section(1, _piece(0, (0, 0, 0), (0, 0, 1650)), _piece(1, (50, 0, 0), (50, 0, 800))),
    )
    written = _export(ds, out, [[(0, 1, 0, 0), (1, 1, 1, 0)]], refine=S)
    g = read_spatial_graph(written["graph"])
    assert len(g.num_edge_points) == 1
    np.testing.assert_allclose(g.point_coordinates[:, 0], 0.0)
    r = read_spatial_graph(written["removed"])
    assert r.edge_int_fields["RemovedReason"].tolist() == [en.REASON_OVERLAP_CHAIN]
    assert set(r.point_int_fields["SectionIdx"].tolist()) == {0, 1}
    record = _record(out)
    end = record["refine"]["end"]
    assert len(end["overlaps"]) == 1
    assert end["overlaps"][0]["pieces"] == [[0, 1], [1, 1]]
    assert end["overlaps"][0]["on_pieces"] == [[0, 0], [1, 0]]
    # The removed chain's join is no longer a join of the graph: it moves to refine.end.
    assert record["interfaces"][0]["joins"] == [[0, 1, 0, 0]]
    assert end["removed_joins"] == [[0, 1, 1, 1, 0]]


def test_a_chain_joined_across_a_gap_and_then_short_is_removed(tmp_path):
    # X (60 Å) at the top of section 0 and Y (60 Å) at the bottom of section 2 join across
    # the 100 Å deep section 1; the joined chain is 220 Å long, under the 250 Å limit, and a
    # flat piece of section 0 ends 100 Å beside X, so the short chain goes.
    out = tmp_path / "out"
    ds = _dataset(
        _section(
            0,
            _piece(0, (20000, 0, 0), (20000, 0, 1000)),
            _piece(1, (0, 0, 940), (0, 0, 1000)),
            _piece(2, (100, 0, 970), (3000, 0, 970)),
        ),
        _section(1, _piece(0, (40000, 0, 0), (42000, 0, 100))),
        _section(2, _piece(0, (60000, 0, 0), (60000, 0, 1000)), _piece(1, (0, 0, 0), (0, 0, 60))),
    )
    written = _export(_add_others(ds), out, [OTHERS, OTHERS], refine=S)
    g = read_spatial_graph(written["graph"])
    assert len(_own(g)) == 4
    assert not g.edge_int_fields["GapJoins"].any()
    r = read_spatial_graph(written["removed"])
    assert r.edge_int_fields["RemovedReason"].tolist() == [en.REASON_SHORT_CHAIN]
    assert r.point_int_fields["SectionIdx"].tolist() == [0, 0, 2, 2]
    end = _record(out)["refine"]["end"]
    # The join went with its chain: the record lists only the joins in the graph.
    assert end["gap_joins"] == []
    assert end["removed_with_chain"] == [{"kind": "gap", "join": [0, 1, 1, 2, 1, 0]}]
    assert [e["pieces"] for e in end["short"]] == [[[0, 1], [2, 1]]]
    assert end["short"][0]["length_A"] == pytest.approx(220.0)


def test_a_chain_joined_across_a_gap_and_then_lying_on_another_is_removed(tmp_path):
    # Z and, 50 Å beside it, X are both traced in sections 0 and 2 only; section 1 holds a
    # piece far away. Both join across section 1, and then X lies on Z and is removed with its
    # join.
    out = tmp_path / "out"
    z = _piece(0, (0, 0, 0), (0, 0, 1650))
    ds = _dataset(
        _section(0, z, _piece(1, (50, 0, 900), (50, 0, 1650))),
        _section(1, _piece(0, (20000, 0, 0), (20000, 0, 1650))),
        _section(2, z, _piece(1, (50, 0, 0), (50, 0, 750))),
    )
    written = _export(_add_others(ds), out, [OTHERS, OTHERS], refine=S)
    g = read_spatial_graph(written["graph"])
    own = _own(g)
    assert len(own) == 2
    assert g.edge_int_fields["GapJoins"][own].tolist() == [1, 0]
    r = read_spatial_graph(written["removed"])
    assert r.edge_int_fields["RemovedReason"].tolist() == [en.REASON_OVERLAP_CHAIN]
    end = _record(out)["refine"]["end"]
    assert end["gap_joins"] == [[0, 0, 1, 2, 0, 0]]
    assert end["removed_with_chain"] == [{"kind": "gap", "join": [0, 1, 1, 2, 1, 0]}]
    assert end["overlaps"][0]["pieces"] == [[0, 1], [2, 1]]
    assert end["overlaps"][0]["on_pieces"] == [[0, 0], [2, 0]]
    assert end["short"] == []
    assert (
        "joins in removed chains: 0 between sections, 0 possible, 1 made at the end"
        in Path(written["log"]).read_text()
    )


# --------------------------------------------------------------------------- #
# Seam smoothing
# --------------------------------------------------------------------------- #
_NEAR, _FAR = 75, 30  # rows of section 0's piece with a 150 Å kink: ~400 Å and ~2600 Å
#                       of arc from the joint


def _kinked_chain():
    c0 = _piece(0, (0, 0, 0), (4000, 0, 1000), step=50.0)
    c1 = _piece(0, (4050, 0, 12.5), (8000, 0, 1000), step=50.0)
    c0[[_NEAR, _FAR], 2] += 150.0
    ds = _dataset(_section(0, c0), _section(1, c1))
    stacked = np.vstack([c0[:, 1:4], c1[:, 1:4] + [0.0, 0.0, 1000.0]])
    return ds, stacked, len(c0)


def test_a_kink_near_a_joint_is_smoothed_and_flagged(tmp_path):
    ds, before, n0 = _kinked_chain()
    out = tmp_path / "out"
    written = _export(
        ds, out, [[(0, 1, 0, 0)]], refine=S, refine_start=st.StartReport(threshold_A=30.0)
    )
    g = read_spatial_graph(written["graph"])
    pts = g.point_coordinates
    shift = np.linalg.norm(pts - before, axis=1)
    moved = g.point_int_fields["Smoothed"] == 1
    np.testing.assert_array_equal(moved, shift > 1e-3)
    assert moved[_NEAR] and not moved[_FAR]
    assert shift.max() <= S.smooth_cap_A + 1e-3
    assert abs(pts[_NEAR, 1]) < 150.0 - 50.0
    # Only points within 1000 Å of arc of the joint move.
    arc = arc_lengths(before)
    joint = (arc[n0 - 1] + arc[n0]) / 2.0
    assert np.all(np.abs(arc[moved] - joint) <= S.seam_smooth_A + 50.0)
    record = _record(out)
    assert record["refine"]["end"]["smoothed_points"] == int(moved.sum())
    assert record["refine"]["threshold_A"] == pytest.approx(30.0)


def test_without_the_start_steps_the_end_measures_the_threshold(tmp_path):
    ds, *_ = _kinked_chain()
    written = _export(ds, tmp_path / "out", [[(0, 1, 0, 0)]], refine=S, refine_start=None)
    g = read_spatial_graph(written["graph"])
    moved = g.point_int_fields["Smoothed"] == 1
    assert moved[_NEAR] and not moved[_FAR]
    record = _record(tmp_path / "out")
    assert record["refine"]["threshold_A"] == pytest.approx(S.smooth_floor_A)
    assert record["refine"]["end"]["threshold_A"] == pytest.approx(S.smooth_floor_A)


# --------------------------------------------------------------------------- #
# The rows stay in step: original section, piece and end (review focus 5)
# --------------------------------------------------------------------------- #
def _mixed_stack():
    """Three 1650 Å sections with a tracing break, a copy, single points, a gap and a short
    piece, pieces traced both ways. The break lies 800 Å above section 0's bottom face, so
    the end steps join it, after the joins between sections."""
    x = 0.375  # microtubule M rises 300 Å in X per 800 Å in Z
    d = np.array([x, 0.0, 1.0]) / np.hypot(x, 1.0)
    # Traced downwards, so the merged piece runs down and the export turns it over.
    m_low = _piece(0, (0, 0, 0), (300, 0, 800))[::-1]
    m_high = _piece(1, np.array([300, 0, 800]) + 300.0 * d, (1650 * x, 0, 1650))[::-1]
    other = _piece(4, (6000, 0, 200), (6000, 2000, 1400))
    copy = other.copy()
    copy[:, 0] = 5
    gx = 200.0 / 750.0  # microtubule G: traced in sections 0 and 2 only
    s0 = _section(
        0,
        m_low,
        m_high,
        _piece(3, (9000, 9000, 900)),
        other,
        copy,
        _piece(6, (20000, 0, 900), (20200, 0, 1650))[::-1],
    )
    s1 = _section(
        1,
        _piece(0, (1650 * x, 0, 0), (3300 * x, 0, 1650))[::-1],
        _piece(1, (30000, 30000, 0), (30000, 30500, 1650)),
        _piece(2, (9000, 9500, 300)),
    )
    s2 = _section(
        2,
        _piece(0, (20000 + 2400 * gx, 0, 0), (20000 + 4050 * gx, 0, 1650)),
        _piece(1, (3300 * x, 0, 0), (4950 * x, 0, 1650)),
        # short, starting 100 Å beside M (which crosses z 800 at x 1537.5): removed
        _piece(2, (1637.5, 0, 800), (1837.5, 0, 800)),
    )
    return _add_others(_dataset(s0, s1, s2))


@pytest.fixture(scope="module")
def mixed_export(tmp_path_factory):
    """The export of :func:`_mixed_stack` with the start and end steps, written once: the
    sections' input rows, the start report, the output folder and the written files. The
    tests only read it."""
    ds = _mixed_stack()
    original = [s.coords.copy() for s in ds.sections]
    rep = st.refine_sections(ds, S, smooth=False)
    rep.threshold_A = 1e9  # nothing moves, so every point can be found in the input
    out = tmp_path_factory.mktemp("mixed") / "out"
    # M's piece at section 0's top face is piece 1.
    sure = [[(1, 0, 0, 1), *OTHERS], [(0, 0, 1, 0), *OTHERS]]
    written = _export(ds, out, sure, refine=S, refine_start=rep)
    return original, rep, out, written


def test_every_point_keeps_its_original_section_and_piece(mixed_export):
    original, _, _, written = mixed_export
    g = read_spatial_graph(written["graph"])
    r = read_spatial_graph(written["removed"])
    z_off = [0.0, 1650.0, 3300.0]
    for graph in (g, r):
        for p, sec, pid in zip(
            graph.point_coordinates,
            graph.point_int_fields["SectionIdx"],
            graph.point_int_fields["PieceId"],
            strict=True,
        ):
            rows = original[sec][original[sec][:, 0] == pid, 1:4]
            local = p - [0.0, 0.0, z_off[sec]]
            assert np.min(np.abs(rows - local).max(axis=1)) < 1e-3, (sec, pid, p)


def test_break_and_gap_joins_are_marked_and_counted(mixed_export):
    *_, written = mixed_export
    g = read_spatial_graph(written["graph"])
    rj = g.point_int_fields["RefineJoin"]
    assert int((rj == 1).sum()) == 2 and int((rj == 2).sum()) == 2
    sec, pid = g.point_int_fields["SectionIdx"], g.point_int_fields["PieceId"]
    for e, brk, gap in zip(
        _edges(g), g.edge_int_fields["BreakJoins"], g.edge_int_fields["GapJoins"], strict=True
    ):
        pieces = set(zip(sec[e].tolist(), pid[e].tolist(), strict=True))
        assert brk == (1 if {(0, 0), (0, 1)} <= pieces else 0)
        assert gap == (1 if {(0, 6), (2, 0)} <= pieces else 0)
        assert (rj[e] == 1).sum() == 2 * brk and (rj[e] == 2).sum() == 2 * gap
    # The break join's rows belong to the two original pieces, side by side.
    at = np.flatnonzero(rj == 1)
    assert at[1] == at[0] + 1 and {int(pid[at[0]]), int(pid[at[1]])} == {0, 1}


def test_the_record_names_original_edges_and_ends(mixed_export):
    _, rep, out, written = mixed_export
    record = _record(out)
    refine = record["refine"]
    assert refine["start"] == json.loads(json.dumps(rep.to_dict()))
    assert refine["start"]["copies"] == [[0, 5]]
    assert refine["start"]["break_joins"] == []
    assert refine["end"]["break_joins"] == [[0, 0, 0, 1, 1]]
    assert refine["end"]["gap_joins"] == [[0, 6, 0, 2, 0, 0]]
    assert refine["end"]["removed_with_chain"] == []
    assert [e["pieces"] for e in refine["end"]["short"]] == [[[2, 2]]]
    others = [list(j) for j in OTHERS]
    assert record["interfaces"][0]["joins"] == [[1, 0, 0, 1], *others]
    assert record["interfaces"][1]["joins"] == [[0, 0, 1, 0], *others]
    r = read_spatial_graph(written["removed"])
    assert r.edge_int_fields["RemovedReason"].tolist() == [st.REASON_COPY, en.REASON_SHORT_CHAIN]
    log = Path(written["log"]).read_text()
    assert "copies 1" in log and "removed tracks: 2" in log


# --------------------------------------------------------------------------- #
# Removed pieces are placed exactly like the kept rows of their section
# --------------------------------------------------------------------------- #
def _bend(xy):
    return np.column_stack([3.0 * np.sin(xy[:, 1] / 700.0), 2.0 * np.cos(xy[:, 0] / 900.0)])


def test_a_removed_copy_lands_on_its_kept_twin(tmp_path):
    a = _piece(0, (1000, 1000, 300), (1500, 1200, 900))
    b = _piece(1, (4000, 4000, 0), (4000, 4500, 1650))  # widens the section's Z range
    copy = a.copy()
    copy[:, 0] = 2
    ds = _dataset(_section(0, a, b, copy), _section(1, _piece(0, (0, 0, 0), (0, 3000, 1650))))
    rep = st.refine_sections(ds, S, smooth=False)
    rep.threshold_A = 1e9
    written = _export(
        ds,
        tmp_path / "out",
        [[]],
        poses=[_IDENTITY, make_pose(2.0, 30.0, -20.0)],
        image_warps=[_Field(_bend)],
        refine=S,
        refine_start=rep,
    )
    g = read_spatial_graph(written["graph"])
    r = read_spatial_graph(written["removed"])
    kept_a = g.point_coordinates[_edges(g)[0]]
    assert not np.allclose(kept_a[:, :2], a[:, 1:3])  # the warp moved it
    np.testing.assert_array_equal(r.point_coordinates, kept_a)
    assert r.edge_int_fields["RemovedReason"].tolist() == [st.REASON_COPY]


# --------------------------------------------------------------------------- #
# Without refine nothing changes; with refine and nothing to do only fields are added
# --------------------------------------------------------------------------- #
def _scene():
    """Three sections under poses and warps: two chains through all three, their pieces
    traced either way, an unjoined piece per section and single points."""
    s0 = _section(
        0,
        _piece(0, (1000, 1000, 0), (1300, 1000, 1650), step=150.0),
        _piece(1, (3000, 2300, 0), (3000, 2000, 1650), step=150.0)[::-1],
        _piece(2, (5000, 5000, 800), (7000, 5000, 900), step=150.0),
        _piece(3, (8000, 8000, 500)),
    )
    s1 = _section(
        1,
        _piece(0, (3000, 2000, 0), (3010, 1700, 1650), step=150.0),
        _piece(1, (1300, 1000, 0), (1600, 1000, 1650), step=150.0)[::-1],
        _piece(2, (9000, 9000, 700)),
    )
    s2 = _section(
        2,
        _piece(0, (1600, 1000, 0), (1900, 1000, 1650), step=150.0),
        _piece(1, (3010, 1700, 0), (3030, 1400, 1650), step=150.0)[::-1],
        _piece(4, (12000, 3000, 100), (12000, 6000, 1500), step=150.0),
    )
    ds = _dataset(s0, s1, s2)
    kw = {
        "poses": [_IDENTITY, make_pose(2.0, 30.0, -20.0), make_pose(-1.0, -15.0, 25.0)],
        "image_warps": [_Field(_bend), _Field(lambda xy: -0.5 * _bend(xy[:, ::-1]))],
    }
    sure = [[(0, 1, 1, 1), (1, 0, 0, 0)], [(1, 0, 0, 0), (0, 1, 1, 1)]]
    return ds, sure, kw


def _digest(written) -> tuple[str, str]:
    """SHA-1 of the graph file without its version line, and of the record without it.

    ``_default_sg_banner`` writes ``datetime.now().year`` as the ending copyright year.
    The recorded digest is ``2026-2026``; pin that year and leave every other byte.
    """
    prefix = b"# PolyForm Noncommercial 1.0.0 * 2026-"
    suffix = b" * Robert Kiewisz"
    kept = []
    for line in Path(written["graph"]).read_bytes().split(b"\n"):
        if line.startswith(b"# pandorica v"):
            continue
        if line.startswith(prefix) and line.endswith(suffix):
            year = line[len(prefix) : -len(suffix)]
            if year.isdigit():
                line = prefix + b"2026" + suffix
        kept.append(line)
    graph = b"\n".join(kept)
    record = json.loads(Path(written["record"]).read_text())
    record.pop("pandorica_version")
    text = json.dumps(record, sort_keys=True).encode()
    return hashlib.sha1(graph).hexdigest(), hashlib.sha1(text).hexdigest()


# Recorded with 1.20.0, on _scene(). The points, filaments and joins are to the bit those of
# 1.12.0 (before the end steps); new are the label group of the joins, the joint angles in 3D,
# and "placed", "possible" and "seam" in the record.
_SCENE_DIGEST = (
    "9c5e479246962d7a83c5346a4070f5fc19c7cbc9",
    "b24c6ff1dfe1f1b8015a2b9b197749cb99acfb55",
)


@pytest.fixture(scope="module")
def plain_scene(tmp_path_factory):
    """The export of :func:`_scene` without refine, written once: its folder and files. The
    tests only read it."""
    ds, sure, kw = _scene()
    out = tmp_path_factory.mktemp("scene") / "plain"
    return out, _export(ds, out, sure, **kw)


def test_without_refine_the_output_is_unchanged(plain_scene):
    out, written = plain_scene
    assert _digest(written) == _SCENE_DIGEST
    assert "removed" not in written
    assert "refine" not in _record(out)


def test_with_refine_and_nothing_to_do_only_fields_are_added(tmp_path, plain_scene):
    plain_out, plain = plain_scene
    ds, sure, kw = _scene()
    refined = _export(
        ds,
        tmp_path / "refined",
        sure,
        refine=S,
        refine_start=st.StartReport(threshold_A=1e9),
        **kw,
    )
    a, b = read_spatial_graph(plain["graph"]), read_spatial_graph(refined["graph"])
    np.testing.assert_array_equal(a.point_coordinates, b.point_coordinates)
    np.testing.assert_array_equal(a.num_edge_points, b.num_edge_points)
    for group in ("point_int_fields", "point_float_fields", "edge_int_fields", "edge_float_fields"):
        for name, values in getattr(a, group).items():
            np.testing.assert_array_equal(getattr(b, group)[name], values, err_msg=name)
    assert set(b.point_int_fields) - set(a.point_int_fields) == {
        "PieceId",
        "Smoothed",
        "RefineJoin",
    }
    assert set(b.edge_int_fields) - set(a.edge_int_fields) == {
        "BreakJoins",
        "GapJoins",
        "WeakGapJoins",
    }
    assert not b.point_int_fields["Smoothed"].any() and not b.point_int_fields["RefineJoin"].any()
    # Every point names the piece it came from (the input ids: nothing was merged).
    sec, pid = b.point_int_fields["SectionIdx"], b.point_int_fields["PieceId"]
    for e in _edges(b):
        for k in set(sec[e].tolist()):
            assert len(set(pid[e][sec[e] == k].tolist())) == 1
    assert "removed" not in refined
    assert _record(plain_out)["interfaces"] == _record(tmp_path / "refined")["interfaces"]


# --------------------------------------------------------------------------- #
# The record; the unchained export; IMOD output
# --------------------------------------------------------------------------- #
def test_the_record_names_a_possible_join_by_its_original_ends(tmp_path):
    # Section 0's piece 1 was merged at the start: its end at the cut is edge 7's end 1.
    ds, sure, kw = _scene()
    ds.sections[0].refine_origin = {(1, 0): (7, 1), (1, 1): (1, 1)}
    cuts = [make_result(sure[0][:1], [((1, 0, 0, 0), 2, "x")]), make_result(sure[1])]
    written = export_stitched(ds, output_dir=str(tmp_path), write_volume=False, cuts=cuts, **kw)
    (possible,) = json.loads(Path(written["record"]).read_text())["interfaces"][0]["possible"]
    assert possible["join"] == [7, 1, 0, 0]


def test_refine_is_skipped_when_the_graph_is_not_chained(tmp_path):
    ds = _gap_stack()
    written = export_stitched(
        ds, [_IDENTITY] * 3, str(tmp_path / "out"), write_volume=False, refine=S
    )
    assert "not chained" in Path(written["log"]).read_text()
    assert "removed" not in written
    refine = _record(tmp_path / "out")["refine"]
    assert refine["end"] is None and refine["settings"] == S.to_dict()
    g = read_spatial_graph(written["graph"])
    assert "PieceId" not in g.point_int_fields


def test_with_imod_output_removed_tracks_are_only_listed(tmp_path):
    out = tmp_path / "out"
    ds = _dataset(
        _section(
            0,
            _piece(0, (0, 0, 0), (0, 0, 1650)),
            _piece(1, (100, 0, 800), (300, 0, 800)),
            graph_format="imod",
        ),
        _section(1, _piece(0, (0, 0, 0), (0, 0, 1650)), graph_format="imod"),
    )
    written = _export(ds, out, [[(0, 1, 0, 0)]], refine=S)
    assert written["graph"].endswith(".mod")
    assert "removed" not in written and not (out / REMOVED).exists()
    assert len(_record(out)["refine"]["end"]["short"]) == 1
    assert "removed tracks: 1" in Path(written["log"]).read_text()


def test_a_section_emptied_at_the_start_places_its_removed_pieces(tmp_path):
    # Section 1 holds only a 60 Å piece: the start steps remove it and leave it empty.
    ds = _dataset(
        _section(0, _piece(0, (0, 0, 0), (0, 0, 1650))),
        _section(1, _piece(0, (500, 0, 300), (500, 0, 360))),
        _section(2, _piece(0, (0, 0, 0), (0, 0, 1650))),
    )
    rep = st.refine_sections(ds, S, smooth=False)
    assert rep.short == [[1, 0]]
    written = _export(ds, tmp_path / "out", [[], []], refine=S, refine_start=rep)
    r = read_spatial_graph(written["removed"])
    assert r.edge_int_fields["RemovedReason"].tolist() == [st.REASON_SHORT]
    # An empty section adds no depth: its removed piece sits at section 2's offset.
    np.testing.assert_allclose(r.point_coordinates, [[500, 0, 1950], [500, 0, 2010]])
