# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Tests for the start steps of the track clean-up and the original ids in the record."""

import json
from itertools import pairwise

import numpy as np
import pytest

from pandorica.stitch import score as sc
from pandorica.stitch.dataset import Dataset, Section
from pandorica.stitch.refine import start as st
from pandorica.stitch.refine.settings import RefineSettings
from pandorica.stitch.refine.smooth import jerk_threshold
from pandorica.stitch.stitch import export_stitched, write_stitch_record
from pandorica.stitch.transform.solver import make_pose

S = RefineSettings()
_IDENTITY = make_pose(0.0, 0.0, 0.0, 1.0)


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


def _section(idx, *pieces):
    coords = np.vstack(pieces) if pieces else np.zeros((0, 4))
    return Section(
        name=f"sec{idx}", index=idx, image_path=None, coord_path=None, coords=coords, pixel_size=1.0
    )


def _dataset(*sections):
    return Dataset(folder="memory", sections=list(sections))


def _ids(section):
    return sorted({int(i) for i in section.coords[:, 0]})


def _rows(section, pid):
    return section.coords[section.coords[:, 0] == pid, 1:4]


def _removed(section):
    return {pid: reason for pid, _, reason in section.refine_removed}


# --------------------------------------------------------------------------- #
# Removals: exact copies, very short pieces, pieces lying on another
# --------------------------------------------------------------------------- #
def test_exact_copies_keep_the_lower_id():
    a = _piece(0, (0, 0, 500), (3000, 0, 500))
    b = _piece(1, (0, 2000, 500), (3000, 2000, 500))
    copy_a = a.copy()
    copy_a[:, 0] = 2
    copy_a[:, 1:] += 0.03  # the same points once rounded to 0.1 Å
    ds = _dataset(_section(0, a, b, copy_a))
    rep = st.refine_sections(ds, S, smooth=False)
    sec = ds.sections[0]
    assert rep.copies == [[0, 2]]
    assert _ids(sec) == [0, 1]
    assert _removed(sec) == {2: st.REASON_COPY}
    np.testing.assert_array_equal(sec.refine_removed[0][1], copy_a[:, 1:4])


def test_a_copy_traced_the_other_way_is_a_copy():
    a = _piece(3, (0, 0, 500), (3000, 0, 500))
    back = a[::-1].copy()
    back[:, 0] = 1
    ds = _dataset(_section(0, a, back))
    rep = st.refine_sections(ds, S, smooth=False)
    assert rep.copies == [[0, 3]]
    assert _ids(ds.sections[0]) == [1]


def test_pieces_under_100_A_are_removed_and_100_A_kept():
    under = _piece(0, (0, 0, 500), (99.9, 0, 500))
    exact = _piece(1, (0, 3000, 500), (100.0, 3000, 500))
    long = _piece(2, (0, 6000, 500), (3000, 6000, 500))
    ds = _dataset(_section(0, under, exact, long))
    rep = st.refine_sections(ds, S, smooth=False)
    assert rep.short == [[0, 0]]
    assert _ids(ds.sections[0]) == [1, 2]
    assert _removed(ds.sections[0]) == {0: st.REASON_SHORT}


def test_a_piece_lying_on_another_in_the_section_is_removed():
    on = _piece(0, (1000, 50, 500), (2000, 50, 500))  # 50 Å beside the long piece
    long = _piece(1, (0, 0, 500), (5000, 0, 500))
    beside = _piece(2, (1000, 300, 500), (2000, 300, 500))  # 300 Å away: kept
    ds = _dataset(_section(0, on, long, beside))
    rep = st.refine_sections(ds, S, smooth=False)
    assert rep.overlaps == [[0, 0]]
    assert _ids(ds.sections[0]) == [1, 2]
    assert _removed(ds.sections[0]) == {0: st.REASON_OVERLAP}


def test_a_piece_lying_only_on_a_removed_piece_is_kept():
    # B lies on A and is removed; C lies on B, 180 Å from A, so not on A. The longer
    # pieces are decided first and C is measured only against the pieces still kept, so it
    # stays.
    a = _piece(0, (0, 0, 500), (5000, 0, 500))
    b = _piece(1, (1000, 90, 500), (5500, 90, 500))
    c = _piece(2, (4600, 180, 500), (5400, 180, 500))
    ds = _dataset(_section(0, a, b, c))
    rep = st.refine_sections(ds, S, smooth=False)
    assert rep.overlaps == [[0, 1]]
    assert _ids(ds.sections[0]) == [0, 2]


# --------------------------------------------------------------------------- #
# Joins of tracing breaks inside a section
# --------------------------------------------------------------------------- #
# The breaks below run along Z, more than 1000 Å from both faces of their section: an end
# nearer a face is left to the joins between sections.
def test_a_break_with_a_300_A_gap_joins_and_keeps_the_lower_id():
    first = _piece(3, (0, 0, 0), (0, 0, 2000))
    second = _piece(1, (0, 0, 2300), (0, 0, 4300))
    ds = _dataset(_section(0, first, second))
    rep = st.refine_sections(ds, S, smooth=False)
    sec = ds.sections[0]
    assert rep.break_joins == [[0, 1, 0, 3, 1]]
    assert _ids(sec) == [1]
    np.testing.assert_array_equal(sec.coords[:, 1:4], np.vstack([first, second])[:, 1:4])
    np.testing.assert_array_equal(sec.refine_piece, [3] * len(first) + [1] * len(second))
    assert sec.refine_origin == {(1, 0): (3, 0), (1, 1): (1, 1)}
    # The two points of the join, and nothing else, carry the join flag.
    want = np.zeros(len(sec.coords), dtype=int)
    want[[len(first) - 1, len(first)]] = st.FLAG_BREAK_JOIN
    np.testing.assert_array_equal(sec.refine_flags, want)
    assert sec.refine_removed == []


@pytest.mark.parametrize(
    "depth, with_short, joined",
    [
        (1100.0, False, True),
        (900.0, False, False),
        # A very short piece 400 Å below held the bottom face; the faces are taken after the
        # removals, so the break is still 900 Å from the face.
        (900.0, True, False),
    ],
)
def test_a_break_joins_at_the_start_only_away_from_both_faces(depth, with_short, joined):
    # A vertical microtubule with a 300 Å break, its lower end `depth` above the bottom face.
    # An end within 1000 Å of a face is left to the joins between sections.
    first = _piece(0, (0, 0, 0), (0, 0, depth))
    second = _piece(1, (0, 0, depth + 300.0), (0, 0, 4000))
    short = _piece(2, (3000, 0, -400), (3050, 0, -400))
    ds = _dataset(_section(0, first, second, *([short] if with_short else [])))
    rep = st.refine_sections(ds, S, smooth=False)
    assert rep.short == ([[0, 2]] if with_short else [])
    assert rep.break_joins == ([[0, 0, 1, 1, 0]] if joined else [])
    assert _ids(ds.sections[0]) == ([0] if joined else [0, 1])


@pytest.mark.parametrize("angle_deg, joined", [(20.0, True), (40.0, False)])
def test_a_break_joins_only_when_the_ends_face_each_other(angle_deg, joined):
    a = np.radians(angle_deg)
    first = _piece(0, (0, 0, 0), (0, 0, 2000))
    start = np.array([0.0, 0.0, 2300.0])
    second = _piece(1, start, start + 2000.0 * np.array([np.sin(a), 0.0, np.cos(a)]))
    ds = _dataset(_section(0, first, second))
    rep = st.refine_sections(ds, S, smooth=False)
    assert (rep.break_joins == [[0, 0, 1, 1, 0]]) is joined
    assert _ids(ds.sections[0]) == ([0] if joined else [0, 1])


def test_three_collinear_pieces_join_into_one_in_score_order():
    # The gaps are 500 Å (pieces 0 and 1) and 200 Å (pieces 1 and 2); piece 1 is traced
    # backwards. The better join (smaller gap) is made first.
    p0 = _piece(0, (0, 0, 0), (0, 0, 2000))
    p1 = _piece(1, (0, 0, 4500), (0, 0, 2500))
    p2 = _piece(2, (0, 0, 4700), (0, 0, 6700))
    ds = _dataset(_section(0, p0, p1, p2))
    rep = st.refine_sections(ds, S, smooth=False)
    sec = ds.sections[0]
    assert rep.break_joins == [[0, 1, 0, 2, 0], [0, 0, 1, 1, 1]]
    assert _ids(sec) == [0]
    z = sec.coords[:, 3]
    assert np.all(np.diff(z) > 0)  # one path, in order, piece 1 turned round
    assert z[0] == 0.0 and z[-1] == 6700.0
    assert sec.refine_origin == {(0, 0): (0, 0), (0, 1): (2, 1)}
    assert np.count_nonzero(sec.refine_flags & st.FLAG_BREAK_JOIN) == 4


def test_a_piece_never_joins_itself():
    # A square loop with a 300 Å gap: its two ends face each other but are one piece.
    loop = _piece(
        0,
        (0, 0, 2150),
        (0, 0, 4000),
        (4000, 0, 4000),
        (4000, 0, 0),
        (0, 0, 0),
        (0, 0, 1850),
    )
    ds = _dataset(_section(0, loop))
    before = loop.copy()
    rep = st.refine_sections(ds, S, smooth=False)
    assert rep.break_joins == []
    np.testing.assert_array_equal(ds.sections[0].coords, before)


def test_two_pieces_that_would_close_a_ring_join_once():
    a = _piece(0, (0, 0, 3150), (0, 0, 5000), (4000, 0, 5000), (4000, 0, 3150))
    b = _piece(1, (4000, 0, 2850), (4000, 0, 1000), (0, 0, 1000), (0, 0, 2850))
    ds = _dataset(_section(0, a, b))
    rep = st.refine_sections(ds, S, smooth=False)
    sec = ds.sections[0]
    assert len(rep.break_joins) == 1
    assert _ids(sec) == [0]
    assert len(sec.coords) == len(a) + len(b)
    assert np.count_nonzero(sec.refine_flags & st.FLAG_BREAK_JOIN) == 2


# --------------------------------------------------------------------------- #
# A piece in two steps (review focus 1)
# --------------------------------------------------------------------------- #
def test_a_copy_that_is_also_short_is_removed_once_as_a_copy():
    tiny = _piece(0, (0, 0, 500), (50, 0, 500))
    tiny_copy = tiny.copy()
    tiny_copy[:, 0] = 1
    long = _piece(2, (0, 3000, 500), (3000, 3000, 500))
    ds = _dataset(_section(0, tiny, tiny_copy, long))
    rep = st.refine_sections(ds, S, smooth=False)
    assert rep.copies == [[0, 1]]
    assert rep.short == [[0, 0]]
    assert _removed(ds.sections[0]) == {1: st.REASON_COPY, 0: st.REASON_SHORT}
    assert len(ds.sections[0].refine_removed) == 2
    assert _ids(ds.sections[0]) == [2]


@pytest.mark.parametrize("with_long", [True, False])
def test_a_piece_removed_as_an_overlap_never_joins(with_long):
    # B lies on A and faces C across a 300 Å break. B goes before the joins, so C stays
    # alone; without A, B is kept and joins C.
    a = _piece(0, (0, 0, 0), (0, 0, 5000))
    b = _piece(1, (50, 0, 1000), (50, 0, 3000))
    c = _piece(2, (50, 0, 3300), (50, 0, 7000))
    pieces = (a, b, c) if with_long else (b, c)
    ds = _dataset(_section(0, *pieces))
    rep = st.refine_sections(ds, S, smooth=False)
    if with_long:
        assert rep.overlaps == [[0, 1]]
        assert rep.break_joins == []
        assert _ids(ds.sections[0]) == [0, 2]
    else:
        assert rep.overlaps == []
        assert rep.break_joins == [[0, 1, 1, 2, 0]]
        assert _ids(ds.sections[0]) == [1]


# --------------------------------------------------------------------------- #
# Sections emptied, left with one piece, or without a graph (review focus 2)
# --------------------------------------------------------------------------- #
def test_a_section_emptied_by_the_steps_does_not_fail(tmp_path):
    s0 = _section(0, _piece(0, (0, 0, 0), (0, 300, 1000)), _piece(1, (0, 0, 0), (0, 300, 1000)))
    s1 = _section(1, _piece(0, (0, 0, 0), (0, 0, 60)))  # only a very short piece
    ds = _dataset(s0, s1)
    rep = st.refine_sections(ds, S, smooth=True)
    assert rep.copies == [[0, 1]]
    assert rep.short == [[1, 0]]
    assert rep.face_moved == [1]
    assert ds.sections[1].coords.shape == (0, 4)
    assert ds.sections[1].refine_flags.shape == (0,)
    assert ds.sections[1].refine_piece.shape == (0,)
    assert ds.sections[1].refine_origin == {}
    assert ds.sections[1].n_mts == 0
    assert _ids(ds.sections[0]) == [0]  # one piece left
    json.dumps(rep.to_dict())
    # The export and the record cope with an empty section and with a single piece.
    export_stitched(
        ds,
        [_IDENTITY, _IDENTITY],
        str(tmp_path / "out"),
        write_volume=False,
        interface_id_pairs=[[]],
        interface_accepted=[True],
    )
    record = sc.load_record(str(tmp_path / "out"))
    assert record["interfaces"][0]["joins"] == []


def test_sections_without_a_graph_are_skipped():
    s0 = _section(0, _piece(0, (0, 0, 0), (3000, 0, 500)))
    s1 = _section(1)
    ds = _dataset(s0, s1)
    rep = st.refine_sections(ds, S, smooth=True)
    assert ds.sections[1].refine_flags is None
    assert ds.sections[1].refine_piece is None
    assert ds.sections[1].refine_origin is None
    assert ds.sections[1].refine_removed is None
    assert rep.face_moved == []


def test_a_section_with_nothing_to_change_keeps_its_points():
    coords = np.vstack(
        [_piece(0, (0, 0, 0), (3000, 0, 500)), _piece(1, (0, 3000, 0), (3000, 3000, 500))]
    )
    ds = _dataset(_section(0, coords.copy()))
    rep = st.refine_sections(ds, S, smooth=True)
    sec = ds.sections[0]
    np.testing.assert_array_equal(sec.coords, coords)
    np.testing.assert_array_equal(sec.refine_piece, coords[:, 0].astype(int))
    np.testing.assert_array_equal(sec.refine_flags, 0)
    assert sec.refine_origin == {} and sec.refine_removed == []
    assert rep.smoothed_points == 0 and rep.face_moved == []
    assert rep.threshold_A == pytest.approx(S.smooth_floor_A)


def test_smoothing_never_counts_as_a_moved_face():
    # The highest point of the only piece is a 150 Å jerk. Smoothing pulls it down, but no
    # piece was removed, so no face is reported as moved.
    p = _piece(0, (0, 0, 500), (3000, 0, 500), step=50.0)
    p[len(p) // 2, 3] += 150.0
    ds = _dataset(_section(0, p))
    rep = st.refine_sections(ds, S, smooth=True)
    assert rep.smoothed_points > 0
    assert ds.sections[0].coords[:, 3].max() < 650.0
    assert rep.face_moved == []


def test_removing_the_piece_that_holds_a_face_is_reported():
    low = _section(
        0, _piece(0, (0, 0, 0), (3000, 0, 1000)), _piece(1, (0, 3000, 1500), (40, 3000, 1500))
    )
    other = _section(1, _piece(0, (0, 0, 0), (3000, 0, 1000)))
    ds = _dataset(low, other)
    rep = st.refine_sections(ds, S, smooth=False)
    assert rep.short == [[0, 1]]
    assert rep.face_moved == [0]


# --------------------------------------------------------------------------- #
# Jerk smoothing at the start
# --------------------------------------------------------------------------- #
def _noisy_section(rng):
    """Twenty noisy straight pieces, one with a 150 Å kink, and a noisy piece lying on another."""
    pieces = []
    for k in range(20):
        p = _piece(k, (0, 2000 * k, 500), (3000, 2000 * k, 500), step=50.0)
        p[:, 2:4] += rng.normal(0.0, 8.0, (len(p), 2))
        pieces.append(p)
    kinked = _piece(20, (0, 40000, 500), (3000, 40000, 500), step=50.0)
    kinked[len(kinked) // 2, 2] += 150.0
    pieces.append(kinked)
    on = _piece(21, (1000, 30, 500), (2000, 30, 500), step=50.0)
    on[:, 2:4] += rng.normal(0.0, 40.0, (len(on), 2))
    pieces.append(on)
    return pieces


def test_smoothing_moves_and_flags_jerks_with_the_threshold_measured_after_removals():
    pieces = _noisy_section(np.random.default_rng(0))
    ds = _dataset(_section(0, *pieces))
    rep = st.refine_sections(ds, S, smooth=True)
    sec = ds.sections[0]
    assert rep.overlaps == [[0, 21]]
    kept = [p[:, 1:4] for p in pieces[:21]]
    assert rep.threshold_A == pytest.approx(jerk_threshold(kept, S))
    assert rep.threshold_A != pytest.approx(jerk_threshold([p[:, 1:4] for p in pieces], S))
    moved = (sec.refine_flags & st.FLAG_SMOOTHED) > 0
    assert rep.smoothed_points == int(moved.sum()) > 0
    # The kink is pulled back towards the line, by at most the cap, and only that piece moves.
    assert set(sec.refine_piece[moved].tolist()) == {20}
    before = np.vstack(kept)
    shift = np.linalg.norm(sec.coords[:, 1:4] - before, axis=1)
    np.testing.assert_array_equal(shift > 0, moved)
    assert shift.max() <= S.smooth_cap_A + 1e-9
    k = len(pieces[20]) // 2
    assert abs(_rows(sec, 20)[k, 1] - 40000.0) < 150.0 - 50.0


def test_without_smoothing_no_point_moves():
    pieces = _noisy_section(np.random.default_rng(0))
    ds = _dataset(_section(0, *pieces))
    rep = st.refine_sections(ds, S, smooth=False)
    assert rep.threshold_A is None and rep.smoothed_points == 0
    np.testing.assert_array_equal(ds.sections[0].coords, np.vstack(pieces[:21]))
    np.testing.assert_array_equal(ds.sections[0].refine_flags, 0)


def test_the_report_is_json_safe():
    a = _piece(0, (0, 0, 0), (0, 0, 2000))
    b = _piece(1, (0, 0, 2300), (0, 0, 4300))
    copy_b = b.copy()
    copy_b[:, 0] = 2
    ds = _dataset(_section(0, a, b, copy_b))
    rep = st.refine_sections(ds, S, smooth=True)
    got = json.loads(json.dumps(rep.to_dict()))
    assert got == {
        "copies": [[0, 2]],
        "short": [],
        "overlaps": [],
        "break_joins": [[0, 0, 1, 1, 0]],
        "smoothed_points": 0,
        "threshold_A": pytest.approx(S.smooth_floor_A),
        "face_moved": [],
    }


# --------------------------------------------------------------------------- #
# The record names the original Amira edges and ends (review focus 3)
# --------------------------------------------------------------------------- #
# One straight microtubule rising through the section, broken 2000 Å along it with a
# 300 Å gap: a lower piece (arc 0 to 2000) and an upper piece (arc 2300 to the top). The
# break lies more than 1000 Å from both faces.
_START = np.array([0.0, 0.0, 100.0])
_UP = np.array([2000.0, 0.0, 5000.0])
_DIR = _UP / np.linalg.norm(_UP)


def _broken_section(idx, lower_id, lower_back, upper_id, upper_back):
    lower = _piece(lower_id, _START, _START + 2000.0 * _DIR)
    upper = _piece(upper_id, _START + 2300.0 * _DIR, _START + _UP)
    if lower_back:
        lower = lower[::-1]
    if upper_back:
        upper = upper[::-1]
    return _section(idx, lower, upper)


@pytest.mark.parametrize(
    "lower_id, lower_back, upper_id, upper_back",
    [
        (0, False, 1, False),
        (0, False, 1, True),
        (0, True, 1, False),
        (0, True, 1, True),
        (1, False, 0, False),
        (1, False, 0, True),
        (1, True, 0, True),
    ],
)
def test_the_record_names_the_original_edge_and_end_of_a_merged_piece(
    tmp_path, lower_id, lower_back, upper_id, upper_back
):
    # Both sections hold the same broken microtubule; the join between them links section
    # 0's top tip (the upper piece's top end) to section 1's bottom tip (the lower piece's
    # bottom end).
    ds = _dataset(
        _broken_section(0, lower_id, lower_back, upper_id, upper_back),
        _broken_section(1, lower_id, lower_back, upper_id, upper_back),
    )
    rep = st.refine_sections(ds, S, smooth=False)
    assert len(rep.break_joins) == 2
    assert all(_ids(s) == [0] for s in ds.sections)
    path = write_stitch_record(
        str(tmp_path / "stitch_record.json"),
        ds,
        [_IDENTITY, _IDENTITY],
        interface_id_pairs=[[(0, 0, 1.0)]],
        interface_accepted=[True],
    )
    record = sc.load_record(path)
    top_end = 0 if upper_back else 1
    bottom_end = 1 if lower_back else 0
    assert record["interfaces"][0]["joins"] == [[upper_id, top_end, lower_id, bottom_end]]


def test_the_record_is_unchanged_without_refine_origin(tmp_path):
    ds = _dataset(
        _section(0, _piece(0, (0, 0, 0), (0, 0, 1000))),
        _section(1, _piece(0, (0, 0, 1000), (0, 0, 0))),
    )
    path = write_stitch_record(
        str(tmp_path / "r.json"),
        ds,
        [_IDENTITY, _IDENTITY],
        interface_id_pairs=[[(0, 0, 1.0)]],
        interface_accepted=[True],
    )
    assert sc.load_record(path)["interfaces"][0]["joins"] == [[0, 1, 0, 1]]


def test_the_record_carries_what_the_warp_fitted_and_its_image_check(tmp_path):
    ds = _dataset(
        _section(0, _piece(0, (0, 0, 0), (0, 0, 1000))),
        _section(1, _piece(0, (0, 0, 1000), (0, 0, 0))),
        _section(2, _piece(0, (0, 0, 1000), (0, 0, 0))),
    )
    path = write_stitch_record(
        str(tmp_path / "r.json"),
        ds,
        [_IDENTITY] * 3,
        interface_id_pairs=[[(0, 0, 1.0)], []],
        interface_accepted=[True, False],
        interface_warp=[
            {
                "face_share": np.float64(0.93),
                "smoothing": 20.0,
                "image_check": {"pose": 0.081, "warp": 0.055, "noise": 0.004, "kept": False},
            },
            None,
        ],
    )
    rec = sc.load_record(path)["interfaces"]
    assert rec[0]["warp"] == {
        "face_share": 0.93,
        "smoothing": 20.0,
        "image_check": {"pose": 0.081, "warp": 0.055, "noise": 0.004, "kept": False},
    }
    assert "warp" not in rec[1]


def test_record_keeps_the_fill_s_keep_rule(tmp_path):
    from pandorica.stitch import image_warp as iw

    ds = _dataset(
        _section(0, _piece(0, (0, 0, 0), (0, 0, 1000))),
        _section(1, _piece(0, (0, 0, 1000), (0, 0, 0))),
        _section(2, _piece(0, (0, 0, 1000), (0, 0, 0))),
    )
    detail = iw.FillDetail(
        30, 2, ((0.10, 0.11), (0.10, 0.112)), 0.003, null_z=(0.5, -0.2, 0.1, 0.0)
    )
    path = write_stitch_record(
        str(tmp_path / "r.json"),
        ds,
        [_IDENTITY] * 3,
        interface_id_pairs=[[(0, 0, 1.0)], []],
        interface_accepted=[True, False],
        interface_fill_check=[detail.as_dict(), None],
    )
    rec = sc.load_record(path)["interfaces"]
    got = rec[0]["image_fill_check"]
    assert got["z"] == detail.z and got["null_z"] == [0.5, -0.2, 0.1, 0.0] and got["kept"] is True
    assert got["bar"] == detail.bar and "image_fill_check" not in rec[1]
