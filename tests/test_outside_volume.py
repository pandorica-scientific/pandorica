"""Graph points outside their volume are cut on loading (1.17.0): the tomogram has no
data there, so anything drawn there is an artifact of the tracing."""

import json

import numpy as np
import pytest

from pandorica.stitch.dataset import (
    _REJOIN_MIN_STROKES,
    clip_to_volume,
    overshoot_strokes,
    rejoin_length,
)

LO = np.array([0.0, 0.0, 0.0])
HI = np.array([2000.0, 1000.0, 200.0])
PX = 10.0


def _mt(i, *pts):
    return np.array([[i, *p] for p in pts], dtype=float)


def _line(coords, i):
    return coords[coords[:, 0] == i, 1:4]


def test_a_graph_inside_is_returned_unchanged():
    c = np.vstack([_mt(0, (10, 10, 10), (20, 20, 190)), _mt(1, (50, 50, 0), (60, 60, 200))])
    out, cut = clip_to_volume(c, LO, HI, PX)
    assert out is c and cut is None


def test_a_microtubule_past_both_faces_ends_where_its_line_crosses_them():
    c = _mt(3, (100, 100, -40), (100, 100, 10), (120, 100, 100), (140, 100, 190), (150, 100, 240))
    out, cut = clip_to_volume(c, LO, HI, PX)
    line = _line(out, 3)
    assert line[0] == pytest.approx([100, 100, 0])
    assert line[-1] == pytest.approx([142, 100, 200])  # 1/5 of the way to the point outside
    assert np.allclose(line[1:-1], c[1:4, 1:4])  # the points inside are untouched
    assert (cut.cut, cut.removed, cut.points) == (1, 0, 2)
    assert cut.voxels == pytest.approx(4.0)  # 40 Å past the face
    json.dumps(cut.as_dict())  # the record and the report write it as JSON


def test_how_far_past_a_face_is_counted_in_voxels_of_that_axis():
    c = _mt(3, (100, 100, 10), (100, 100, 230))  # 30 Å past the top face
    _, cut = clip_to_volume(c, LO, HI, (10.0, 10.0, 15.0))
    assert cut.voxels == pytest.approx(2.0) and "2.0 voxels past its faces" in cut.note("g")


def test_a_point_without_a_position_is_dropped_alone():
    c = _mt(0, (10, 10, 10), (20, 20, 100), (30, 30, 190))
    c[1, 1] = np.nan
    out, cut = clip_to_volume(c, LO, HI, PX)
    assert np.allclose(_line(out, 0), [[10, 10, 10], [30, 30, 190]])
    assert (cut.points, cut.unplaced, cut.removed) == (0, 1, 0)
    assert cut.note("g") == "g: 1 points without a position (not a number) dropped"
    json.loads(json.dumps(cut.as_dict(), allow_nan=False))  # valid JSON, no NaN


def test_a_two_point_line_through_the_volume_is_kept_inside():
    c = _mt(0, (100, 100, -50), (100, 100, 250))  # no point inside, the line crosses it
    out, cut = clip_to_volume(c, LO, HI, PX)
    assert np.allclose(_line(out, 0), [[100, 100, 0], [100, 100, 200]])
    assert cut.removed == 0 and cut.cut == 1


def test_a_microtubule_wholly_outside_is_removed_and_the_others_keep_their_ids():
    c = np.vstack(
        [
            _mt(0, (10, 10, 10), (20, 20, 100)),
            _mt(1, (10, 10, 230), (90, 10, 260)),
            _mt(2, (30, 30, 50), (40, 40, 60)),
        ]
    )
    out, cut = clip_to_volume(c, LO, HI, PX)
    assert sorted(set(out[:, 0])) == [0, 2]
    assert np.array_equal(out, c[[0, 1, 4, 5]])  # rows and order kept
    assert (cut.removed, cut.points) == (1, 2)


def _dip(back):
    """A microtubule along the top face that strays out over x 400..600 and comes back for
    ``back`` Å."""
    return _mt(
        0,
        (0, 500, 190),
        (200, 500, 195),
        (400, 500, 198),
        (450, 500, 215),
        (550, 500, 215),
        (600, 500, 198),
        (600 + back, 500, 196),
    )


def test_a_long_part_after_a_stretch_outside_is_joined_back_along_the_face():
    out, cut = clip_to_volume(_dip(500.0), LO, HI, PX, rejoin_min=300.0)
    line = _line(out, 0)
    assert len(set(out[:, 0])) == 1
    assert line[0] == pytest.approx([0, 500, 190]) and line[-1] == pytest.approx([1100, 500, 196])
    assert np.all(line[:, 2] <= 200.0)  # the stretch outside lies on the face
    assert (cut.rejoined, cut.dropped, cut.cut) == (1, 0, 0)


def test_a_short_part_after_a_stretch_outside_is_left_out():
    out, cut = clip_to_volume(_dip(100.0), LO, HI, PX, rejoin_min=300.0)
    line = _line(out, 0)
    assert line[0] == pytest.approx([0, 500, 190])
    assert line[-1][2] == pytest.approx(200.0)  # ends where it first crosses the face
    assert line[-1][0] < 450.0
    assert (cut.rejoined, cut.dropped, cut.cut) == (0, 1, 1)


def test_overshoot_strokes_are_measured_from_the_face():
    c = np.vstack(
        [
            _mt(0, (100, 100, 100), (100, 100, 230), (100, 100, 330)),
            _mt(1, (300, 300, -60), (300, 300, 50)),
        ]
    )
    assert sorted(overshoot_strokes(c, LO, HI)) == pytest.approx([60.0, 130.0])


def test_the_rejoin_length_comes_from_the_stack_s_own_strokes():
    assert rejoin_length([]) == 0.0
    assert rejoin_length([50.0, 300.0, 120.0]) == 300.0  # few strokes: the longest
    many = np.arange(1, _REJOIN_MIN_STROKES * 5 + 1, dtype=float)
    assert rejoin_length(many) == pytest.approx(np.quantile(many, 0.95))
