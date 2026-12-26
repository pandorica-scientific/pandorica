# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The cuts of a stack: each placed and joined on its own, then the sections' poses."""

import numpy as np
import pytest

from pandorica.stitch.cuts import join_cut, number_possible, stitch_sections
from pandorica.stitch.matching.joins import MIN_FRAME_JOINS, decide
from pandorica.stitch.matching.mt_endpoints import FaceEnds
from pandorica.stitch.matching.placement import Placement, place
from pandorica.stitch.parallel import cut_pool
from pandorica.stitch.transform.solver import pose_from_matrix, rotation_matrix
from tests.cut_maker import make_cut, make_result
from tests.rounding import assert_same_numbers

SIZE, THICK = 20000.0, 3000.0


def _stack(n=80, sections=3, seed=0, turns=(0.0, 40.0, -75.0), gap_A=200.0):
    """Sections of one volume cut into slabs, each turned and moved on its own: their graphs and
    the poses (section → first section) that undo it."""
    rng = np.random.default_rng(seed)
    at, slope = rng.uniform(0, SIZE, (n, 2)), rng.normal(0, 0.5, (n, 2))
    graphs, poses = [], []
    for k in range(sections):
        z0 = k * (THICK + gap_A)
        z = np.linspace(z0, z0 + THICK, 16)
        turn, shift = rotation_matrix(turns[k]), np.array([3000.0 * k, -1500.0 * k])
        rows = []
        for i in range(n):
            xy = (at[i] + slope[i] * z[:, None] - shift) @ turn  # the inverse of the pose
            order = slice(None, None, -1) if rng.random() < 0.5 else slice(None)
            rows.append(np.column_stack([np.full(16, i), xy, z - z0])[order])
        graphs.append(np.vstack(rows))
        poses.append(pose_from_matrix(turn, shift))
    return graphs, poses


def test_a_stack_comes_back_with_its_joins_and_poses():
    graphs, poses = _stack()
    found = stitch_sections(graphs)
    assert all(cut.placed and not cut.few for cut in found.cuts)
    at = np.random.default_rng(1).uniform(0, SIZE, (50, 2))
    for k in (1, 2):
        off = np.linalg.norm(found.poses[k].apply(at) - poses[k].apply(at), axis=1)
        assert np.median(off) < 60 * k
    for cut in found.cuts:
        assert len(cut.sure) >= 70 and all(j.lower == j.upper for j in cut.sure)
        assert cut.chained and not cut.few and cut.ends == (80, 80)


def test_the_joins_name_the_ends_that_meet():
    graphs, _ = _stack()
    for k, cut in enumerate(stitch_sections(graphs).cuts):
        for j in cut.sure:
            low, up = (
                graphs[k][graphs[k][:, 0] == j.lower],
                graphs[k + 1][graphs[k + 1][:, 0] == j.upper],
            )
            assert low[-j.lower_end, 3] == low[:, 3].max()  # rows 0 or -1
            assert up[-j.upper_end, 3] == up[:, 3].min()


def test_the_number_of_workers_changes_nothing():
    graphs, _ = _stack(n=40)
    alone = stitch_sections(graphs)
    with cut_pool(2) as pool:
        side_by_side = stitch_sections(graphs, pool=pool)
    for a, b in zip(alone.cuts, side_by_side.cuts, strict=True):
        assert a.sure == b.sure and a.possible == b.possible
        assert_same_numbers(a.pose.matrix, b.pose.matrix, rtol=1e-9)
        assert_same_numbers(a.pose.shift, b.pose.shift, rtol=1e-9, atol=1e-5)


def test_a_section_that_cannot_be_placed_is_named_and_joins_nothing():
    graphs, _ = _stack(n=60, sections=3, turns=(0.0, 10.0, 25.0))
    stranger, _ = _stack(n=60, sections=1, seed=99)
    found = stitch_sections([graphs[0], stranger[0], graphs[1], graphs[2]])
    first, second, third = found.cuts
    for cut in (first, second):
        assert not cut.placed and not cut.chained and not cut.sure and not cut.possible
        assert cut.warp.is_identity
        s = np.linalg.svd(cut.pose.matrix, compute_uv=False)
        np.testing.assert_allclose(s, 1.0, atol=1e-9)  # rotation and shift only
    assert third.placed and len(third.sure) >= 50


@pytest.mark.parametrize("empty", [0, 1, 2])
def test_a_section_without_microtubules_is_no_error(empty):
    graphs, _ = _stack(n=40)
    graphs[empty] = np.empty((0, 4))
    found = stitch_sections(graphs)
    assert len(found.poses) == 3 and not all(cut.placed for cut in found.cuts)


def test_few_sure_joins_are_kept_and_marked():
    cut = make_result(sure=[(i, 1, i, 0) for i in range(MIN_FRAME_JOINS - 1)])
    assert cut.placed and cut.chained and cut.few


def test_possible_joins_are_numbered_over_the_whole_stack():
    a = make_result(possible=[((1, 1, 1, 0), 3, "x"), ((2, 1, 2, 0), 1, "y")])
    b = make_result(possible=[((1, 1, 1, 0), 2, "z")])
    assert number_possible([a, make_result(), b]) == [[1, 2], [], [3]]


def test_progress_and_the_name_of_a_failing_cut():
    graphs, _ = _stack(n=30)
    seen = []
    stitch_sections(graphs, progress=lambda k, n: seen.append((k, n)))
    assert seen == [(0, 2), (1, 2)]
    graphs[2] = graphs[2][:, :3]  # no z: an error in the second cut
    with pytest.raises(Exception) as caught:
        stitch_sections(graphs, section_names=["a", "b", "c"])
    assert "b->c" in "".join(getattr(caught.value, "__notes__", []))
    with pytest.raises(ValueError, match="2 section names for 3 sections"):
        stitch_sections(graphs, section_names=["a", "b"])


@pytest.mark.parametrize("width, seed", [(0.0, 3), (20.0, 4), (80.0, 2), (300.0, 3)])
def test_microtubules_along_a_line_do_not_bend_or_shrink_the_rest_of_the_section(width, seed):
    """A bundle seen edge on says nothing of what lies beside it: there the placement holds."""
    rng = np.random.default_rng(seed)
    n, box = 40, 30000.0
    at = np.column_stack([rng.uniform(0, box, n), box / 2 + width * rng.normal(size=n)])
    lean = np.column_stack([0.3 * rng.normal(size=(n, 2)), np.ones(n)])

    def face():
        seen = lean + 0.03 * rng.normal(size=(n, 3))
        return FaceEnds(
            np.arange(n),
            np.zeros(n, np.int8),
            np.column_stack([at + rng.normal(0, 20, (n, 2)), np.zeros(n)]),
            seen / np.linalg.norm(seen, axis=1, keepdims=True),
            rng.exponential(5, n),
        )

    lower, upper = face(), face()
    cut = join_cut(lower, upper, place(lower, upper))
    corners = np.array([[0, 0], [box, 0], [0, box], [box, box]])
    placed = cut.pose.apply(corners)
    assert len(cut.sure) >= 35
    assert np.linalg.norm(placed + cut.warp.displacement(placed) - corners, axis=1).max() < 300
    # and the pose alone, which the section's other face follows
    assert np.linalg.norm(placed - corners, axis=1).max() < 300


def test_the_height_the_placement_found_reaches_the_decision(monkeypatch):
    seen = []
    monkeypatch.setattr(
        "pandorica.stitch.cuts.decide", lambda lo, up, h: seen.append(h) or decide(lo, up, h)
    )
    cut = make_cut(n=60, seed=4)
    join_cut(cut.lower, cut.upper, Placement(cut.pose, joins=100.0, seam_height=300.0))
    assert seen == [300.0]
