# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Tests for the crossing guard and for the path each face tip carries (``FaceEnds.trace``).

The scenes are small synthetic cuts at real scale (Å). The reference section's top face and
the moving section's bottom face both lie at z 0, held there by one vertical microtubule far
from everything else (id 99 on both sides). The microtubules under test are flat: they run
along x and climb 1 Å in z for every 10 Å in x, so each crosses the cut at a shallow angle,
as the swapped joins Robert found do.
"""

import copy
import pickle
from dataclasses import replace

import numpy as np
import pytest

from pandorica.stitch.matching.cross_guard import _REF, _Cut, guard_crossings
from pandorica.stitch.matching.matcher import MatchResult
from pandorica.stitch.matching.mt_endpoints import FaceEnds, face_endpoints
from pandorica.stitch.pipeline import core
from pandorica.stitch.refine.geometry import arc_lengths
from pandorica.stitch.refine.settings import RefineSettings
from pandorica.stitch.transform.solver import make_pose, pose_from_matrix
from pandorica.stitch.transform.warp import WarpSettings
from tests.ends import ends

S = RefineSettings()
POINTS = round(S.trace_len_A / S.trace_step_A) + 1  # 31


# --------------------------------------------------------------------------- #
# Scenes
# --------------------------------------------------------------------------- #
def _line(x0, x1, y, slope=0.1, z0=0.0, step=50.0):
    """A flat piece along x from ``x0`` to ``x1`` at ``y``, with z = z0 + slope·x."""
    n = round(abs(x1 - x0) / step) + 1
    x = np.linspace(x0, x1, n)
    return np.column_stack([x, np.full(n, float(y)), z0 + slope * x])


def _vertical(z0, z1, xy=(20000.0, 20000.0)):
    z = np.linspace(z0, z1, 31)
    return np.column_stack([np.full(31, xy[0]), np.full(31, xy[1]), z])


def _section(pieces) -> np.ndarray:
    """A section graph ``[N, 4]`` from ``{id: points [n, 3]}``."""
    return np.vstack([np.column_stack([np.full(len(p), float(i)), p]) for i, p in pieces.items()])


def _faces(ref_pieces, mov_pieces, with_trace=True):
    """The reference top-face tips and the moving bottom-face tips, both faces at z 0."""
    ref = _section({**ref_pieces, 99: _vertical(-3000.0, 0.0)})
    mov = _section({**mov_pieces, 99: _vertical(0.0, 3000.0)})
    return (
        face_endpoints(ref, "top", with_trace=with_trace),
        face_endpoints(mov, "bottom", with_trace=with_trace),
    )


def _decision(ref: FaceEnds, mov: FaceEnds, pairs, fraction=0.5) -> MatchResult:
    """A join decision with the given ``(ref_id, mov_id, cost)`` joins, as decide_joins gives."""
    r = ref.index_of([a for a, _, _ in pairs])
    m = mov.index_of([b for _, b, _ in pairs])
    costs = [float(c) for _, _, c in pairs]
    conf = {
        "n_matches": len(pairs),
        "match_fraction": fraction,
        "mean_cost": float(np.mean(costs)) if costs else np.inf,
        "shift_incoherence_rho": 1.0,
    }
    matches = [(int(a), int(b), c) for a, b, c in zip(r, m, costs, strict=True)]
    return MatchResult(
        matches,
        ref.xy[r].reshape(-1, 2),
        mov.xy[m].reshape(-1, 2),
        conf,
        [(int(a), int(b), float(c)) for a, b, c in pairs],
    )


def _joins(res: MatchResult) -> set:
    return {(a, b) for a, b, _ in res.id_pairs}


def _assert_rows_follow_the_tips(res: MatchResult, ref: FaceEnds, mov: FaceEnds):
    """ref_xy and mov_xy hold the tips of id_pairs, row for row."""
    r = ref.index_of([a for a, _, _ in res.id_pairs])
    m = mov.index_of([b for _, b, _ in res.id_pairs])
    np.testing.assert_array_equal(res.ref_xy, ref.xy[r].reshape(-1, 2))
    np.testing.assert_array_equal(res.mov_xy, mov.xy[m].reshape(-1, 2))


# Two parallel microtubules 300 Å apart, A at y 0 and B at y 300, each traced in both
# sections, with a few hundred Å of each lost at the cut.
SWAP_REF = {1: _line(-6000, -500, 0), 2: _line(-6000, -400, 300)}
SWAP_MOV = {11: _line(200, 6000, 0), 12: _line(300, 6000, 300)}
# The decision joined them the wrong way round: A to B and B to A.
SWAPPED = [(1, 12, -2.0), (2, 11, -3.0)]


# --------------------------------------------------------------------------- #
# The guard
# --------------------------------------------------------------------------- #
def test_two_swapped_joins_of_parallel_tracks_are_swapped_back():
    ref, mov = _faces(SWAP_REF, SWAP_MOV)
    out = _decision(ref, mov, SWAPPED)
    res, acts = guard_crossings(ref, mov, out, S)
    assert _joins(res) == {(1, 11), (2, 12)}
    # A swapped pair costs the mean of the two.
    assert [c for _, _, c in res.id_pairs] == [-2.5, -2.5]
    assert len(acts["swapped"]) == 1 and not acts["reassigned"] and not acts["refused"]
    a, b, c, d = acts["swapped"][0]
    assert {(a, b), (c, d)} == {(1, 12), (2, 11)}
    assert res.confidence["join_guard"] == acts
    assert res.confidence["n_matches"] == 2 and res.confidence["mean_cost"] == -2.5
    assert res.confidence["match_fraction"] == 0.5
    _assert_rows_follow_the_tips(res, ref, mov)
    assert res.matches == []  # both rows changed
    # The decision given is left as it was.
    assert out.id_pairs == SWAPPED and "join_guard" not in out.confidence


def test_the_guard_swaps_back_in_the_frame_of_the_image_path():
    # The moving section in its own frame (rotated and shifted), brought onto the reference by
    # the coarse pose and then shifted by a warp, as _warp_cut does: the traces must follow.
    rel = make_pose(23.0, 1500.0, -800.0)
    back = rel.inverse()
    own = {k: np.column_stack([back.apply(p[:, :2]), p[:, 2]]) for k, p in SWAP_MOV.items()}
    ref, mov_own = _faces(SWAP_REF, own)
    mov = mov_own.moved(rel)
    mov = mov.with_xy(mov.xy + np.array([30.0, -20.0]))
    res, acts = guard_crossings(ref, mov, _decision(ref, mov, SWAPPED), S)
    assert _joins(res) == {(1, 11), (2, 12)} and len(acts["swapped"]) == 1


def test_a_join_that_crosses_a_free_tip_is_given_to_that_tip():
    # A (y 0) ends in the reference section, B (y 300) starts in the moving one, and the
    # decision joined them. C, a flat piece of the reference section lying just under the face
    # between them, has no join here; the join crosses it and swaps sides with it.
    ref_pieces = {1: _line(-6000, -100, 0), 3: _line(-1500, 1500, 150, slope=0.01, z0=-55.0)}
    mov_pieces = {12: _line(100, 6000, 300)}
    ref, mov = _faces(ref_pieces, mov_pieces)
    out = _decision(ref, mov, [(1, 12, -2.0), (99, 99, -4.0)])
    res, acts = guard_crossings(ref, mov, out, S)
    assert acts["reassigned"] == [[1, 12, 3, 12]]
    assert not acts["swapped"] and not acts["refused"]
    assert res.id_pairs == [(3, 12, -2.0), (99, 99, -4.0)]  # the old cost is kept
    _assert_rows_follow_the_tips(res, ref, mov)
    assert res.matches == [out.matches[1]]  # only the untouched row
    assert res.confidence["n_matches"] == 2 and res.confidence["mean_cost"] == -3.0


def test_an_x_whose_swap_breaks_the_gates_is_refused():
    # As the swapped pair, but A lost 3000 Å at the cut: A to A would be 3000 Å apart in the
    # plane, beyond the decision's 2500 Å. The worse join (higher cost) is refused.
    ref_pieces = {1: _line(-6000, -1500, 0), 2: _line(-6000, -200, 300)}
    mov_pieces = {11: _line(1500, 6000, 0), 12: _line(200, 6000, 300)}
    ref, mov = _faces(ref_pieces, mov_pieces)
    out = _decision(ref, mov, [(1, 12, -2.0), (2, 11, -3.0)], fraction=0.4)
    res, acts = guard_crossings(ref, mov, out, S)
    assert acts["refused"] == [[1, 12]] and not acts["swapped"] and not acts["reassigned"]
    assert res.id_pairs == [(2, 11, -3.0)]
    assert res.matches == [out.matches[1]]
    _assert_rows_follow_the_tips(res, ref, mov)
    assert res.confidence["n_matches"] == 1
    assert res.confidence["mean_cost"] == -3.0
    assert res.confidence["match_fraction"] == pytest.approx(0.2)


def test_stacked_tracks_that_pass_close_are_still_swapped_back():
    # A and B only 80 Å apart: the swapped-back joins pass close, but they make no X.
    ref_pieces = {1: _line(-6000, -500, 0), 2: _line(-6000, -400, 80)}
    mov_pieces = {11: _line(200, 6000, 0), 12: _line(300, 6000, 80)}
    ref, mov = _faces(ref_pieces, mov_pieces)
    res, acts = guard_crossings(ref, mov, _decision(ref, mov, SWAPPED), S)
    assert _joins(res) == {(1, 11), (2, 12)} and len(acts["swapped"]) == 1


def test_a_swap_or_reassignment_that_makes_an_x_is_not_accepted():
    # The acceptance tests themselves: the right joins hold, the crossing ones do not.
    ref, mov = _faces(SWAP_REF, SWAP_MOV)
    cut = _Cut(ref, mov, S)
    r1, r2 = ref.index_of([1, 2])
    m1, m2 = mov.index_of([11, 12])
    assert cut.swap_holds((r1, m1), (r2, m2))
    assert not cut.swap_holds((r1, m2), (r2, m1))
    # The free-tip scene: giving the join back to A would cross C again.
    ref_pieces = {1: _line(-6000, -100, 0), 3: _line(-1500, 1500, 150, slope=0.01, z0=-55.0)}
    ref, mov = _faces(ref_pieces, {12: _line(100, 6000, 300)})
    cut = _Cut(ref, mov, S)
    a, c = ref.index_of([1, 3])
    b = mov.index_of([12])[0]
    assert cut.reassign_holds((c, b), _REF, a)
    assert not cut.reassign_holds((a, b), _REF, c)


def test_the_guard_scans_within_guard_near_a():
    ref, mov = _faces(SWAP_REF, SWAP_MOV)
    out = _decision(ref, mov, SWAPPED)
    assert guard_crossings(ref, mov, out, replace(S, guard_near_A=0.0))[0] is out
    res, _ = guard_crossings(ref, mov, out, S)
    assert _joins(res) == {(1, 11), (2, 12)}


def test_two_joins_that_cross_at_40_degrees_are_left_alone():
    # A along x; D the same track turned 40° and moved 150 Å along x, so D's step passes
    # within 100 Å of A's track. Both joins are right: the tracks are not parallel.
    turn = make_pose(40.0, 150.0, 0.0)

    def turned(p):
        return np.column_stack([turn.apply(p[:, :2]), p[:, 2]])

    ref_pieces = {1: _line(-6000, -100, 0), 4: turned(_line(-6000, -100, 0))}
    mov_pieces = {11: _line(100, 6000, 0), 14: turned(_line(100, 6000, 0))}
    ref, mov = _faces(ref_pieces, mov_pieces)
    out = _decision(ref, mov, [(1, 11, -3.0), (4, 14, -3.0)])
    res, acts = guard_crossings(ref, mov, out, S)
    assert res is out
    assert acts == {"swapped": [], "reassigned": [], "refused": []}


@pytest.mark.parametrize("pairs", [[], [(1, 11, -3.0)]])
def test_fewer_than_two_joins_without_a_crossing_are_left_alone(pairs):
    ref, mov = _faces(SWAP_REF, SWAP_MOV)
    out = _decision(ref, mov, pairs)
    res, _ = guard_crossings(ref, mov, out, S)
    assert res is out


def test_without_traces_the_guard_does_nothing():
    ref, mov = _faces(SWAP_REF, SWAP_MOV, with_trace=False)
    out = _decision(ref, mov, SWAPPED)
    assert guard_crossings(ref, mov, out, S)[0] is out
    # Ends built by hand carry no traces either.
    hand = ends([{"id": 1, "pos": [0.0, 0.0, 0.0], "dir": [0.0, 0.0, 1.0]}])
    assert hand.trace is None
    assert guard_crossings(hand, mov, out, S)[0] is out


def test_traces_shorter_than_3000_angstrom_are_used_as_far_as_they_go():
    # Every piece is 2000 Å long, so the traces end in NaN rows.
    ref_pieces = {1: _line(-2500, -500, 0), 2: _line(-2400, -400, 300)}
    mov_pieces = {11: _line(200, 2200, 0), 12: _line(300, 2300, 300)}
    ref, mov = _faces(ref_pieces, mov_pieces)
    assert np.isnan(ref.trace).any() and np.isnan(mov.trace).any()
    res, acts = guard_crossings(ref, mov, _decision(ref, mov, SWAPPED), S)
    assert _joins(res) == {(1, 11), (2, 12)} and len(acts["swapped"]) == 1


def test_decide_in_frame_runs_the_guard_on_its_last_decision(monkeypatch):
    ref, mov = _faces(SWAP_REF, SWAP_MOV)
    monkeypatch.setattr(core, "decide_joins", lambda r, m, rho: _decision(r, m, SWAPPED))
    res = core._decide_in_frame(ref, mov, mov, 300.0, WarpSettings())
    assert _joins(res) == {(1, 11), (2, 12)}
    assert len(res.confidence["join_guard"]["swapped"]) == 1
    assert res.confidence["join_rounds"] == 1 and res.confidence["join_stop"] == "few joins"


def test_decide_in_frame_returns_the_decision_itself_when_nothing_crosses(monkeypatch):
    ref, mov = _faces(SWAP_REF, SWAP_MOV)
    made = []

    def decide(r, m, rho):
        made.append(_decision(r, m, [(1, 11, -3.0), (2, 12, -3.0)]))
        return made[-1]

    monkeypatch.setattr(core, "decide_joins", decide)
    assert core._decide_in_frame(ref, mov, mov, 300.0, WarpSettings()) is made[-1]


# --------------------------------------------------------------------------- #
# FaceEnds.trace
# --------------------------------------------------------------------------- #
def _random_graph(rng, n_mt=12):
    """Wavy microtubules of random length and tilt, some shorter than 3000 Å."""
    pieces = {}
    for i in range(n_mt):
        n = int(rng.integers(3, 60))
        steps = rng.normal(0.0, 1.0, (n, 3)) * [40.0, 40.0, 10.0] + [0.0, 0.0, 90.0]
        p = rng.uniform(0.0, 5000.0, 3) * [1.0, 1.0, 0.2] + np.cumsum(steps, axis=0)
        pieces[10 + i] = p if rng.random() < 0.5 else p[::-1]
    return _section(pieces)


@pytest.mark.parametrize("face", ["top", "bottom"])
@pytest.mark.parametrize("seed", [0, 1])
def test_traces_leave_every_other_output_unchanged(face, seed):
    coords = _random_graph(np.random.default_rng(seed))
    plain = face_endpoints(coords, face)
    traced = face_endpoints(coords, face, with_trace=True)
    assert plain.trace is None
    for name in ("ids", "end", "pos", "dir", "zgap"):
        a, b = getattr(plain, name), getattr(traced, name)
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), name
    assert traced.trace.shape == (len(traced), POINTS, 3)


def test_a_trace_starts_at_the_tip_and_follows_the_path_every_100_angstrom():
    # A bent piece, 2350 Å long: a point every 100 Å of path up to 2300 Å, then NaN rows.
    a = _line(0, 1000, 0, slope=0.0)
    b = np.column_stack([np.full(28, 1000.0), np.linspace(0.0, 1350.0, 28), np.zeros(28)])
    p = np.vstack([a, b[1:]])
    p[:, 2] = np.linspace(-500.0, 0.0, len(p))  # rises towards the end: the top tip
    ends_ = face_endpoints(_section({5: p, 99: _vertical(-3000.0, 0.0)}), "top", with_trace=True)
    t = ends_.trace[ends_.index_of([5])[0]]
    np.testing.assert_array_equal(t[0], p[-1])
    valid = np.isfinite(t).all(axis=1)
    path = p[::-1]
    total = arc_lengths(path)[-1]
    assert valid.sum() == int(total // 100.0) + 1 and not valid[valid.sum() :].any()
    # Each point lies on the path at 100 Å steps of arc from the tip.
    arc = arc_lengths(path)
    want = np.column_stack(
        [np.interp(100.0 * np.arange(valid.sum()), arc, path[:, c]) for c in range(3)]
    )
    np.testing.assert_allclose(t[valid], want)


def test_an_empty_face_has_an_empty_trace():
    assert FaceEnds.empty().trace is None
    got = face_endpoints(np.empty((0, 4)), "top", with_trace=True)
    assert len(got) == 0 and got.trace.shape == (0, POINTS, 3)


@pytest.mark.parametrize(
    "pose",
    [
        make_pose(17.3, 1234.5, -987.25, 1.0),
        pose_from_matrix(np.array([[1.03, 0.02], [-0.01, 0.95]]), np.array([50.0, -70.0])),
    ],
)
def test_moved_maps_the_traces_like_the_tips(pose):
    e = face_endpoints(_random_graph(np.random.default_rng(3)), "bottom", with_trace=True)
    got = e.moved(pose)
    # The tip row of each trace is mapped by the same expression as the tip itself.
    assert got.trace[:, 0, :2].tobytes() == np.ascontiguousarray(got.pos[:, :2]).tobytes()
    valid = np.isfinite(e.trace).all(axis=2)
    np.testing.assert_allclose(got.trace[valid][:, :2], pose.apply(e.trace[valid][:, :2]))
    np.testing.assert_array_equal(got.trace[..., 2], e.trace[..., 2])
    np.testing.assert_array_equal(np.isnan(got.trace), np.isnan(e.trace))


def test_with_xy_shifts_each_trace_by_its_tip_shift():
    e = face_endpoints(_random_graph(np.random.default_rng(4)), "top", with_trace=True)
    shift = np.random.default_rng(5).normal(0.0, 100.0, (len(e), 2))
    got = e.with_xy(e.xy + shift)
    np.testing.assert_allclose(got.trace[..., :2], e.trace[..., :2] + shift[:, None, :])
    np.testing.assert_array_equal(got.trace[..., 2], e.trace[..., 2])


def test_take_pickling_and_copies_keep_the_traces_read_only():
    e = face_endpoints(_random_graph(np.random.default_rng(6)), "top", with_trace=True)
    np.testing.assert_array_equal(e.take([3, 0]).trace, e.trace[[3, 0]])
    made = {
        "face_endpoints": e,
        "take": e.take([2, 0]),
        "moved": e.moved(make_pose(10.0, 5.0, -3.0)),
        "with_xy": e.with_xy(e.xy + 1.0),
        "pickled": pickle.loads(pickle.dumps(e)),
        "pickled with protocol 4": pickle.loads(pickle.dumps(e, protocol=4)),
        "deep copy": copy.deepcopy(e),
    }
    for how, got in made.items():
        assert got.trace is not None and not got.trace.flags.writeable, how
    np.testing.assert_array_equal(made["pickled with protocol 4"].trace, e.trace)
    # A FaceEnds without traces stays without them through the same steps.
    plain = face_endpoints(_random_graph(np.random.default_rng(6)), "top")
    assert pickle.loads(pickle.dumps(plain, protocol=4)).trace is None
    assert plain.moved(make_pose(10.0)).trace is None and plain.with_xy(plain.xy).trace is None
