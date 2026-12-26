# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The join decision of a cut: the seam step, sure and possible joins, and the warp."""

import pickle
from dataclasses import replace

import numpy as np
import pytest

from pandorica.stitch.geometry import endpoint_rho
from pandorica.stitch.matching.joins import (
    SURE_LEAD,
    JoinWarp,
    SeamLaw,
    assign,
    carry,
    decide,
    fit_field,
    fit_seam_law,
    join_log_odds,
)
from pandorica.stitch.matching.mt_endpoints import FaceEnds
from pandorica.stitch.transform.solver import Pose
from tests.cut_maker import make_cut
from tests.ends import ends


def _sure(found):
    return {tuple(map(int, p)) for p in found.sure}


# --- the model of a right pair ---------------------------------------------------------------- #
def _odds(lower, upper):
    faces = (lower.xy, upper.xy, lower.dir, upper.dir, lower.zgap, upper.zgap)
    return join_log_odds(*faces, endpoint_rho(lower, upper))


def test_the_odds_do_not_depend_on_which_section_is_the_lower_one():
    """One face has many more ends that lead nowhere, so a chance partner is likelier there."""
    cut = make_cut(seed=6, noise_A=100.0, unrelated=200)
    lower = cut.lower.take(np.arange(170))
    one, other = _odds(lower, cut.upper)[0], _odds(cut.upper, lower)[0].T
    both = np.isfinite(one) & np.isfinite(other)
    assert np.median(np.abs(one[both] - other[both])) < 0.15


def test_the_numbers_of_the_model_stay_as_they_were_measured():
    """The results on the reviewed stacks hold for these odds: after a change, measure again."""
    cut = make_cut(seed=8, noise_A=100.0, depth_A=250.0)
    odds, model = _odds(cut.lower, cut.upper)
    deepest = np.array([max(cut.lower.zgap[i], cut.upper.zgap[j]) for i, j in sorted(cut.pairs)])
    right = np.array([odds[i, j] for i, j in sorted(cut.pairs)])
    found = [np.median(right[deepest < 300]), np.median(right[deepest > 600])]
    found += [model.spread / 100, model.growth, model.turn_sd, model.ratio, *model.continues]
    measured = [5.788, 2.575, 1.036, 0.164, 3.0, 2.848, 0.876, 0.870, 0.620, 0.546, 0.257]
    assert found == pytest.approx(measured, abs=0.02)


# --- the decision ----------------------------------------------------------------------------- #
@pytest.mark.parametrize("gap_A", [0.0, 300.0])
def test_a_placed_cut_is_joined_and_nothing_wrong_is_sure(gap_A):
    cut = make_cut(gap_A=gap_A, seed=1)
    found = decide(cut.lower, cut.upper)
    assert len(_sure(found) & cut.pairs) >= 140  # of 150
    assert not _sure(found) - cut.pairs


def test_the_missing_height_is_found_and_not_taken_for_a_bend():
    """Ends that lean every way lie apart by their own slopes: no smooth field explains that."""
    cut = make_cut(gap_A=400.0, seed=2, depth_A=1.0)
    found = decide(cut.lower, cut.upper)
    assert found.law.g == pytest.approx(400.0, abs=40.0)
    assert np.abs(found.warp.displacement(cut.upper.xy)).max() < 60.0


def test_a_strongly_bent_cut_is_joined_in_more_than_one_decision(monkeypatch):
    cut = make_cut(seed=5)
    x, pos = cut.upper.xy, cut.upper.pos.copy()
    pos[:, 0] += 1000 * np.sin(x[:, 1] / 6000)
    pos[:, 1] += 1000 * np.cos(x[:, 0] / 6000)
    bent = replace(cut.upper, pos=pos)
    assert _sure(decide(cut.lower, bent)) == cut.pairs
    monkeypatch.setattr("pandorica.stitch.matching.joins.DECISIONS", 1)
    assert len(_sure(decide(cut.lower, bent))) < len(cut.pairs)


def test_the_warp_is_fitted_on_the_sure_joins_alone():
    cut = make_cut(gap_A=200.0, seed=3, noise_A=150.0, turn=0.1, unrelated=80)
    found = decide(cut.lower, cut.upper)
    assert found.possible  # there is something that must not count
    a, b = found.sure.T
    law = fit_seam_law(cut.lower, cut.upper, found.sure, SeamLaw())
    P, Q = carry(cut.lower, cut.upper, law)
    again = fit_field(Q[b], P[a] - Q[b], found.warp.scale)
    at = cut.upper.xy
    np.testing.assert_allclose(again.displacement(at), found.warp.displacement(at), atol=1e-6)


def test_two_equal_partners_make_a_possible_join_only():
    """One microtubule below, two alike above, a hair apart: neither can be sure."""
    cut = make_cut(seed=4, unrelated=0)
    up = cut.upper
    lower_row = 5
    twin = next(j for i, j in cut.pairs if i == lower_row)
    add = lambda a, v: np.concatenate([a, np.asarray(v)[None]])  # noqa: E731
    upper = FaceEnds(
        add(up.ids, 999),
        add(up.end, 0),
        add(up.pos, up.pos[twin] + [8.0, 0, 0]),
        add(up.dir, up.dir[twin]),
        add(up.zgap, up.zgap[twin]),
    )
    found = decide(cut.lower, upper)
    assert lower_row not in {i for i, _ in _sure(found)}
    (join,) = [p for p in found.possible if p.lower == lower_row]
    assert join.level == 1 and "another partner is nearly as good" in join.reason


def test_an_end_is_used_once_whether_sure_or_possible():
    cut = make_cut(seed=5, noise_A=200.0, turn=0.2, unrelated=100)
    found = decide(cut.lower, cut.upper)
    pairs = [*map(tuple, found.sure), *((p.lower, p.upper) for p in found.possible)]
    for side in zip(*pairs, strict=True):
        assert len(side) == len(set(side))


def test_the_levels_follow_the_lead():
    cut = make_cut(seed=6, noise_A=250.0, turn=0.25, unrelated=150)
    levels = {p.level for p in decide(cut.lower, cut.upper).possible}
    assert levels == {1, 2, 3}


def test_a_deep_end_is_named_as_the_reason():
    cut = make_cut(seed=7, noise_A=250.0, turn=0.25, unrelated=150, depth_A=200.0)
    found = decide(cut.lower, cut.upper)
    for p in found.possible:
        deep = max(cut.lower.zgap[p.lower], cut.upper.zgap[p.upper]) > 300
        assert ("deep below its face" in p.reason) == deep


def test_faces_that_do_not_belong_together_have_no_sure_join():
    a, b = make_cut(seed=8), make_cut(seed=9)
    assert len(decide(a.lower, b.upper).sure) == 0


@pytest.mark.parametrize("n_low, n_up", [(0, 0), (1, 5), (5, 0), (2, 1)])
def test_faces_with_hardly_an_end_give_no_error_and_no_warp(n_low, n_up):
    cut = make_cut(n=10, unrelated=0, seed=10)
    found = decide(cut.lower.take(slice(n_low)), cut.upper.take(slice(n_up)))
    assert found.warp.is_identity and not len(found.sure)


def test_microtubules_that_all_run_parallel_are_joined():
    cut = make_cut(lean=(1.5, 0.0), lean_sd=0.02, gap_A=300.0, seed=11)
    found = decide(cut.lower, cut.upper.moved(Pose(tx=-450.0)))  # tips on tips
    assert not _sure(found) - cut.pairs and len(found.sure) >= 120


def test_fewer_sure_joins_than_the_frame_needs_leave_no_warp():
    cut = make_cut(n=5, unrelated=0, seed=12, noise_A=5.0)
    found = decide(cut.lower, cut.upper)
    assert found.warp.is_identity and found.law == SeamLaw()


def test_the_lead_counts_the_best_rival_and_no_join():
    log_odds = np.array([[9.0, 7.0, -np.inf], [2.0, 1.0, -np.inf], [-np.inf, -np.inf, -4.0]])
    pairs, lead = assign(log_odds)
    assert dict(zip(map(tuple, pairs.tolist()), lead.tolist(), strict=True)) == {
        (0, 0): 2.0,  # against 7 in its row
        (1, 1): -6.0,  # taken for the sum, though each end has a better partner
    }
    assert SURE_LEAD == 3.0


# --- the seam law and carrying ------------------------------------------------------------------ #
def test_ends_are_carried_along_their_own_directions_to_meet():
    low = ends([{"id": 0, "pos": [0, 0, 900], "dir": [0.6, 0, 0.8], "zgap": 100}])
    up = ends([{"id": 0, "pos": [375, 0, 100], "dir": [0.6, 0, 0.8], "zgap": 100}])
    P, Q = carry(low, up, SeamLaw(300.0, 1.0))  # 0.75 Å sideways per Å: 187.5 Å from each side
    np.testing.assert_allclose(P, [[187.5, 0]])
    np.testing.assert_allclose(Q, [[187.5, 0]])


def test_a_flat_end_is_carried_at_most_four_to_one():
    flat = ends([{"id": 0, "pos": [0, 0, 0], "dir": [0.999, 0, 0.0447], "zgap": 100}])
    P, _ = carry(flat, flat, SeamLaw(0.0, 1.0))
    assert P[0, 0] == pytest.approx(100 * 0.999 / 0.25)


# --- the field ---------------------------------------------------------------------------------- #
def test_the_field_does_not_run_off_outside_its_joins():
    rng = np.random.default_rng(0)
    at = rng.uniform(0, 20000, (200, 2))
    shift = np.column_stack([200 * np.sin(at[:, 0] / 5000), 200 * np.cos(at[:, 1] / 4000)])
    warp = fit_field(at, shift, 1000.0)
    assert np.median(np.linalg.norm(warp.displacement(at) - shift, axis=1)) < 20
    ring = np.array([[x, y] for x in (-20000, 40000) for y in (-20000, 10000, 40000)], float)
    assert np.abs(warp.displacement(ring)).max() < 1000


def test_noise_is_smoothed_and_a_clean_field_is_followed():
    rng = np.random.default_rng(1)
    at = rng.uniform(0, 20000, (150, 2))
    clean = np.column_stack([at[:, 1] / 100, 100 * np.sin(at[:, 0] / 3000)])
    assert fit_field(at, clean, 1000.0).smoothing == 0.0
    noisy = fit_field(at, clean + rng.normal(0, 200, at.shape), 1000.0)
    assert noisy.smoothing >= 5.0


def test_a_warp_without_joins_moves_nothing_and_is_not_applied():
    warp = JoinWarp()
    assert warp.is_identity and not warp.accepted
    assert not warp.displacement(np.ones((3, 2))).any()


def test_a_warp_survives_a_worker_process_and_a_whole_canvas():
    rng = np.random.default_rng(2)
    at = rng.uniform(0, 20000, (30, 2))
    warp = pickle.loads(pickle.dumps(fit_field(at, rng.normal(0, 50, at.shape), 1000.0)))
    many = rng.uniform(0, 20000, (70000, 2))
    np.testing.assert_allclose(
        warp.displacement(many)[65530:65540], warp.displacement(many[65530:65540])
    )


def test_a_field_splits_into_a_plain_map_and_a_bend():
    rng = np.random.default_rng(3)
    at = rng.uniform(0, 20000, (120, 2))
    turn = np.array([[0.999, -0.03], [0.031, 1.002]])
    shift = at @ turn.T + [400, -250] - at + 60 * np.sin(at[:, ::-1] / 3000)
    warp = fit_field(at, shift, 1000.0)
    plain, bend = warp.split(at)
    there = plain.apply(at)
    np.testing.assert_allclose(
        there + bend.displacement(there), at + warp.displacement(at), atol=1e-6
    )
    size = lambda d: np.median(np.linalg.norm(d, axis=1))  # noqa: E731
    assert size(bend.displacement(there)) < 80 < 200 < size(warp.displacement(at))
    np.testing.assert_allclose(plain.matrix, turn, atol=0.02)


def test_where_all_lean_alike_the_height_of_the_placement_stands():
    """The joins cannot tell a missing height from a shift there. Fitted freely, the section slid
    back along the lean by up to 586 Å."""
    slides = []
    for seed in range(4):
        cut = make_cut(lean=(1.5, 0.0), lean_sd=0.02, gap_A=300.0, seed=seed)
        found = decide(cut.lower, cut.upper, 300.0)
        slides.append(np.median(found.warp.displacement(cut.upper.xy), axis=0)[0])
    assert np.abs(np.mean(slides)) < 60


def test_the_error_of_the_slopes_does_not_shrink_the_step():
    """Directions measured with an error of 6° pull a plain fit of the height towards 0."""
    heights = []
    for seed in range(4):
        cut = make_cut(gap_A=400.0, lean_sd=0.25, turn=0.1, depth_A=1.0, n=300, seed=seed)
        heights.append(decide(cut.lower, cut.upper, 300.0).law.g)
    assert np.mean(heights) == pytest.approx(400.0, abs=40.0)


def test_a_dipping_end_keeps_its_travel_and_its_height():
    """A hooked end can point down a little. Read as nearly flat, it was carried 4 Å per Å."""
    dip = ends([{"id": 0, "pos": [0, 0, 0], "dir": [0.6, 0, -0.8], "zgap": 100}])
    P, _ = carry(dip, dip, SeamLaw(0.0, 1.0))
    assert P[0, 0] == pytest.approx(75.0)
