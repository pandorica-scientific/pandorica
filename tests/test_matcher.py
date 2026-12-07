# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Tests for the search matcher and the join decision (``matcher.py``)."""

import numpy as np
import pytest

from pandorica.stitch.matching import matcher as mt


def _ep(mt_id, pos, direction=(1.0, 0.0, 0.0)):
    return {
        "id": mt_id,
        "pos": np.array(pos, dtype=float),
        "dir": np.array(direction, dtype=float),
        "zgap": 0.0,
    }


def _grid_endpoints(n=5, step=10.0, direction=(1.0, 0.0, 0.0)):
    eps = []
    k = 0
    for i in range(n):
        for j in range(n):
            eps.append(_ep(k, (i * step, j * step, 0.0), direction))
            k += 1
    return eps


# --------------------------------------------------------------------------- #
# vMF direction cost
# --------------------------------------------------------------------------- #
def test_vmf_cost_extremes():
    assert mt._vmf_direction_cost(np.array([1, 0, 0]), np.array([1, 0, 0])) == pytest.approx(0.0)
    assert mt._vmf_direction_cost(np.array([1, 0, 0]), np.array([-1, 0, 0])) == pytest.approx(0.0)
    assert mt._vmf_direction_cost(np.array([1, 0, 0]), np.array([0, 1, 0])) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Dedupe (W1a)
# --------------------------------------------------------------------------- #
def test_dedupe_removes_near_coincident():
    eps = [_ep(0, (0, 0, 0)), _ep(1, (0.01, 0, 0)), _ep(2, (5, 0, 0))]
    kept = mt.dedupe_endpoints(eps, rho=1.0, dup_frac=0.1)
    assert len(kept) == 2  # the 0.01-apart duplicate is dropped


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #
def test_matches_known_correspondence_under_small_shift():
    ref = _grid_endpoints()
    rho = 10.0
    # moving = same grid shifted by less than the distance gate
    mov = [_ep(e["id"], e["pos"] + np.array([1.0, 1.0, 0.0]), e["dir"]) for e in ref]
    matches, ref_xy, mov_xy, conf, id_pairs = mt.match_sections(ref, mov, rho)
    assert conf["match_fraction"] == pytest.approx(1.0)
    # every matched pair is the same grid node (ref == mov - shift)
    assert np.allclose(ref_xy, mov_xy - np.array([1.0, 1.0]))
    # id_pairs parallel to matches: same length, same costs
    assert len(id_pairs) == len(matches)


def test_distance_gate_blocks_far_points():
    # Disable the physical clamp so this test exercises pure ρ-scaling.
    rho = 1.0
    ref = [_ep(0, (0, 0, 0))]
    mov = [_ep(0, (100, 0, 0))]  # way beyond max_dist_rho * rho
    matches, ref_xy, _, conf, _ = mt.match_sections(
        ref,
        mov,
        rho,
        max_dist_rho=5.0,
        min_dist_A=0.0,
        max_dist_A=10.0,
    )
    assert matches == []
    assert conf["n_matches"] == 0


def test_distance_gate_clamps_to_physical_max():
    # ρ-scaling alone would allow a 5000 Å match (5 × ρ), but the physical
    # ceiling caps it at max_dist_A. Pair at 3000 Å should be REJECTED when
    # max_dist_A=2500.
    rho = 1000.0
    ref = [_ep(0, (0, 0, 0))]
    mov = [_ep(0, (3000, 0, 0))]
    matches, *_, _ = mt.match_sections(
        ref,
        mov,
        rho,
        max_dist_rho=5.0,
        min_dist_A=500.0,
        max_dist_A=2500.0,
    )
    assert matches == []


def test_distance_gate_clamps_to_physical_min():
    # ρ-scaling alone would gate at 50 Å (5 × ρ) but the physical floor
    # (default 500 Å) lifts the gate to 500 Å. Pair at 200 Å should be KEPT.
    rho = 10.0
    ref = [_ep(0, (0, 0, 0))]
    mov = [_ep(0, (200, 0, 0))]
    matches, *_, _ = mt.match_sections(
        ref,
        mov,
        rho,
        max_dist_rho=5.0,
        min_dist_A=500.0,
        max_dist_A=2500.0,
    )
    assert len(matches) == 1


def test_angle_gate_blocks_misaligned_directions():
    rho = 1.0
    ref = [_ep(0, (0, 0, 0), (1, 0, 0))]
    mov = [_ep(0, (0.5, 0, 0), (0, 1, 0))]  # perpendicular tangent
    matches, *_ = mt.match_sections(ref, mov, rho, max_angle_deg=30.0)
    assert matches == []


# --------------------------------------------------------------------------- #
# W1b outlier rejection
# --------------------------------------------------------------------------- #
def test_outlier_match_is_rejected():
    ref = _grid_endpoints()
    rho = 10.0
    mov = [_ep(e["id"], e["pos"] + np.array([1.0, 1.0, 0.0]), e["dir"]) for e in ref]
    # Corrupt one moving endpoint so its post-fit residual is large but it still
    # falls inside the distance gate of its true partner's neighbourhood.
    mov[12]["pos"] = mov[12]["pos"] + np.array([6.0, -6.0, 0.0])
    matches, ref_xy, mov_xy, conf, _ = mt.match_sections(ref, mov, rho, max_resid_rho=0.5)
    # The corrupted pair should be dropped; the rest survive.
    assert conf["n_matches"] >= len(ref) - 2
    # No surviving pair has a large residual to the consensus shift.
    shifts = ref_xy - mov_xy
    assert np.std(shifts, axis=0).max() < 1.0


# --------------------------------------------------------------------------- #
# orientation (sign) gate: reject fold-back (anti-parallel) matches
# --------------------------------------------------------------------------- #
def test_sign_gate_rejects_fold_back():
    # Anti-parallel in-plane tangents = a fold-back (two different MTs). The
    # |cos| angle gate accepts it (reads as aligned); the orientation gate rejects.
    rho = 1.0
    ref = [_ep(0, (0, 0, 0), (1, 0, 0))]
    mov = [_ep(0, (1, 0, 0), (-1, 0, 0))]  # within distance, anti-parallel
    matches, *_ = mt.match_sections(ref, mov, rho)
    assert matches == []  # rejected by the orientation gate
    # Disabling the orientation gate (very negative threshold) lets it match again,
    # confirming it was the sign gate (not distance/angle) that dropped it.
    matches2, *_ = mt.match_sections(ref, mov, rho, sign_min_cos=-2.0)
    assert len(matches2) == 1


def test_sign_gate_exempts_near_vertical():
    # Near-vertical stubs have negligible, noisy in-plane tangents, so the sign
    # gate must NOT judge them — they match on position as before.
    rho = 1.0
    ref = [_ep(0, (0, 0, 0), (0.1, 0.0, 0.99))]
    mov = [_ep(0, (1, 0, 0), (-0.1, 0.0, 0.99))]  # in-plane anti-parallel but |d_xy|<0.2
    matches, *_ = mt.match_sections(ref, mov, rho)
    assert len(matches) == 1  # exempt from the orientation gate


# --------------------------------------------------------------------------- #
# geometry-default uncrosser: resolve parallel rung-swaps
# --------------------------------------------------------------------------- #
def test_uncrosser_fixes_parallel_rung_swap():
    # Two parallel MTs whose Hungarian assignment came out CROSSED. Direction can't
    # tell crossed from uncrossed (both parallel), so the old direction-only rule
    # (margin 0) leaves it; the geometry-default rule uncrosses it.
    ref = [_ep(0, (0, 0, 0), (0, 1, 0)), _ep(1, (20, 0, 0), (0, 1, 0))]
    mov = [_ep(0, (0, 5, 0), (0, 1, 0)), _ep(1, (20, 5, 0), (0, 1, 0))]
    crossed = [(0, 1, 0.0), (1, 0, 0.0)]  # A->Q, B->P  (segments cross)
    rho = 20.0
    kept = mt.uncross_pairs(crossed, ref, mov, rho, dir_veto_margin=0.0)
    assert [(r, c) for r, c, _ in kept] == [(0, 1), (1, 0)]  # old rule: unchanged
    fixed = mt.uncross_pairs(crossed, ref, mov, rho, dir_veto_margin=0.2)
    assert [(r, c) for r, c, _ in fixed] == [(0, 0), (1, 1)]  # geometry: uncrossed


def test_uncrosser_keeps_a_genuine_crossing():
    # When the tangents CLEARLY prefer the crossed pairing (each stub points at its
    # crossed partner), the veto wins and the crossing is preserved.
    ref = [_ep(0, (0, 0, 0), (1, 1, 0)), _ep(1, (20, 0, 0), (-1, 1, 0))]
    mov = [_ep(0, (0, 5, 0), (-1, 1, 0)), _ep(1, (20, 5, 0), (1, 1, 0))]
    crossed = [(0, 1, 0.0), (1, 0, 0.0)]  # A->Q, B->P: tangents continue across
    kept = mt.uncross_pairs(crossed, ref, mov, 20.0, dir_veto_margin=0.2)
    assert [(r, c) for r, c, _ in kept] == [(0, 1), (1, 0)]  # veto: stays crossed


def test_confidence_separates_good_from_incoherent():
    ref = _grid_endpoints()
    rho = 10.0
    good = [_ep(e["id"], e["pos"] + np.array([1.0, 1.0, 0.0]), e["dir"]) for e in ref]
    _, _, _, conf_good, _ = mt.match_sections(ref, good, rho)
    # Incoherent: random per-endpoint shifts inside the gate.
    rng = np.random.default_rng(0)
    bad = [_ep(e["id"], e["pos"] + np.r_[rng.uniform(-15, 15, 2), 0.0], e["dir"]) for e in ref]
    _, _, _, conf_bad, _ = mt.match_sections(ref, bad, rho, max_resid_rho=100.0)
    assert conf_good["shift_incoherence_rho"] < conf_bad["shift_incoherence_rho"]


# --------------------------------------------------------------------------- #
# Join decision (decide_joins): synthetic interfaces at real scale, lengths in Å
# --------------------------------------------------------------------------- #
def _unit(v):
    return v / np.linalg.norm(v)


def _interface(
    seed=0, n_cont=80, n_end=40, side=50.0, along=150.0, shift=None, cont_zgap=(0.0, 200.0)
):
    """``n_cont`` microtubules cross the gap; ``n_end`` real ends on each side do not.

    Crossing pairs are offset by ``along`` (standard deviation, Å) along the microtubule's
    in-plane direction and ``side`` across it, plus an optional smooth ``shift(xy)``; their
    tips lie ``cont_zgap`` (Å, uniform) below the face. Real ends lie 30–90 nm below the
    face, the moving ones scattered anywhere. Reference ends sit on a jittered 60 nm grid.
    """
    rng = np.random.default_rng(seed)
    grid = np.array([(i, j) for i in range(11) for j in range(11)], float) * 600.0
    grid += rng.uniform(-150, 150, grid.shape)
    idx = rng.permutation(len(grid))
    ref, mov = [], []
    for k, i in enumerate(idx[:n_cont]):
        tilt, az = np.radians(rng.uniform(10, 35)), rng.uniform(0, 2 * np.pi)
        d = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
        u = _unit(d[:2])
        off = u * rng.normal(0, along) + np.array([-u[1], u[0]]) * rng.normal(0, side)
        if shift is not None:
            off = off + shift(grid[i])
        ref.append(
            {"id": k, "pos": np.r_[grid[i], 2000.0], "dir": d, "zgap": rng.uniform(*cont_zgap)}
        )
        mov.append(
            {
                "id": k,
                "pos": np.r_[grid[i] + off, 0.0],
                "dir": _unit(d + rng.normal(0, 0.05, 3)),
                "zgap": rng.uniform(*cont_zgap),
            }
        )
    for k, i in enumerate(idx[n_cont : n_cont + n_end]):
        ref.append(
            {
                "id": 1000 + k,
                "pos": np.r_[grid[i], 1500.0],
                "dir": _unit(np.r_[rng.normal(0, 0.4, 2), 1.0]),
                "zgap": rng.uniform(300, 900),
            }
        )
    for k in range(n_end):
        mov.append(
            {
                "id": 2000 + k,
                "pos": np.r_[rng.uniform(0, 6000, 2), 500.0],
                "dir": _unit(np.r_[rng.normal(0, 0.4, 2), 1.0]),
                "zgap": rng.uniform(300, 900),
            }
        )
    return ref, mov


def _true_false(id_pairs):
    true = sum(a == b for a, b, _ in id_pairs)
    return true, len(id_pairs) - true


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_decide_joins_keeps_continuations_and_leaves_real_ends(seed):
    ref, mov = _interface(seed)
    *_, conf, id_pairs = mt.decide_joins(ref, mov, rho=500.0)
    true, false = _true_false(id_pairs)
    assert true >= 76 and false <= 3
    assert conf["match_fraction"] == pytest.approx(len(id_pairs) / 120, abs=0.01)  # dedupe
    # The search matcher pairs as many ends as its gates allow: it joins real ends too.
    *_, search_pairs = mt.match_sections(ref, mov, rho=500.0)
    assert _true_false(search_pairs)[1] >= 10


@pytest.mark.parametrize("side, along, lo, hi", [(50.0, 150.0, 2.4, 3.4), (100.0, 100.0, 1.0, 1.3)])
def test_decide_joins_learns_the_along_sideways_slack(side, along, lo, hi):
    ref, mov = _interface(seed=1, side=side, along=along)
    *_, conf, _ = mt.decide_joins(ref, mov, rho=500.0)
    assert lo <= conf["along_ratio"] <= hi


def test_decide_joins_absorbs_a_shared_local_shift():
    # Half the field carries an extra 35 nm shift, more than the sideways spread: the
    # neighbour term measures each offset against its neighbours' shared shift.
    def shift(xy):
        return np.array([350.0, 0.0]) if xy[0] > 3000.0 else np.zeros(2)

    ref, mov = _interface(seed=3, shift=shift)
    true, false = _true_false(mt.decide_joins(ref, mov, rho=500.0)[4])
    assert true >= 76 and false <= 3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_decide_joins_with_all_tips_on_the_face(seed):
    # Every crossing tip at zgap 0: one depth bin carries all the weight, so the spread at
    # the face must be fitted without also fitting its growth with depth (a joint fit on
    # one bin collapsed the spread to its floor and lost 10-15 of these 80 joins).
    ref, mov = _interface(seed=seed, side=150.0, along=150.0, cont_zgap=(0.0, 0.0))
    true, false = _true_false(mt.decide_joins(ref, mov, rho=500.0)[4])
    assert true >= 76 and false <= 3


def test_decide_joins_does_not_need_unit_directions():
    ref, mov = _interface(seed=2)
    shrunk = [{**e, "dir": 0.9 * e["dir"]} for e in mov]
    got, want = mt.decide_joins(ref, shrunk, rho=500.0)[4], mt.decide_joins(ref, mov, rho=500.0)[4]
    assert [(a, b) for a, b, _ in got] == [(a, b) for a, b, _ in want]
    assert [c for *_, c in got] == pytest.approx([c for *_, c in want])


def test_decide_joins_with_no_candidates_returns_nothing():
    ref = [_ep(0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))]
    far = [_ep(1, (10000.0, 0.0, 0.0), (0.0, 0.0, 1.0))]
    for out in (mt.decide_joins(ref, far, rho=500.0), mt.decide_joins([], far, rho=500.0)):
        matches, ref_xy, mov_xy, conf, id_pairs = out
        assert matches == [] and id_pairs == []
        assert ref_xy.shape == mov_xy.shape == (0, 2)
        assert conf["match_fraction"] == 0.0


def test_assign_positive_is_one_to_one_and_skips_ratio_below_one():
    score = np.array([[2.0, 1.0, -np.inf], [1.5, -0.5, -1.0], [-np.inf, -2.0, -0.1]])
    pairs = mt._assign_positive(score)
    assert sorted((r, c) for r, c, _ in pairs) == [(0, 1), (1, 0)]  # 1.0 + 1.5 > 2.0
    assert all(cost < 0 for _, _, cost in pairs)  # cost = -log ratio
