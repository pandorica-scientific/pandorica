# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Tests for the track clean-up settings and the shared geometry (lengths, ends, overlap, X)."""

import dataclasses

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pandorica.stitch.refine import geometry as g
from pandorica.stitch.refine import settings as rs
from pandorica.stitch.refine.settings import RefineSettings

S = RefineSettings()


def _line(start, stop, step=20.0):
    """Straight track from ``start`` to ``stop`` (``[x, y, z]`` in Å), a point every ``step``."""
    start, stop = np.asarray(start, float), np.asarray(stop, float)
    n = round(float(np.linalg.norm(stop - start)) / step) + 1
    return start + np.linspace(0.0, 1.0, n)[:, None] * (stop - start)


def _closest_index(red, other):
    """Red's index of its closest approach to ``other``."""
    d, _ = cKDTree(other).query(red)
    return int(np.argmin(d))


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
def test_settings_hold_every_value_of_the_design():
    expected = {
        "start_min_length_A": 100,
        "end_min_length_A": 250,
        "overlap_step_A": 20,
        "overlap_near_A": 150,
        "overlap_fraction": 0.75,
        "overlap_median_A": 100,
        "overlap_angle_deg": 10,
        "break_gap_A": 800,
        "break_facing_deg": 30,
        "break_sideways_A": 250,
        "gap_gap_A": 5000,
        "gap_facing_deg": 40,
        "gap_sideways_A": 600,
        "gap_face_zone_A": 1000,
        "gap_clear_A": 300,
        "dir_skip_A": 150,
        "dir_len_A": 1000,
        "cross_angle_deg": 12,
        "cross_chord_A": 3000,
        "cross_side_A": 900,
        "cross_side_from_A": 1000,
        "cross_side_to_A": 3000,
        "cross_swap_at_A": 600,
        "cross_step_A": 20,
        "guard_near_A": 150,
        "guard_max_xy_A": 2500,
        "guard_max_angle_deg": 60,
        "guard_passes": 3,
        "trace_len_A": 3000,
        "trace_step_A": 100,
        "smooth_sigma_A": 200,
        "smooth_end_A": 200,
        "smooth_min_points": 5,
        "smooth_min_length_A": 500,
        "smooth_mad_k": 5.0,
        "smooth_floor_A": 30,
        "smooth_widen_A": 200,
        "smooth_strength": 0.7,
        "smooth_cap_A": 125,
        "seam_smooth_A": 1000,
        "end_short_near_A": 150,
        "gap_density_min": 0.3,
        "density_slab_step_A": 100,
        "density_slab_half_A": 100,
        "density_search_A": 100,
        "density_template_half_A": 300,
        "density_max_jump_vox": 3,
        "density_jump_penalty": 0.02,
        "density_windows": 100,
        "density_window_len_A": 300,
        "density_min_piece_A": 1000,
        "density_window_margin_A": 300,
        "density_max_draws": 2000,
        "density_min_windows": 20,
        "density_steep_dz": 0.7,
    }
    assert S.to_dict() == expected
    assert rs.SMOOTH_AT_START is True
    with pytest.raises(dataclasses.FrozenInstanceError):
        S.start_min_length_A = 50.0


# --------------------------------------------------------------------------- #
# Length and resampling
# --------------------------------------------------------------------------- #
def test_track_length_sums_the_segments():
    p = np.array([[0.0, 0, 0], [300, 0, 0], [300, 400, 0]])
    assert g.track_length(p) == pytest.approx(700.0)
    assert g.track_length(p[:1]) == 0.0


def test_resample_keeps_both_ends_and_the_step():
    p = np.array([[0.0, 0, 0], [300, 0, 0], [300, 410, 0]])
    r = g.resample(p, 20.0)
    np.testing.assert_array_equal(r[0], p[0])
    np.testing.assert_array_equal(r[-1], p[-1])
    seg = np.linalg.norm(np.diff(r, axis=0), axis=1)
    # Every step is 20 Å of arc except the last (710 = 35 × 20 + 10); a step across the
    # corner is a chord and so a little shorter.
    assert len(r) == 37
    assert seg[-1] == pytest.approx(10.0)
    assert np.all(seg[:-1] <= 20.0 + 1e-9)
    assert g.track_length(r) == pytest.approx(710.0, abs=6.0)


# --------------------------------------------------------------------------- #
# End direction
# --------------------------------------------------------------------------- #
def test_end_direction_points_outward_at_both_ends():
    p = _line([0, 0, 0], [3000, 0, 0], step=50.0)
    np.testing.assert_allclose(g.end_direction(p, 0), [-1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(g.end_direction(p, 1), [1, 0, 0], atol=1e-12)


def test_end_direction_skips_a_bent_tip():
    # The last 100 Å turn sideways (a tracing bend); the window 150–1150 Å from the tip
    # does not see it.
    body = _line([0, 0, 0], [3000, 0, 0], step=50.0)
    tip = np.array([[3050.0, 50, 0], [3100, 100, 0]])
    d = g.end_direction(np.vstack([body, tip]), 1)
    np.testing.assert_allclose(d, [1, 0, 0], atol=1e-12)


def test_end_direction_falls_back_to_the_whole_chord():
    p = np.array([[0.0, 0, 0], [60, 0, 0], [100, 0, 0]])
    np.testing.assert_allclose(g.end_direction(p, 0), [-1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(g.end_direction(p, 1), [1, 0, 0], atol=1e-12)
    np.testing.assert_array_equal(g.end_direction(p[:1], 0), [0, 0, 0])


# --------------------------------------------------------------------------- #
# Pair geometry and mutual best
# --------------------------------------------------------------------------- #
def test_pair_geometry_of_two_facing_ends():
    gap, facing, sideways, ahead = g.pair_geometry(
        np.array([0.0, 0, 0]),
        np.array([1.0, 0, 0]),
        np.array([300.0, 0, 0]),
        np.array([-1.0, 0, 0]),
    )
    assert (gap, facing, sideways, ahead) == pytest.approx((300.0, 0.0, 0.0, 300.0))


def test_pair_geometry_sideways_and_behind():
    # b lies 100 Å beside a's line; a's own line misses b by the same.
    _, facing, sideways, ahead = g.pair_geometry(
        np.array([0.0, 0, 0]),
        np.array([1.0, 0, 0]),
        np.array([300.0, 100, 0]),
        np.array([-1.0, 0, 0]),
    )
    assert facing == pytest.approx(0.0)
    assert sideways == pytest.approx(100.0)
    assert ahead == pytest.approx(300.0)
    # Two ends pointing the same way: facing 180°, and b is behind its own direction.
    _, facing, _, ahead = g.pair_geometry(
        np.array([0.0, 0, 0]), np.array([1.0, 0, 0]), np.array([300.0, 0, 0]), np.array([1.0, 0, 0])
    )
    assert facing == pytest.approx(180.0)
    assert ahead == pytest.approx(-300.0)


def test_mutual_best_drops_a_one_sided_pair():
    # End 0's best is end 1, but end 1 prefers end 2: (0, 1) is one-sided.
    cands = [(0, 1, 5.0), (1, 2, 3.0), (3, 4, 1.0)]
    assert g.mutual_best(cands) == [(3, 4, 1.0), (1, 2, 3.0)]


def test_mutual_best_uses_each_end_once():
    cands = [(0, 1, 2.0), (1, 0, 2.0), (2, 2, 0.5), (0, 3, 4.0)]
    # The repeated pair is kept once; an end paired with itself is ignored.
    assert g.mutual_best(cands) == [(0, 1, 2.0)]
    assert g.mutual_best([]) == []


# --------------------------------------------------------------------------- #
# Overlap rule
# --------------------------------------------------------------------------- #
def test_lies_on_a_piece_beside_a_longer_one():
    long = _line([0, 0, 0], [5000, 0, 0])
    short = _line([2000, 50, 0], [3000, 50, 0])
    assert g.lies_on(short, long, S)


def test_lies_on_false_at_300_angstrom_offset():
    long = _line([0, 0, 0], [5000, 0, 0])
    short = _line([2000, 300, 0], [3000, 300, 0])
    assert not g.lies_on(short, long, S)


def test_lies_on_false_at_20_degrees():
    # Crosses the longer piece at its middle: most points are near it, the median is small,
    # but the direction is off by 20°.
    long = _line([0, 0, 0], [5000, 0, 0])
    a = np.deg2rad(20.0)
    half = 500.0 * np.array([np.cos(a), np.sin(a), 0.0])
    mid = np.array([2500.0, 0, 0])
    short = _line(mid - half, mid + half)
    assert not g.lies_on(short, long, S)


@pytest.mark.parametrize("offset, overlap", [(95.0, True), (107.0, False)])
def test_lies_on_robert_margin(offset, overlap):
    # Robert's labelled pairs: median 95 Å was an overlap, 107 Å was kept.
    long = _line([0, 0, 0], [5000, 0, 0])
    short = _line([1500, 0, offset], [3500, 0, offset])
    assert g.lies_on(short, long, S) is overlap


def test_lies_on_needs_most_of_the_shorter_near():
    # Only the first 40% of the shorter piece runs along the longer one.
    long = _line([0, 0, 0], [5000, 0, 0])
    short = np.vstack([_line([4200, 50, 0], [5000, 50, 0]), _line([5020, 50, 0], [6200, 50, 0])])
    assert not g.lies_on(short, long, S)


# --------------------------------------------------------------------------- #
# Crossing rule
# --------------------------------------------------------------------------- #
def test_x_crossing_two_near_parallel_tracks_that_swap_sides():
    # 5° apart, passing 40 Å apart in z: the sides swap through the pass.
    red = _line([-5000, 0, 0], [5000, 0, 0])
    t = np.tan(np.deg2rad(5.0))
    other = _line([-5000, -5000 * t, 40], [5000, 5000 * t, 40])
    assert g.x_crossing(red, other, _closest_index(red, other), S)


def test_x_crossing_an_s_bend_that_swaps_sides():
    # The other track moves from 300 Å on one side to 300 Å on the other through a 40 Å pass.
    red = _line([-5000, 0, 0], [5000, 0, 0])
    x = np.arange(-5000.0, 5000.0 + 1, 20.0)
    other = np.column_stack([x, 300.0 * np.tanh(x / 400.0), np.full_like(x, 40.0)])
    other = g.resample(other, 20.0)
    assert g.x_crossing(red, other, _closest_index(red, other), S)


def test_x_crossing_false_for_a_30_degree_crossing():
    red = _line([-5000, 0, 0], [5000, 0, 0])
    t = np.tan(np.deg2rad(30.0))
    other = g.resample(_line([-4000, -4000 * t, 40], [4000, 4000 * t, 40]), 20.0)
    assert not g.x_crossing(red, other, _closest_index(red, other), S)


def test_x_crossing_false_for_parallel_tracks_that_do_not_swap():
    red = _line([-5000, 0, 0], [5000, 0, 0])
    beside = _line([-5000, 40, 0], [5000, 40, 0])
    assert not g.x_crossing(red, beside, _closest_index(red, beside), S)
    # Comes in to 40 Å and goes back out on the same side.
    x = np.arange(-5000.0, 5000.0 + 1, 20.0)
    touch = g.resample(np.column_stack([x, 40.0 + 200.0 * (x / 3000.0) ** 2, 0.0 * x]), 20.0)
    assert not g.x_crossing(red, touch, _closest_index(red, touch), S)


def test_x_crossing_false_for_a_short_piece_that_is_not_side_by_side():
    # Crosses at 5° but is only 1000 Å long: red's points 1000–3000 Å away are far from it.
    red = _line([-5000, 0, 0], [5000, 0, 0])
    t = np.tan(np.deg2rad(5.0))
    other = _line([-500, -500 * t, 40], [500, 500 * t, 40])
    assert not g.x_crossing(red, other, _closest_index(red, other), S)


def test_x_crossing_false_when_red_ends_near_the_pass():
    # Red stops 300 Å after the closest point: there is nothing after it to compare.
    red = _line([-5000, 0, 0], [300, 0, 0])
    t = np.tan(np.deg2rad(5.0))
    other = _line([-5000, -5000 * t, 40], [5000, 5000 * t, 40])
    assert not g.x_crossing(red, other, _closest_index(red, other), S)
