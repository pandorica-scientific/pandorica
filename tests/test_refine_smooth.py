# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Tests for the jerk smoothing: deviations from a smooth line, the threshold and the move."""

import dataclasses

import numpy as np
import pytest

from pandorica.stitch.refine import smooth as sm
from pandorica.stitch.refine.settings import RefineSettings

S = RefineSettings()


def _straight(n=61, length=3000.0):
    """A straight track along x, ``n`` points over ``length`` Å."""
    x = np.linspace(0.0, length, n)
    return np.column_stack([x, np.zeros(n), np.zeros(n)])


def _noisy(rng, sigma=5.0):
    """A straight 3000 Å track along x, a point every 50 Å, with sideways noise."""
    p = _straight()
    p[:, 1:] += rng.normal(0.0, sigma, (len(p), 2))
    return p


def _noisy_lines(sigma=5.0, n=50, seed=0):
    rng = np.random.default_rng(seed)
    return [_noisy(rng, sigma) for _ in range(n)]


# --------------------------------------------------------------------------- #
# Deviations
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("spacing", ["even", "uneven"])
def test_a_straight_line_has_no_deviation_and_nothing_moves(spacing):
    rng = np.random.default_rng(3)
    if spacing == "even":
        t = np.linspace(0.0, 3000.0, 61)
    else:
        t = np.sort(np.concatenate([[0.0, 3000.0], rng.uniform(0.0, 3000.0, 80)]))
    u = np.array([1.0, 2.0, 0.5]) / np.linalg.norm([1.0, 2.0, 0.5])
    p = np.array([100.0, -50.0, 20.0]) + t[:, None] * u
    d = sm.deviations(p, S)
    assert np.isfinite(d).sum() > 0
    np.testing.assert_allclose(d[np.isfinite(d)], 0.0, atol=1e-9)
    new, moved = sm.smooth_jerks(p, 30.0, S)
    np.testing.assert_array_equal(new, p)
    assert not moved.any()


def test_points_near_an_end_are_not_measured():
    p = _straight()
    d = sm.deviations(p, S)
    x = p[:, 0]
    near_end = (x <= 200.0) | (x >= 2800.0)
    assert np.all(np.isnan(d[near_end]))
    assert np.all(np.isfinite(d[~near_end]))


def test_short_tracks_are_not_measured():
    assert np.all(np.isnan(sm.deviations(_straight(n=4), S)))
    assert np.all(np.isnan(sm.deviations(_straight(n=10, length=450.0), S)))
    assert np.isfinite(sm.deviations(_straight(n=7, length=600.0), S)).any()


# --------------------------------------------------------------------------- #
# Threshold
# --------------------------------------------------------------------------- #
def test_threshold_is_median_plus_five_mad_with_a_floor():
    lines = _noisy_lines(sigma=15.0)
    dev = np.concatenate([sm.deviations(p, S) for p in lines])
    dev = dev[np.isfinite(dev)]
    med = np.median(dev)
    expected = med + 5.0 * 1.4826 * np.median(np.abs(dev - med))
    assert expected > 30.0
    assert sm.jerk_threshold(lines, S) == pytest.approx(expected)
    # Quiet lines fall under the floor.
    assert sm.jerk_threshold([_straight()] * 3, S) == 30.0
    assert sm.jerk_threshold([], S) == 30.0


# --------------------------------------------------------------------------- #
# Smoothing
# --------------------------------------------------------------------------- #
def _kinked(seed=1, height=150.0):
    """A noisy 3000 Å line with one point at x = 1500 Å pushed ``height`` Å sideways."""
    p = _noisy(np.random.default_rng(seed))
    p[30, 1] += height
    return p


def test_a_kink_is_found_and_pulled_back_with_the_ends_fixed():
    threshold = sm.jerk_threshold(_noisy_lines(), S)
    assert 30.0 <= threshold < 60.0
    p = _kinked()
    before = p.copy()
    d = sm.deviations(p, S)
    assert np.flatnonzero(d > threshold).tolist() == [30]

    new, moved = sm.smooth_jerks(p, threshold, S)
    np.testing.assert_array_equal(p, before)  # the input is left as it was
    assert new.shape == p.shape
    shift = np.linalg.norm(new - p, axis=1)
    assert shift.max() <= 125.0 + 1e-9
    # The kink moved back towards the line by most of its deviation.
    assert p[30, 1] - new[30, 1] > 0.6 * d[30]
    assert np.isclose(shift[30], 0.7 * d[30])
    # Only the kink and its neighbours within 200 Å of arc moved; order kept.
    assert moved[30]
    assert set(np.flatnonzero(moved)) <= {28, 29, 30, 31, 32}
    np.testing.assert_array_equal(moved, shift > 0)
    assert np.all(np.diff(new[:, 0]) > 0)
    # Points within 200 Å of an end never move.
    ends = (p[:, 0] <= 200.0) | (p[:, 0] >= 2800.0)
    np.testing.assert_array_equal(new[ends], p[ends])


def test_the_shift_is_capped():
    s = dataclasses.replace(S, smooth_cap_A=40.0)
    p = _kinked()
    new, _ = sm.smooth_jerks(p, 30.0, s)
    shift = np.linalg.norm(new - p, axis=1)
    assert shift[30] == pytest.approx(40.0)
    assert shift.max() <= 40.0 + 1e-9


def test_a_kink_near_an_end_is_left_alone():
    # "Near" is arc length: the kink at x = 50 Å is 158 Å of path from the end.
    p = _straight()
    p[1, 1] += 150.0
    near = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]) <= 200
    assert near.tolist()[:3] == [True, True, False]
    assert np.all(np.isnan(sm.deviations(p, S)[near]))
    new, moved = sm.smooth_jerks(p, 30.0, S)
    assert not moved[near].any()
    np.testing.assert_array_equal(new[near], p[near])


def test_only_the_allowed_points_move():
    p = _straight()
    p[15, 1] += 150.0  # x = 750 Å
    p[45, 1] += 150.0  # x = 2250 Å
    only = p[:, 0] < 1500.0
    new, moved = sm.smooth_jerks(p, 30.0, S, only=only)
    assert moved[15]
    assert not moved[~only].any()
    np.testing.assert_array_equal(new[~only], p[~only])
    # Without the mask both kinks move.
    _, moved_all = sm.smooth_jerks(p, 30.0, S)
    assert moved_all[15] and moved_all[45]


@pytest.mark.parametrize("n, length, height", [(4, 3000.0, 150.0), (9, 400.0, 40.0)])
def test_a_short_track_is_returned_unchanged(n, length, height):
    # Too few points, or under 500 Å of arc even with the kink.
    p = _straight(n=n, length=length)
    p[n // 2, 1] += height
    new, moved = sm.smooth_jerks(p, 30.0, S)
    np.testing.assert_array_equal(new, p)
    assert not moved.any()
