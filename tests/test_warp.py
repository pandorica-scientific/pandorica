# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Tests for the guarded TPS warp (``warp.py``).

The two critical behaviours: recover a benign smooth non-rigid field, and
**refuse** a vortex (foldover) field rather than apply it.
"""

import numpy as np
import pytest

from pandorica.stitch.transform import warp
from tests import serial_stitching_utils as syn


def _grid_xy(n=12, lo=-8.0, hi=8.0):
    x = np.linspace(lo, hi, n)
    X, Y = np.meshgrid(x, x)
    return np.column_stack([X.ravel(), Y.ravel()])


# --------------------------------------------------------------------------- #
# Benign smooth field: accepted and recovered
# --------------------------------------------------------------------------- #
def test_recovers_benign_smooth_field():
    src = _grid_xy()
    d = syn.smooth_rbf(centers=np.array([[0.0, 0.0]]), amps=np.array([[0.6, -0.4]]), sigma=5.0)
    dst = d.apply_xy(src)
    w = warp.fit_guarded_warp(src, dst)
    assert w.accepted
    assert w.certificate.passed
    # At smoothing 0 the TPS interpolates the correspondences exactly.
    recovered = src + w.displacement(src)
    rms = np.sqrt(((recovered - dst) ** 2).sum(1).mean())
    assert rms < 1e-6


# --------------------------------------------------------------------------- #
# Vortex: refused
# --------------------------------------------------------------------------- #
def test_refuses_vortex_foldover():
    src = _grid_xy()
    d = syn.vortex(center=(0.0, 0.0), strength=5.0, radius=3.0)
    dst = d.apply_xy(src)
    unguarded = warp.fit_guarded_warp(src, dst, smoothings=(0.0,))
    assert unguarded.certificate.min_det_j < 0.0, "test setup: at smoothing 0 the field folds"
    # Bounded smoothing ladder: a genuine foldover cannot be made safe without
    # destroying the fit, so the warp must be rejected, not silently applied.
    w = warp.fit_guarded_warp(src, dst, smoothings=(0.0, 0.5, 2.0))
    assert not w.accepted
    assert not w.certificate.passed


# --------------------------------------------------------------------------- #
# Degenerate input
# --------------------------------------------------------------------------- #
def test_too_few_points_is_identity():
    src = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    w = warp.fit_guarded_warp(src, src + 0.1)
    assert w.accepted
    assert np.allclose(w.displacement(src), 0.0)


# --------------------------------------------------------------------------- #
# A local fold between two close, conflicting correspondences
# --------------------------------------------------------------------------- #
def _fine_min_det_j(w, lo, hi, step=0.02):
    """det J of a warp on a grid far finer than the certificate's, over [lo, hi]."""
    from pandorica.stitch.transform.diagnostics import jacobian_det

    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    x = np.arange(lo[0], hi[0], step)
    y = np.arange(lo[1], hi[1], step)
    X, Y = np.meshgrid(x, y)
    U = w.displacement(np.column_stack([X.ravel(), Y.ravel()])).reshape(len(y), len(x), 2)
    return float(jacobian_det(U, step, step)[1:-1, 1:-1].min())


def test_refuses_a_fold_between_close_conflicting_correspondences():
    # Monopoles sec09->sec10 (1.6.1): two matched ends 0.2 rho apart asked for displacements
    # ~2 rho apart; the exact spline twisted between them and folded (det J -5.8), while the
    # 48 x 48 certificate, ~2 rho per cell, reported +0.76. The guard must see the fold
    # and smooth it away (or refuse), never accept it.
    rng = np.random.default_rng(3)
    src = _grid_xy(n=30, lo=-15.0, hi=15.0)  # rho ~ 1.03
    src = src + rng.normal(scale=0.05, size=src.shape)
    dst = src + np.array([0.1, 0.05])
    near = np.argmin(np.linalg.norm(src - [0.3, 0.2], axis=1))
    extra_src = src[near] + np.array([0.2, 0.0])  # a second end, 0.2 rho away ...
    extra_dst = extra_src + np.array([2.0, 0.0])  # ... asking for a 2 rho jump
    src = np.vstack([src, extra_src])
    dst = np.vstack([dst, extra_dst])

    box = (extra_src - 1.5, extra_src + 1.5)  # around the conflicting pair
    exact = warp.fit_guarded_warp(src, dst, smoothings=(0.0,))
    assert _fine_min_det_j(exact, *box) < 0.0, "test setup: the exact spline folds here"
    w = warp.fit_guarded_warp(src, dst)
    assert w.accepted, "a single outlier can be smoothed over"
    assert w.smoothing > 0.0, "the exact interpolant folds and must not be accepted"
    assert _fine_min_det_j(w, *box) > 0.0


def test_points_held_exactly_stay_exact_on_every_rung():
    # A smoothed rung follows the matches loosely; the points it is told to hold it still
    # passes through exactly (the image fill's held join pins: zero displacement).
    rng = np.random.default_rng(5)
    src = _grid_xy(n=10)
    dst = src + rng.normal(scale=0.3, size=src.shape)
    held = np.zeros(len(src), bool)
    held[::7] = True
    dst[held] = src[held]  # held at zero displacement
    loose = warp.fit_guarded_warp(src, dst, smoothings=(20.0,))
    assert np.abs(loose.displacement(src[held])).max() > 0.01, "test setup: rung 20 is loose"
    w = warp.fit_guarded_warp(src, dst, smoothings=(20.0,), exact=held)
    assert w.accepted and w.smoothing == 20.0
    np.testing.assert_allclose(w.displacement(src[held]), 0.0, atol=1e-6)
    # the other points are still smoothed, not interpolated
    assert np.abs(w.displacement(src[~held]) - (dst - src)[~held]).max() > 0.01


@pytest.mark.parametrize("extra", [-1, 1])
def test_exact_of_the_wrong_length_is_refused_by_name(extra):
    src = _grid_xy(n=6)
    held = np.zeros(len(src) + extra, bool)
    held[0] = True
    with pytest.raises(ValueError, match="exact has shape"):
        warp.fit_guarded_warp(src, src + 0.1, exact=held)
