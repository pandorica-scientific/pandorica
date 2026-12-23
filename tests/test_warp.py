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
    # Bounded smoothing ladder: a genuine foldover cannot be made safe without
    # destroying the fit, so the warp must be rejected, not silently applied.
    w = warp.fit_guarded_warp(src, dst, smoothings=(0.0, 0.5, 2.0))
    assert not w.accepted
    assert not w.certificate.passed


def test_unguarded_vortex_field_folds():
    """Sanity: at smoothing 0 the vortex correspondences do produce det J < 0."""
    src = _grid_xy()
    dst = syn.vortex((0.0, 0.0), strength=5.0, radius=3.0).apply_xy(src)
    w = warp.fit_guarded_warp(src, dst, smoothings=(0.0,))
    assert w.certificate.min_det_j < 0.0


# --------------------------------------------------------------------------- #
# Local softening: a few conflicting joins no longer refuse the whole warp
# --------------------------------------------------------------------------- #
def _local_swirl(n_out=8, jump=4.0):
    """A jittered 24 x 24 grid shifted as one, except ``n_out`` neighbouring points around
    (2, 1) pushed ``jump`` outward in a ring: a twist the smoothing ladder cannot pass."""
    rng = np.random.default_rng(0)
    src = _grid_xy(n=24, lo=-12.0, hi=12.0) + rng.normal(scale=0.05, size=(576, 2))
    dst = src + np.array([0.1, 0.05])
    near = np.argsort(np.linalg.norm(src - [2.0, 1.0], axis=1))[:n_out]
    for j, i in enumerate(near):
        a = 2 * np.pi * j / n_out
        dst[i] += jump * np.array([np.cos(a), np.sin(a)])
    return src, dst, near


def test_softening_passes_a_few_conflicting_joins():
    src, dst, near = _local_swirl()
    plain = warp.fit_guarded_warp(src, dst, omega_max=0.2)
    assert not plain.accepted and plain.softened == 0, "test setup: the ladder refuses it"
    soft = warp.fit_guarded_warp(src, dst, omega_max=0.2, soften=True)
    assert soft.accepted and soft.certificate.passed
    assert 0 < soft.softened <= len(near)
    assert soft.smoothing == 100.0
    # Away from the twist the warp still follows the joins.
    far = np.linalg.norm(src - [2.0, 1.0], axis=1) > 6.0
    assert np.abs(soft.displacement(src[far]) - [0.1, 0.05]).max() < 0.05


def test_softening_refuses_a_broad_twist():
    # A vortex over many joins is not a few joins to soften: still refused.
    src = _grid_xy()
    dst = syn.vortex(center=(0.0, 0.0), strength=5.0, radius=3.0).apply_xy(src)
    w = warp.fit_guarded_warp(src, dst, soften=True)
    assert not w.accepted and w.softened == 0


def test_softening_leaves_an_accepted_warp_alone():
    src = _grid_xy(n=16)
    dst = src + 0.05 * np.column_stack([np.sin(src[:, 1] / 5), np.cos(src[:, 0] / 5)])
    plain = warp.fit_guarded_warp(src, dst)
    soft = warp.fit_guarded_warp(src, dst, soften=True)
    assert soft.softened == 0 and soft.smoothing == plain.smoothing
    np.testing.assert_array_equal(soft.displacement(src), plain.displacement(src))


def test_softening_follows_only_the_pair_that_breaks_the_field():
    rng = np.random.default_rng(3)
    src = _grid_xy(n=30, lo=-15.0, hi=15.0) + rng.normal(scale=0.05, size=(900, 2))
    dst = src + np.array([0.1, 0.05])
    dst[465] += [2.0, 1.0]  # one pair asks for a jump its neighbours do not make
    plain = warp.fit_guarded_warp(src, dst, smoothings=(5.0,), omega_max=0.3)
    assert not plain.accepted, "test setup: the ladder refuses it"
    soft = warp.fit_guarded_warp(src, dst, smoothings=(5.0,), omega_max=0.3, soften=True)
    assert soft.accepted and soft.softened == 1
    assert np.flatnonzero(soft._rbf.smoothing > 5.0).tolist() == [465]


def test_softening_gives_up_at_its_limit_and_returns_the_ladder_s_fit(monkeypatch):
    src, dst, _ = _local_swirl()
    plain = warp.fit_guarded_warp(src, dst, omega_max=0.2)
    monkeypatch.setattr(warp, "_SOFTEN_MAX_PAIRS", 1)
    soft = warp.fit_guarded_warp(src, dst, omega_max=0.2, soften=True)
    assert not soft.accepted and soft.softened == 0 and soft.smoothing == plain.smoothing
    np.testing.assert_array_equal(soft.displacement(src), plain.displacement(src))


def test_softening_needs_a_smoothing_to_raise():
    # A ladder that ends at 0 has nothing to multiply: the ladder's refusal stands.
    src, dst, _ = _local_swirl()
    w = warp.fit_guarded_warp(src, dst, smoothings=(0.0,), omega_max=0.2, soften=True)
    assert not w.accepted and w.softened == 0


def test_warp_settings_pass_softening_on():
    src, dst, _ = _local_swirl()
    settings = warp.WarpSettings(omega_max=0.2)
    assert not settings.fit(src, dst, None).accepted
    assert settings.fit(src, dst, None, soften=True).accepted


# --------------------------------------------------------------------------- #
# Degenerate input
# --------------------------------------------------------------------------- #
def test_too_few_points_is_identity():
    src = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    w = warp.fit_guarded_warp(src, src + 0.1)
    assert w.accepted
    assert np.allclose(w.displacement(src), 0.0)


# --------------------------------------------------------------------------- #
# Tangent-continuity term (Part 2: minimise stairs)
# --------------------------------------------------------------------------- #
def _warped_tan(w, p, t, eps=1e-2):
    a, b = (p + eps * t)[None], (p - eps * t)[None]
    d = (a + w.displacement(a))[0] - (b + w.displacement(b))[0]
    return d / np.linalg.norm(d)


def test_tangent_term_reduces_kink_and_stays_diffeomorphism():
    # Identity position map, but every stub's in-plane tangent is 30° off the reference.
    # The soft tangent term swings the warped tangent toward the reference while the field
    # stays a clean diffeomorphism.
    src = _grid_xy(n=7, lo=-6.0, hi=6.0)
    dst = src.copy()
    a = np.deg2rad(30.0)
    mov_tan = np.tile([np.sin(a), np.cos(a)], (len(src), 1))
    ref_tan = np.tile([0.0, 1.0], (len(src), 1))
    w0 = warp.fit_guarded_warp(src, dst)
    w1 = warp.fit_guarded_warp(
        src, dst, src_tan=mov_tan, dst_tan=ref_tan, tangent_weight=0.8, tangent_step=0.2
    )
    p = np.array([0.0, 0.0])
    ang0 = np.degrees(np.arccos(abs(_warped_tan(w0, p, mov_tan[0]) @ ref_tan[0])))
    ang1 = np.degrees(np.arccos(abs(_warped_tan(w1, p, mov_tan[0]) @ ref_tan[0])))
    assert ang0 > 25.0  # no term: the ~30° kink is intact
    assert ang1 < ang0 - 3.0  # term: the kink is reduced
    assert w1.accepted and w1.certificate.passed


def test_tangent_term_skips_unreliable_vertical_tangents():
    # Near-vertical stubs (tiny |tan_xy|) have no usable in-plane direction and must be
    # skipped -> no augmentation -> identity warp -> a probe tangent is left unchanged;
    # shallow stubs DO get augmented -> the probe tangent swings toward the reference.
    src = _grid_xy(n=7, lo=-6.0, hi=6.0)
    dst = src.copy()
    a = np.deg2rad(30.0)
    mov = np.tile([np.sin(a), np.cos(a)], (len(src), 1))  # reliable (|xy| = 1)
    ref = np.tile([0.0, 1.0], (len(src), 1))
    vert = np.tile([0.1, 0.1], (len(src), 1))  # |xy| ≈ 0.14 < min_xy 0.2

    def kink(w):
        wt = _warped_tan(w, np.array([0.0, 0.0]), mov[0])
        return np.degrees(np.arccos(abs(wt @ ref[0])))

    w_vert = warp.fit_guarded_warp(src, dst, src_tan=vert, dst_tan=vert, tangent_weight=0.8)
    w_shallow = warp.fit_guarded_warp(src, dst, src_tan=mov, dst_tan=ref, tangent_weight=0.8)
    assert kink(w_vert) > 27.0  # vertical gated out -> ~30° kink intact
    assert kink(w_shallow) < kink(w_vert) - 3.0  # shallow augmented -> kink reduced


def test_tangent_term_off_by_default():
    src = _grid_xy(n=7, lo=-6.0, hi=6.0)
    dst = src + 0.1
    tan = np.tile([0.0, 1.0], (len(src), 1))
    w_off = warp.fit_guarded_warp(src, dst)
    w_zero = warp.fit_guarded_warp(src, dst, src_tan=tan, dst_tan=tan, tangent_weight=0.0)
    assert np.allclose(w_off.displacement(src), w_zero.displacement(src))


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


def test_exact_points_cannot_be_softened():
    src = _grid_xy(n=6)
    held = np.zeros(len(src), bool)
    held[0] = True
    with pytest.raises(ValueError, match="cannot be softened"):
        warp.fit_guarded_warp(src, src + 0.1, exact=held, soften=True)


@pytest.mark.parametrize("extra", [-1, 1])
def test_exact_of_the_wrong_length_is_refused_by_name(extra):
    src = _grid_xy(n=6)
    held = np.zeros(len(src) + extra, bool)
    held[0] = True
    with pytest.raises(ValueError, match="exact has shape"):
        warp.fit_guarded_warp(src, src + 0.1, exact=held)
