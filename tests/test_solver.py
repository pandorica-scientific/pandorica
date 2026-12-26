# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Tests for the pose algebra (``solver.py``)."""

import numpy as np
import pytest

from pandorica.stitch.transform import solver as sv

# --------------------------------------------------------------------------- #
# Anisotropic / shear affine core: apply == L@x+t, compose == matmul, invert
# is analytic — all exact outside the similarity group (the generalisation that
# lets a per-section (sx, sy)/shear be carried end-to-end).
# --------------------------------------------------------------------------- #
# An aniso + shear linear part (det != 0, sx != sy, off-diagonal shear): the
# regime that a single scalar Scale cannot represent.
_L_ANISO = np.array([[1.20, 0.15], [-0.05, 0.85]])
_T_ANISO = np.array([12.0, -7.0])


def _rand_pts(seed=0, m=24):
    return np.random.default_rng(seed).normal(size=(m, 2)) * 50.0


def test_apply_pose_matches_known_affine():
    P = sv.pose_from_matrix(_L_ANISO, _T_ANISO)
    xy = _rand_pts()
    assert np.allclose(sv.apply_pose(P, xy), xy @ _L_ANISO.T + _T_ANISO)
    assert np.allclose(sv.linear_part(P), _L_ANISO)


def test_compose_exact_under_anisotropy():
    A = sv.pose_from_matrix(np.array([[0.9, -0.2], [0.1, 1.1]]), np.array([3.0, 4.0]))
    B = sv.pose_from_matrix(np.array([[1.05, 0.07], [-0.03, 0.98]]), np.array([-2.0, 5.0]))
    xy = _rand_pts(seed=1)
    # compose(A, B) == "apply B then A"; and its linear part is the matrix product.
    assert np.allclose(
        sv.apply_pose(sv.compose_poses(A, B), xy),
        sv.apply_pose(A, sv.apply_pose(B, xy)),
    )
    assert np.allclose(
        sv.linear_part(sv.compose_poses(A, B)),
        sv.linear_part(A) @ sv.linear_part(B),
    )


def test_invert_round_trips_under_anisotropy():
    P = sv.pose_from_matrix(_L_ANISO, _T_ANISO)
    xy = _rand_pts(seed=2)
    assert np.allclose(sv.apply_pose(sv.invert_pose(P), sv.apply_pose(P, xy)), xy)


def test_make_pose_is_a_similarity():
    # make_pose() builds L = scale·R(angle), and the derived Angle/Scale view must
    # round-trip the constructor arguments.
    P = sv.make_pose(angle=25.0, tx=1.0, ty=2.0, scale=1.3)
    L_exp = 1.3 * sv.rotation_matrix(25.0)
    xy = _rand_pts(seed=4)
    assert np.allclose(sv.apply_pose(P, xy), xy @ L_exp.T + np.array([1.0, 2.0]))
    assert P.angle == pytest.approx(25.0)
    assert P.scale == pytest.approx(1.3)


def test_polar_view_is_rotation_and_sqrt_det():
    # The derived (Angle, Scale) view of an aniso L is its polar rotation and
    # sqrt|det| — the lossy similarity readout used for logging.
    P = sv.pose_from_matrix(_L_ANISO, _T_ANISO)
    assert P.scale == pytest.approx(np.sqrt(abs(np.linalg.det(_L_ANISO))))
    U, _s, Vt = np.linalg.svd(_L_ANISO)
    Rp = U @ Vt
    assert P.angle == pytest.approx(np.degrees(np.arctan2(Rp[1, 0], Rp[0, 0])))
