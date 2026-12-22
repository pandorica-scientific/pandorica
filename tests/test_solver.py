# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Tests for the pose algebra and the greedy pose chain (``solver.py``).
"""

import numpy as np
import pytest

from pandorica.stitch.transform import solver as sv


def _rms(poses, interfaces):
    """RMS cross-interface endpoint discrepancy under the given poses."""
    d = [
        sv.apply_pose(poses[k], A) - sv.apply_pose(poses[k + 1], B)
        for k, (A, B) in enumerate(interfaces)
        if len(A)
    ]
    return float(np.sqrt(np.mean(np.concatenate(d) ** 2) * 2)) if d else 0.0


def _build_chain(n=6, m=8, noise=0.0, seed=0):
    """GT poses (constant step, unit scale) + matched interfaces (+ optional noise)."""
    rng = np.random.default_rng(seed)
    gt = [sv.IDENTITY]
    # Realistic serial-section step: small rotation (<1°).
    step = sv.make_pose(0.5, 6.0, -3.0)
    for _ in range(n - 1):
        gt.append(sv.compose_poses(gt[-1], step))

    interfaces = []
    for k in range(n - 1):
        B = rng.uniform(-50, 50, size=(m, 2))
        glob = sv.apply_pose(gt[k + 1], B)
        A = sv.apply_pose(sv.invert_pose(gt[k]), glob)
        if noise > 0:
            A = A + rng.normal(0, noise, A.shape)
        interfaces.append((A, B))
    return gt, interfaces


# --------------------------------------------------------------------------- #
# Clean data: recovered exactly
# --------------------------------------------------------------------------- #
def test_noiseless_recovers_ground_truth():
    gt, interfaces = _build_chain(noise=0.0)
    poses = sv.greedy_chain(interfaces)
    assert _rms(poses, interfaces) < 1e-5
    assert poses[-1].angle == pytest.approx(gt[-1].angle, abs=1e-4)
    assert poses[-1].tx == pytest.approx(gt[-1].tx, abs=1e-3)


def test_gauge_anchor_is_identity():
    _, interfaces = _build_chain(noise=1.0)
    assert sv.greedy_chain(interfaces)[0] == sv.IDENTITY


def test_compose_and_apply_consistent():
    a = sv.make_pose(20.0, 3.0, -1.0)
    b = sv.make_pose(-10.0, -2.0, 5.0)
    xy = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(
        sv.apply_pose(a, sv.apply_pose(b, xy)),
        sv.apply_pose(sv.compose_poses(a, b), xy),
    )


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
