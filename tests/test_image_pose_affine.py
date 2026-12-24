# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Tests for the anisotropic/shear affine refine in ``image_pose``.

Three layers:
  * ``mt_transform.fit_affine_2d`` / ``image_pose._ransac_affine`` recover a known affine and
    reject outliers;
  * ``_affine_refine`` on a synthetic textured face injects ~no anisotropy on a pure
    rotation (the iso primary case) and recovers a planted ``(sx, sy)`` on an aniso
    plant, with reproducible synthetic texture;
  * an end-to-end ``image_only_poses`` run commits the planted anisotropy into the
    pose and surfaces ``(sx, sy)`` through ``on_interface``.
"""

import cv2
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from pandorica.stitch import dataset as io
from pandorica.stitch import image_pose as ip
from pandorica.stitch.matching.mt_transform import fit_affine_2d
from pandorica.stitch.transform.solver import apply_pose, linear_part, rotation_matrix


def _texture(size=256, seed=0):
    """High-frequency textured face block_match can lock onto."""
    rng = np.random.default_rng(seed)
    t = gaussian_filter(rng.normal(0, 1, (size, size)).astype(np.float32), 2.0)
    t = (t - t.min()) / (np.ptp(t) + 1e-9) * 255.0
    return t.astype(np.float32)


def _render(fixed, L, t, noise=4.0, seed=1):
    """moving(y) = fixed(L y + t) (cv2.warpAffine inverts M); block_match then recovers L."""
    h, w = fixed.shape
    Linv = np.linalg.inv(L)
    M = np.hstack([Linv, (-Linv @ np.asarray(t, float)).reshape(2, 1)]).astype(np.float64)
    mov = cv2.warpAffine(fixed, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    rng = np.random.default_rng(seed)
    return (mov + rng.normal(0, noise, mov.shape)).astype(np.float32)


# --------------------------------------------------------------------------- #
# fitters
# --------------------------------------------------------------------------- #
def test_fit_affine_recovers_known():
    rng = np.random.default_rng(0)
    A = np.array([[1.1, 0.08], [-0.05, 0.93]])
    t = np.array([4.0, -7.0])
    src = rng.normal(0, 20, (30, 2))
    dst = src @ A.T + t
    A_hat, t_hat = fit_affine_2d(dst, src)
    assert np.allclose(A_hat, A, atol=1e-9)
    assert np.allclose(t_hat, t, atol=1e-9)


def test_fit_affine_zero_weight_ignores_outlier():
    rng = np.random.default_rng(1)
    A = np.array([[0.95, -0.1], [0.04, 1.08]])
    src = rng.normal(0, 20, (12, 2))
    dst = src @ A.T + np.array([2.0, 3.0])
    dst[0] += 500.0  # gross outlier
    w = np.ones(12)
    w[0] = 0.0
    A_hat, _ = fit_affine_2d(dst, src, weights=w)
    assert np.allclose(A_hat, A, atol=1e-9)
    assert not np.allclose(fit_affine_2d(dst, src)[0], A, atol=1e-3)


def test_ransac_affine_rejects_outliers():
    rng = np.random.default_rng(3)
    A = np.array([[0.95, 0.04], [0.02, 1.07]])
    t = np.array([6.0, 3.0])
    src = rng.normal(0, 25, (60, 2))
    dst = src @ A.T + t
    out = rng.random(60) < 0.3  # 30% gross outliers
    dst[out] += rng.uniform(-80, 80, (out.sum(), 2))
    conf = np.ones(60)
    A_hat, _t_hat, inl = ip._ransac_affine(src, dst, conf, tol=2.0)
    assert np.allclose(A_hat, A, atol=0.02)
    assert inl.sum() >= (~out).sum() - 2  # recovers ~all true inliers
    assert not inl[out].any()  # and excludes every planted outlier


def test_ransac_affine_is_seed_stable_at_a_low_inlier_share():
    # Real EM faces (Monopoles, 1.6.1): only 11-14 % of the affine stage's block matches
    # are right, the rest are ~200 px off, and their confidences barely differ. A random
    # 3-pair sample is then all-inlier ~0.2 % of the time, so 300 fixed tries often found
    # none: the fitted stretch ran 0.85..1.15 with the seed, and a one-voxel shift of the
    # input moved the coarse pose by up to 7,500 Å. The fit must find the planted affine
    # whatever the seed.
    rng = np.random.default_rng(11)
    n = 220
    A = np.array([[0.97, 0.0], [0.0, 1.03]])
    src = rng.uniform(-700.0, 700.0, (n, 2))
    dst = src @ A.T + rng.normal(0.0, 4.0, (n, 2))
    out = np.ones(n, bool)
    out[rng.choice(n, size=26, replace=False)] = False  # 12 % inliers
    dst[out] = src[out] + rng.uniform(-250.0, 250.0, (out.sum(), 2))
    conf = rng.uniform(4.0, 5.0, n)
    for seed in range(10):
        A_hat, _, inl = ip._ransac_affine(src, dst, conf, tol=32.0, seed=seed)
        sv = np.sort(np.linalg.svd(A_hat, compute_uv=False))
        assert np.allclose(sv, [0.97, 1.03], atol=0.01), (seed, sv)
        assert inl[~out].sum() >= 24, seed


# --------------------------------------------------------------------------- #
# _affine_refine on a textured face (ang=0 isolates the fit from angle search)
# --------------------------------------------------------------------------- #
_MK = {"metric": "ncc", "grid": 12, "search": 40, "workers": 2}


def test_affine_refine_no_spurious_aniso_on_pure_rotation():
    # A pure rotation has singular values (1, 1): the refine must NOT manufacture
    # anisotropy from a rotation (this is what protects the isotropic primary case).
    fixed = _texture(256, seed=1)
    moving = _render(fixed, rotation_matrix(9.0), np.array([8.0, -5.0]))
    out = ip._affine_refine(fixed, moving, 9.0, np.array([128.0, 128.0]), **_MK)
    assert out is not None
    _L, _shift, (sx, sy), _n = out
    assert max(sx, sy) / min(sx, sy) - 1.0 < 0.02  # essentially isotropic


def test_affine_refine_recovers_planted_anisotropy():
    # Pure axis-aligned stretch at zero rotation -> singular values recover (sx, sy).
    fixed = _texture(256, seed=2)
    moving = _render(fixed, np.diag([1.12, 0.90]), np.array([6.0, -4.0]))
    out = ip._affine_refine(fixed, moving, 0.0, np.array([128.0, 128.0]), **_MK)
    assert out is not None
    _L, _shift, (sx, sy), _n = out
    assert sorted((sx, sy)) == pytest.approx([0.90, 1.12], abs=0.04)


# --------------------------------------------------------------------------- #
# end-to-end: image_only_poses commits the aniso and surfaces (sx, sy)
# --------------------------------------------------------------------------- #
def _mem_section(name, i, vol, px):
    s = io.Section(
        name=name,
        index=i,
        image_path="mem",
        coord_path=None,
        coords=np.empty((0, 4)),
        pixel_size=px,
    )
    s._volume = vol
    return s


def test_image_only_poses_commits_anisotropy(monkeypatch):
    monkeypatch.setattr(io.Section, "drop_volume", lambda self: None)
    # Two sections; section-1 bottom face = anisotropic warp of section-0 top face.
    face0 = _texture(256, seed=5)
    L_true = np.diag([1.12, 0.90])
    face1 = _render(face0, L_true, np.array([7.0, -4.0]), noise=3.0)
    vol0 = np.repeat(face0[None], 3, axis=0)  # constant-Z stacks -> face == the texture
    vol1 = np.repeat(face1[None], 3, axis=0)
    ds = io.Dataset(
        folder="mem",
        sections=[
            _mem_section("s0", 0, vol0, 1.0),
            _mem_section("s1", 1, vol1, 1.0),
        ],
    )

    seen = []
    poses = ip.image_only_poses(
        ds,
        load_downscale=1,
        n_slices=3,
        match_search=40,
        on_interface=lambda info: seen.append(info),
        log=lambda *a, **k: None,
    )
    assert len(seen) == 1
    info = seen[0]
    assert info["aniso_committed"] is True
    assert sorted((info["sx"], info["sy"])) == pytest.approx([0.90, 1.12], abs=0.05)
    # the committed relative pose's linear part must be anisotropic (not a similarity)
    rel_L = linear_part(poses[1])
    svals = np.linalg.svd(rel_L, compute_uv=False)
    assert svals.max() / svals.min() - 1.0 > 0.10
    # The pose before the stretch is handed on: the same rotation and shift, no stretch.
    assert info["plain"].angle == pytest.approx(info["rot"])
    np.testing.assert_allclose(np.linalg.svd(linear_part(info["plain"]))[1], 1.0, atol=1e-9)
    c = info["center"]  # it turns about the face's centre, then shifts (1 Å pixels)
    np.testing.assert_allclose(apply_pose(info["plain"], c[None])[0], c + info["shift"], atol=1e-6)


def test_image_only_poses_keeps_a_large_real_stretch(monkeypatch):
    # FemalePN sections differ in area by up to 17% (sec12->sec13: singular values 1.12 and
    # 1.05, from this fit and from the microtubule joins alike). A clamp to an area band of
    # 0.90-1.10 rescaled the linear part about pixel (0, 0) and kept the fitted shift, which
    # put that interface 3.2 µm off at the face centre.
    monkeypatch.setattr(io.Section, "drop_volume", lambda self: None)
    face0 = _texture(256, seed=5)
    L_true, t_true = np.diag([1.12, 1.05]), np.array([7.0, -4.0])
    face1 = _render(face0, L_true, t_true, noise=3.0)
    ds = io.Dataset(
        folder="mem",
        sections=[
            _mem_section("s0", 0, np.repeat(face0[None], 3, axis=0), 1.0),
            _mem_section("s1", 1, np.repeat(face1[None], 3, axis=0), 1.0),
        ],
    )
    poses = ip.image_only_poses(
        ds, load_downscale=1, n_slices=3, match_search=40, log=lambda *a, **k: None
    )
    assert np.linalg.det(linear_part(poses[1])) == pytest.approx(np.linalg.det(L_true), abs=0.03)
    # _render's moving pixel y shows fixed pixel L_true y + t_true (cv2.warpAffine inverts
    # its matrix); check the pose across the face, not only near pixel (0, 0)
    y = np.array([[x, z] for x in (64.0, 128.0, 192.0) for z in (64.0, 128.0, 192.0)])
    expected = y @ L_true.T + t_true
    assert np.abs(apply_pose(poses[1], y) - expected).max() < 1.5


def test_image_only_poses_refuses_a_stretch_no_section_shows(monkeypatch):
    # A fitted stretch far outside any real section (here 1.40 x 1.50, area 2.1) is an overfit:
    # the rigid pose is kept and the interface is flagged for review. On the image-only path
    # nothing else checks the stretch.
    monkeypatch.setattr(io.Section, "drop_volume", lambda self: None)
    face0 = _texture(256, seed=5)
    face1 = _render(face0, np.eye(2), np.array([7.0, -4.0]), noise=3.0)
    ds = io.Dataset(
        folder="mem",
        sections=[
            _mem_section("s0", 0, np.repeat(face0[None], 3, axis=0), 1.0),
            _mem_section("s1", 1, np.repeat(face1[None], 3, axis=0), 1.0),
        ],
    )
    over = (np.diag([1.40, 1.50]), np.zeros(2), (1.40, 1.50), 50)
    monkeypatch.setattr(ip, "_affine_refine", lambda *a, **k: over)
    seen, logged = [], []
    poses = ip.image_only_poses(
        ds,
        load_downscale=1,
        n_slices=3,
        match_search=40,
        on_interface=lambda info: seen.append(info),
        log=lambda msg, *a, **k: logged.append(str(msg)),
    )
    assert seen[0]["aniso_committed"] is False
    assert seen[0]["plain"] == poses[1]  # no stretch: the pose is the plain one
    assert np.linalg.det(linear_part(poses[1])) == pytest.approx(1.0, abs=1e-6)
    assert any("NEEDS REVIEW (stretch)" in m for m in logged)
