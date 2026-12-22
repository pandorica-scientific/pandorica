# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Core stitcher logic tests: pose geometry, dataset names, the pipeline, image
rotation and RANSAC, block matching, the CPU and GPU warps, and the stitched
volume + microtubule export (warp canvas sizing, Z-stacking, graph merge).
"""

import os
from pathlib import Path

import numpy as np
import pytest

from pandorica.stitch import geometry as geo
from pandorica.stitch import dataset as io
from pandorica.stitch import stitch as st
from pandorica.stitch.coarse.coarse_hybrid import HybridCoarseResult
from pandorica.stitch.pipeline import core
from pandorica.stitch.pipeline.stitcher import SerialStitchResult, stitch_sections
from pandorica.stitch.match import block_match
from pandorica.stitch import accel as accel
from pandorica.stitch import image_pose as ip
from pandorica.stitch.matching.mt_transform import fit_rigid_transform_2d
from pandorica.stitch.transform.solver import (
    IDENTITY,
    apply_pose,
    make_pose,
    pose_from_matrix,
    rotation_matrix,
)


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #
def test_pose_to_pixel_scales_translation_only():
    pose = make_pose(20.0, 100.0, -40.0, 1.0)
    p = geo.pose_to_pixel(pose, pixel_size=10.0)
    assert p.angle == pytest.approx(20.0) and p.scale == pytest.approx(1.0)
    assert p.tx == 10.0 and p.ty == -4.0


def test_centroid_pose_fixes_center():
    c = np.array([5.0, 5.0])
    pose = geo.centroid_pose(45.0, 0.0, 0.0, c)
    assert np.allclose(apply_pose(pose, c[None])[0], c)  # centre is invariant


def test_centroid_pose_anisotropic_is_centred_affine():
    # Independent (sx, sy): x' = R · diag(sx, sy) · (x − c) + c + (tx, ty).
    c = np.array([30.0, -10.0])
    xy = np.array([[12.0, 3.0], [-4.0, 22.0], [30.0, -10.0]])
    pose = geo.centroid_pose(18.0, 7.0, -2.0, c, sx=1.15, sy=0.9)
    L = rotation_matrix(18.0) @ np.diag([1.15, 0.9])
    expected = (xy - c) @ L.T + c + np.array([7.0, -2.0])
    assert np.allclose(apply_pose(pose, xy), expected)
    # centre maps to centre + (tx, ty) (only the translation moves it)
    assert np.allclose(apply_pose(pose, c[None])[0], c + np.array([7.0, -2.0]))


def test_pose_to_pixel_preserves_anisotropic_linear_part():
    # An anisotropic pose must stay anisotropic through the pixel conversion: the
    # linear part (L) is unchanged, only the translation is divided by pixel size.
    pose = geo.centroid_pose(12.0, 100.0, -40.0, np.array([0.0, 0.0]), sx=1.2, sy=0.85)
    p = geo.pose_to_pixel(pose, pixel_size=10.0)
    for key in ("L00", "L01", "L10", "L11"):
        assert getattr(p, key.lower()) == pytest.approx(getattr(pose, key.lower()))
    assert p.tx == pytest.approx(pose.tx / 10.0)
    assert p.ty == pytest.approx(pose.ty / 10.0)


def test_zmax_face_picks_correct_end():
    vol = np.zeros((6, 2, 2), dtype=np.uint8)
    vol[-1] = 9  # high-Z slice (top)
    vol[0] = 5  # low-Z slice (bottom)
    assert geo.zmax_face(vol, "top", n_slices=2).max() == 9
    assert geo.zmax_face(vol, "bottom", n_slices=2).max() == 5


# --------------------------------------------------------------------------- #
# section naming — must stay unique (coarse_gt.json keys depend on it)
# --------------------------------------------------------------------------- #
def test_derive_names_secNN():
    stems = [
        "T0619_Grid11A_FemalePN_sec09.rec_flattrim.corrected",
        "T0619_Grid11A_FemalePN_sec10.rec_flattrim.corrected",
    ]
    assert io._derive_names(stems) == ["sec09", "sec10"]


def test_derive_names_trailing_index_unique():
    # MaleMeiosis convention: distinguishing token is the trailing _N
    stems = [f"T0391_worm13_metaphase02_{n}" for n in (4, 5, 6, 7, 8)]
    names = io._derive_names(stems)
    assert names == ["4", "5", "6", "7", "8"]
    assert len(set(names)) == len(names)  # no collision


def test_derive_names_fallback_unique_on_collision():
    names = io._derive_names(["same", "same"])
    assert len(set(names)) == 2


# --------------------------------------------------------------------------- #
# export: synthetic in-memory volumes + graph merge
# --------------------------------------------------------------------------- #
def _mem_section(name, i, vol, px, coords):
    s = io.Section(
        name=name,
        index=i,
        image_path="mem",
        coord_path=None,
        coords=coords,
        pixel_size=px,
    )
    s._volume = vol
    return s


def test_export_stitched_volume_and_graph(tmp_path, monkeypatch):
    # keep preset in-memory volumes alive (export drops + would otherwise reload)
    monkeypatch.setattr(io.Section, "drop_volume", lambda self: None)

    vol = np.zeros((4, 30, 40), np.uint8)
    vol[:, 10:20, 12:28] = 200
    c = np.array([[0, 24.0, 30.0, 2.0], [0, 30.0, 30.0, 4.0]])
    ds = io.Dataset(
        folder=str(tmp_path),
        sections=[
            _mem_section("s0", 0, vol, 2.0, c),
            _mem_section("s1", 1, vol.copy(), 2.0, c.copy()),
        ],
    )
    poses = [IDENTITY, make_pose(20.0, 30.0, -10.0, 1.0)]
    out = str(tmp_path / "stitched_output")
    written = st.export_stitched(ds, poses, out, downscale=1, write_volume=True)

    assert os.path.isfile(written["volume"])
    assert os.path.isfile(written["graph"])
    # stitched volume Z must equal the sum of section thicknesses (4 + 4).
    head = Path(written["volume"]).read_bytes()[:3000].decode("latin1")
    lattice = next(ln for ln in head.splitlines() if "define Lattice" in ln)
    z = int(lattice.split()[-1])
    assert z == 8


def test_export_no_volume_stacks_graph_in_z(tmp_path):
    # MT-only export (write_volume=False): no volumes means no slice counts to
    # stack the graph in Z. The Z offset must come from each section's own MT
    # Z-extent — otherwise every section lands at Z=0 and the graph collapses onto
    # one plane (the flat-slab bug). Each section's MTs span [0, thick] locally;
    # stacked over n sections the output must span ~n*thick, not ~thick.
    from pandorica.io.amira import read_segmented_points

    n, thick = 3, 100.0
    coords = np.array([[0, 5.0, 5.0, 0.0], [0, 7.0, 9.0, thick]])
    ds = io.Dataset(
        folder=str(tmp_path),
        sections=[
            io.Section(
                name=f"s{i}",
                index=i,
                image_path=None,
                coord_path=None,
                coords=coords.copy(),
                pixel_size=1.0,
            )
            for i in range(n)
        ],
    )
    poses = [IDENTITY for _ in range(n)]
    written = st.export_stitched(ds, poses, str(tmp_path / "out"), write_volume=False)

    pts = read_segmented_points(written["graph"])[:, 1:]  # the graph is binary
    # the stacking axis (the one section thickness landed on) spans ~n sections;
    # the tiny XY axes span only a few units, so the max-span column is Z.
    zspan = max(float(np.ptp(pts[:, j])) for j in range(3))
    assert (n - 0.5) * thick < zspan < (n + 0.5) * thick


class _MockWarp:
    """Stand-in GuardedWarp with a known displacement field, for frame tests."""

    def __init__(self, field, accepted=True):
        self.accepted = accepted
        self._field = field  # callable [M,2]->[M,2]

    def displacement(self, xy):
        return self._field(np.asarray(xy, float))


def test_framed_warp_maps_through_frame_pose():
    # base displacement defined in the prev-section local frame
    base = _MockWarp(lambda u: u * 0.1)
    P = make_pose(30.0, 50.0, -20.0, 1.0)
    fw = st.FramedWarp(base, P, coord_to_A=1.0)
    u = np.array([[3.0, 7.0], [-4.0, 2.0]])
    y = apply_pose(P, u)  # query point in the output frame
    rot = make_pose(P.angle, 0.0, 0.0, P.scale)
    expected = apply_pose(rot, base.displacement(u))  # rotate disp into frame
    assert np.allclose(fw.displacement(y), expected)
    assert fw.accepted


def test_framed_warp_carries_the_frame_stretch():
    # An anisotropic frame pose: a local displacement d is d' = L d in the output frame
    # (P(x + d) = P(x) + L d), not its mean rotation and scale applied to d.
    base = _MockWarp(lambda u: np.tile([[10.0, -6.0]], (len(u), 1)))
    L = rotation_matrix(20.0) @ np.diag([1.15, 0.92])
    P = pose_from_matrix(L, np.array([50.0, -20.0]))
    u = np.array([[3.0, 7.0], [-4.0, 2.0]])
    d = st.FramedWarp(base, P, coord_to_A=1.0).displacement(apply_pose(P, u))
    assert np.allclose(d, (L @ np.array([10.0, -6.0]))[None].repeat(2, 0))


def test_framed_warp_coord_to_A_scaling():
    base = _MockWarp(lambda u: np.full_like(u, 4.0))  # constant 4 Å displacement
    P = IDENTITY
    fw = st.FramedWarp(base, P, coord_to_A=2.0)  # 2 Å per working unit
    # identity frame: 4 Å displacement -> 2 working units
    assert np.allclose(fw.displacement(np.zeros((1, 2))), [[2.0, 2.0]])


def test_export_warp_changes_volume(tmp_path, monkeypatch):
    monkeypatch.setattr(io.Section, "drop_volume", lambda self: None)
    vol = np.zeros((4, 30, 40), np.uint8)
    vol[:, 8:22, 10:30] = 200
    c = np.array([[0, 24.0, 30.0, 2.0], [0, 30.0, 30.0, 4.0]])

    def make_ds():
        return io.Dataset(
            folder=str(tmp_path),
            sections=[
                _mem_section("s0", 0, vol.copy(), 2.0, c.copy()),
                _mem_section("s1", 1, vol.copy(), 2.0, c.copy()),
            ],
        )

    poses = [IDENTITY, IDENTITY]
    # section 1 gets a constant-shift "warp" (10 Å); section 0 has none.
    warps = [_MockWarp(lambda u: np.full_like(u, 10.0))]

    st.export_stitched(make_ds(), poses, str(tmp_path / "rigid"), write_volume=True)
    st.export_stitched(make_ds(), poses, str(tmp_path / "warped"), write_volume=True, warps=warps)
    rigid = Path(tmp_path / "rigid" / "stitched_volume.am").read_bytes()
    warped = Path(tmp_path / "warped" / "stitched_volume.am").read_bytes()
    assert rigid != warped  # the TPS warp visibly changes the output


def _const_inverse(hc, wc, z, bottom_xy, top_xy=None, coarse_px=8):
    """Canvas grid + slice inverse of constant face shifts (a constant is its own
    inverse displacement, so the expected output positions are exact)."""
    grid = st._CanvasGrid((hc, wc), coarse_px)
    yy, xx = np.meshgrid(np.arange(hc), np.arange(wc), indexing="ij")
    out_pts = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)

    def const(xy):
        return np.broadcast_to(np.asarray(xy, float), (*grid.shape, 2)).copy()

    b = const(bottom_xy)
    t = None if top_xy is None else const(top_xy)
    return grid, out_pts, st._SliceInverse(grid, b, t, z)


def test_zblend_slice_endpoints():
    # bright pixel at (y=10, x=10); bottom slice shifts +3 in x, top slice no shift
    vol = np.zeros((3, 20, 20), np.uint8)
    vol[:, 10, 10] = 255
    grid, out_pts, inverse = _const_inverse(20, 20, 3, [3.0, 0.0])  # +3 x at bottom only
    out = st._warp_volume_zblend(vol, IDENTITY, out_pts, grid, inverse)
    # bottom slice: pixel moved to x=13; top slice: stays at x=10
    assert np.unravel_index(out[0].argmax(), out[0].shape) == (10, 13)
    assert np.unravel_index(out[-1].argmax(), out[-1].shape) == (10, 10)


def test_rotation_search_recovers_angle():
    # asymmetric pattern (breaks 180° symmetry) rotated by a known angle
    fixed = np.zeros((200, 200), np.float32)
    fixed[60:140, 80:120] = 200.0  # off-centre bar
    fixed[60:80, 80:160] = 200.0  # + arm -> L-shape (asymmetric)
    center = np.array([100.0, 100.0])
    moving = ip._rotate_face(fixed, 25.0, center)  # rotate by +25°
    found = ip.rotation_search(fixed, moving, metric="ncc")
    # to align moving back onto fixed, rotate by -25°
    assert abs(((found - (-25.0)) + 180) % 360 - 180) < 2.0


@pytest.mark.parametrize("cut", [(0, 7), (5, 0), (0, -7), (-5, -4)])
def test_rotation_search_takes_sections_of_another_size(cut):
    # Sections need not be the same size: the moving face is compared on the fixed face's frame
    # (1.15.0 stopped with "operands could not be broadcast together" when they differed).
    # ``cut``: rows and columns taken from (positive) or added to (negative) the moving face.
    fixed = np.zeros((200, 200), np.float32)
    fixed[60:140, 80:120] = 200.0
    fixed[60:80, 80:160] = 200.0
    moving = ip._rotate_face(fixed, 25.0, np.array([100.0, 100.0]))
    dy, dx = cut
    if dy >= 0 and dx >= 0:
        moving = moving[: 200 - dy, : 200 - dx]
    else:
        moving = np.pad(moving, ((0, -dy), (0, -dx)))
    found = ip.rotation_search(fixed, moving, metric="ncc")
    assert abs(((found - (-25.0)) + 180) % 360 - 180) < 2.0


@pytest.mark.parametrize("size", [(300, 300), (600, 280), (280, 600)])
def test_image_pose_takes_a_much_smaller_moving_face(size):
    # A moving face smaller than the fixed one by more than a window and its search (a binned
    # section, or a narrow one): the cells sit on the fixed face, and one with no pixels of the
    # moving face is skipped (before 1.17.0 its empty template stopped the run in OpenCV).
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(4)
    fixed = gaussian_filter(rng.normal(size=(600, 600)), 3.0).astype(np.float32)
    fixed = (fixed - fixed.min()) / np.ptp(fixed) * 200.0 + 20.0
    h, w = size
    moving = fixed[:h, :w].copy()  # the same specimen, cut smaller: the true pose is identity
    center = np.array([w / 2.0, h / 2.0])
    kw = {"metric": "ncc", "grid": 8, "search": 64, "tol": 12.0, "workers": 1, "half": 64}
    out = ip._match_rigid(fixed, moving, 0.0, center, **kw)
    assert out["ncell"] > 0 and out["agree"] > 0.8
    assert abs(out["rot"]) < 0.5 and np.hypot(*out["shift"]) < 1.0
    aff = ip._affine_refine(fixed, moving, 0.0, center, metric="ncc", grid=8, search=64, workers=1)
    assert aff is None or np.hypot(*aff[1]) < 1.0


def test_canvas_holds_every_section_whole():
    # The stitched canvas spans every section's own frame: before 1.17.0 it took the first
    # section's size for all, and a larger later section was cut at the canvas edge.
    poses = [IDENTITY, IDENTITY.shifted(5.0, -3.0)]
    hc, wc, offset = st._corner_bbox(poses, [(100, 120), (140, 90)])
    assert (hc, wc) == (140, 120) and list(offset) == [0.0, 3.0]  # y -3..137, x 0..120
    hc, wc, _ = st._corner_bbox(poses, [(100, 120), (100, 120)])
    assert (hc, wc) == (103, 125)  # one size for all: as before


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_face_slab_reads_values_that_are_not_finite_as_no_data(bad):
    vol = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6) + 1.0
    vol[0, 2, 3] = bad
    vol[-1, 0, 0] = bad
    bottom = geo.face_slab(vol, "bottom", 2)
    assert np.isfinite(bottom).all() and bottom[0, 2, 3] == 0.0
    np.testing.assert_array_equal(
        np.delete(bottom.ravel(), 2 * 6 + 3), np.delete(vol[:2].ravel(), 2 * 6 + 3)
    )
    assert geo.zmax_face(vol, "top", 2)[0, 0] == vol[-2, 0, 0]  # 0 under the slab's max
    ints = np.zeros((4, 5, 6), np.uint8)
    assert geo.face_slab(ints, "bottom", 2).dtype == np.uint8  # whole numbers: read as they are


def test_fit_rigid_recovers_transform_and_honours_weights():
    # Closed-form weighted 2-D rigid (Kabsch): dst = R(theta)*src + t exactly.
    rng = np.random.default_rng(2)
    src = rng.standard_normal((12, 2)) * 80.0
    t = np.array([-6.0, 11.0])
    dst = src @ rotation_matrix(-23.0).T + t
    ang, tx, ty, sc = fit_rigid_transform_2d(dst, src, allow_scale=False)
    assert ang == pytest.approx(-23.0, abs=1e-6) and sc == 1.0
    assert np.allclose([tx, ty], t, atol=1e-6)
    # a zero-weight outlier must not move the fit
    dst[0] += 400.0
    w = np.ones(12)
    w[0] = 0.0
    ang, tx, ty, _ = fit_rigid_transform_2d(dst, src, allow_scale=False, weights=w)
    assert ang == pytest.approx(-23.0, abs=1e-6)
    assert np.allclose([tx, ty], t, atol=1e-6)


def test_ransac_rigid_recovers_transform_with_outliers():
    # Weighted RANSAC fits a rigid (rotation+translation) from cell correspondences and
    # rejects gross outliers; the minimal sample is "2 good candidates" (2 point pairs).
    rng = np.random.default_rng(1)
    src = rng.standard_normal((24, 2)) * 100.0
    R = rotation_matrix(18.0)
    t = np.array([7.0, -4.0])
    dst = src @ R.T + t
    dst[:9] = rng.standard_normal((9, 2)) * 400.0  # 9/24 gross outliers
    conf = np.ones(24)
    ang, t_hat, inl, support = ip._ransac_rigid(src, dst, conf, tol=3.0)
    assert abs(ang - 18.0) < 0.5  # rotation recovered through the outliers
    assert np.allclose(t_hat, t, atol=0.5)  # translation recovered
    assert not inl[:9].any() and inl[9:].all()  # exactly the 15 clean pairs are inliers
    assert support == 15.0  # weighted support = sum conf over inliers (conf == 1)


def test_agree_rotation_picks_true_branch_by_support():
    # Image-only rotation ranks each swept angle by weighted RANSAC inlier SUPPORT (sum
    # of match confidence over cells consistent with ONE rigid transform), not a raw
    # agreeing-cell count. A wrong 180° flip leaves few rigidly consistent cells, so its
    # support collapses while the true angle's stays high. Realistically-scaled blocky
    # texture (raw std ≳ 5, ~0–255) so block_match's std / peakiness gates pass, and the
    # 8-px blocks survive the rotation interpolation.
    rng = np.random.default_rng(0)
    fixed = (np.kron(rng.standard_normal((32, 32)), np.ones((8, 8))) * 50 + 128).astype(
        np.float32
    )  # 256×256
    h, w = fixed.shape
    center = np.array([w / 2.0, h / 2.0])
    true = 15.0
    moving = ip._rotate_face(fixed, true, center)  # moving = fixed rotated by +15°
    mk = {"metric": "ncc", "grid": 8, "search": 24, "tol": 8.0, "workers": 1}
    win, opp = ip._agree_rotation(fixed, moving, center, mk=mk)
    # recovers the true branch (≈ -15°, aligning moving onto fixed), NOT the +165° flip
    assert ip._angle_gap(win["rot"], -true) < 5.0
    assert opp is not None
    # the flip keeps few rigidly consistent cells, so it loses on weighted SUPPORT
    assert win["support"] > opp["support"]


def test_gpu_warp_matches_cpu_zblend():
    # torch grid_sample (CPU) must reproduce the scipy Z-blend warp
    rng = np.random.default_rng(0)
    vol = (rng.random((3, 40, 50)) * 255).astype(np.uint8)
    hc, wc = 40, 50
    grid, out_pts, inverse = _const_inverse(hc, wc, 3, [2.0, -1.0])  # low-Z shift only
    inv = IDENTITY
    cpu = st._warp_volume_zblend(vol, inv, out_pts, grid, inverse)
    _, _, inverse = _const_inverse(hc, wc, 3, [2.0, -1.0])
    gpu = accel.warp_volume_torch(vol, inv, out_pts, grid, inverse, device="cpu", chunk=2)
    assert cpu.shape == gpu.shape
    assert np.mean(np.abs(cpu.astype(int) - gpu.astype(int))) < 2.0


def test_gpu_warp_matches_cpu_zblend_anisotropic():
    # Same CPU/GPU equivalence but with an anisotropic + sheared inverse pose, to
    # confirm warp_volume_torch consumes the full 2×2 L (not just Angle/Scale).
    rng = np.random.default_rng(1)
    vol = (rng.random((3, 40, 50)) * 255).astype(np.uint8)
    hc, wc = 40, 50
    grid, out_pts, inverse = _const_inverse(hc, wc, 3, [2.0, -1.0])
    # Mild aniso + shear about the image centre so most samples stay in-bounds.
    L = np.array([[1.08, 0.06], [-0.04, 0.93]])
    c = np.array([wc / 2.0, hc / 2.0])
    inv = pose_from_matrix(L, c - L @ c)
    cpu = st._warp_volume_zblend(vol, inv, out_pts, grid, inverse)
    gpu = accel.warp_volume_torch(vol, inv, out_pts, grid, inverse, device="cpu", chunk=2)
    assert cpu.shape == gpu.shape
    # Looser than the near-identity case: the aniso warp pushes more samples to the
    # volume edge, where scipy map_coordinates(mode="constant") and torch
    # grid_sample(padding_mode="zeros") differ on boundary bilinear weights. The
    # interior agrees to ~1 intensity; a real L mismatch would be tens–hundreds.
    assert np.mean(np.abs(cpu.astype(int) - gpu.astype(int))) < 5.0
    # Guard: dropping L (falling back to the isotropic Angle/Scale view) must change
    # the warp — proving the anisotropy/shear is really being applied, not ignored.
    iso = make_pose(inv.angle, inv.tx, inv.ty, inv.scale)
    gpu_iso = accel.warp_volume_torch(vol, iso, out_pts, grid, inverse, device="cpu", chunk=2)
    assert np.mean(np.abs(gpu.astype(int) - gpu_iso.astype(int))) > 1.0


def test_export_carries_anisotropy_end_to_end(tmp_path, monkeypatch):
    # Full pipeline: an anisotropic section pose must propagate
    # pose -> pose_to_pixel -> canvas bbox -> applier inverse-map -> .am output. We
    # export the anisotropic pose and its isotropic polar Angle/Scale view and require
    # the written volumes to differ.
    monkeypatch.setattr(io.Section, "drop_volume", lambda self: None)
    vol = np.zeros((3, 40, 40), np.uint8)
    vol[:, 12:28, 8:32] = 200  # off-square so an x vs y stretch is visible
    c = np.array([[0, 40.0, 40.0, 2.0], [0, 40.0, 40.0, 4.0]])

    def make_ds():
        return io.Dataset(
            folder=str(tmp_path),
            sections=[
                _mem_section("s0", 0, vol.copy(), 2.0, c.copy()),
                _mem_section("s1", 1, vol.copy(), 2.0, c.copy()),
            ],
        )

    aniso = geo.centroid_pose(8.0, 4.0, -3.0, np.array([40.0, 40.0]), sx=1.3, sy=0.8)
    iso = make_pose(aniso.angle, aniso.tx, aniso.ty, aniso.scale)  # polar view
    st.export_stitched(make_ds(), [IDENTITY, aniso], str(tmp_path / "aniso"))
    st.export_stitched(make_ds(), [IDENTITY, iso], str(tmp_path / "iso"))
    a = Path(tmp_path / "aniso" / "stitched_volume.am").read_bytes()
    i = Path(tmp_path / "iso" / "stitched_volume.am").read_bytes()
    assert a != i


# --------------------------------------------------------------------------- #
# image-fill warp (NCC block-match + MT mask)
# --------------------------------------------------------------------------- #
def test_block_match_recovers_known_shift():
    rng = np.random.default_rng(0)
    fixed = rng.random((256, 256)).astype(np.float32) * 100
    # moving = fixed shifted by (+6 x, -4 y): moving[y,x] = fixed[y+4, x-6]
    moving = np.roll(fixed, shift=(4, -6), axis=(0, 1))
    src, dst, _conf = block_match(fixed, moving, grid=6, half=24, search=12)
    assert len(src) > 0
    shift = (dst - src).mean(0)  # should recover (+6, -4)
    assert np.allclose(shift, [6.0, -4.0], atol=1.0)


@pytest.mark.parametrize("scale", [1.0 / 255.0, 257.0])  # floating point near 0-1; 16-bit
def test_block_match_texture_test_ignores_the_grey_value_range(scale):
    # The texture test is relative to the face's own noise: the same faces in another grey
    # range give the same matches. (A fixed 5 grey levels kept no cell of a 0-1 face.)
    rng = np.random.default_rng(2)
    fixed = (np.kron(rng.standard_normal((32, 32)), np.ones((8, 8))) * 30 + 128).astype(np.float32)
    fixed += rng.normal(0, 4, fixed.shape).astype(np.float32)
    moving = np.roll(fixed, shift=(4, -6), axis=(0, 1))
    want = block_match(fixed, moving, grid=6, half=24, search=12)
    got = block_match(fixed * scale, moving * scale, grid=6, half=24, search=12)
    assert len(want[0]) > 0
    assert np.array_equal(got[0], want[0]) and np.allclose(got[1], want[1], atol=0.05)


def test_block_match_skips_flat_windows():
    # A window flatter than a share of the face's noise (here: a blank strip with almost no
    # noise) is not matched; textured windows are.
    rng = np.random.default_rng(3)
    fixed = (np.kron(rng.standard_normal((32, 32)), np.ones((8, 8))) * 30 + 128).astype(np.float32)
    fixed += rng.normal(0, 4, fixed.shape).astype(np.float32)
    fixed[:, :64] = 128.0 + rng.normal(0, 0.05, (256, 64)).astype(np.float32)  # blank strip
    moving = np.roll(fixed, shift=(3, 3), axis=(0, 1))
    kw = {"grid": 6, "half": 24, "search": 10, "min_peakiness": -1e9}  # the texture test alone
    src = block_match(fixed, moving, **kw)[0]
    assert len(src) > 0 and src[:, 0].min() >= 64 - 24  # no window inside the strip
    assert block_match(fixed, moving, min_texture=0.0, **kw)[0][:, 0].min() < 64 - 24


def test_face_noise_ignores_padding_and_scales_with_the_grey_values():
    from pandorica.stitch.match import face_noise

    rng = np.random.default_rng(4)
    face = rng.normal(100, 10, (200, 200)).astype(np.float32)
    padded = face.copy()
    padded[:, 150:] = 0.0
    n = face_noise(face)
    assert n > 0 and face_noise(padded) == pytest.approx(n, rel=0.1)
    assert face_noise(face * 3.0) == pytest.approx(3.0 * n, rel=1e-3)
    assert face_noise(np.zeros((50, 50), np.float32)) == 0.0


def test_mt_mask_excludes_matches():
    rng = np.random.default_rng(1)
    fixed = rng.random((256, 256)).astype(np.float32) * 100
    moving = np.roll(fixed, shift=(3, 3), axis=(0, 1))
    full = np.zeros((256, 256), bool)  # no MTs -> matches allowed
    masked = np.ones((256, 256), bool)  # all MT -> everything excluded
    n_open = len(block_match(fixed, moving, full, grid=6, half=24, search=10)[0])
    n_blocked = len(block_match(fixed, moving, masked, grid=6, half=24, search=10)[0])
    assert n_open > 0 and n_blocked == 0


def test_sum_warp_adds_displacements():
    a = _MockWarp(lambda u: np.full_like(u, 3.0))
    b = _MockWarp(lambda u: np.full_like(u, 4.0))
    s = st._SumWarp([a, b, None, _MockWarp(None, accepted=False)])
    assert s.accepted
    assert np.allclose(s.displacement(np.zeros((2, 2))), 7.0)
    assert not st._SumWarp([]).accepted


def test_export_graph_only(tmp_path):
    c = np.array([[0, 1.0, 2.0, 0.0], [0, 5.0, 6.0, 1.0]])
    ds = io.Dataset(
        folder=str(tmp_path),
        sections=[
            io.Section("s0", 0, None, None, c.copy()),
            io.Section("s1", 1, None, None, c.copy()),
        ],
    )
    poses = [IDENTITY, IDENTITY]
    written = st.export_stitched(ds, poses, str(tmp_path / "out"), write_volume=False)
    assert "volume" not in written
    assert os.path.isfile(written["graph"])


def test_rows_of_an_interface_without_a_join_decision():
    # A failed interface and one without a warp carry no fitted values: the rows say so.
    c = np.column_stack([np.zeros(4), np.zeros(4), np.zeros(4), np.linspace(0.0, 300.0, 4)])
    ds = io.Dataset(".", [io.Section(f"s{i}", i, None, None, c.copy()) for i in range(3)])
    ifaces = [core._failed_interface("too few matches"), core._warpless_interface(IDENTITY)]
    base = core.StitchResult(poses=[make_pose()] * 3, interfaces=ifaces, accepted=False)
    res = SerialStitchResult(
        poses=base.poses, base=base, hybrid=HybridCoarseResult(angles=[0.0, 0.0], records=[])
    )
    rows = st.interface_rows(res, ds)
    assert all(np.isnan(r["along_ratio"]) and np.isnan(r["depth_slope"]) for r in rows)
    assert f"{rows[0]['depth_slope']:.2f}" == "nan"  # as the joints line prints it


# --------------------------------------------------------------------------- #
# real-data path (skipped if the example dataset is absent)
# --------------------------------------------------------------------------- #
_DATA = os.environ.get("PANDORICA_TEST_DATA", "")


@pytest.mark.skipif(not os.path.isdir(_DATA), reason="example dataset not present")
def test_real_dataset_load_run_rows():
    ds = io.load_dataset(_DATA)
    assert len(ds) >= 2
    coords = ds.coords_list()
    res_c = stitch_sections(coords)
    assert len(res_c.poses) == len(ds)
    rows = st.interface_rows(res_c, ds)
    assert len(rows) == len(ds) - 1
    assert {"interface", "hybrid_deg", "qc_ok"} <= set(rows[0])


def test_rows_carry_the_decision_rounds_of_each_interface_and_why_they_ended():
    c = np.column_stack([np.zeros(4), np.zeros(4), np.zeros(4), np.linspace(0.0, 300.0, 4)])
    ds = io.Dataset(".", [io.Section(f"s{i}", i, None, None, c.copy()) for i in range(3)])
    decided = core._warpless_interface(IDENTITY)
    decided.confidence.update(join_rounds=4, join_stop="repeat")
    ifaces = [decided, core._failed_interface("too few matches")]  # the second: no decision
    base = core.StitchResult(poses=[make_pose()] * 3, interfaces=ifaces, accepted=False)
    res = SerialStitchResult(
        poses=base.poses, base=base, hybrid=HybridCoarseResult(angles=[0.0, 0.0], records=[])
    )
    rows = st.interface_rows(res, ds)
    assert [(r["join_rounds"], r["join_stop"]) for r in rows] == [(4, "repeat"), (0, "")]
