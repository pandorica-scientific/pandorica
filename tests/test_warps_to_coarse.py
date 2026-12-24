# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Tests for ``core.register_warps_to_coarse`` — the *fine* half of the coarse→fine
pipeline — and for the steps around it: the pose rescue, the scale check, the join
decision's rounds and the graph-only path's warp.

The contract of the fine half, which encodes the architecture decision:

  * the supplied image-coarse pose chain passes through **unchanged** — the global
    pose is the image coarse, never re-fit from MT correspondences;
  * with a perfectly coarse-aligned stack the MT residual warp is ~zero;
  * a planted **spatially-varying** residual is absorbed by the **warp**, while the
    poses stay exactly the coarse poses (the deformation does NOT leak into a global
    transform — this is the whole reason MT-global-affine was reverted);
  * an MT-free interface is **pose-accepted** with no warp (image-fill covers it),
    not failed.
"""

from dataclasses import replace

import numpy as np
import pytest

from pandorica.stitch import geometry as geo
from pandorica.stitch.matching.mt_endpoints import face_endpoints
from tests.ends import ends
from pandorica.stitch.pipeline import core
from pandorica.stitch.pipeline.stitcher import stitch_sections
from pandorica.stitch.transform.diagnostics import FieldCertificate
from pandorica.stitch.transform.solver import (
    IDENTITY,
    apply_pose,
    invert_pose,
    compose_poses,
    make_pose,
    pose_from_matrix,
    linear_part,
)
from pandorica.stitch.transform import warp as wp
from pandorica.stitch.transform.warp import GuardedWarp, WarpSettings
from pandorica.stitch.matching import matcher as mt
from pandorica.stitch.matching.matcher import MatchResult, MatchSettings

_STEP = make_pose(0.5, 6.0, -3.0, 1.0)


def _coarse_chain(n_sections):
    gt = [IDENTITY]
    for _ in range(n_sections - 1):
        gt.append(compose_poses(gt[-1], _STEP))
    return gt


def _stack(gt, m=14, seed=0, residual=None, spread=(40.0, 40.0)):
    """Section graphs whose cross-gap endpoints correspond under ``gt``.

    ``residual(glob)->[M,2]`` (optional) is a smooth spatially-varying field added
    to the **moving** crossing points before they are mapped into the next
    section's local frame — so after the coarse pose aligns the gap, that field is
    exactly the leftover the fine warp must capture.

    ``spread`` is the half-extent of the crossing-point cloud per axis; a wide
    (asymmetric) cloud makes a *wrong* rotation genuinely collapse the cross-gap
    match (a square cloud is ~symmetric under 90° and self-matches spuriously).
    """
    rng = np.random.default_rng(seed)
    n = len(gt)
    rows = [[] for _ in range(n)]
    next_id = [0]

    def add_vertical(sec, xy, z0, z1):
        for z in np.linspace(z0, z1, 6):
            rows[sec].append([next_id[0], xy[0], xy[1], z])
        next_id[0] += 1

    for k in range(n - 1):
        glob = rng.uniform([-spread[0], -spread[1]], [spread[0], spread[1]], size=(m, 2))
        glob_mov = glob if residual is None else glob + residual(glob)
        loc_k = apply_pose(invert_pose(gt[k]), glob)  # ref: sec k top (high-z)
        loc_k1 = apply_pose(invert_pose(gt[k + 1]), glob_mov)  # mov: sec k+1 bot (low-z)
        for xy in loc_k:
            add_vertical(k, xy, 1500.0, 3000.0)
        for xy in loc_k1:
            add_vertical(k + 1, xy, 0.0, 1500.0)
    return [np.array(r, dtype=float) for r in rows]


def _poses_match(got, want):
    for p, g in zip(got, want, strict=True):
        for key in ("Angle", "Tx", "Ty", "Scale"):
            assert getattr(p, key.lower()) == pytest.approx(getattr(g, key.lower()), abs=1e-9), key


def _ref_xy(coords_k):
    return face_endpoints(coords_k, "top").xy


# --------------------------------------------------------------------------- #
# passthrough + zero residual on a perfectly coarse-aligned stack
# --------------------------------------------------------------------------- #
def test_passthrough_and_zero_residual_on_clean_stack():
    gt = _coarse_chain(4)
    coords = _stack(gt, m=16, seed=1)
    res = core.register_warps_to_coarse(coords, gt)

    assert len(res.poses) == len(gt)
    _poses_match(res.poses, gt)  # the coarse pose chain is untouched
    assert res.accepted
    for k, iface in enumerate(res.interfaces):
        assert iface.warp.accepted
        # nothing left for the warp once the coarse pose aligns the gap
        disp = iface.warp.displacement(_ref_xy(coords[k]))
        assert np.abs(disp).max() < 1.0
    # Each interface reports its decision rounds: on a clean stack the second decision repeats
    # the first, so the loop ends there.
    assert [iface.confidence["join_rounds"] for iface in res.interfaces] == [2, 2, 2]
    assert [iface.confidence["join_stop"] for iface in res.interfaces] == ["repeat"] * 3


# --------------------------------------------------------------------------- #
# a spatially-varying residual lands in the WARP, not the pose
# --------------------------------------------------------------------------- #
def test_spatially_varying_residual_goes_to_warp_not_pose():
    gt = _coarse_chain(3)

    def field(glob):  # smooth, ~±5 units, well within the match gate
        return 5.0 * np.column_stack([np.sin(glob[:, 1] / 40.0), np.cos(glob[:, 0] / 40.0)])

    coords = _stack(gt, m=20, seed=2, residual=field)
    res = core.register_warps_to_coarse(coords, gt)

    # KEY: the deformation did NOT leak into a global transform.
    _poses_match(res.poses, gt)
    assert res.accepted
    for k, iface in enumerate(res.interfaces):
        assert iface.warp.accepted
        disp = iface.warp.displacement(_ref_xy(coords[k]))
        # the warp captured a real, non-trivial field (vs <1.0 on the clean stack)
        assert np.abs(disp).max() > 2.0


# --------------------------------------------------------------------------- #
# the warp bootstrap recovers pairs a single rigid-frame match drops
# --------------------------------------------------------------------------- #
def test_bootstrap_recovers_pairs_a_single_match_drops():
    # A residual large enough (a few ρ) that the matcher's rigid-residual gate drops
    # the displaced-but-correct pairs on a single match — the exact failure the
    # bootstrap targets. Iteratively pre-warping the moving endpoints pulls those
    # partners back inside the (unchanged) gate, so the converged match fraction
    # clears the first-pass one, the warp stays accepted, and the pose never leaves
    # the coarse chain. ``match_fraction_single`` is the un-bootstrapped first pass.
    gt = _coarse_chain(2)

    def field(glob):  # smooth, several ρ in amplitude
        return 34.0 * np.column_stack([np.sin(glob[:, 1] / 80.0), np.cos(glob[:, 0] / 80.0)])

    coords = _stack(gt, m=45, seed=5, residual=field, spread=(60.0, 60.0))
    res = core.register_warps_to_coarse(coords, gt)

    _poses_match(res.poses, gt)  # pose stays the coarse chain
    conf = res.interfaces[0].confidence
    single = conf["match_fraction_single"]
    final = conf["match_fraction"]
    assert single < 0.9  # a single match really dropped pairs
    assert final >= single + 0.1  # the bootstrap recovered a real chunk
    assert res.interfaces[0].warp.accepted


# --------------------------------------------------------------------------- #
# an MT-free interface is pose-accepted (image-fill covers it), not failed
# --------------------------------------------------------------------------- #
def test_mt_free_interface_is_pose_accepted_not_failed():
    gt = _coarse_chain(2)
    ref = _stack(gt, m=12, seed=3)[0]  # section 0 keeps its MTs
    coords = [ref, np.empty((0, 4), dtype=float)]  # section 1 has no MTs at all
    res = core.register_warps_to_coarse(coords, gt)

    _poses_match(res.poses, gt)  # pose still comes from the image coarse
    assert res.accepted  # not a failure
    iface = res.interfaces[0]
    assert iface.qc.accepted  # the interface is pose-accepted...
    assert not iface.warp.accepted  # ...with no MT residual warp
    assert iface.warp.displacement(np.zeros((3, 2))).shape == (3, 2)  # safe to call


# --------------------------------------------------------------------------- #
# Pose rescue: when the image coarse rotation fails, the dense MTs fix it
# --------------------------------------------------------------------------- #
def test_rescue_corrects_a_wrong_coarse_rotation():
    # The MTs correspond at the TRUE rotation, but the coarse pose of section 1 is
    # spun 90° wrong (the sec01->sec02 failure). We inject the match collapse the
    # real bundles show (a dense *synthetic* cloud finds ~30% spurious partners under
    # any rotation, which is a fixture limitation, not the rescue's); the part under
    # test is the rescue's own MT rotation search, which runs on the true coords.
    gt = _coarse_chain(2)
    coords = _stack(gt, m=40, seed=7)  # vertical fibres -> confident MT search
    bad = [gt[0], compose_poses(gt[1], make_pose(90.0))]

    fixed, rescues = core.rescue_coarse_poses(
        coords,
        bad,
        [0.0],
        joined_fractions=[0.0],
        match_gate=0.3,
        search_kwargs={"use_cpd": True},
    )
    assert len(rescues) == 1 and rescues[0].k == 0 and rescues[0].source == "MT"
    # the stack is isotropic: the rescue must NOT invent anisotropy (gate safety)
    assert rescues[0].aniso is None
    # the MTs re-estimate the true relative rotation, not the 90°-off image guess
    assert abs(fixed[1].angle - gt[1].angle) < 5.0
    # and the corrected pose actually matches the MTs
    base = core.register_warps_to_coarse(coords, fixed)
    assert base.interfaces[0].qc.match_fraction >= 0.3


def test_stitch_sections_runs_rescue_path_clean():
    # Wiring: the coarse_poses path executes the rescue stage and, on a healthy
    # stack, rescues nothing and leaves the poses untouched.
    gt = _coarse_chain(3)
    coords = _stack(gt, m=30, seed=8)
    res = stitch_sections(coords, coarse_poses=gt)
    assert isinstance(res.rescues, list) and res.rescues == []
    _poses_match(res.poses, gt)


def test_single_interface_slice_matches_full_pass():
    # The incremental re-warp reuses pass-1 interfaces and recomputes ONLY the
    # rescued/gated ones from a 2-section SLICE. That reuse is correct only if a slice
    # reproduces the full pass's interface for the same index — assert the invariant.
    gt = _coarse_chain(4)

    def field(glob):
        return 5.0 * np.column_stack([np.sin(glob[:, 1] / 40.0), np.cos(glob[:, 0] / 40.0)])

    coords = _stack(gt, m=20, seed=2, residual=field)
    full = core.register_warps_to_coarse(coords, gt)

    for k in range(len(gt) - 1):
        sliced = core.register_warps_to_coarse(coords[k : k + 2], gt[k : k + 2])
        assert len(sliced.interfaces) == 1
        fi, si = full.interfaces[k], sliced.interfaces[0]
        assert si.warp.accepted == fi.warp.accepted
        assert {(int(a), int(b)) for a, b, _ in si.id_pairs} == {
            (int(a), int(b)) for a, b, _ in fi.id_pairs
        }
        pts = _ref_xy(coords[k])
        np.testing.assert_allclose(si.warp.displacement(pts), fi.warp.displacement(pts), atol=1e-9)


def test_incremental_rewarp_equals_full_repass_after_correction():
    # Drive stitch_sections through a real scale-gate/rescue correction so the
    # incremental re-warp block runs, then assert the spliced interfaces equal a FULL
    # re-warp over the final corrected chain (the pre-optimization behavior), field for
    # field — so reusing the unchanged interfaces from pass 1 changed nothing.
    gt = _coarse_chain(4)
    coords = _stack(gt, m=45, seed=5, spread=(60.0, 60.0))
    # An overfit anisotropic scale on section 2, far-centered, that the MTs reject.
    R, t = linear_part(gt[2]), np.array([gt[2].tx, gt[2].ty])
    S, c0 = np.diag([1.16, 0.97]), np.array([5000.0, 0.0])
    bad2 = pose_from_matrix(R @ S, R @ ((np.eye(2) - S) @ c0) + t)
    bad = [gt[0], gt[1], bad2, gt[3]]

    res = stitch_sections(coords, coarse_poses=bad)
    assert res.scale_gates or res.rescues  # a correction fired -> incremental block ran

    full = core.register_warps_to_coarse(coords, res.poses)
    assert len(full.interfaces) == len(res.base.interfaces)
    g = np.linspace(-50, 50, 12)
    XY = np.column_stack([np.repeat(g, 12), np.tile(g, 12)])
    for fi, si in zip(full.interfaces, res.base.interfaces, strict=True):
        assert si.warp.accepted == fi.warp.accepted
        np.testing.assert_allclose(si.warp.displacement(XY), fi.warp.displacement(XY), atol=1e-4)


# --------------------------------------------------------------------------- #
# scale-gate: drop an overfit image scale the MTs reject (rotation-only matches better)
# --------------------------------------------------------------------------- #
def test_scale_gate_drops_an_overfit_image_scale():
    # The MTs correspond under a RIGID gt (rotation + shift). The image coarse pose for
    # section 1 carries an extra anisotropic over-stretch (det ~1.12) the MTs reject:
    # rotation-only then matches better, so the gate must drop the scale and re-accumulate
    # the chain back to ~rotation-only. This is the sec12->sec13 failure in miniature.
    gt = _coarse_chain(2)
    coords = _stack(gt, m=45, seed=5, spread=(60.0, 60.0))
    # An anisotropic scale about a center FAR from the cloud (as on real data, where the
    # section centre is tens of thousands of Å from the origin): it both stretches AND
    # mis-maps the whole cloud, collapsing the match — exactly what the MTs reject.
    R1, t1 = linear_part(gt[1]), np.array([gt[1].tx, gt[1].ty])
    S, c0 = np.diag([1.16, 0.97]), np.array([5000.0, 0.0])  # det(S) ~1.125
    bad = pose_from_matrix(R1 @ S, R1 @ ((np.eye(2) - S) @ c0) + t1)

    new_poses, gated = core.gate_coarse_scale(coords, [gt[0], bad])

    assert len(gated) == 1 and gated[0][0] == 0
    assert gated[0][3] > gated[0][2]  # rot-only beat the full scale
    rel = compose_poses(invert_pose(new_poses[0]), new_poses[1])
    sv = np.linalg.svd(linear_part(rel), compute_uv=False)
    assert max(abs(sv[0] - 1.0), abs(sv[1] - 1.0)) < 0.05  # scale dropped


def test_scale_gate_keeps_a_genuine_aniso():
    # The MTs correspond under a genuine ANISO gt, so the full pose (with that scale)
    # matches best — the gate must NOT drop it (the knife-compression case that HELPS).
    L = np.diag([1.12, 0.96]) @ linear_part(make_pose(0.6))
    gt = [IDENTITY, pose_from_matrix(L, np.array([6.0, -3.0]))]
    coords = _stack(gt, m=45, seed=6, spread=(60.0, 60.0))

    new_poses, gated = core.gate_coarse_scale(coords, gt)

    assert gated == []  # genuine aniso kept
    _poses_match(new_poses, gt)  # poses untouched


def _turned_by_a_stretch(stretch=(1.09, 0.92), turn=3.7):
    """Two sections in Å, µm apart, that match under the image step's rotation and shift
    (``plain``), and the pose it committed: with a stretch the sections do not have, which also
    turned it. Returns the graphs, the committed chain and ``plain``."""
    plain = make_pose(2.8, 6000.0, -7000.0)
    coords = _stack([IDENTITY, plain], m=200, seed=3, spread=(40000.0, 30000.0))
    L = linear_part(make_pose(turn)) @ linear_part(plain) @ np.diag(stretch)
    return coords, [IDENTITY, pose_from_matrix(L, np.array([plain.tx, plain.ty]))], plain


def test_scale_gate_compares_with_the_image_s_own_rotation_and_shift():
    # The stretch's fit turned the pose too, so rotation alone at the turned angle, without the
    # shift, matches no better and the wrong stretch stayed. The pose the image step had before
    # the stretch does. The cut is joined well above the rescue's limit with the wrong stretch:
    # this check is the only one that sees it.
    coords, bad, plain = _turned_by_a_stretch()
    joined = core.register_warps_to_coarse(coords, bad).interfaces[0].qc.match_fraction
    assert joined > 0.5
    assert core.gate_coarse_scale(coords, bad)[1] == []
    new_poses, gated = core.gate_coarse_scale(coords, bad, plain_rels=[plain])
    ((k, _det, full, without),) = gated
    assert k == 0 and without >= 0.9 > full + 0.1
    _poses_match(new_poses, [IDENTITY, plain])
    # A cut without a plain pose is checked as before.
    assert core.gate_coarse_scale(coords, bad, plain_rels=[None])[1] == []


def test_scale_gate_keeps_a_genuine_aniso_over_the_plain_pose():
    real = pose_from_matrix(
        linear_part(make_pose(2.8)) @ np.diag([1.12, 0.90]), np.array([6000.0, -7000.0])
    )
    coords = _stack([IDENTITY, real], m=80, seed=3, spread=(20000.0, 12000.0))
    plain = make_pose(2.8, 6000.0, -7000.0)
    new_poses, gated = core.gate_coarse_scale(coords, [IDENTITY, real], plain_rels=[plain])
    assert gated == []
    _poses_match(new_poses, [IDENTITY, real])


def test_a_dropped_stretch_leaves_nothing_for_the_rescue():
    # A stretch bad enough for the rescue to step in, which would search a new rotation and
    # find one a degree off. The stretch check runs first: the plain pose joins the cut, and
    # the rescue has no reason to try it.
    coords, bad, plain = _turned_by_a_stretch(stretch=(1.2, 0.85), turn=9.0)
    # A caller that does not know the plain pose: the rescue goes first, as the check could only
    # turn the ends in place by the stretched pose's angle, and keep it wrong.
    alone = stitch_sections(coords, coarse_poses=bad, **_RUN_WARP)
    assert alone.rescues and alone.scale_gates == []
    assert abs(alone.poses[1].angle - plain.angle) < 1.5  # the search's own step
    result = stitch_sections(coords, coarse_poses=bad, plain_rels=[plain], **_RUN_WARP)
    assert [g[0] for g in result.scale_gates] == [0] and result.rescues == []
    assert result.base.interfaces[0].qc.chainable
    _poses_match(result.poses, [IDENTITY, plain])


# The command line's warp settings, which differ from the library defaults.
_RUN_WARP = {"warp_omega_max": 0.3, "warp_tangent_weight": 0.4, "cut_vertical_jog_rho": 1.5}


def _search_score(result) -> float:
    return result.interfaces[0].confidence["match_fraction_search"]


def test_the_scale_check_scores_with_the_main_pass_s_warp():
    # On this wavy stack the rotation-only score depends on the warp (1.0 with the defaults,
    # about 0.8 with the run's settings), so the scores show which warp the check used.
    coords, bad = _overfit_stretch(residual=_wavy, seed=6)
    first = core.register_warps_to_coarse(coords, bad, **_RUN_WARP)
    fixed, gated = core.gate_coarse_scale(coords, list(bad), **_RUN_WARP)
    fixed_reusing, gated_reusing = core.gate_coarse_scale(
        coords, list(bad), full_match_fractions=[_search_score(first)], **_RUN_WARP
    )
    rotation_only = core.register_warps_to_coarse(coords, fixed, **_RUN_WARP)

    ((_k, _det, full_score, rotation_score),) = gated
    assert full_score == _search_score(first)
    assert rotation_score == _search_score(rotation_only)
    assert rotation_score != _search_score(core.register_warps_to_coarse(coords, fixed))
    assert gated_reusing == gated  # the reused score is the one it would compute
    _poses_match(fixed_reusing, fixed)  # and the corrected chain the same


def _overfit_stretch(residual=None, seed=5):
    """Two sections that match under a rigid pose, and an image pose with a stretch on top."""
    gt = _coarse_chain(2)
    coords = _stack(gt, m=45, seed=seed, residual=residual, spread=(60.0, 60.0))
    R, t = linear_part(gt[1]), np.array([gt[1].tx, gt[1].ty])
    S, c0 = np.diag([1.16, 0.97]), np.array([5000.0, 0.0])
    return coords, [gt[0], pose_from_matrix(R @ S, R @ ((np.eye(2) - S) @ c0) + t)]


def _spun_with_a_stretch():
    """Two sections with a real stretch, the image rotation 90° off."""
    L = np.diag([1.12, 0.96]) @ linear_part(make_pose(0.6))
    gt = [IDENTITY, pose_from_matrix(L, np.array([6.0, -3.0]))]
    return _stack(gt, m=45, seed=6, spread=(60.0, 60.0)), [
        gt[0],
        compose_poses(gt[1], make_pose(90.0)),
    ]


def _real_stretch():
    """Two sections that match under a pose with a real stretch (the scale check keeps it)."""
    L = np.diag([1.12, 0.96]) @ linear_part(make_pose(0.6))
    gt = [IDENTITY, pose_from_matrix(L, np.array([6.0, -3.0]))]
    return _stack(gt, m=45, seed=6, spread=(60.0, 60.0)), gt


@pytest.mark.parametrize(
    "stage", ["stitch with a rescue", "stitch with a stretch", "rescue", "scale check"]
)
def test_every_warp_uses_the_run_s_settings(monkeypatch, stage):
    # The rescue and the scale check judge a pose by warping with it; they warp as the main
    # pass and the re-warp do, with the run's settings.
    seen = set()
    real = core._warp_cut

    def spy(ref_eps, mov_eps, rel, cut):
        seen.add((cut.warp, cut.cut_vertical_jog_rho))
        return real(ref_eps, mov_eps, rel, cut)

    monkeypatch.setattr(core, "_warp_cut", spy)
    if stage == "stitch with a rescue":
        coords, _gt, bad = _shifted_in_angstrom()  # a pose µm off: the stitch rescues it
        assert stitch_sections(coords, coarse_poses=bad, workers=1, **_RUN_WARP).rescues
    elif stage == "stitch with a stretch":
        # The scale check scores rotation alone with a fresh warp, and keeps the stretch.
        coords, poses = _real_stretch()
        result = stitch_sections(coords, coarse_poses=poses, workers=1, **_RUN_WARP)
        assert not result.rescues and not result.scale_gates
    elif stage == "rescue":
        coords, bad = _spun_with_a_stretch()
        _, rescues = core.rescue_coarse_poses(
            coords,
            bad,
            [0.0],
            joined_fractions=[0.0],
            match_gate=0.3,
            search_kwargs={"use_cpd": True},
            **_RUN_WARP,
        )
        assert rescues
    else:
        coords, bad = _overfit_stretch()
        assert core.gate_coarse_scale(coords, bad, **_RUN_WARP)[1]
    assert seen == {(WarpSettings(omega_max=0.3, tangent_weight=0.4), 1.5)}


def test_rescue_recovers_anisotropy_when_image_failed():
    # Image coarse failed (section 1 spun 90° wrong) AND the dense MTs correspond under a
    # genuine ANISOTROPIC gt. The rescue must recover BOTH the rotation and the anisotropy,
    # so the gap a rigid-only rescue would leave is closed in the COARSE pose.
    L = np.diag([1.12, 0.96]) @ linear_part(make_pose(0.6))
    gt = [IDENTITY, pose_from_matrix(L, np.array([6.0, -3.0]))]
    coords = _stack(gt, m=45, seed=6, spread=(60.0, 60.0))
    bad = [gt[0], compose_poses(gt[1], make_pose(90.0))]

    fixed, rescues = core.rescue_coarse_poses(
        coords,
        bad,
        [0.0],
        joined_fractions=[0.0],
        match_gate=0.3,
        search_kwargs={"use_cpd": True},
    )
    assert len(rescues) == 1
    aniso = rescues[0].aniso
    assert aniso is not None  # anisotropy was recovered
    assert aniso[0] / aniso[1] > 1.08  # ~the planted 1.12/0.96 = 1.17
    sv = np.linalg.svd(
        linear_part(compose_poses(invert_pose(fixed[0]), fixed[1])), compute_uv=False
    )
    assert sv[0] / sv[1] > 1.08  # the corrected pose carries the aniso


# --------------------------------------------------------------------------- #
# Pose rescue: the shift vote and its rules
# --------------------------------------------------------------------------- #
def _shifted_in_angstrom(seed=3):
    """Two sections in Å whose image pose has the right rotation but a shift µm off."""
    gt = [IDENTITY, make_pose(0.5, 600.0, -300.0)]
    coords = _stack(gt, m=60, seed=seed, spread=(20000.0, 12000.0))
    return coords, gt, [gt[0], compose_poses(gt[1], make_pose(0.0, 9000.0, -6000.0))]


def test_shift_vote_finds_a_planted_shift():
    rng = np.random.default_rng(0)
    ref = rng.uniform(-10000.0, 10000.0, size=(80, 2))
    shift = np.array([3040.0, -2060.0])  # inside a bin, away from its edges
    got, ratio = core._shift_vote(ref, ref - shift)
    # The peak's 3 x 3 block holds the votes' bin, so the shift is within a bin and a half: the
    # tie between blocks falls to the other ends' scattered votes.
    assert np.all(np.abs(got - shift) <= 1.5 * core._VOTE_BIN_A)
    assert ratio >= core._VOTE_MIN_PEAK


def test_shift_vote_is_not_pulled_to_one_side():
    # Tight offsets all fall in one bin, so the nine 3x3 sums around it tie: the shift must
    # still come out at the votes, not at the neighbour bin a tie-break happens to pick.
    rng = np.random.default_rng(1)
    errors = []
    for _ in range(40):
        ref = rng.uniform(-10000.0, 10000.0, size=(40, 2))
        shift = rng.uniform(-3000.0, 3000.0, 2)
        got, _ = core._shift_vote(ref, ref - shift + rng.normal(0.0, 5.0, ref.shape))
        errors.append(got - shift)
    errors = np.array(errors)
    assert np.abs(errors).max() <= core._VOTE_BIN_A / 2 + 20.0
    assert np.all(np.abs(errors.mean(axis=0)) < 15.0)


def test_shift_vote_needs_enough_offsets():
    ref = np.array([[0.0, 0.0], [500.0, 0.0], [0.0, 500.0]])
    assert core._shift_vote(ref, ref + 50.0) == (None, 0.0)


def test_shift_vote_flat_offsets_have_no_peak():
    # One offset in every bin of the disc: nothing stands out (ratio 1, under the 3x needed).
    g = np.arange(-14000.0, 14000.0, core._VOTE_BIN_A) + core._VOTE_BIN_A / 2
    mov = np.array([(x, y) for x in g for y in g])
    _, ratio = core._shift_vote(np.zeros((1, 2)), mov)
    assert ratio < core._VOTE_MIN_PEAK


def test_shift_vote_background_is_at_least_one():
    # Ten offsets in one bin and nothing else: the median is 0, the background 1. (The 3 x 3
    # sums tie around a lone bin; the first in row order is taken, within one bin.)
    shift, ratio = core._shift_vote(np.zeros((1, 2)), np.full((10, 2), -2050.0))
    assert ratio == 10.0 and np.all(np.abs(shift - 2050.0) <= core._VOTE_BIN_A)


def test_shift_vote_does_not_wrap_around_the_edge():
    # 6 offsets in the last bin and 5 in the first: wrapped, both would sum to 11 and the first
    # bin would win; unwrapped, the last bin's 6 win.
    mov = np.array([[-14960.0, 0.0]] * 6 + [[14960.0, 0.0]] * 5)
    shift, ratio = core._shift_vote(np.zeros((1, 2)), mov)
    assert shift[0] > 14000.0 and ratio == 6.0


def test_rescue_moves_the_image_shift_by_the_vote(monkeypatch):
    # The rotation search finds nothing (as on a face where it locks onto a decoy); the image
    # rotation is right and only its shift is far off: the vote puts the ends back.
    coords, gt, bad = _shifted_in_angstrom()
    monkeypatch.setattr(core, "_rescue_relative", lambda *a, **k: None)
    fixed, rescues = core.rescue_coarse_poses(
        coords, bad, [0.0], joined_fractions=[0.0], search_kwargs={"use_cpd": True}
    )
    assert len(rescues) == 1
    r = rescues[0]
    assert r.source == "image + shift" and r.shift is not None
    assert r.new_match >= 0.9 and r.image_match == 0.0
    rel = compose_poses(invert_pose(fixed[0]), fixed[1])
    assert np.hypot(rel.tx - gt[1].tx, rel.ty - gt[1].ty) < 2 * core._VOTE_BIN_A
    assert rel.angle == pytest.approx(bad[1].angle)


def test_rescue_tries_a_cut_whose_joins_failed():
    # The single pass matched well but the decided joins collapsed: the cut is tried.
    coords, _gt, bad = _shifted_in_angstrom()
    _, rescues = core.rescue_coarse_poses(
        coords, bad, [0.9], joined_fractions=[0.0], search_kwargs={"use_cpd": True}
    )
    assert [r.k for r in rescues] == [0]


def test_rescue_tries_a_cut_the_image_step_guessed():
    # Where too few image patches agreed, the image pose is a guess, and a wrong one need not
    # collapse the match (an evenly spread stack decided half its ends as joins 78° off): the cut
    # is tried whatever its match, and the microtubules' pose adopted by the usual rule.
    gt = _coarse_chain(2)
    coords = _stack(gt, m=40, seed=7)
    bad = [gt[0], compose_poses(gt[1], make_pose(90.0))]
    kw = {"joined_fractions": [0.5], "match_gate": 0.3, "search_kwargs": {"use_cpd": True}}
    _, rescues = core.rescue_coarse_poses(coords, bad, [0.6], **kw)
    assert rescues == []  # above the gate: not tried
    fixed, rescues = core.rescue_coarse_poses(coords, bad, [0.6], also_try=[0], **kw)
    assert [r.k for r in rescues] == [0] and rescues[0].source == "MT"
    assert abs(fixed[1].angle - gt[1].angle) < 5.0
    # a good image pose tried the same way is kept: nothing beats it by the margin
    _, rescues = core.rescue_coarse_poses(
        coords, gt, [1.0], also_try=[0], **kw | {"joined_fractions": [1.0]}
    )
    assert rescues == []


def _trial(monkeypatch, image_joined, mt_joined, mt_joins, vote_joined, vote_joins):
    """``_rescue_cut`` with the microtubule fit and the vote's warp replaced by these scores:
    the vote always moves the image pose by 2 µm."""
    coords, _, bad = _shifted_in_angstrom()
    rel = compose_poses(invert_pose(bad[0]), bad[1])
    fit = core.RescueFit(rel, None, mt_joined, mt_joins)
    monkeypatch.setattr(core, "_rescue_relative", lambda *a, **k: fit)
    calls = iter([(np.array([20000.0, 0.0]), 9.0), (None, 0.0)])
    monkeypatch.setattr(core, "_shift_vote", lambda *a: next(calls))

    class _It:
        qc = type("Q", (), {"match_fraction": vote_joined})()
        id_pairs = [(0, 0, 0.0)] * vote_joins

    monkeypatch.setattr(core, "_warp_cut", lambda *a: _It())
    ref = face_endpoints(coords[0], "top", with_trace=True)
    mov = face_endpoints(coords[1], "bottom", with_trace=True)
    return core._rescue_cut(ref, mov, rel, image_joined, None, core.CutSettings())


@pytest.mark.parametrize(
    "scores, adopted",
    [
        ((0.0, 0.30, 12, 0.0, 0), "MT"),
        ((0.0, 0.09, 12, 0.0, 0), None),  # under the 0.10 margin over the image pose
        ((0.0, 0.40, 3, 0.0, 0), None),  # 3 joins: under the 4 needed
        ((0.0, 0.0, 0, 0.40, 12), "image + shift"),
        ((0.30, 0.0, 0, 0.33, 12), None),  # the vote beats its base by 0.03, not 0.05
        ((0.0, 0.40, 12, 0.40, 12), "MT"),  # a tie: the earlier candidate
        ((0.2, 0.3, 4, 0.0, 0), "MT"),  # exactly the margin (0.2 + 0.1 rounds above 0.3)
    ],
)
def test_rescue_adoption_rules(monkeypatch, scores, adopted):
    trial = _trial(monkeypatch, *scores)
    assert (trial.adopt[0] if trial.adopt else None) == adopted


def test_rescue_falls_back_to_the_seed(monkeypatch):
    # The rigid fit finds too few matches: the search's seed itself is the candidate, scored by
    # its decided joins.
    coords, _, _ = _shifted_in_angstrom()
    monkeypatch.setattr(core, "_evaluate_seed", lambda *a, **k: None)
    ref = face_endpoints(coords[0], "top", with_trace=True)
    mov = face_endpoints(coords[1], "bottom", with_trace=True)
    cut = core.CutSettings()
    fit = core._rescue_relative(ref, mov, {"use_cpd": True}, cut)
    seed = core._centroid_rotation_seed(
        core.global_rotation_search(ref, mov, core.geo.endpoint_rho(ref), use_cpd=True).angle,
        mov,
    )
    it = core._warp_cut(ref, mov, seed, cut)
    assert fit.rel == seed and fit.aniso is None
    assert (fit.joined, fit.joins) == (float(it.qc.match_fraction), len(it.id_pairs))


def test_cut_vertical_jog_drops_only_vertical_local_outlier():
    # 16 pairs on a grid sharing a smooth coarse displacement, EXCEPT one NEAR-VERTICAL pair
    # whose displacement deviates from its neighbourhood -> a local outlier -> cut. A shallow
    # outlier (reliable tangent) is left for the direction-based split; a true pair in a
    # uniformly-displaced (deformed) field is NOT cut (it agrees with its neighbours).
    pos = np.array([[x, y] for x in range(4) for y in range(4)], float) * 3.0
    shallow, vert = [1.0, 0.0], [0.05, 0.05]
    out_pos = 5
    id_pairs = [(i, i, 0.1) for i in range(16)]

    dirs = np.tile(shallow, (16, 1))
    dirs[out_pos] = vert
    disp = np.tile([1.0, 0.0], (16, 1))
    disp[out_pos] = [1.0, 6.0]  # deviates ~6ρ
    out = core._cut_vertical_jog(id_pairs, pos + disp, pos, dirs, dirs, 1.0, 2.0, k=6)
    assert out_pos not in [p[0] for p in out] and len(out) == 15  # vertical outlier cut

    dirs2 = np.tile(shallow, (16, 1))  # same outlier, shallow
    out2 = core._cut_vertical_jog(id_pairs, pos + disp, pos, dirs2, dirs2, 1.0, 2.0, k=6)
    assert len(out2) == 16  # split judges shallow

    smooth = np.tile([2.0, 0.0], (16, 1))  # uniform 2ρ deformation
    out3 = core._cut_vertical_jog(id_pairs, pos + smooth, pos, dirs, dirs, 1.0, 2.0, k=6)
    assert len(out3) == 16  # no local outlier -> kept

    assert len(core._cut_vertical_jog(id_pairs, pos + disp, pos, dirs, dirs, 1.0, 0.0, k=6)) == 16


def test_cut_vertical_jog_limit_from_the_fitted_spread():
    # By default the limit is the decision's own offset model (a 2-D Student-t tail at 0.001 of
    # the fitted spread at the pair's depth), never below 2 spacings; a number pins it.
    pos = np.array([[x, y] for x in range(4) for y in range(4)], float) * 300.0
    id_pairs = [(i, i, 0.1) for i in range(16)]
    vert = np.tile([0.05, 0.05], (16, 1))
    disp = np.zeros((16, 2))
    disp[5] = [0.0, 800.0]  # an 800 Å jog
    rho = 300.0
    c = core._t_radius(core._JOG_ALPHA, 4.0)
    assert c == pytest.approx(np.sqrt(4.0 * (1e-3**-0.5 - 1.0)))

    def cut(spread, jog=None):
        return core._cut_vertical_jog(
            id_pairs, pos + disp, pos, vert, vert, rho, jog, k=6, spread=spread
        )

    assert len(cut(np.full(16, 50.0))) == 15  # 800 Å > c x 50 Å: cut
    assert len(cut(np.full(16, 100.0))) == 16  # 800 Å < c x 100 Å: kept
    assert len(cut(np.full(16, 100.0), jog=2.0)) == 15  # pinned at 2 spacings (600 Å): cut
    assert len(cut(np.full(16, 50.0), jog=0.0)) == 16  # off
    assert len(cut(None)) == 15  # no fitted spread: 2 spacings
    disp[5] = [0.0, 500.0]  # 500 Å: above c x 20 Å, below 2 spacings
    assert len(cut(np.full(16, 20.0))) == 16  # the fitted limit is never below 2 spacings


def test_pose_maps_directions_through_its_linear_part_as_unit_vectors():
    d = np.array([np.sin(np.radians(45.0)), 0.0, np.cos(np.radians(45.0))])
    ep = ends([{"id": 0, "pos": np.array([100.0, 0.0, 0.0]), "dir": d}])
    stretched = pose_from_matrix(
        np.diag([1.1, 0.95]) @ linear_part(make_pose(90.0)), np.array([5.0, 7.0])
    )
    out = ep.moved(stretched).dir[0]
    assert np.linalg.norm(out) == pytest.approx(1.0)
    want = np.array([0.0, 0.95 * d[0], d[2]])  # rotated to +y, then stretched
    assert out == pytest.approx(want / np.linalg.norm(want))


def test_a_rotated_coarse_pose_leaves_continuing_directions_continuous(monkeypatch):
    # Tilted microtubules continue across the gap; the moving section is stored rotated
    # by -30 degrees and the coarse pose undoes it. The directions the warp fit is given
    # (moving ends posed, lower ends as stored) must then be parallel.
    tangents = []
    real_fit = wp.fit_guarded_warp

    def recording_fit(src, dst, **kw):
        if kw.get("src_tan") is not None:  # the join search's frame refits take none
            tangents.append((np.asarray(kw["src_tan"]), np.asarray(kw["dst_tan"])))
        return real_fit(src, dst, **kw)

    monkeypatch.setattr(wp, "fit_guarded_warp", recording_fit)
    rel = make_pose(30.0, 0.0, 0.0)
    inv = invert_pose(rel)
    d = np.array([0.5, 0.0, np.sqrt(0.75)])
    d_mov = np.r_[apply_pose(replace(inv, tx=0.0, ty=0.0), d[None, :2])[0], d[2]]
    top, bottom = [], []
    for k, (a, b) in enumerate((a, b) for a in range(8) for b in range(8)):
        g = np.array([a, b], float) * 800.0
        g_mov = apply_pose(inv, g[None])[0]
        z_top = np.arange(1500.0, 3001.0, 100.0)
        z_bot = np.arange(0.0, 1501.0, 100.0)
        top.append(
            np.column_stack(
                [np.full(len(z_top), k), g + np.outer((z_top - 3000.0) / d[2], d[:2]), z_top]
            )
        )
        bottom.append(
            np.column_stack(
                [np.full(len(z_bot), k), g_mov + np.outer(z_bot / d[2], d_mov[:2]), z_bot]
            )
        )
    r = core.register_warps_to_coarse([np.vstack(top), np.vstack(bottom)], [IDENTITY, rel])
    it = r.interfaces[0]
    assert len(it.id_pairs) >= 60
    assert tangents
    for mov_tan, ref_tan in tangents:
        assert len(mov_tan) == len(ref_tan) >= 60
        cos = np.abs(np.sum(mov_tan * ref_tan, axis=1)) / (
            np.linalg.norm(mov_tan, axis=1) * np.linalg.norm(ref_tan, axis=1)
        )
        assert np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).max() < 2.0


# --------------------------------------------------------------------------- #
# one warp at a time: every warp is fitted from the unwarped ends, never on a warp
# --------------------------------------------------------------------------- #
_WARP = WarpSettings()


def _wavy(glob):  # smooth residual of several ρ: one search pass does not find every pair
    return 34.0 * np.column_stack([np.sin(glob[:, 1] / 80.0), np.cos(glob[:, 0] / 80.0)])


def _record_warp_sources(monkeypatch):
    """Every ``src_xy`` that the stitch hands to ``fit_guarded_warp`` (the fit itself is real)."""
    sources, real = [], wp.fit_guarded_warp

    def fit(src_xy, dst_xy, **kwargs):
        sources.append(np.array(src_xy, dtype=float))
        return real(src_xy, dst_xy, **kwargs)

    monkeypatch.setattr(wp, "fit_guarded_warp", fit)
    return sources


def _rows(xy):
    return {tuple(np.round(p, 6)) for p in np.asarray(xy, dtype=float).reshape(-1, 2)}


def test_find_joins_fits_every_warp_from_the_unwarped_ends(monkeypatch):
    gt = _coarse_chain(2)
    coords = _stack(gt, m=45, seed=5, residual=_wavy, spread=(60.0, 60.0))
    ref_eps = face_endpoints(coords[0], "top")
    mov_c0 = face_endpoints(coords[1], "bottom").moved(_STEP)
    sources = _record_warp_sources(monkeypatch)

    core._find_joins(ref_eps, mov_c0, geo.endpoint_rho(ref_eps), MatchSettings(), _WARP)

    unwarped = _rows(mov_c0.xy)
    assert len(sources) >= 3  # the search refits, and so does the decision
    for src in sources:
        assert _rows(src) <= unwarped  # a warped position here means a warp went on a warp


def test_graph_only_path_fits_every_warp_from_the_posed_ends(monkeypatch):
    gt = _coarse_chain(2)
    coords = _stack(gt, m=45, seed=5, residual=_wavy, spread=(60.0, 60.0))
    sources = _record_warp_sources(monkeypatch)

    res = core.register_section_stack(coords, [0.0])

    rel = res.interfaces[0].relative
    posed = _rows(face_endpoints(coords[1], "bottom").moved(rel).xy)
    assert len(sources) >= 4  # after the rigid fit, in the search, in the decision, for the export
    for src in sources:
        assert _rows(src) <= posed


def _end(i, x, y):
    return {
        "id": i,
        "end": 0,
        "pos": np.array([x, y, 0.0]),
        "dir": np.array([0.0, 0.0, 1.0]),
        "zgap": 0.0,
    }


# Four ends on a square, and spare ends 10, 11, ... for join sets that never repeat.
_ENDS = ends(
    [_end(0, 0.0, 0.0), _end(1, 50.0, 0.0), _end(2, 0.0, 50.0), _end(3, 50.0, 50.0)]
    + [_end(10 + k, 25.0, 60.0 + k) for k in range(40)]
)
_SQUARE = _ENDS.take(np.arange(4))
_STRAIGHT = ((0, 0), (1, 1), (2, 2), (3, 3))
_OTHER = ((0, 0), (1, 1), (2, 2), (3, 10))


def _xy(ends):
    return {int(i): xy.copy() for i, xy in zip(ends.ids, ends.xy, strict=True)}


def _fake_decisions(monkeypatch, join_sets, shifts=()):
    """``decide_joins`` returning the given join sets in turn (the last one for ever).

    Decision ``k`` reports each partner ``shifts[k]`` away from where its moving end STARTED
    (no shift when none is given), so the warp refitted on its joins is that shift and is
    always safe. Returns the list of frames the decisions ran in: ``{id: xy}`` of the moving
    ends, one entry per decision made.
    """
    at = _xy(_ENDS)
    frames = []

    def decide(ref_eps, mov_eps, rho):
        k = len(frames)
        joins = join_sets[min(k, len(join_sets) - 1)]
        shift = np.array(shifts[k] if k < len(shifts) else (0.0, 0.0))
        frames.append(_xy(mov_eps))
        ref_xy = np.array([at[b] + shift for _, b in joins])
        mov_xy = np.array([frames[-1][b] for _, b in joins])
        return MatchResult([], ref_xy, mov_xy, {}, [(a, b, 0.0) for a, b in joins])

    monkeypatch.setattr(core, "decide_joins", decide)
    return frames


def _moved(ends, shift):
    return {i: xy + np.array(shift) for i, xy in _xy(ends).items()}


def _same_frame(got, want):
    return got.keys() == want.keys() and all(np.allclose(got[i], want[i], atol=1e-6) for i in want)


def test_each_decision_runs_in_the_start_frame_moved_by_the_one_refitted_warp(monkeypatch):
    # The joins of decision 1 ask for a shift of 5 Å, those of decision 2 for 9 Å. Decision 2
    # then runs with the ends 5 Å from where they started and decision 3 with them 9 Å from
    # there: not 14 Å, which a warp on top of a warp would give.
    frames = _fake_decisions(monkeypatch, [_STRAIGHT, _OTHER], shifts=[(5.0, 0.0), (9.0, 0.0)])

    core._decide_in_frame(_SQUARE, _ENDS, _ENDS, 50.0, _WARP)

    assert len(frames) == 3
    assert _same_frame(frames[0], _moved(_ENDS, (0.0, 0.0)))
    assert _same_frame(frames[1], _moved(_ENDS, (5.0, 0.0)))
    assert _same_frame(frames[2], _moved(_ENDS, (9.0, 0.0)))


def test_decision_does_not_refit_a_warp_on_fewer_than_four_joins(monkeypatch):
    frames = _fake_decisions(monkeypatch, [_STRAIGHT[:3], _STRAIGHT])
    sources = _record_warp_sources(monkeypatch)

    out = core._decide_in_frame(_SQUARE, _ENDS, _ENDS, 50.0, _WARP)

    assert len(frames) == 1  # three joins cannot pin a warp: the first decision stands
    assert sources == []
    assert (out[3]["join_rounds"], out[3]["join_stop"]) == (1, "few joins")


def test_decision_stops_when_the_refitted_warp_is_refused(monkeypatch):
    frames = _fake_decisions(monkeypatch, [_STRAIGHT, _OTHER], shifts=[(5.0, 0.0)])
    refused = GuardedWarp(FieldCertificate(-1.0, 0.0, 0.05, 1.0, passed=False), 0.0, False, None)
    monkeypatch.setattr(wp, "fit_guarded_warp", lambda src, dst, **kwargs: refused)

    out = core._decide_in_frame(_SQUARE, _ENDS, _ENDS, 50.0, _WARP)

    assert len(frames) == 1  # an unsafe warp is never applied, so no decision follows it
    assert (out[3]["join_rounds"], out[3]["join_stop"]) == (1, "warp refused")


def _fake_search(monkeypatch, fractions, shifts):
    """``match_sections`` whose pass ``k`` pairs ``fractions[k]`` of the ends and reports each
    partner ``shifts[k]`` away from where its moving end started. Returns the frames the
    passes ran in, as :func:`_fake_decisions` does."""
    at = _xy(_ENDS)
    frames = []

    def match(ref_eps, mov_eps, rho, **kwargs):
        k = len(frames)
        frames.append(_xy(mov_eps))
        ref_xy = np.array([at[b] + np.array(shifts[k]) for _, b in _STRAIGHT])
        mov_xy = np.array([frames[-1][b] for _, b in _STRAIGHT])
        conf = {"match_fraction": fractions[k]}
        return MatchResult([], ref_xy, mov_xy, conf, [(a, b, 0.0) for a, b in _STRAIGHT])

    monkeypatch.setattr(mt, "match_sections", match)
    return frames


def test_each_search_pass_runs_in_the_start_frame_moved_by_the_one_refitted_warp(monkeypatch):
    # Pass 1 asks for 5 Å, pass 2 for 9 Å: pass 3 runs 9 Å from the start, not 14 Å.
    passes = _fake_search(monkeypatch, [0.5, 0.8, 0.7], [(5.0, 0.0), (9.0, 0.0), (13.0, 0.0)])
    _fake_decisions(monkeypatch, [_STRAIGHT])

    core._find_joins(_SQUARE, _ENDS, 50.0, MatchSettings(), _WARP)

    assert len(passes) == 3  # the third pass pairs fewer ends, so the search ends there
    assert _same_frame(passes[0], _moved(_ENDS, (0.0, 0.0)))
    assert _same_frame(passes[1], _moved(_ENDS, (5.0, 0.0)))
    assert _same_frame(passes[2], _moved(_ENDS, (9.0, 0.0)))


def test_decision_starts_in_the_frame_of_the_best_search_pass(monkeypatch):
    # Pass 2 paired the most ends, and it ran 5 Å from the start. The last pass ran 9 Å from it.
    _fake_search(monkeypatch, [0.5, 0.8, 0.7], [(5.0, 0.0), (9.0, 0.0), (13.0, 0.0)])
    decisions = _fake_decisions(monkeypatch, [_STRAIGHT])

    found = core._find_joins(_SQUARE, _ENDS, 50.0, MatchSettings(), _WARP)
    first_frac, best_frac = found.first_fraction, found.best_fraction

    assert _same_frame(decisions[0], _moved(_ENDS, (5.0, 0.0)))
    assert (first_frac, best_frac) == (0.5, 0.8)


def test_decision_stops_as_soon_as_the_joins_repeat(monkeypatch):
    frames = _fake_decisions(monkeypatch, [_STRAIGHT])

    out = core._decide_in_frame(_SQUARE, _ENDS, _ENDS, 50.0, _WARP)

    assert len(frames) == 2  # decide, refit the warp, decide again: nothing changed
    assert (out[3]["join_rounds"], out[3]["join_stop"]) == (2, "repeat")


def test_decision_stops_when_the_joins_return_to_an_earlier_set(monkeypatch):
    frames = _fake_decisions(monkeypatch, [_STRAIGHT, _OTHER, _STRAIGHT, _OTHER])

    out = core._decide_in_frame(_SQUARE, _ENDS, _ENDS, 50.0, _WARP)

    assert len(frames) == 3  # the third decision is the first one again: a loop, not progress
    assert (out[3]["join_rounds"], out[3]["join_stop"]) == (3, "repeat")


def test_decision_gives_up_at_the_round_limit(monkeypatch):
    never_twice = [((0, 0), (1, 1), (2, 2), (3, 10 + k)) for k in range(40)]
    frames = _fake_decisions(monkeypatch, never_twice)
    monkeypatch.setattr(core, "_JOIN_MAX_ROUNDS", 7)

    out = core._decide_in_frame(_SQUARE, _ENDS, _ENDS, 50.0, _WARP)

    assert len(frames) == 7  # the eighth decision never happens
    assert (out[3]["join_rounds"], out[3]["join_stop"]) == (7, "limit")


@pytest.fixture(scope="module")
def graph_only_wavy():
    """The graph-only registration of a stack with a residual of several ρ (the jog cut after
    the decision is off: it is a separate filter and not under test). Section 0 holds
    microtubules 0..59, section 1 their continuations 60..119 in the same order. The tests only
    read it."""

    def field(glob):
        return 48.0 * np.column_stack([np.sin(glob[:, 1] / 80.0), np.cos(glob[:, 0] / 80.0)])

    coords = _stack(_coarse_chain(2), m=60, seed=5, residual=field, spread=(80.0, 80.0))
    return coords, core.register_section_stack(coords, [0.0], cut_vertical_jog_rho=0.0)


def test_graph_only_path_searches_the_warp_before_it_decides(graph_only_wavy):
    # A residual of several ρ: the warp from one search pass leaves half the ends out of the
    # decision's reach, and it joins many of them to a neighbour. Refitting the warp and
    # searching again finds them, as on the image-coarse path.
    _coords, res = graph_only_wavy
    joins = {(a, b) for a, b, _ in res.interfaces[0].id_pairs}
    assert joins == {(i, i + 60) for i in range(60)}


def test_graph_only_warp_is_the_warp_of_the_decided_joins(graph_only_wavy):
    # The warp that is stored for the export and the QC is refitted on the decided joins, from
    # the posed ends: after it, joined ends meet. A warp left over from the first search pass,
    # which paired only part of them, leaves most joins more than 1 ρ apart on this stack.
    coords, res = graph_only_wavy
    it = res.interfaces[0]

    ref_eps = face_endpoints(coords[0], "top")
    ref = _xy(ref_eps)
    mov = _xy(face_endpoints(coords[1], "bottom").moved(it.relative))
    src = np.array([mov[b] for _, b, _ in it.id_pairs])
    dst = np.array([ref[a] for a, _, _ in it.id_pairs])
    apart = np.linalg.norm(src + it.warp.displacement(src) - dst, axis=1)
    assert len(it.id_pairs) == 60
    assert it.warp.accepted
    assert apart.max() < 0.1 * geo.endpoint_rho(ref_eps)


# --------------------------------------------------------------------------- #
# a stretch is kept only where it predicts held-out joins (D13, 1.17.0)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "lin, want",
    [
        (np.eye(2), False),  # no stretch
        (np.diag([1.04, 0.97]), True),  # an uneven stretch
        (np.diag([0.97, 0.97]), True),  # an even shrink, against rotation + shift
    ],
)
def test_stretch_predicts_better_compares_with_the_fit_used_otherwise(lin, want):
    from pandorica.stitch.matching.mt_transform import stretch_predicts_better

    rng = np.random.default_rng(5)
    mov = rng.uniform(0.0, 50000.0, (60, 2))
    c, s = np.cos(0.03), np.sin(0.03)
    ref = mov @ (np.array([[c, -s], [s, c]]) @ lin).T + (900.0, -400.0)
    ref = ref + rng.normal(0.0, 60.0, ref.shape)
    assert stretch_predicts_better(ref, mov) is want


def test_stretch_predicts_better_needs_four_pairs_a_fold():
    from pandorica.stitch.matching.mt_transform import stretch_predicts_better

    mov = np.random.default_rng(0).uniform(0.0, 100.0, (11, 2))
    assert not stretch_predicts_better(mov @ np.diag([1.2, 0.8]).T, mov)
