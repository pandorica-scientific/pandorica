# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Tests for the placement refit (``core.refit_placements``): a cut's pose fitted again on the
joins it made, while more ends join."""

import numpy as np
import pytest

from pandorica.stitch.pipeline import core
from pandorica.stitch.pipeline import parallel as par
from pandorica.stitch.pipeline import stitcher
from pandorica.stitch.pipeline.stitcher import stitch_sections
from pandorica.stitch.transform.solver import (
    IDENTITY,
    apply_pose,
    compose_poses,
    linear_part,
    make_pose,
    pose_from_matrix,
)
from tests.test_parallel import _same
from tests.test_warps_to_coarse import _RUN_WARP, _stack

RHO = 2400.0  # about the spacing of the ends below, Å
GT = make_pose(2.8, 6000.0, -7000.0)


def _coords(gt=GT, m=200, seed=3):
    return _stack([IDENTITY, gt], m=m, seed=seed, spread=(40000.0, 30000.0))


def _off(gt=GT, turn=4.0, shift=(1.2 * RHO, -RHO)):
    """``gt`` turned and shifted a little: about 40% of the ends join from there."""
    return pose_from_matrix(
        linear_part(make_pose(turn)) @ linear_part(gt), np.array([gt.tx, gt.ty]) + shift
    )


def _refit(coords, pose, corrected=(0,), **kw):
    base = core.register_warps_to_coarse(coords, [IDENTITY, pose], **_RUN_WARP)
    return base, core.refit_placements(
        coords, [IDENTITY, pose], base.interfaces, corrected, **_RUN_WARP, **kw
    )


def _miss(pose, gt=GT):
    xy = np.random.default_rng(1).uniform(-30000.0, 30000.0, (200, 2))
    return float(np.median(np.linalg.norm(apply_pose(pose, xy) - apply_pose(gt, xy), axis=1)))


def test_a_placement_a_little_off_finds_the_right_one():
    coords, pose = _coords(), _off()
    base, (poses, refits) = _refit(coords, pose)
    assert _miss(pose) > 1.5 * RHO
    ((k, before, after, rounds, stretch),) = refits
    assert k == 0 and before == base.interfaces[0].qc.match_fraction
    assert before < 0.5 and after > 0.95
    assert 1 <= rounds <= core._REFIT_ROUNDS and stretch is None
    assert _miss(poses[1]) < 0.05 * RHO


def test_a_real_stretch_is_fitted_with_the_placement():
    gt = pose_from_matrix(
        linear_part(make_pose(2.8)) @ np.diag([1.08, 0.94]), np.array([6000.0, -7000.0])
    )
    _, (poses, refits) = _refit(_coords(gt, m=400), make_pose(6.8, 6000.0, -7000.0))
    assert refits[0].stretch == pytest.approx((1.08, 0.94), abs=0.01)
    assert _miss(poses[1], gt) < 0.05 * RHO


def test_joins_on_one_side_do_not_add_a_stretch(monkeypatch):
    # Joins in one corner fit a stretch by chance that throws the far side of the face off. The
    # stretch must predict joins it was not fitted on; with noise alone it does not.
    rng = np.random.default_rng(4)
    coords = _coords()
    ref = core.face_endpoints(coords[0], "top", with_trace=True)
    mov = core.face_endpoints(coords[1], "bottom", with_trace=True)
    gap = np.linalg.norm(ref.xy[:, None] - apply_pose(GT, mov.xy)[None], axis=2)
    corner = np.argsort(ref.xy[:, 0])[:14]
    pairs = [(int(ref.ids[i]), int(mov.ids[gap[i].argmin()]), -3.0) for i in corner]
    noisy = mov.pos.copy()
    noisy[:, :2] += rng.normal(0.0, 150.0, (len(noisy), 2))
    mov = core.FaceEnds(mov.ids, mov.end, noisy, mov.dir, mov.zgap, mov.trace)
    tried = []
    real = core._warp_cut
    monkeypatch.setattr(core, "_warp_cut", lambda r, m, p, c: tried.append(p) or real(r, m, p, c))
    core._refit_cut(ref, mov, GT, 0.1, pairs, core._REFIT_MIN_GAIN, core.CutSettings())
    np.testing.assert_allclose(np.linalg.svd(linear_part(tried[0]))[1], 1.0, atol=1e-9)


def test_fewer_than_twelve_joins_give_no_refit(monkeypatch):
    coords = _coords(m=11)
    base = core.register_warps_to_coarse(coords, [IDENTITY, GT])
    assert len(base.interfaces[0].id_pairs) == 11
    monkeypatch.setattr(core, "_warp_cut", lambda *a: pytest.fail("a refit was tried"))
    poses, refits = core.refit_placements(coords, [IDENTITY, GT], base.interfaces, (0,))
    assert refits == [] and poses[1] == GT


def test_a_mirrored_face_is_not_placed():
    # The faces do not belong together: no refit may join the cut.
    coords = _coords()
    coords[1][:, 2] *= -1.0
    pose = compose_poses(GT, make_pose(0.0, 0.0, -2 * 7000.0))
    base, (poses, refits) = _refit(coords, pose, corrected=())
    assert base.interfaces[0].qc.match_fraction < 0.1
    assert refits == [] and poses[1] == pose


@pytest.mark.parametrize(
    ("corrected", "gain", "adopted"),
    [
        ((0,), 0.02, True),  # the stretch check or the rescue moved the cut: any clear gain
        ((0,), 0.004, False),
        ((), 0.09, False),  # the image pose was kept: the rescue's margin
        ((), 0.11, True),
    ],
)
def test_the_gain_a_refit_needs(monkeypatch, corrected, gain, adopted):
    coords = _coords(m=40)
    base = core.register_warps_to_coarse(coords, [IDENTITY, GT])
    start = base.interfaces[0]
    start.qc.match_fraction = 0.2
    pairs = start.id_pairs

    class _Result:
        qc = type("Q", (), {"match_fraction": 0.2 + gain})
        id_pairs = pairs

    monkeypatch.setattr(core, "_warp_cut", lambda *a: _Result)
    poses, refits = core.refit_placements(coords, [IDENTITY, GT], base.interfaces, corrected)
    assert bool(refits) == adopted and (poses[1] != GT) == adopted


def test_a_cut_no_check_moved_and_well_joined_is_left_alone(monkeypatch):
    coords = _coords(m=40)
    base = core.register_warps_to_coarse(coords, [IDENTITY, GT])
    monkeypatch.setattr(core, "_warp_cut", lambda *a: pytest.fail("a refit was tried"))
    assert core.refit_placements(coords, [IDENTITY, GT], base.interfaces, ()) == (
        [IDENTITY, GT],
        [],
    )


def test_a_stretch_no_section_shows_ends_the_refit(monkeypatch):
    coords, pose = _coords(), _off()
    monkeypatch.setattr(core, "stretch_predicts_better", lambda *a: True)
    monkeypatch.setattr(core, "fit_affine_2d", lambda r, m: (np.diag([1.5, 1.4]), np.zeros(2)))
    _, (poses, refits) = _refit(coords, pose)
    assert refits == [] and poses[1] == pose


def test_the_refit_is_the_same_with_workers():
    coords, pose = _coords(), _off()
    _, (one, r1) = _refit(coords, pose)
    with par.cut_pool(2) as pool:
        _, (two, r2) = _refit(coords, pose, pool=pool)
    assert r1
    _same(one, two, "poses")
    _same(r1, r2, "refits")


def test_the_stitch_refits_what_it_corrected_and_warps_it_again():
    # The stretch check drops the wrong stretch for a plain pose that is itself a little off, as
    # an image pose is; the refit finishes the placement and the cut's warp is fitted under it.
    coords, plain = _coords(), _off(turn=3.0, shift=(RHO, -RHO))
    bad = pose_from_matrix(
        linear_part(make_pose(12.0)) @ linear_part(GT) @ np.diag([1.25, 0.8]),
        np.array([GT.tx, GT.ty]),
    )
    result = stitch_sections(coords, coarse_poses=[IDENTITY, bad], plain_rels=[plain], **_RUN_WARP)
    assert [g[0] for g in result.scale_gates] == [0] and [r.k for r in result.refits] == [0]
    assert _miss(result.poses[1]) < 0.05 * RHO
    assert result.base.interfaces[0].relative == result.poses[1]
    assert result.base.poses == result.poses


def test_a_rescued_cut_is_refitted_and_says_where_it_ended(monkeypatch):
    # The rescue's pose is a first guess: the refit starts from it, and the rescue then names the
    # rotation and the share the cut ended with.
    coords, off = _coords(), _off()
    spun = compose_poses(GT, make_pose(90.0))
    guess = core.Rescue(0, float(spun.angle), float(off.angle), 0.0, 0.41, None, "MT")
    monkeypatch.setattr(stitcher, "rescue_coarse_poses", lambda *a, **k: ([IDENTITY, off], [guess]))
    result = stitch_sections(coords, coarse_poses=[IDENTITY, spun], **_RUN_WARP)
    assert [r.k for r in result.refits] == [0]
    (rescue,) = result.rescues
    assert rescue.new_angle == pytest.approx(GT.angle, abs=0.1)
    assert rescue.new_match == result.refits[0].after > 0.95
    assert rescue.image_angle == guess.image_angle


def test_the_refit_sees_the_crossing_guard_s_traces(monkeypatch):
    coords = _coords(m=40)
    base = core.register_warps_to_coarse(coords, [IDENTITY, GT])
    seen = []
    real = core._refit_cut
    monkeypatch.setattr(core, "_refit_cut", lambda r, m, *a: seen.append((r, m)) or real(r, m, *a))
    core.refit_placements(coords, [IDENTITY, GT], base.interfaces, (0,))
    assert seen[0][0].trace is not None and seen[0][1].trace is not None
