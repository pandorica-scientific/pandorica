# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Tests for the final microtubule warp fitted at the faces (1.17.0): the joined tips moved to
their faces along their microtubule (``core._joins_at_faces``), the smoothing chosen by
cross-validation (``warp.cross_validated_smoothing``) and the fit that uses both
(``core._final_warp``).
"""

import numpy as np
import pytest

from pandorica.stitch.matching.mt_endpoints import FaceEnds
from pandorica.stitch.pipeline import core
from pandorica.stitch.transform import warp as wp
from pandorica.stitch.transform.warp import WarpSettings


def _slanted_joins(n=200, share=1.0, seed=0, noise=0.0):
    """Joined tips of microtubules crossing a perfectly placed cut at a slant: each pair is the
    same microtubule, its reference tip ``zr`` below the cut and its moving tip ``zm`` above
    it, so the raw tips are apart by ``share × slope × (zr + zm)``."""
    rng = np.random.default_rng(seed)
    face = rng.uniform(0, 20000, (n, 2))
    tilt = np.radians(rng.uniform(10, 60, n))
    turn = rng.uniform(0, 2 * np.pi, n)
    d = np.c_[np.sin(tilt) * np.cos(turn), np.sin(tilt) * np.sin(turn), np.cos(tilt)]
    slope = d[:, :2] / d[:, 2:3]
    zr, zm = rng.uniform(50, 300, n), rng.uniform(50, 300, n)
    ref = face - share * slope * zr[:, None] + rng.normal(0, noise, (n, 2))
    mov = face + share * slope * zm[:, None] + rng.normal(0, noise, (n, 2))
    return ref, mov, d, zr, zm, face


def test_tips_go_back_to_where_they_cross_the_faces():
    ref, mov, d, zr, zm, face = _slanted_joins()
    src, dst, share, fitted = core._joins_at_faces(ref, mov, d, d, zr, zm)
    assert share == pytest.approx(1.0, abs=1e-6)
    assert fitted[0] == pytest.approx(1.0, abs=1e-6) and fitted[1] < 1e-6
    np.testing.assert_allclose(src, face, atol=1e-6)
    np.testing.assert_allclose(dst, face, atol=1e-6)


def test_share_is_fitted_and_directions_may_point_down():
    ref, mov, d, zr, zm, _face = _slanted_joins(share=0.6, seed=1)
    # the reference end's direction points down: it is turned up before the slope is taken
    src, dst, share, _ = core._joins_at_faces(ref, mov, -d, d, zr, zm)
    assert share == pytest.approx(0.6, abs=1e-6)
    np.testing.assert_allclose(dst - src, 0.0, atol=1e-6)


def test_share_is_fitted_under_an_affine_misplacement():
    ref, mov, d, zr, zm, _ = _slanted_joins(share=0.8, seed=2)
    a = np.array([[1.01, 0.02], [-0.015, 0.99]])
    ref = (ref - 10000) @ a.T + 10000 + [120.0, -40.0]
    _, _, share, (raw, se) = core._joins_at_faces(ref, mov, d, d, zr, zm)
    assert share == pytest.approx(0.8, abs=0.02)
    assert raw == share and 0 < se < 0.02


@pytest.mark.parametrize("true_share, want", [(3.0, 1.5), (-1.0, 0.0)])
def test_share_is_clipped(true_share, want):
    ref, mov, d, zr, zm, _ = _slanted_joins(share=true_share, seed=3)
    _, _, share, (raw, _) = core._joins_at_faces(ref, mov, d, d, zr, zm)
    assert share == want and raw == pytest.approx(true_share, abs=1e-6)  # the record keeps it


def test_few_joins_keep_a_share_of_one_and_flat_ends_a_bounded_slope():
    ref, mov, d, zr, zm, _ = _slanted_joins(n=3)
    assert core._joins_at_faces(ref, mov, d, d, zr, zm)[2:] == (1.0, None)
    flat = np.array([[1.0, 0.0, 0.0]] * 3)  # lying in the face: slope capped at 4:1
    src, *_ = core._joins_at_faces(ref, mov, flat, flat, zr, zm)
    np.testing.assert_allclose(src[:, 0], mov[:, 0] - 4.0 * zm)


def test_cross_validation_follows_exact_pairs_and_smooths_noisy_ones():
    rng = np.random.default_rng(4)
    src = rng.uniform(0, 20000, (400, 2))
    smooth = np.c_[300 * np.sin(src[:, 1] / 6000), 200 * np.cos(src[:, 0] / 5000)]
    assert wp.cross_validated_smoothing(src, src + smooth, 700.0) == 0.0
    noisy = src + smooth + rng.normal(0, 150, src.shape)
    picked = wp.cross_validated_smoothing(src, noisy, 700.0)
    assert picked >= 20.0
    assert wp.cross_validated_smoothing(src, noisy, 700.0) == picked  # repeats exactly


def test_cross_validation_with_too_few_pairs_is_zero():
    src = np.array([[0.0, 0.0], [1000.0, 0.0]])
    assert wp.cross_validated_smoothing(src, src + 5.0, 500.0) == 0.0
    # four pairs: each fold trains on 2 or 3, which a spline cannot fit for every fold
    src = np.array([[0.0, 0.0], [1000.0, 0.0], [0.0, 1000.0], [1000.0, 1000.0]])
    assert wp.cross_validated_smoothing(src, src + 5.0, 500.0) == 0.0


def test_ladder_starts_at_the_chosen_smoothing():
    assert wp.ladder_from(0.0) == (0.0, 1.0, 5.0, 20.0, 100.0)
    assert wp.ladder_from(20.0) == (20.0, 100.0)
    assert wp.ladder_from(500.0) == (500.0,)


def _ends(xy, d, zgap):
    n = len(xy)
    pos = np.c_[xy, np.zeros(n)]
    return FaceEnds(np.arange(n, dtype=np.int64), np.zeros(n, np.int8), pos, d, zgap)


def test_final_warp_without_face_fit_is_the_old_fit():
    ref, mov, d, zr, zm, _ = _slanted_joins(n=150, seed=5)
    cut = core.CutSettings(warp=WarpSettings(0.05, 0.3, 48, 0.1, 0.0))
    warp, info = core._final_warp(
        cut, ref, mov, _ends(ref, d, zr), _ends(mov, d, zm), 700.0, d[:, :2], d[:, :2]
    )
    old = cut.warp.fit(mov, ref, 700.0, src_tan=d[:, :2], dst_tan=d[:, :2])
    assert info == {}
    np.testing.assert_array_equal(warp.displacement(mov), old.displacement(mov))


def test_final_warp_at_the_faces_leaves_a_well_placed_cut_alone():
    # The cut is placed perfectly; only the slant separates the raw tips. The old fit stretches
    # the face to close it, the face fit has nothing to correct.
    ref, mov, d, zr, zm, face = _slanted_joins(n=300, seed=6)
    cut = core.CutSettings(warp=WarpSettings(0.05, 0.3, 48, 0.1, 0.0), face_fit=True)
    warp, info = core._final_warp(
        cut, ref, mov, _ends(ref, d, zr), _ends(mov, d, zm), 700.0, d[:, :2], d[:, :2]
    )
    assert info["warp_face_share"] == pytest.approx(1.0, abs=1e-6)
    assert info["warp_face_share_fit"] == pytest.approx(1.0, abs=1e-6)
    assert 0.0 <= info["warp_smoothing_cv"] <= wp._CV_MAX_SMOOTHING
    assert warp.accepted
    assert np.abs(warp.displacement(face)).max() < 1.0  # Å
    old, _ = core._final_warp(
        core.CutSettings(warp=cut.warp),
        ref,
        mov,
        _ends(ref, d, zr),
        _ends(mov, d, zm),
        700.0,
        d[:, :2],
        d[:, :2],
    )
    assert np.abs(old.displacement(face)).max() > 50.0


def test_a_warp_the_image_refuses_is_left_out_as_the_guard_leaves_one_out():
    from pandorica.stitch.image_warp import WarpCheck
    from pandorica.stitch.pipeline.core import InterfaceResult, StitchResult
    from pandorica.stitch.pipeline.qc import InterfaceQC
    from pandorica.stitch.pipeline.stitcher import SerialStitchResult, refuse_warps
    from pandorica.stitch.transform.solver import IDENTITY
    from dataclasses import replace

    src = np.random.default_rng(7).uniform(0, 10000, (40, 2))
    good = replace(wp.fit_guarded_warp(src, src + 30.0), softened=2)

    def iface():
        qc = InterfaceQC(True, True, 0.8, 0.4, 12.0)
        conf = {"warp_face_share": 0.9, "warp_softened": 2}
        return InterfaceResult(IDENTITY, IDENTITY, good, qc, conf, [(1, 2, 0.1)])

    base = StitchResult([IDENTITY] * 3, [iface(), iface()], accepted=True)
    result = SerialStitchResult([IDENTITY] * 3, base, hybrid=None, accepted=True)
    out = refuse_warps(result, [WarpCheck(0.08, 0.10, 0.004), WarpCheck(0.081, 0.055, 0.004)])
    kept, left = out.base.interfaces
    assert kept.warp is good and kept.qc.accepted
    assert kept.confidence["warp_image_check"]["kept"] is True
    assert kept.confidence["warp_face_share"] == 0.9
    assert not left.warp.accepted and left.warp.softened == 0
    assert not left.qc.accepted and left.qc.chainable  # still joined
    assert left.qc.reasons[-1].startswith("warp refused by the image check (faces agree 0.081")
    assert "warp_softened" not in left.confidence
    assert left.id_pairs == [(1, 2, 0.1)]
    assert not out.base.accepted and not out.accepted
    # the input is not changed, and no check changes nothing
    assert result.base.interfaces[1].warp.accepted and result.accepted
    same = refuse_warps(result, [None, None])
    assert same.base.interfaces == result.base.interfaces and same.accepted


def test_a_cut_with_too_few_joins_for_a_warp_records_nothing():
    ref, mov, d, zr, zm, _ = _slanted_joins(n=3, seed=8)
    cut = core.CutSettings(warp=WarpSettings(0.05, 0.3, 48, 0.1, 0.0), face_fit=True)
    warp, info = core._final_warp(
        cut, ref, mov, _ends(ref, d, zr), _ends(mov, d, zm), 700.0, d[:, :2], d[:, :2]
    )
    assert info == {} and warp.is_identity


def test_a_run_passes_the_warp_the_image_refused_to_the_fill_and_the_export_left_out(
    tmp_path, monkeypatch
):
    from dataclasses import replace
    from types import SimpleNamespace

    from pandorica.stitch import cli as stitch_cli
    from pandorica.stitch import contrast, image_pose
    from pandorica.stitch.image_warp import FillOutcome, FillResult, WarpCheck, fill_settings
    from pandorica.stitch.pipeline.core import InterfaceResult, StitchResult
    from pandorica.stitch.pipeline.qc import InterfaceQC
    from pandorica.stitch.pipeline.stitcher import SerialStitchResult
    from pandorica.stitch.transform.solver import IDENTITY
    from tests.test_cli_refine import _line, _memory_stack

    _memory_stack(tmp_path, monkeypatch, [_line(i, 300.0) for i in range(3)], with_volumes=True)
    src = np.random.default_rng(9).uniform(0, 10000, (40, 2))
    warp = replace(wp.fit_guarded_warp(src, src + 30.0), softened=2)
    ifaces = [
        InterfaceResult(
            IDENTITY,
            IDENTITY,
            warp,
            InterfaceQC(True, True, 0.8, 0.4, 12.0),
            {"warp_face_share": 0.9, "warp_smoothing_cv": 20.0},
            [(0, 0, 0.1)],
        )
        for _ in range(2)
    ]
    result = SerialStitchResult(
        [IDENTITY] * 3,
        StitchResult([IDENTITY] * 3, ifaces, accepted=True),
        hybrid=SimpleNamespace(records=[], angles=[]),
        accepted=True,
    )
    faces = [("top", "bottom", 92.8)] * 3
    seen = {}

    class _Stop(Exception):
        pass

    def fill(ds, poses, mt_warps=None, **kw):
        seen["fill"], seen["faces"] = list(mt_warps), kw.get("faces")
        n = len(mt_warps)
        return FillResult([], fill_settings(23.2), [FillOutcome.NOT_BETTER] * n, details=[None] * n)

    def export(ds, poses, out, **kw):
        seen["export"], seen["record"] = list(kw["warps"]), kw["interface_warp"]
        seen["softened"] = kw["interface_softened"]
        raise _Stop

    monkeypatch.setattr(image_pose, "image_only_poses", lambda *a, **k: [IDENTITY] * 3)
    monkeypatch.setattr(contrast, "check_contrast", lambda *a, **k: None)  # no volume files
    monkeypatch.setattr(stitch_cli, "stitch_sections", lambda *a, **k: result)
    monkeypatch.setattr(stitch_cli.imgwarp, "read_faces", lambda ds, **k: faces)
    monkeypatch.setattr(
        stitch_cli.imgwarp,
        "check_mt_warps",
        lambda ds, poses, warps, f, **k: [WarpCheck(0.081, 0.055, 0.004), None],
    )
    monkeypatch.setattr(stitch_cli.imgwarp, "image_residual_warps", fill)
    monkeypatch.setattr(stitch_cli.stitch, "export_stitched", export)
    lines: list[str] = []
    with pytest.raises(_Stop):
        stitch_cli.run_stitch(
            str(tmp_path), str(tmp_path / "out"), workers=1, use_gpu=False, log=lines.append
        )
    assert seen["faces"] is faces  # read once, for the check and the fill
    for got in (seen["fill"], seen["export"]):
        assert not got[0].accepted and got[1].accepted
    assert seen["softened"] == [0, 2]
    assert seen["record"][0]["image_check"]["kept"] is False
    assert seen["record"][1] == {"face_share": 0.9, "smoothing": 20.0}
    text = "\n".join(lines)
    assert "warp left out (the faces agree better without it)" in text
    assert "microtubule warp left out at 1 cut(s)" in text


def test_cross_validation_goes_past_its_last_candidate_while_the_miss_falls(monkeypatch):
    # D21 (1.17.0): with a ladder that stops too low, the search goes on in steps of 5 while
    # held-out pairs are predicted better, and stops at the first step that does not help.
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 20000, (300, 2))
    dst = src + np.array([30.0, -20.0]) + rng.normal(0, 4000.0, src.shape)  # no field, noise
    full = wp.cross_validated_smoothing(src, dst, 700.0)
    monkeypatch.setattr(wp, "_CV_SMOOTHINGS", (0.0, 1.0))
    short = wp.cross_validated_smoothing(src, dst, 700.0)
    assert short > 1.0 and short in {1.0 * 5.0**k for k in range(1, 9)}
    assert short == pytest.approx(full, rel=4.0)  # the same region as the full ladder's pick
    monkeypatch.setattr(wp, "_CV_MAX_SMOOTHING", 1.0)
    assert wp.cross_validated_smoothing(src, dst, 700.0) == 1.0  # the cap holds
