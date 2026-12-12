# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The settings and result objects of the stitch: same defaults and same answers as the
keyword arguments they carry."""

import inspect
import pickle

from dataclasses import FrozenInstanceError, asdict, fields

import numpy as np
import pytest

from pandorica.stitch import image_warp as iw
from pandorica.stitch.matching import matcher as mt
from pandorica.stitch.transform import warp as wp
from tests.ends import ends


def _defaults(func, names):
    params = inspect.signature(func).parameters
    return {n: params[n].default for n in names}


def _grid(shift=(0.0, 0.0), n=6, step=10.0):
    return ends(
        {
            "id": i * n + j,
            "pos": np.array([i * step + shift[0], j * step + shift[1], 0.0]),
            "dir": np.array([1.0, 0.0, 0.0]),
        }
        for i in range(n)
        for j in range(n)
    )


def test_match_settings_defaults_are_the_matcher_keyword_defaults():
    names = [f.name for f in fields(mt.MatchSettings)]
    assert len(names) == 15
    assert asdict(mt.MatchSettings()) == _defaults(mt.match_sections, names)


def test_match_settings_refuse_an_unknown_setting():
    with pytest.raises(TypeError):
        mt.MatchSettings(max_dist_roh=5.0)


def test_match_settings_are_frozen_and_survive_pickling():
    s = mt.MatchSettings(max_dist_rho=4.0)
    with pytest.raises(FrozenInstanceError):
        s.max_dist_rho = 3.0
    assert pickle.loads(pickle.dumps(s)) == s


def test_match_settings_match_as_the_keyword_call():
    ref, mov = _grid(), _grid(shift=(1.0, 1.5))
    s = mt.MatchSettings(max_dist_rho=3.0, max_resid_rho=1.0)
    got = s.match(ref, mov, 10.0)
    want = mt.match_sections(ref, mov, 10.0, max_dist_rho=3.0, max_resid_rho=1.0)
    assert got.id_pairs == want.id_pairs and got.confidence == want.confidence
    assert np.array_equal(got.ref_xy, want.ref_xy) and np.array_equal(got.mov_xy, want.mov_xy)


def test_match_result_names_its_fields_and_still_unpacks():
    res = mt.match_sections(_grid(), _grid(shift=(1.0, 1.0)), 10.0)
    assert isinstance(res, mt.MatchResult)
    matches, ref_xy, mov_xy, confidence, id_pairs = res
    assert (ref_xy, mov_xy) == (res.ref_xy, res.mov_xy)
    assert matches is res.matches and id_pairs is res.id_pairs
    assert confidence is res.confidence and confidence["n_matches"] == len(id_pairs) == 36


def test_decide_joins_returns_a_match_result():
    res = mt.decide_joins(_grid(), _grid(shift=(1.0, 1.0)), 10.0)
    assert isinstance(res, mt.MatchResult)
    assert {"along_ratio", "depth_slope"} <= res.confidence.keys()


def test_warp_settings_defaults_are_the_warp_fit_defaults():
    names = [f.name for f in fields(wp.WarpSettings)]
    assert names == ["eps", "omega_max", "grid_n", "pad", "tangent_weight"]
    assert asdict(wp.WarpSettings()) == _defaults(wp.fit_guarded_warp, names)


def _warp_pairs(seed=0, m=40):
    rng = np.random.default_rng(seed)
    src = rng.uniform(0.0, 400.0, (m, 2))
    dst = src + 6.0 * np.column_stack([np.sin(src[:, 1] / 90.0), np.cos(src[:, 0] / 90.0)])
    tan = rng.normal(size=(m, 2))
    return src, dst, tan, tan + rng.normal(scale=0.1, size=(m, 2))


def _same_warp(a, b):
    grid = np.random.default_rng(1).uniform(0.0, 400.0, (50, 2))
    return (
        a.accepted == b.accepted
        and a.smoothing == b.smoothing
        and a.certificate == b.certificate
        and np.array_equal(a.displacement(grid), b.displacement(grid))
    )


def test_warp_settings_fit_as_the_keyword_call():
    src, dst, s_tan, d_tan = _warp_pairs()
    s = wp.WarpSettings(eps=0.1, omega_max=0.3, grid_n=32, pad=0.2, tangent_weight=0.4)
    got = s.fit(src, dst, 20.0, src_tan=s_tan, dst_tan=d_tan)
    want = wp.fit_guarded_warp(
        src,
        dst,
        rho=20.0,
        eps=0.1,
        omega_max=0.3,
        grid_n=32,
        pad=0.2,
        src_tan=s_tan,
        dst_tan=d_tan,
        tangent_weight=0.4,
    )
    assert _same_warp(got, want)


def test_warp_settings_fit_without_tangents_ignores_the_tangent_weight():
    # The join search refits its warps without tangents; the run's tangent weight must not
    # reach them.
    src, dst, _, _ = _warp_pairs(seed=2)
    got = wp.WarpSettings(omega_max=0.3, tangent_weight=0.4).fit(src, dst, 20.0)
    want = wp.fit_guarded_warp(src, dst, rho=20.0, omega_max=0.3)
    assert _same_warp(got, want)


def test_fill_outcomes_read_as_before():
    assert [str(o) for o in iw.FillOutcome] == [
        "filled",
        "too few matches",
        "refused by the guard",
        "with disagreeing matches",
        "no faces",
        "too small for the window",
    ]
    assert f"{iw.FillOutcome.REFUSED}" == "refused by the guard"
    assert iw.FillOutcome.TOO_FEW == "too few matches"


def test_cut_settings_defaults_are_those_of_the_warp_stage():
    from pandorica.stitch.pipeline import core

    d = _defaults(
        core.register_warps_to_coarse,
        [
            "face_zone_A",
            "warp_eps",
            "warp_omega_max",
            "warp_grid_n",
            "warp_pad",
            "warp_tangent_weight",
            "qc_min_match_fraction",
            "qc_max_shift_incoherence_rho",
            "cut_vertical_jog_rho",
        ],
    )
    cut = core.CutSettings()
    assert cut.match == mt.MatchSettings()
    assert cut.warp == wp.WarpSettings(
        d["warp_eps"],
        d["warp_omega_max"],
        d["warp_grid_n"],
        d["warp_pad"],
        d["warp_tangent_weight"],
    )
    assert (
        cut.face_zone_A,
        cut.qc_min_match_fraction,
        cut.qc_max_shift_incoherence_rho,
        cut.cut_vertical_jog_rho,
    ) == (
        d["face_zone_A"],
        d["qc_min_match_fraction"],
        d["qc_max_shift_incoherence_rho"],
        d["cut_vertical_jog_rho"],
    )
