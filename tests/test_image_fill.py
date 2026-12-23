# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The image fill (:mod:`pandorica.stitch.image_warp`): its settings from the pixel size, its
outcomes, the matches it drops, the joins it holds, and the image checks that keep a fill or a
microtubule warp.
"""

import hashlib
import warnings
from functools import partial

from types import SimpleNamespace

import numpy as np
import pytest

from pandorica.stitch import image_warp as iw
from pandorica.stitch.dataset import Dataset, Section
from pandorica.stitch.match import block_match, disagreeing_matches
from pandorica.stitch.transform.solver import IDENTITY
from pandorica.stitch.transform.warp import fit_guarded_warp


def _sec(i, px):
    """A section with a volume file name and a resolved pixel size; no file is opened."""
    return Section(
        name=f"s{i}",
        index=i,
        image_path=f"s{i}.am",
        coord_path=None,
        coords=np.empty((0, 4)),
        pixel_size_full=px,
    )


def _flat_faces(n, size=512, px=102.88):
    """``n`` flat faces of ``size`` pixels: a 2048-pixel image at projection downscale 4."""
    return [(np.zeros((size, size), np.float32), np.zeros((size, size), np.float32), px)] * n


def _no_matches():
    return np.empty((0, 2)), np.empty((0, 2)), np.empty((0,))


@pytest.mark.parametrize(
    "px, want",  # (proj_downscale, n_slices, half, search, mask_radius_px)
    [
        (23.2, (4, 10, 64, 64, 24)),
        (25.72, (4, 9, 58, 58, 22)),
        (4.0, (23, 58, 65, 65, 24)),
        (1000.0, (1, 1, 8, 8, 2)),  # very coarse pixels: the lower bounds
        (None, (4, 10, 64, 64, 24)),
    ],
)
def test_fill_settings_follow_the_pixel_size(px, want):
    s = iw.fill_settings(px)
    assert (s.proj_downscale, s.n_slices, s.half, s.search, s.mask_radius_px) == want
    assert s.grid == 16


def test_fill_settings_keep_explicit_values():
    s = iw.fill_settings(25.72, half=64, mask_radius_px=0)
    assert (s.half, s.search, s.mask_radius_px) == (64, 58, 0)


def test_fill_settings_describe_names_the_values():
    text = iw.fill_settings(25.72).describe()
    for part in ("102.9 Å", "downscale 4", "25.72 Å", "9 slices", "58", "22", "16 x 16"):
        assert part in text, part


@pytest.mark.parametrize(
    "sizes, want, note",
    [
        ((25.72, 26.5), 25.72, "26.5"),  # sections that differ: the first, the other noted
        ((23.2, 23.25), 23.2, None),  # agreeing sections: no note
        ((1.0, 1.0), None, "no calibrated pixel size"),  # placeholders only
        ((23.2, 1.0), 23.2, "s1"),  # a placeholder is skipped and named
    ],
)
def test_stack_pixel_size_takes_the_first_and_notes_the_others(sizes, want, note):
    sections = [_sec(i, size) for i, size in enumerate(sizes)]
    px, text = iw.stack_pixel_size(Dataset(folder=".", sections=sections))
    assert px == want
    if note is None:
        assert text is None
    else:
        assert text is not None and note in text


def test_image_fill_uses_the_scaled_settings(monkeypatch):
    seen = {}

    def faces(ds, n, d):
        seen["faces"] = (n, d)
        return _flat_faces(2)

    def mask(pts, shape, r):
        seen["mask"] = r
        return np.zeros(shape, bool)

    def match(*a, **k):
        seen.update(k)
        return _no_matches()

    monkeypatch.setattr(iw, "_faces", faces)
    monkeypatch.setattr(iw, "_mt_mask", mask)
    monkeypatch.setattr(iw, "block_match", match)
    ds = Dataset(folder=".", sections=[_sec(0, 25.72), _sec(1, 25.72)])
    res = iw.image_residual_warps(ds, [IDENTITY] * 2)
    assert seen["faces"] == (9, 4) and seen["mask"] == 22
    assert (seen["half"], seen["search"], seen["grid"]) == (58, 58, 16)
    assert res.settings.half == 58 and len(res.warps) == 1


# --------------------------------------------------------------------------- #
# outcomes: too few matches, refused by the guard, not shown to help
# --------------------------------------------------------------------------- #
def _lattice(n_side, spacing, origin=100.0):
    """``n_side`` x ``n_side`` grid points (face pixels), row by row."""
    g = origin + spacing * np.arange(n_side, dtype=float)
    return np.array([(x, y) for y in g for x in g])


def _grid_matches(n, size=64):
    """``n`` matches spread over a face, each moved by zero (src == dst), in face pixels."""
    side = int(np.ceil(np.sqrt(n)))
    pts = _lattice(side, (size - 16) / max(side - 1, 1), origin=8.0)[:n]
    return pts, pts.copy(), np.ones(n)


def _identity_warp(accepted):
    w = fit_guarded_warp(np.empty((0, 2)), np.empty((0, 2)))  # not the patched one
    w.accepted = accepted
    return w


@pytest.mark.parametrize(
    "n_matches, guard_ok, outcome, accepted",
    [
        (2, True, iw.FillOutcome.TOO_FEW, False),
        # flat faces: nothing to show that the fill helps
        (30, True, iw.FillOutcome.NOT_BETTER, False),
        (30, False, iw.FillOutcome.REFUSED, False),
    ],
)
def test_image_fill_outcomes(monkeypatch, n_matches, guard_ok, outcome, accepted):
    monkeypatch.setattr(iw, "_faces", lambda *a: _flat_faces(2))
    monkeypatch.setattr(iw, "block_match", lambda *a, **k: _grid_matches(n_matches))
    if not guard_ok:
        monkeypatch.setattr(iw, "fit_guarded_warp", lambda *a, **k: _identity_warp(False))
    ds = Dataset(folder=".", sections=[_sec(0, 23.2), _sec(1, 23.2)])
    res = iw.image_residual_warps(ds, [IDENTITY] * 2)
    assert res.outcomes == [outcome] and res.warps[0].accepted is accepted


def test_image_fill_missing_face_is_no_fill(monkeypatch):
    faces = _flat_faces(2)
    faces[1] = (None, None, 1.0)
    monkeypatch.setattr(iw, "_faces", lambda *a: faces)
    ds = Dataset(folder=".", sections=[_sec(0, 23.2), _sec(1, 23.2)])
    res = iw.image_residual_warps(ds, [IDENTITY] * 2)
    assert res.outcomes == [iw.FillOutcome.NO_FACES] and res.warps[0].accepted is False


@pytest.mark.parametrize(
    "outcomes, text",
    [
        (
            [
                iw.FillOutcome.FILLED,
                iw.FillOutcome.TOO_FEW,
                iw.FillOutcome.TOO_FEW,
                iw.FillOutcome.REFUSED,
            ],
            "1/4 interfaces filled (2 too few matches, 1 refused by the guard)",
        ),
        ([iw.FillOutcome.FILLED], "1/1 interfaces filled"),
        ([iw.FillOutcome.FACE_TOO_SMALL] * 2, "0/2 interfaces filled (2 too small for the window)"),
        (
            [
                iw.FillOutcome.FILLED,
                iw.FillOutcome.REFUSED,
                iw.FillOutcome.REFUSED,
                iw.FillOutcome.NOT_BETTER,
            ],
            "1/4 interfaces filled (2 refused by the guard, 1 not shown to help)",
        ),
    ],
)
def test_fill_summary_counts_each_outcome(outcomes, text):
    assert iw.FillResult([], iw.fill_settings(23.2), outcomes).summary() == text


# --------------------------------------------------------------------------- #
# faces smaller than one window plus its search (fine pixels, small field of view)
# --------------------------------------------------------------------------- #
def _texture(size, seed=0):
    return (np.random.default_rng(seed).normal(size=(size, size)) * 40 + 128).astype(np.float32)


def test_block_match_face_smaller_than_window_and_search_gives_no_cells():
    face = _texture(100)
    src, dst, conf = block_match(face, face, None, half=30, search=30)  # needs 120 pixels
    assert src.shape == (0, 2) and dst.shape == (0, 2) and conf.shape == (0,)


@pytest.mark.parametrize("px, size", [(4.0, 89), (8.0, 170)])  # 2048-pixel images
def test_image_fill_face_smaller_than_the_window_is_no_fill(monkeypatch, px, size):
    pxf = px * iw.fill_settings(px).proj_downscale
    monkeypatch.setattr(iw, "_faces", lambda *a: [(_texture(size), _texture(size), pxf)] * 2)
    ds = Dataset(folder=".", sections=[_sec(0, px), _sec(1, px)])
    res = iw.image_residual_warps(ds, [IDENTITY] * 2)
    assert res.outcomes == [iw.FillOutcome.FACE_TOO_SMALL] and res.warps[0].accepted is False
    need = 2 * (res.settings.half + res.settings.search)
    assert f"{size} x {size} pixels" in res.note and f"{need} pixels" in res.note


# --------------------------------------------------------------------------- #
# a placeholder pixel size (an uncalibrated volume) is no pixel size
# --------------------------------------------------------------------------- #
def test_image_fill_placeholder_pixel_size_uses_the_tuned_settings(monkeypatch):
    seen = {}

    def faces(ds, n, d):
        seen["faces"] = (n, d)
        return _flat_faces(2)

    monkeypatch.setattr(iw, "_faces", faces)
    monkeypatch.setattr(iw, "block_match", lambda *a, **k: _no_matches())
    ds = Dataset(folder=".", sections=[_sec(0, 1.0), _sec(1, 1.0)])
    res = iw.image_residual_warps(ds, [IDENTITY] * 2)
    assert seen["faces"] == (10, 4) and res.settings.half == 64
    assert "no calibrated pixel size" in res.settings.note


def test_fill_notes_for_the_log():
    st = iw.fill_settings(4.0, note="sections differ in pixel size")
    res = iw.FillResult([], st, [iw.FillOutcome.FACE_TOO_SMALL], note="faces of 89 x 89 pixels")
    assert res.notes() == ["sections differ in pixel size", "faces of 89 x 89 pixels"]
    assert iw.FillResult([], iw.fill_settings(23.2), [iw.FillOutcome.FILLED]).notes() == []


# --------------------------------------------------------------------------- #
# disagreeing matches: a match that disagrees with its neighbours, or a peak on the edge of
# the search region, is flagged (normalised median test after a whole-face affine fit)
# --------------------------------------------------------------------------- #
def test_disagreeing_matches_flags_a_lone_false_match():
    src = _lattice(7, 60)
    d = np.array([1.0, -0.5]) + np.random.default_rng(0).normal(0, 0.3, src.shape)
    centre = 24
    d[centre] = (40, -30)
    flags = disagreeing_matches(src, src + d, search=64, tolerance=2.0)
    assert np.flatnonzero(flags).tolist() == [centre]


@pytest.mark.parametrize("field", ["rotation", "scale"])
def test_disagreeing_matches_ignore_rotation_and_scale_of_sparse_matches(field):
    rng = np.random.default_rng(1)
    src = np.vstack([np.array([100.0, 100.0]) + rng.uniform(-20, 20, (8, 2)), [[700.0, 700.0]]])
    th = np.radians(3.0)
    m = (
        np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        if field == "rotation"
        else 1.05 * np.eye(2)
    )
    c = np.array([400.0, 400.0])
    dst = c + (src - c) @ m.T
    assert not disagreeing_matches(src, dst, search=64, tolerance=2.0).any()


def test_disagreeing_matches_flags_a_peak_on_the_search_edge():
    src = _lattice(5, 20)
    d = np.zeros_like(src)
    d[3] = (3.0, 0.0)  # on the edge of a search of 3 pixels
    d[7] = (2.4, 0.0)  # inside it
    flags = disagreeing_matches(src, src + d, search=3, tolerance=10.0)
    assert np.flatnonzero(flags).tolist() == [3]


def test_disagreeing_matches_tests_repeated_positions_once():
    src = _lattice(6, 30)
    dst = src.copy()
    dst[14] += (40, 30)
    # a face barely larger than the minimum repeats grid cells: the same match 6 times
    src = np.vstack([src, np.repeat(src[14:15], 5, axis=0)])
    dst = np.vstack([dst, np.repeat(dst[14:15], 5, axis=0)])
    flags = disagreeing_matches(src, dst, search=64, tolerance=2.0)
    assert np.flatnonzero(flags).tolist() == [14, 36, 37, 38, 39, 40]


def test_disagreeing_matches_near_copies_are_not_neighbours():
    # a face a few pixels larger than the minimum puts the 16 grid rows within 6 pixels of
    # each other: each column's matches are near-copies of one measurement
    xs = 100 + 50 * np.arange(6.0)
    ys = 100 + 0.4 * np.arange(16)
    src = np.array([(x, y) for x in xs for y in ys])
    dst = src.copy()
    false = src[:, 0] == xs[2]
    dst[false] += (40, 30)
    flags = disagreeing_matches(src, dst, search=58, tolerance=1.8, near=58 / 8)
    assert np.array_equal(flags, false)


def test_disagreeing_matches_few_matches():
    rng = np.random.default_rng(0)
    src = rng.uniform(100, 900, (5, 2))
    d = rng.normal(0, 0.3, (5, 2))
    d[0] = (55, -40)
    assert np.flatnonzero(disagreeing_matches(src, src + d, search=64, tolerance=2.0)).tolist() == [
        0
    ]
    four = src[:4]
    assert not disagreeing_matches(four, four + 2.0, search=64, tolerance=2.0).any()


def test_disagreeing_matches_collinear_uniform_shift():
    src = np.c_[np.linspace(100, 1000, 10), np.full(10, 50.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flags = disagreeing_matches(src, src + np.array([3.0, 1.0]), search=64, tolerance=2.0)
    assert not flags.any()


def test_fill_settings_match_tolerance():
    assert iw.fill_settings(23.2).match_tolerance == 2.0
    assert iw.fill_settings(25.72).match_tolerance == pytest.approx(2 * 92.8 / 102.88)
    assert iw.fill_settings(None).match_tolerance == 2.0
    assert "match tolerance 1.8 pixels" in iw.fill_settings(25.72).describe()


# --------------------------------------------------------------------------- #
# the fill drops the matches that disagree before it fits
# --------------------------------------------------------------------------- #
def _matches_with_a_false_one():
    src, dst, conf = _grid_matches(36, size=512)
    dst[14] += (40, 30)
    return src, dst, conf


def _watch_the_test(monkeypatch):
    calls = []

    def watched(src, dst, **k):
        calls.append(k)
        return disagreeing_matches(src, dst, **k)

    monkeypatch.setattr(iw, "disagreeing_matches", watched)
    return calls


def _fill_one_interface(monkeypatch, guard_ok=True, **kw):
    """The fill of one cut whose matches include one false match; every fit is watched."""
    monkeypatch.setattr(iw, "_faces", lambda *a: _flat_faces(2))
    monkeypatch.setattr(iw, "block_match", lambda *a, **k: _matches_with_a_false_one())
    fits = []
    warp = _identity_warp(guard_ok)

    def fit(src, dst, **k):
        fits.append((np.array(src), k))
        return warp

    monkeypatch.setattr(iw, "fit_guarded_warp", fit)
    ds = Dataset(folder=".", sections=[_sec(0, 23.2), _sec(1, 23.2)])
    return iw.image_residual_warps(ds, [IDENTITY] * 2, **kw), fits


def test_image_fill_drops_disagreeing_matches_before_the_fit(monkeypatch):
    calls = _watch_the_test(monkeypatch)
    res, fits = _fill_one_interface(monkeypatch)
    st = res.settings
    want = {"search": st.search, "tolerance": st.match_tolerance, "near": st.half / 8}
    assert calls == [{**want, "threshold": 3.0}]
    src, _, _ = _matches_with_a_false_one()
    first = fits[0][0]
    pxf = 102.88  # the face pixels of _flat_faces
    assert np.any(np.all(np.isclose(first, src[13] * pxf), axis=1))
    assert len(first) == 35 and not np.any(np.all(np.isclose(first, src[14] * pxf), axis=1))
    assert res.details[0].kept == 35 and res.details[0].dropped == 1


def test_image_fill_guard_refusal_after_the_test(monkeypatch):
    calls = _watch_the_test(monkeypatch)
    res, fits = _fill_one_interface(monkeypatch, guard_ok=False)
    fitted = [f for f in fits if len(f[0])]  # not the empty no-fill warp
    assert res.outcomes == [iw.FillOutcome.REFUSED] and len(calls) == 1 and len(fitted) == 1


def test_image_fill_disagreement_test_can_be_turned_off(monkeypatch):
    calls = _watch_the_test(monkeypatch)
    res, fits = _fill_one_interface(monkeypatch, disagreement_threshold=None)
    assert calls == [] and len(fits[0][0]) == 36 and res.details[0].dropped == 0


def test_image_fill_takes_rho_from_the_matches(monkeypatch):
    _res, fits = _fill_one_interface(monkeypatch)
    src, _, _ = _matches_with_a_false_one()
    kept = np.delete(src, 14, axis=0)
    from pandorica.stitch.geometry import median_nn_spacing

    assert fits[0][1]["rho"] == pytest.approx(median_nn_spacing(kept) * 102.88)


def test_match_rho_ignores_near_copies():
    pts = _lattice(4, 100.0)
    copies = np.vstack([pts, pts + 0.5])  # every match twice, half a pixel apart
    assert iw._match_rho(copies, near=8.0, pxf=10.0) == pytest.approx(1000.0)
    assert iw._match_rho(pts[:1], near=8.0, pxf=10.0) is None


# --------------------------------------------------------------------------- #
# the fill is held at zero at both ends of each chained join
# --------------------------------------------------------------------------- #
def _ends_section(i, xy, face):
    """A section whose microtubules end at ``face`` ("top": high z) at ``xy`` (Å), with ids
    10, 11, ..."""
    rows = []
    for j, (x, y) in enumerate(xy):
        zs = (0.0, 1500.0) if face == "bottom" else (1500.0, 3000.0)
        rows.extend([10 + j, x, y, z] for z in np.linspace(*zs, 6))
    sec = _sec(i, 23.2)
    sec.coords = np.array(rows, float)
    return sec


def test_join_pins_are_both_ends_of_each_join():
    from pandorica.stitch.matching.mt_endpoints import face_endpoints
    from pandorica.stitch.transform.solver import apply_pose, make_pose

    top_xy = np.array([[1000.0, 2000.0], [5000.0, 3000.0], [9000.0, 1000.0]])
    bot_xy = np.array([[1100.0, 2100.0], [5200.0, 2900.0]])
    top = face_endpoints(_ends_section(0, top_xy, "top").coords, "top")
    bottom = face_endpoints(_ends_section(1, bot_xy, "bottom").coords, "bottom")
    rel = make_pose(2.0, 300.0, -200.0)
    pins = iw._join_pins(top, bottom, rel, [(11, 10, 0.4), (12, 99, 0.1)])  # 99: not at the face
    want = np.vstack([top_xy[1], apply_pose(rel, bot_xy[:1])])
    np.testing.assert_allclose(pins, want)
    assert iw._join_pins(top, bottom, rel, []).shape == (0, 2)


@pytest.mark.parametrize("joins, n_pins", [(None, 5), ([[(10, 10)]], 2), ([[]], 0)])
def test_image_fill_pins_the_joins(monkeypatch, joins, n_pins):
    # None keeps the pins of before: every end of both faces.
    monkeypatch.setattr(iw, "_faces", lambda *a: _flat_faces(2))
    monkeypatch.setattr(iw, "block_match", lambda *a, **k: _grid_matches(30, size=512))
    fits = []

    def fit(src, dst, **k):
        fits.append(np.array(src))
        return _identity_warp(False)

    monkeypatch.setattr(iw, "fit_guarded_warp", fit)
    top_xy = np.array([[1000.0, 2000.0], [5000.0, 3000.0], [9000.0, 1000.0]])
    bot_xy = np.array([[1100.0, 2100.0], [5200.0, 2900.0]])
    ds = Dataset(
        folder=".",
        sections=[_ends_section(0, top_xy, "top"), _ends_section(1, bot_xy, "bottom")],
    )
    iw.image_residual_warps(ds, [IDENTITY] * 2, joins=joins)
    assert len(fits[0]) == 30 + n_pins


def _smoothed_rung(monkeypatch, rung=20.0):
    """Every guarded fit on one smoothed rung, so pins are not met exactly unless held."""
    fit = iw.fit_guarded_warp
    monkeypatch.setattr(iw, "fit_guarded_warp", lambda *a, **k: fit(*a, smoothings=(rung,), **k))


def _pulled_pairs(n_side=8, seed=2):
    """Matches (face pixels, 10 Å each) that move a patch of the face by 40 px, and 6 joined
    pairs (Å: the top-face ends, then their partners 5 Å away), 3 inside the patch."""
    rng = np.random.default_rng(seed)
    src = _lattice(n_side, 100.0) + rng.normal(scale=3.0, size=(n_side**2, 2))
    dst = src + rng.normal(scale=6.0, size=src.shape)
    dst[20:28] += 40.0
    top = src[[3, 10, 45, 21, 23, 25]] * 10.0 + 150.0
    return src, dst, np.vstack([top, top + 5.0])


def test_a_held_pin_is_met_exactly_on_a_smoothed_rung(monkeypatch):
    # A pin marked held is met exactly on every rung, and wins over a match at the same place;
    # the others keep the rung's smoothing.
    _smoothed_rung(monkeypatch)
    rng = np.random.default_rng(2)
    src = _lattice(6, 100.0) + rng.normal(scale=3.0, size=(36, 2))
    dst = src + rng.normal(scale=4.0, size=src.shape)
    pins = np.vstack([src[[3, 17]] * 10.0, [[2550.0, 1250.0]]])  # two on a match, one between
    soft = iw._fit_fill(src, dst, 10.0, pins, rho=1000.0, omega_max=1.0)
    warp = iw._fit_fill(src, dst, 10.0, pins, 1000.0, 1.0, np.array([True, True, False]))
    assert warp.accepted and warp.smoothing == 20.0
    assert np.abs(soft.displacement(pins[:2])).max() > 0.01, "setup: the rung moves them"
    np.testing.assert_allclose(warp.displacement(pins[:2]), 0.0, atol=1e-6)
    assert np.abs(warp.displacement(pins[2:])).max() > 1e-4


def test_near_coincident_points_keep_the_first_and_any_flag():
    pts = np.array([[0.0, 0.0], [5.0, 5.0], [0.2, 0.1], [9.0, 0.0]])
    idx, flagged = iw._first_of_each(pts, np.array([False, False, True, False]))
    np.testing.assert_array_equal(idx, [0, 1, 3])
    np.testing.assert_array_equal(flagged, [True, False, False])


def test_near_points_are_merged_by_distance_not_by_grid_cell():
    # 0.02 Å apart on either side of a 1 Å grid line: one point. 1.27 Å apart in one grid
    # cell: two points. A chain 0.9 Å apart: each point is measured against those kept.
    idx, _ = iw._first_of_each(np.array([[0.49, 0.0], [0.51, 0.0]]), np.zeros(2, bool))
    np.testing.assert_array_equal(idx, [0])
    idx, _ = iw._first_of_each(np.array([[0.55, 0.55], [1.45, 1.45]]), np.zeros(2, bool))
    np.testing.assert_array_equal(idx, [0, 1])
    chain = np.array([[0.0, 0.0], [0.9, 0.0], [1.8, 0.0]])
    idx, flagged = iw._first_of_each(chain, np.array([False, True, False]))
    np.testing.assert_array_equal(idx, [0, 2])
    np.testing.assert_array_equal(flagged, [True, False])


def test_far_joins_are_held_until_none_is_left(monkeypatch):
    _smoothed_rung(monkeypatch)
    src, dst, pins = _pulled_pairs()
    n = len(pins) // 2
    fit = partial(iw._fit_fill, src, dst, 10.0, pins, 1000.0, 1.0)
    soft = fit(None)
    pull = iw._join_pull(soft, pins, n)
    radius = 80.0
    assert (pull > radius).sum() == 3 and (pull <= radius).sum() == 3, "setup"
    warp, held = iw._hold_far_joins(fit, soft, pins, n, radius, np.zeros(2 * n, bool))
    assert warp.accepted and warp is not soft
    np.testing.assert_array_equal(held[:n], held[n:])  # a pair is held at both ends
    assert held[:n][pull > radius].all() and not held[:n].all()
    after = iw._join_pull(warp, pins, n)
    np.testing.assert_allclose(after[held[:n]], 0.0, atol=1e-6)
    assert (after <= radius).all()


def test_a_refused_refit_keeps_the_last_fill_and_without_a_radius_nothing_is_held(monkeypatch):
    _smoothed_rung(monkeypatch)
    src, dst, pins = _pulled_pairs()
    n = len(pins) // 2
    soft = partial(iw._fit_fill, src, dst, 10.0, pins, 1000.0, 1.0)(None)
    none = np.zeros(2 * n, bool)

    def refused(held):
        return SimpleNamespace(accepted=False)

    for radius in (80.0, None):
        warp, held = iw._hold_far_joins(refused, soft, pins, n, radius, none)
        assert warp is soft and not held.any()


def _pulling(pulls):
    """A stand-in fill that pulls each joined pair apart by ``pulls`` (Å, along x)."""
    d = np.r_[pulls, pulls]
    return SimpleNamespace(
        accepted=True, displacement=lambda xy: np.c_[d[: len(xy)], np.zeros(len(xy))]
    )


def test_a_refit_refused_after_one_accepted_keeps_the_accepted_one():
    first, second = _pulling([10.0, 0.0, 0.0]), _pulling([0.0, 10.0, 0.0])
    fits = iter([second, SimpleNamespace(accepted=False)])
    pins, none = np.zeros((6, 2)), np.zeros(6, bool)
    warp, held = iw._hold_far_joins(lambda h: next(fits), first, pins, 3, 5.0, none)
    assert warp is second
    np.testing.assert_array_equal(held, [True, False, False, True, False, False])


def test_the_pin_radius_is_where_right_joins_are_in_19_of_20():
    # The join decision's offset is a 2-D Student-t of scale offset_sd (4 degrees of freedom):
    # a right join lies farther apart than the radius 1 time in 20.
    radius = iw._pin_radius({"offset_sd": 100.0, "offset_growth": 0.2})
    rng = np.random.default_rng(0)
    nu = 4.0
    t = rng.normal(size=(200_000, 2)) / np.sqrt(rng.chisquare(nu, size=(200_000, 1)) / nu)
    assert np.mean(np.linalg.norm(t, axis=1) * 100.0 > radius) == pytest.approx(0.05, abs=0.003)
    assert iw._pin_radius(None) is None and iw._pin_radius({}) is None


def test_a_kept_fill_that_leaves_a_pair_beyond_its_limit_is_named():
    # The guard refused the refit that would hold the pair: the command line warns.
    detail = SimpleNamespace
    details = [
        None,
        detail(pull_left=None),
        detail(pull_left=100.0),
        detail(pull_left=400.0),
        detail(pull_left=400.0),
    ]
    fill = iw.FillResult(warps=[], settings=iw.fill_settings(None), outcomes=[], details=details)
    join_fit = [{"offset_sd": 50.0}] * 4 + [{}]
    ((k, pull, limit),) = fill.pulled_apart(join_fit)
    assert (k, pull) == (3, 400.0) and limit == pytest.approx(iw._pin_radius({"offset_sd": 50.0}))
    assert fill.pulled_apart(None) == []


@pytest.mark.parametrize("sd", [None, float("nan"), float("inf"), 0.0, -5.0, "100"])
def test_a_spread_that_is_not_a_positive_number_is_refused(sd):
    # Not a number would hold no pair, zero or less every pair: both silently.
    with pytest.raises(ValueError, match="offset_sd must be a positive number"):
        iw._pin_radius({"offset_sd": sd})


@pytest.mark.parametrize(
    "joins, join_fit, radius",
    [
        ([[(10, 10)]], None, None),
        ([[(10, 10)]], [{"offset_sd": 50.0}], "fitted"),
        ([[(10, 10)]], [{}], None),
        (None, [{"offset_sd": 50.0}], None),  # no joins: every end is a pin, none a pair
    ],
)
def test_each_cut_gets_the_radius_of_its_own_join_fit(monkeypatch, joins, join_fit, radius):
    monkeypatch.setattr(iw, "_faces", lambda *a: _flat_faces(2))
    seen = []

    def fill_cut(*args):
        seen.append(args[-1])
        return None, iw.FillOutcome.TOO_FEW, None

    monkeypatch.setattr(iw, "_fill_cut", fill_cut)
    ds = Dataset(
        folder=".",
        sections=[
            _ends_section(0, np.array([[1000.0, 2000.0]]), "top"),
            _ends_section(1, np.array([[1100.0, 2100.0]]), "bottom"),
        ],
    )
    iw.image_residual_warps(ds, [IDENTITY] * 2, joins=joins, join_fit=join_fit)
    want = iw._pin_radius({"offset_sd": 50.0}) if radius == "fitted" else None
    assert seen == [want]
    with pytest.raises(ValueError, match="join_fit has 2 entries"):
        iw.image_residual_warps(ds, [IDENTITY] * 2, joins=joins, join_fit=[{}, {}])


# --------------------------------------------------------------------------- #
# a fill is kept only when it helps where it was not fitted
# --------------------------------------------------------------------------- #
def _shifted_faces(size=512, seed=3):
    """A textured fixed face and a moving face whose content is moved by a smooth field of up
    to ~5 pixels, as a fill should find it."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    rng = np.random.default_rng(seed)
    fixed = gaussian_filter(rng.normal(size=(size, size)), 2.0).astype(np.float32) * 100 + 128
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    ux = 4.0 * np.sin(2 * np.pi * yy / size)
    uy = 3.0 * np.cos(2 * np.pi * xx / size)
    moving = map_coordinates(fixed, [yy + uy, xx + ux], order=1, mode="nearest")
    return fixed, moving.astype(np.float32)


def _cfg(**kw):
    st = iw.fill_settings(23.2)
    return iw._FillCut(st, "ncc", 4.0, 0.3, 3.0, 1, **kw)


_MATCHES = {}  # block matches by their inputs, for this module's tests


def _digest(a):
    if a is None:
        return None
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(), a.shape, a.dtype.str


def _block_match_once(fixed, moving, mask=None, **kw):
    """:func:`block_match`, computed once for the same faces, mask and settings (the faces of
    :func:`_shifted_faces` are matched in many tests); every call gets its own copies."""
    key = (_digest(fixed), _digest(moving), _digest(mask), tuple(sorted(kw.items())))
    if key not in _MATCHES:
        _MATCHES[key] = block_match(fixed, moving, mask, **kw)
    return tuple(a.copy() for a in _MATCHES[key])


def _match_once(monkeypatch):
    """The fill's block match through :func:`_block_match_once`."""
    monkeypatch.setattr(iw, "block_match", _block_match_once)


def test_fill_that_helps_where_it_was_not_fitted_is_kept(monkeypatch):
    # The one fill of these faces from a block match of its own; the second fill and the fills
    # of the tests below reuse its matches.
    _MATCHES.clear()
    _match_once(monkeypatch)
    fixed, moving = _shifted_faces()
    none = np.empty((0, 2))
    warp, outcome, detail = iw._fill_cut(
        fixed, moving, 92.8, IDENTITY, None, none, none, none, 0, _cfg()
    )
    assert len(_MATCHES) == 1  # computed here
    assert outcome is iw.FillOutcome.FILLED and warp.accepted
    assert len(detail.halves) == 2 and all(after > before for before, after in detail.halves)
    # kept because the gain beats its noise and the scrambled fills, not only because both
    # halves gained
    assert len(detail.null_z) == iw._NULL_FILLS and detail.z > detail.bar >= iw._CHECK_Z
    assert detail.centre < detail.z / 2
    again = iw._fill_cut(fixed, moving, 92.8, IDENTITY, None, none, none, none, 0, _cfg())
    # seeded: the same scrambled fills, whatever the workers (and the reused matches are these)
    assert again[2] == detail


def test_fill_that_does_not_help_is_not_kept(monkeypatch):
    # The faces already agree; matches that report a smooth shift anyway would move them apart.
    fixed, _ = _shifted_faces()
    src, _, _conf = _grid_matches(64, size=512)
    src = src * 0.6 + 100  # inside the face
    dst = src + np.c_[4.0 * np.sin(src[:, 1] / 80), 3.0 * np.cos(src[:, 0] / 80)]
    monkeypatch.setattr(iw, "block_match", lambda *a, **k: (src, dst, np.ones(len(src))))
    none = np.empty((0, 2))
    warp, outcome, detail = iw._fill_cut(
        fixed, fixed.copy(), 92.8, IDENTITY, None, none, none, none, 0, _cfg()
    )
    assert outcome is iw.FillOutcome.NOT_BETTER and warp is None
    assert any(h is None or h[1] <= h[0] for h in detail.halves)


def test_cell_parity_is_a_chessboard():
    st = iw.fill_settings(23.2)
    size = 512
    reach = st.half + st.search
    c = np.linspace(reach, size - reach, st.grid).astype(int)
    src = np.array([(x, y) for y in c[:2] for x in c[:2]], float)
    assert iw._cell_parity(src, (size, size), st).tolist() == [0, 1, 1, 0]


def test_fill_detail_reads_as_a_log_line():
    d = iw.FillDetail(33, 4, ((0.124, 0.151), (0.118, 0.139)))
    assert d.describe() == (
        "33 matches (4 dropped as disagreeing), held-out agreement 0.124 -> 0.151 and "
        "0.118 -> 0.139"
    )
    res = iw.FillResult(
        [],
        iw.fill_settings(23.2),
        [iw.FillOutcome.FILLED, iw.FillOutcome.NO_FACES, iw.FillOutcome.TOO_FEW],
        details=[d, None, iw.FillDetail(2, 0)],
    )
    assert res.cut_lines(["a->b", "b->c", "c->d"]) == [
        f"a->b: filled, {d.describe()}",
        "c->d: too few matches, 2 matches",
    ]


def test_image_fill_joins_must_cover_every_cut():
    ds = Dataset(folder=".", sections=[_sec(0, 23.2), _sec(1, 23.2), _sec(2, 23.2)])
    with pytest.raises(ValueError, match="2 cuts"):
        iw.image_residual_warps(ds, [IDENTITY] * 3, joins=[[]])


def test_check_field_matches_the_warp_between_its_points():
    from pandorica.stitch.stitch import FramedWarp

    rng = np.random.default_rng(0)
    src = rng.uniform(5000.0, 45000.0, (80, 2))
    dst = src + np.c_[300 * np.sin(src[:, 1] / 8000), 200 * np.cos(src[:, 0] / 8000)]
    warp = fit_guarded_warp(src, dst)
    h, w, pxf = 61, 90, 92.8  # not multiples of the step: the last row and column are exact
    nodes = iw._Nodes((h, w), iw._CHECK_FIELD_STEP)
    got = nodes.lookup(nodes.field(warp, pxf), nodes.pixels)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    want = FramedWarp(warp, IDENTITY, coord_to_A=pxf).displacement(
        np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    )
    assert np.abs(got - want).max() < 0.01


# --------------------------------------------------------------------------- #
# the microtubule warp is checked against the image (1.17.0)
# --------------------------------------------------------------------------- #
class _FieldWarp:
    """A microtubule warp given as a field: ``sign`` × the shift of :func:`_shifted_faces` (in
    Å), so ``sign=1`` aligns the faces and ``sign=-1`` moves them further apart."""

    accepted = True
    is_identity = False

    def __init__(self, sign, pxf=92.8, size=512):
        self.sign, self.pxf, self.size = sign, pxf, size

    def displacement(self, xy):
        x, y = xy[:, 0] / self.pxf, xy[:, 1] / self.pxf
        u = np.c_[4.0 * np.sin(2 * np.pi * y / self.size), 3.0 * np.cos(2 * np.pi * x / self.size)]
        return self.sign * u * self.pxf


@pytest.mark.parametrize("sign, kept", [(1.0, True), (-1.0, False)])
def test_the_image_check_keeps_a_warp_that_helps_and_refuses_one_that_hurts(sign, kept):
    fixed, moving = _shifted_faces()
    check = iw._check_mt_warp(fixed, moving, 92.8, IDENTITY, _FieldWarp(sign))
    assert check.kept is kept
    assert (check.warp > check.pose) is kept
    assert 0 < check.noise < abs(check.warp - check.pose)
    assert "with the rotation and shift alone" in check.describe()


def test_the_image_check_needs_enough_pixels_and_tiles():
    fixed, moving = _shifted_faces(size=512)
    blank = np.zeros_like(fixed)  # all padding: nothing to score
    assert iw._check_mt_warp(blank, moving, 92.8, IDENTITY, _FieldWarp(1.0)) is None
    # 150 x 150 pixels are enough pixels but only 9 tiles of 64: no noise, no decision
    small_f, small_m = fixed[:150, :150], moving[:150, :150]
    assert iw._check_mt_warp(small_f, small_m, 92.8, IDENTITY, _FieldWarp(1.0)) is None


def test_padding_on_the_moving_face_is_not_covered():
    fixed, moving = _shifted_faces()
    moving[:, 300:] = 0  # the moving face's own padding
    h, w = fixed.shape
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    grid = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    _, cover = iw._aligner(moving, IDENTITY, 92.8, (h, w))(grid)
    cover = cover.reshape(h, w)
    # less one pixel all round: the edge of the face and the pixel next to the padding
    assert cover[1:-1, 1:299].all() and not cover[:, 299:].any()


def test_padding_does_not_leak_into_the_band_pass():
    fixed, _ = _shifted_faces()
    data = np.ones(fixed.shape, bool)
    data[:, 300:] = False
    padded = np.where(data, fixed, 0).astype(np.float32)
    whole = iw._band_pass(fixed)[:, 270:300]  # the same pixels with no padding next to them
    on_data, leaked = iw._band_pass(padded, data), iw._band_pass(padded)

    def corr(a):
        return np.corrcoef(a[:, 270:300].ravel(), whole.ravel())[0, 1]

    # next to the padding the filtered data stays what it is without padding (no bias, same
    # pattern); filtered with the padding it is biased by about two of its spreads
    assert abs(on_data[:, 270:300].mean()) < 2.0 and corr(on_data) > 0.99
    assert leaked[:, 280:300].mean() > 20.0 and corr(leaked) < 0.7
    assert not on_data[:, 300:].any()


def test_nan_is_not_data_and_gives_no_nan_score():
    fixed, moving = _shifted_faces()
    fixed[:40] = np.nan  # a float volume padded with NaN
    check = iw._check_mt_warp(fixed, moving, 92.8, IDENTITY, _FieldWarp(1.0))
    assert check is not None and np.isfinite([check.pose, check.warp, check.noise]).all()
    assert check.kept


@pytest.mark.parametrize(
    "pose, warp, noise, kept",
    [
        (0.081, 0.055, 0.004, False),  # worse by 6.5 times the noise
        (0.081, 0.075, 0.004, True),  # worse by 1.5 times: within 1.645, the joins decide
        (0.081, 0.074, 0.004, False),  # worse by 1.75 times
        (0.081, 0.090, 0.004, True),  # better
    ],
)
def test_a_warp_is_refused_only_when_the_image_is_sure(pose, warp, noise, kept):
    check = iw.WarpCheck(pose, warp, noise)
    assert check.kept is kept
    assert check.as_dict() == {
        "pose": pose,
        "warp": warp,
        "noise": noise,
        "kept": kept,
        "z": (warp - pose) / noise,
    }
    side = "better" if warp >= pose else "worse"
    assert check.describe().endswith(
        f"{warp:.3f} with the warp (± {noise:.3f}: {side} by {abs(warp - pose) / noise:.1f} "
        "times the noise with the warp, refused beyond 1.6)"
    )


def test_check_mt_warps_checks_only_accepted_warps_with_both_faces():
    fixed, moving = _shifted_faces()
    ds = SimpleNamespace(sections=[None] * 4, interface_label=lambda k: f"s{k}->s{k + 1}")
    faces = [
        (fixed, None, 92.8),
        (moving, moving, 92.8),
        (None, moving, 92.8),
        (fixed, fixed, 92.8),
    ]
    refused = _FieldWarp(1.0)
    refused.accepted = False
    checks = iw.check_mt_warps(
        ds, [IDENTITY] * 4, [_FieldWarp(-1.0), refused, _FieldWarp(1.0)], faces
    )
    assert len(checks) == 3
    assert not checks[0].kept  # faces 0 -> 1 with a warp that hurts
    assert checks[1] is None  # the guard refused it already
    assert checks[2] is None  # a face is missing
    # the identity (too few joins for a warp) is not checked
    none = fit_guarded_warp(np.zeros((2, 2)), np.ones((2, 2)))
    assert none.accepted and none.is_identity
    assert iw.check_mt_warps(ds, [IDENTITY] * 4, [none, refused, refused], faces)[0] is None


# --------------------------------------------------------------------------- #
# a fill is kept only when its gain is larger than its noise (1.17.0)
# --------------------------------------------------------------------------- #
def _scorer(real, scrambled):
    """A held-out scorer that gives ``real`` for the fill's own matches and ``scrambled`` for
    every fill after it (the scrambled fills)."""
    calls = []

    def make(*a):
        def score(dst, keep=None):
            calls.append(dst)
            return real if len(calls) == 1 else scrambled

        return score

    return make


# Scrambled fills that gain nothing: centre 0, so the bar is 0 + 1.645 x sqrt(1 + 1/4) = 1.84.
_NO_GAIN = (((0.100, 0.100), (0.100, 0.100)), 0.003)


@pytest.mark.parametrize(
    "halves, noise, outcome",
    [
        (((0.100, 0.103), (0.100, 0.104)), 0.003, iw.FillOutcome.NOT_BETTER),  # 1.2 < 1.645
        (((0.100, 0.110), (0.100, 0.112)), 0.003, iw.FillOutcome.FILLED),  # 3.7 > 1.84
        (((0.100, 0.105), (0.100, 0.105)), 0.003, iw.FillOutcome.NOT_BETTER),  # 1.67: < 1.84
        (((0.100, 0.110), None), 0.003, iw.FillOutcome.NOT_BETTER),  # a half not scored
        (((0.100, 0.110), (0.100, 0.112)), None, iw.FillOutcome.NOT_BETTER),  # no noise measured
        (((0.100, 0.130), (0.100, 0.099)), 0.004, iw.FillOutcome.FILLED),  # one half worse
    ],
)
def test_a_fill_is_kept_only_above_its_noise(monkeypatch, halves, noise, outcome):
    _match_once(monkeypatch)
    fixed, moving = _shifted_faces()
    monkeypatch.setattr(iw, "_held_out_scorer", _scorer((halves, noise), _NO_GAIN))
    none = np.empty((0, 2))
    warp, got, detail = iw._fill_cut(
        fixed, moving, 92.8, IDENTITY, None, none, none, none, 0, _cfg()
    )
    assert got is outcome
    assert (warp is not None) is (outcome is iw.FillOutcome.FILLED)
    assert detail.noise == noise


def test_a_fill_must_beat_the_scrambled_fills_at_its_cut(monkeypatch):
    # The same fill (3.7 times its noise) at a cut where scrambled fills gain 2.0 by
    # themselves: bar 2.0 + 1.84, not kept.
    _match_once(monkeypatch)
    fixed, moving = _shifted_faces()
    real = (((0.100, 0.110), (0.100, 0.112)), 0.003)
    monkeypatch.setattr(
        iw, "_held_out_scorer", _scorer(real, (((0.1, 0.106), (0.1, 0.106)), 0.003))
    )
    none = np.empty((0, 2))
    warp, got, detail = iw._fill_cut(
        fixed, moving, 92.8, IDENTITY, None, none, none, none, 0, _cfg()
    )
    assert got is iw.FillOutcome.NOT_BETTER and warp is None
    assert detail.centre == pytest.approx(2.0) and detail.bar == pytest.approx(3.84, abs=0.01)
    assert "fills from scrambled matches +2.0 here, so the bar is 3.8" in detail.describe()
    assert detail.as_dict()["kept"] is False and detail.as_dict()["null_z"] == pytest.approx(
        [2.0] * 4
    )


def test_a_scrambled_fill_that_cannot_be_scored_counts_as_no_gain(monkeypatch):
    _match_once(monkeypatch)
    fixed, moving = _shifted_faces()
    real = (((0.100, 0.110), (0.100, 0.112)), 0.003)
    monkeypatch.setattr(iw, "_held_out_scorer", _scorer(real, ((None, None), None)))
    none = np.empty((0, 2))
    _warp, got, detail = iw._fill_cut(
        fixed, moving, 92.8, IDENTITY, None, none, none, none, 0, _cfg()
    )
    assert detail.null_z == (0.0,) * iw._NULL_FILLS and got is iw.FillOutcome.FILLED


def test_null_spread_pools_the_cuts_and_flags_a_run_unlike_the_stacks():
    s = iw.NullSpread.pooled([(1.0, 3.0), (0.0, 0.0, 3.0), (5.0,)])
    # sums of squares 2 and 6 over 1 + 2 degrees of freedom; the single score adds nothing
    assert s.df == 3 and s.variance == pytest.approx(8.0 / 3)
    assert iw.NullSpread.pooled([(1.0,)]) is None
    lo, hi = iw.NullSpread(1.0, 36).chance
    assert lo < 1 < hi and hi == pytest.approx(1.19, abs=0.01)
    assert iw.NullSpread(1.0, 36).describe().endswith("chance gives 0.80 to 1.19)")
    assert "more than chance" in iw.NullSpread(1.5**2, 36).describe()
    assert "less than chance" in iw.NullSpread(0.5**2, 36).describe()


def test_the_warp_is_undone_exactly():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 47000, (200, 2))
    # a 15% compression in x and a 10% stretch in y, so a swap of the two components shows
    dst = np.c_[0.85 * src[:, 0] + 3000, 1.10 * src[:, 1] - 2000]
    warp = fit_guarded_warp(src, dst, omega_max=0.3, smoothings=(5.0,))
    nodes = iw._Nodes((512, 512))
    field = nodes.field(warp, 92.8)
    y = nodes.pixels
    x = y - nodes.undo(field)
    inside = np.all((y > 20) & (y < 490), axis=1)
    assert np.abs(x + nodes.lookup(field, x) - y)[inside].max() < 0.3
    first = y - nodes.lookup(field, y)
    assert np.abs(first + nodes.lookup(field, first) - y)[inside].max() > 5


def test_the_scrambled_fills_depend_on_the_cut_only():
    # Each cut's generator is seeded from its index: other cuts get other scrambled fills, and
    # the same cut gets the same ones (whatever worker runs it).
    src = np.random.default_rng(1).uniform(0, 500, (50, 2))
    dst = src + 3.0

    def scrambled(k):
        return iw._scrambled(src, dst, np.random.default_rng([iw._CHECK_SEED, k]))

    assert np.array_equal(scrambled(3), scrambled(3))
    assert not np.allclose(scrambled(3), scrambled(4))
    # turned, not resized
    assert np.allclose(np.linalg.norm(scrambled(3) - src, axis=1), np.hypot(3.0, 3.0))


def test_gain_noise_from_tiles():
    rng = np.random.default_rng(0)
    a = rng.normal(size=128 * 128)
    b = a + rng.normal(size=a.size)
    tiles = (np.arange(a.size) // 128 // 32) * 4 + (np.arange(a.size) % 128) // 32  # 16 tiles
    assert iw._gain_noise(a, b, b, tiles, 0) == 0.0  # the same alignment twice: no spread
    c = a + rng.normal(size=a.size) * 0.5
    se = iw._gain_noise(a, b, c, tiles, 0)
    assert se > 0 and iw._gain_noise(a, b, c, tiles, 0) == se  # repeats exactly
    assert iw._gain_noise(a, b, c, np.minimum(tiles, 8), 0) is None  # 9 tiles: too few
    # the sums give the normalised cross-correlation
    sums = iw._tile_sums(a, c, tiles).sum(axis=0)
    assert float(iw._ncc_of_sums(sums)) == pytest.approx(np.corrcoef(a, c)[0, 1], abs=1e-12)


def test_fill_detail_reads_its_gain_and_noise():
    d = iw.FillDetail(33, 4, ((0.124, 0.151), (0.118, 0.139)), noise=0.006)
    assert d.gain == pytest.approx(0.024)
    assert d.describe().endswith("0.118 -> 0.139, gain 0.024 ± 0.006 (4.0 times its noise)")


# --------------------------------------------------------------------------- #
# a kept fill is held at zero where it does harm (1.18.0)
# --------------------------------------------------------------------------- #
def _patch_matches(shift):
    """The fill's matches on :func:`_shifted_faces`, those within 70 pixels of one point moved
    by ``shift`` pixels (a wrongly matched patch), and which they are."""
    fixed, moving = _shifted_faces()
    st = _cfg().settings
    src, dst, _ = _block_match_once(
        fixed, moving, None, method="ncc", grid=st.grid, half=st.half, search=st.search
    )
    patch = np.linalg.norm(src - [380.0, 140.0], axis=1) < 70
    dst = dst.copy()
    dst[patch] += shift
    return fixed, moving, src, dst, patch


@pytest.mark.parametrize("shift", [(0.0, 0.0), (6.0, -4.2)])
def test_the_matches_where_a_kept_fill_does_harm_are_found(shift):
    fixed, moving, src, dst, patch = _patch_matches(shift)
    cfg, none = _cfg(), np.empty((0, 2))
    rho = iw._match_rho(src, cfg.settings.half / 8, 92.8)
    warp = iw._fit_fill(src, dst, 92.8, none, rho, cfg.omega_max)
    kept = {}
    iw._held_out_scorer(fixed, moving, 92.8, IDENTITY, None, src, none, rho, cfg)(dst, kept)
    harmful = iw._harmful_matches(kept, src, warp)
    if not any(shift):
        assert not harmful.any()  # matches that are all right: no harm anywhere
        return
    assert (harmful & patch).sum() >= patch.sum() / 2  # most of the wrong patch
    # and nothing far from it (its neighbours at most)
    assert np.linalg.norm(src[harmful] - [380.0, 140.0], axis=1).max() < 70 * 1.5


def _recording_fits(monkeypatch, flagged, refit_passes=True):
    """``_fill_cut`` on :func:`_shifted_faces` with a passing check and ``flagged(n)`` as the
    harmful matches; returns the calls to ``_fit_fill`` as ``(src, pins)``, filled per call."""
    from dataclasses import replace

    real = (((0.100, 0.110), (0.100, 0.112)), 0.003)
    _match_once(monkeypatch)
    monkeypatch.setattr(iw, "_held_out_scorer", _scorer(real, _NO_GAIN))
    monkeypatch.setattr(iw, "_harmful_matches", lambda kept, src, warp: flagged(len(src)))
    fits = []
    fit = iw._fit_fill

    def recording(src, dst, pxf, pins, rho, omega, held=None):
        warp = fit(src, dst, pxf, pins, rho, omega, held)
        fits.append((src.copy(), np.asarray(pins).copy()))
        return warp if refit_passes or len(fits) == 1 else replace(warp, accepted=False)

    monkeypatch.setattr(iw, "_fit_fill", recording)
    return fits


# two join pins (Å) between the grid's matches, so no match falls on one
_JOIN_PINS = np.array([[130.5, 170.5], [350.5, 290.5]]) * 92.8


@pytest.mark.parametrize("refit_passes", [True, False])
def test_a_kept_fill_is_refitted_with_its_harmful_matches_held_at_zero(monkeypatch, refit_passes):
    fixed, moving = _shifted_faces()
    fits = _recording_fits(monkeypatch, lambda n: np.arange(n) < 3, refit_passes)
    none = np.empty((0, 2))
    warp, got, detail = iw._fill_cut(
        fixed, moving, 92.8, IDENTITY, None, none, none, _JOIN_PINS, 0, _cfg()
    )
    assert got is iw.FillOutcome.FILLED and warp.accepted
    (src, pins), (src2, pins2) = fits[0], fits[-1]
    assert len(fits) == 2 and len(src2) == len(src) - 3  # refitted once, without them
    # the joins stay pinned, and the harmful matches are pinned with them
    np.testing.assert_allclose(pins, _JOIN_PINS)
    np.testing.assert_allclose(pins2, np.vstack([_JOIN_PINS, src[:3] * 92.8]))
    assert detail.pinned == (3 if refit_passes else 0)
    assert ("held at zero around 3 matches" in detail.describe()) is refit_passes
    assert detail.as_dict()["pinned"] == detail.pinned


def test_a_kept_fill_is_kept_as_it_was_when_too_few_matches_would_remain(monkeypatch):
    fixed, moving = _shifted_faces()
    fits = _recording_fits(monkeypatch, lambda n: np.arange(n) >= 3)  # all but 3 do harm
    none = np.empty((0, 2))
    warp, got, detail = iw._fill_cut(
        fixed, moving, 92.8, IDENTITY, None, none, none, none, 0, _cfg()
    )
    assert got is iw.FillOutcome.FILLED and warp.accepted
    assert len(fits) == 1 and detail.pinned == 0  # no refit on 3 matches


def test_no_harm_is_found_without_a_kept_check_or_a_positive_noise(monkeypatch):
    fixed, moving, src, dst, _ = _patch_matches((6.0, -4.2))
    cfg, none = _cfg(), np.empty((0, 2))
    rho = iw._match_rho(src, cfg.settings.half / 8, 92.8)
    warp = iw._fit_fill(src, dst, 92.8, none, rho, cfg.omega_max)
    assert not iw._harmful_matches({}, src, warp).any()  # the check kept nothing
    kept = {}
    iw._held_out_scorer(fixed, moving, 92.8, IDENTITY, None, src, none, rho, cfg)(dst, kept)
    monkeypatch.setattr(iw, "_blocked_noise", lambda *a: 0.0)
    assert not iw._harmful_matches(kept, src, warp).any()  # no noise: no verdict


def test_a_kept_fill_records_the_joined_pairs_it_holds(monkeypatch):
    # Without a radius nothing is held and no pull is recorded; a radius no pair reaches keeps
    # the fill exactly as without one; a small radius holds pairs and leaves none beyond it.
    _smoothed_rung(monkeypatch, 100.0)
    _match_once(monkeypatch)
    real = (((0.100, 0.110), (0.100, 0.112)), 0.003)
    monkeypatch.setattr(iw, "_harmful_matches", lambda kept, src, warp: np.zeros(len(src), bool))
    fixed, moving = _shifted_faces()
    top = np.array([[9000.0, 11000.0], [24000.0, 30500.0], [39000.0, 8000.0], [20500, 21000.0]])
    pins = np.vstack([top, top + 5.0])
    none = np.empty((0, 2))
    out = {}
    for radius in (None, 1e9, 1.0):
        monkeypatch.setattr(iw, "_held_out_scorer", _scorer(real, _NO_GAIN))
        out[radius] = iw._fill_cut(
            fixed, moving, 92.8, IDENTITY, None, none, none, pins, 0, _cfg(), radius
        )
    for radius, (warp, outcome, _) in out.items():
        assert outcome is iw.FillOutcome.FILLED and warp.accepted, radius
    assert out[None][2].held == 0 and out[None][2].pull_left is None
    np.testing.assert_array_equal(out[1e9][0].displacement(pins), out[None][0].displacement(pins))
    assert out[1e9][2].held == 0 and out[1e9][2].pull_left > 1.0, "setup: the fill pulls pairs"
    held = out[1.0][2]
    assert held.held > 0 and held.pull_left <= 1.0
    assert held.as_dict()["held"] == held.held and "held exactly" in held.describe()


def _held_pairs_cut(monkeypatch, radius, **patches):
    """``_fill_cut`` on :func:`_shifted_faces` on rung 100 with 4 joined pairs (5 Å apart);
    returns its result, the pins, and the ``held`` given to every ``_fit_fill`` as ``(n src,
    n pins, held)``."""
    _smoothed_rung(monkeypatch, 100.0)
    _match_once(monkeypatch)
    for name, value in patches.items():
        monkeypatch.setattr(iw, name, value)
    calls = []
    fit = iw._fit_fill

    def recording(src, dst, pxf, pins, rho, omega, held=None):
        calls.append((len(src), len(pins), None if held is None else np.array(held)))
        return fit(src, dst, pxf, pins, rho, omega, held)

    monkeypatch.setattr(iw, "_fit_fill", recording)
    fixed, moving = _shifted_faces()
    top = np.array([[9000.0, 11000.0], [24000.0, 30500.0], [39000.0, 8000.0], [20500, 21000.0]])
    pins = np.vstack([top, top + 5.0])
    none = np.empty((0, 2))
    got = iw._fill_cut(fixed, moving, 92.8, IDENTITY, None, none, none, pins, 0, _cfg(), radius)
    return got, pins, calls


def test_the_held_out_check_holds_the_same_pairs_as_the_fill(monkeypatch):
    # The half fills, of the real matches and of the scrambled ones, hold exactly the pairs the
    # cut's fill holds.
    (_, _, detail), pins, calls = _held_pairs_cut(monkeypatch, 1.0)
    assert detail.held > 0
    n_src = calls[0][0]
    halves = [c for c in calls if c[0] < n_src]
    assert len(halves) == 2 * (1 + iw._NULL_FILLS)
    final = [c for c in calls if c[0] == n_src and c[2] is not None][-1][2]
    assert final.sum() == 2 * detail.held
    for _, n_pins, held in halves:
        assert n_pins == len(pins)
        np.testing.assert_array_equal(held, final)


def test_the_region_steps_refit_keeps_the_held_pairs(monkeypatch):
    # The refit without the harmful matches starts from the held pairs (the harmful matches,
    # appended to the pins, are not held exactly) and leaves no pair beyond the radius.
    real = (((0.100, 0.110), (0.100, 0.112)), 0.003)
    (_, outcome, detail), pins, calls = _held_pairs_cut(
        monkeypatch,
        1.0,
        _held_out_scorer=_scorer(real, _NO_GAIN),
        _harmful_matches=lambda kept, src, warp: np.arange(len(src)) < 3,
    )
    assert outcome is iw.FillOutcome.FILLED and detail.pinned == 3 and detail.held > 0
    n_src = calls[0][0]
    before = [c for c in calls if c[0] == n_src and c[2] is not None][-1][2]
    refits = [c for c in calls if c[0] == n_src - 3]
    assert refits and all(n_pins == len(pins) + 3 for _, n_pins, _ in refits)
    np.testing.assert_array_equal(refits[0][2][: len(pins)], before)
    assert not any(held[len(pins) :].any() for _, _, held in refits)
    assert detail.pull_left <= 1.0
