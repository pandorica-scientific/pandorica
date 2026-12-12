# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Image-fill settings from the pixel size (:mod:`pandorica.stitch.image_warp`)."""

import warnings

import numpy as np
import pytest

from pandorica.stitch import image_warp as iw
from pandorica.stitch.dataset import Dataset, Section
from pandorica.stitch.match import disagreeing_matches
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


def test_stack_pixel_size_notes_a_mismatch():
    px, note = iw.stack_pixel_size(Dataset(folder=".", sections=[_sec(0, 25.72), _sec(1, 26.5)]))
    assert px == 25.72 and "26.5" in note


def test_stack_pixel_size_agreeing_sections_no_note():
    px, note = iw.stack_pixel_size(Dataset(folder=".", sections=[_sec(0, 23.2), _sec(1, 23.25)]))
    assert px == 23.2 and note is None


def test_image_fill_uses_the_scaled_settings(monkeypatch):
    seen = {}

    def faces(ds, n, d, inv):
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
# outcomes: filled, too few matches, refused by the guard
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
        (30, True, iw.FillOutcome.FILLED, True),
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
                iw.FillOutcome.DISAGREE,
            ],
            "1/4 interfaces filled (2 refused by the guard, 1 with disagreeing matches)",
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
    from pandorica.stitch.match import block_match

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
def test_stack_pixel_size_skips_a_placeholder():
    px, note = iw.stack_pixel_size(Dataset(folder=".", sections=[_sec(0, 1.0), _sec(1, 1.0)]))
    assert px is None and "no calibrated pixel size" in note
    px, note = iw.stack_pixel_size(Dataset(folder=".", sections=[_sec(0, 23.2), _sec(1, 1.0)]))
    assert px == 23.2 and "s1" in note


def test_image_fill_placeholder_pixel_size_uses_the_tuned_settings(monkeypatch):
    seen = {}

    def faces(ds, n, d, inv):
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
# the fill refuses an accepted warp whose matches disagree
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
    monkeypatch.setattr(iw, "_faces", lambda *a: _flat_faces(2))
    monkeypatch.setattr(iw, "block_match", lambda *a, **k: _matches_with_a_false_one())
    warp = _identity_warp(guard_ok)
    monkeypatch.setattr(iw, "fit_guarded_warp", lambda *a, **k: warp)
    ds = Dataset(folder=".", sections=[_sec(0, 23.2), _sec(1, 23.2)])
    return iw.image_residual_warps(ds, [IDENTITY] * 2, **kw)


def test_image_fill_disagreeing_matches_is_no_fill(monkeypatch):
    calls = _watch_the_test(monkeypatch)
    res = _fill_one_interface(monkeypatch)
    assert res.outcomes == [iw.FillOutcome.DISAGREE] and res.warps[0].accepted is False
    st = res.settings
    want = {"search": st.search, "tolerance": st.match_tolerance, "near": st.half / 8}
    assert calls == [{**want, "threshold": 3.0}]


def test_image_fill_guard_refusal_is_not_tested(monkeypatch):
    calls = _watch_the_test(monkeypatch)
    res = _fill_one_interface(monkeypatch, guard_ok=False)
    assert res.outcomes == [iw.FillOutcome.REFUSED] and calls == []


def test_image_fill_disagreement_test_can_be_turned_off(monkeypatch):
    res = _fill_one_interface(monkeypatch, disagreement_threshold=None)
    assert res.outcomes == [iw.FillOutcome.FILLED] and res.warps[0].accepted is True
