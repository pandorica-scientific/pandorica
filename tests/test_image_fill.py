# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Image-fill settings from the pixel size (:mod:`pandorica.stitch.image_warp`)."""

import numpy as np
import pytest

from pandorica.stitch import image_warp as iw
from pandorica.stitch.dataset import Dataset, Section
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
        (1000.0, (1, 1, 8, 8, 2)),  # Review Focus 5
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
    res = iw.image_residual_warps(ds, [dict(IDENTITY)] * 2)
    assert seen["faces"] == (9, 4) and seen["mask"] == 22
    assert (seen["half"], seen["search"], seen["grid"]) == (58, 58, 16)
    assert res.settings.half == 58 and len(res.warps) == 1


# --------------------------------------------------------------------------- #
# outcomes: filled, too few matches, refused by the guard
# --------------------------------------------------------------------------- #
def _grid_matches(n, size=64):
    """``n`` matches spread over a face, each moved by zero (src == dst), in face pixels."""
    side = int(np.ceil(np.sqrt(n)))
    g = np.linspace(8, size - 8, side)
    pts = np.array([(x, y) for x in g for y in g][:n], dtype=float)
    return pts, pts.copy(), np.ones(n)


def _refused_warp():
    w = fit_guarded_warp(np.empty((0, 2)), np.empty((0, 2)))  # not the patched one
    w.accepted = False
    return w


@pytest.mark.parametrize(
    "n_matches, guard_ok, outcome, accepted",
    [(2, True, iw.TOO_FEW, False), (30, True, iw.FILLED, True), (30, False, iw.REFUSED, False)],
)
def test_image_fill_outcomes(monkeypatch, n_matches, guard_ok, outcome, accepted):
    monkeypatch.setattr(iw, "_faces", lambda *a: _flat_faces(2))
    monkeypatch.setattr(iw, "block_match", lambda *a, **k: _grid_matches(n_matches))
    if not guard_ok:
        monkeypatch.setattr(iw, "fit_guarded_warp", lambda *a, **k: _refused_warp())
    ds = Dataset(folder=".", sections=[_sec(0, 23.2), _sec(1, 23.2)])
    res = iw.image_residual_warps(ds, [dict(IDENTITY)] * 2)
    assert res.outcomes == [outcome] and res.warps[0].accepted is accepted


def test_image_fill_missing_face_is_no_fill(monkeypatch):
    faces = _flat_faces(2)
    faces[1] = (None, None, 1.0)
    monkeypatch.setattr(iw, "_faces", lambda *a: faces)
    ds = Dataset(folder=".", sections=[_sec(0, 23.2), _sec(1, 23.2)])
    res = iw.image_residual_warps(ds, [dict(IDENTITY)] * 2)
    assert res.outcomes == [iw.NO_FACES] and res.warps[0].accepted is False


def test_fill_summary_counts_each_outcome():
    res = iw.FillResult(
        warps=[],
        settings=iw.fill_settings(23.2),
        outcomes=[iw.FILLED, iw.TOO_FEW, iw.TOO_FEW, iw.REFUSED],
    )
    assert res.summary() == "1/4 interfaces filled (2 too few matches, 1 refused by the guard)"
    assert iw.FillResult([], iw.fill_settings(None), [iw.FILLED]).summary() == (
        "1/1 interfaces filled"
    )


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
    res = iw.image_residual_warps(ds, [dict(IDENTITY)] * 2)
    assert res.outcomes == [iw.FACE_TOO_SMALL] and res.warps[0].accepted is False
    need = 2 * (res.settings.half + res.settings.search)
    assert f"{size} x {size} pixels" in res.note and f"{need} pixels" in res.note


def test_fill_summary_counts_faces_too_small():
    res = iw.FillResult([], iw.fill_settings(4.0), [iw.FACE_TOO_SMALL] * 2)
    assert res.summary() == "0/2 interfaces filled (2 too small for the window)"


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
    res = iw.image_residual_warps(ds, [dict(IDENTITY)] * 2)
    assert seen["faces"] == (10, 4) and res.settings.half == 64
    assert "no calibrated pixel size" in res.settings.note


def test_fill_notes_for_the_log():
    st = iw.fill_settings(4.0, note="sections differ in pixel size")
    res = iw.FillResult([], st, [iw.FACE_TOO_SMALL], note="faces of 89 x 89 pixels")
    assert res.notes() == ["sections differ in pixel size", "faces of 89 x 89 pixels"]
    assert iw.FillResult([], iw.fill_settings(23.2), [iw.FILLED]).notes() == []
