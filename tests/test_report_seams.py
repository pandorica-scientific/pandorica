# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The seam keeper: face pictures, warp arrows, joined, possible and free ends, section counts."""

import base64

import cv2
import numpy as np
import pytest

from pandorica.stitch.possible import PossibleTips
from pandorica.stitch.report.seams import SeamKeeper

PX = 10.0  # Å per canvas pixel


def _feed(keeper, vol, chunk=5):
    for z in range(0, len(vol), chunk):
        keeper.write(vol[z : z + chunk])


def _decode(url):
    raw = base64.b64decode(url.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)


def _z_volume(shape, dtype=np.uint8):
    vol = np.zeros(shape, dtype=dtype)
    vol += np.arange(shape[0], dtype=dtype)[:, None, None]
    return vol


def test_a_face_is_the_mean_of_its_outermost_slices():
    k = SeamKeeper(["a", "b"])
    k.begin((24, 40, 80), [12, 12], np.uint8, PX)
    _feed(k, _z_volume((24, 40, 80)))
    assert np.allclose(k.face_mean(0, "lower"), np.mean(range(3, 12)))
    assert np.allclose(k.face_mean(0, "upper"), np.mean(range(12, 21)))
    (seam,) = k.seam_data()["seams"]
    assert _decode(seam["a"]).shape == (40, 80)
    assert _decode(seam["b"]).shape == (40, 80)


def test_faces_of_a_float16_volume_are_taken():
    k = SeamKeeper(["a", "b"])
    k.begin((24, 40, 80), [12, 12], np.float16, PX)
    vol = _z_volume((24, 40, 80), np.float16) + np.float16(0.5)
    _feed(k, vol, chunk=1)
    assert np.allclose(k.face_mean(0, "upper"), np.mean(range(12, 21)) + 0.5)


def test_a_large_canvas_is_shrunk_to_at_most_max_side():
    k = SeamKeeper(["a", "b"], max_side=50)
    k.begin((24, 40, 120), [12, 12], np.uint8, PX)
    _feed(k, _z_volume((24, 40, 120)) + 1)
    data = k.seam_data()
    assert (data["w"], data["h"]) == (40, 13)
    assert _decode(data["seams"][0]["a"]).shape == (13, 40)


def test_uncovered_canvas_stays_black():
    k = SeamKeeper(["a", "b"])
    k.begin((24, 40, 80), [12, 12], np.uint8, PX)
    vol = np.random.default_rng(0).integers(50, 200, (24, 40, 80)).astype(np.uint8)
    vol[:, :, 60:] = 0  # the section's footprint does not reach the canvas' right edge
    _feed(k, vol)
    img = _decode(k.seam_data()["seams"][0]["a"])
    assert img[:, 64:].max() <= 8  # JPEG ringing at most
    assert img[:, :56].mean() > 60


def _chain_rows(fid, sec, pts):
    pts = np.asarray(pts, dtype=float)
    rows = np.column_stack([np.full(len(pts), fid), pts])
    return rows, np.full(len(pts), sec)


def _stack(*parts):
    rows = np.concatenate([p[0] for p in parts])
    sec = np.concatenate([p[1] for p in parts])
    return rows, sec


def test_the_extended_ends_give_the_distance_at_the_cut():
    # Section 0's piece rises 1 Å in Z per 1 Å in X towards the cut at Z = 1000 and ends 100 Å
    # below it; section 1's piece starts 100 Å above it, rising the same way, 30 Å off in Y.
    lower = [(500 + d, 500, 900 + d) for d in (-400, -300, -200, -100, 0)]
    upper = [(600 + d + 100, 530, 1100 + d) for d in (0, 100, 200, 300)]
    rows, sec = _stack(_chain_rows(7, 0, lower), _chain_rows(7, 1, upper))
    k = SeamKeeper(["a", "b"])
    k.keep_joins(rows, sec, [1000.0])
    (pair,) = k.pairs(0)
    # Lower: (500, 500, 900) + 100·(1, 0, 1) -> (600, 500); upper: (700, 530, 1100) - 100·(1, 0, 1)
    # -> (600, 530): 30 Å apart at the cut, where the end points are 104 Å apart.
    assert pair[:4] == pytest.approx([600, 500, 600, 530], abs=1.0)
    assert pair[4] == pytest.approx(30.0, abs=1.0)


@pytest.mark.parametrize(
    "lower",
    [
        [(500 + d, 500, 1100 + d) for d in (-300, -200, -100, 0)],  # ends past the plane
        [(500 + d, 500, 990 + 0.05 * d) for d in (-3000, -2000, -1000, 0)],  # nearly flat
        [(500, 500, -500 + d) for d in (-200, -100, 0)],  # the plane 1500 Å away
    ],
)
def test_an_end_past_the_plane_or_far_or_flat_uses_the_end_point(lower):
    upper = [(800, 500, 1100), (800, 500, 1300)]
    rows, sec = _stack(_chain_rows(3, 0, lower), _chain_rows(3, 1, upper))
    k = SeamKeeper(["a", "b"])
    k.keep_joins(rows, sec, [1000.0])
    (pair,) = k.pairs(0)
    assert pair[:2] == pytest.approx(list(lower[-1][:2]), abs=1e-6)


def test_free_ends_are_traced_ends_within_600_A_of_the_cut():
    near = _chain_rows(1, 0, [(100, 100, 200), (110, 100, 700)])  # top end 300 Å below
    far = _chain_rows(2, 0, [(200, 100, 0), (210, 100, 200)])  # 800 Å below
    above = _chain_rows(3, 1, [(300, 100, 1400), (310, 100, 2000)])  # bottom end 400 Å above
    rows, sec = _stack(near, far, above)
    k = SeamKeeper(["a", "b"])
    k.keep_graph(rows, sec, np.ones(len(rows), bool), [])
    k.set_cuts([1000.0])
    assert k.free_ends(0) == ([(110.0, 100.0)], [(300.0, 100.0)])


def _tips(*joins) -> PossibleTips:
    """Possible joins given as ``(number, level, cut, lower row, upper row)``."""
    t = np.array(joins, dtype=np.int64)
    return PossibleTips(t[:, 0], t[:, 1], t[:, 2], t[:, 3:])


def _own_rows(parts) -> np.ndarray:
    """Each row's place in its section, where every section's pieces follow one another."""
    seen: dict[int, int] = {}
    rows = []
    for _, sec in parts:
        first = seen.get(int(sec[0]), 0)
        rows.append(np.arange(first, first + len(sec)))
        seen[int(sec[0])] = first + len(sec)
    return np.concatenate(rows)


# A possible join of filaments 1 and 2 across the cut at Z = 1000, each leaning 1 Å in X per Å of
# height, and one end on either side that found no partner.
_MAYBE = [
    _chain_rows(1, 0, [(-100, 500, 100), (500, 500, 700), (600, 500, 800), (700, 500, 900)]),
    _chain_rows(3, 0, [(3000, 500, 200), (3000, 500, 900)]),
    _chain_rows(2, 1, [(900, 560, 1100), (1000, 560, 1200), (1700, 560, 1900)]),
    _chain_rows(4, 1, [(5000, 500, 1100), (5000, 500, 1900)]),
]


def test_the_ends_of_a_possible_join_are_kept_apart_from_the_free_ones():
    rows, sec = _stack(*_MAYBE)
    k = SeamKeeper(["a", "b"])
    k.set_cuts([1000.0])
    k.keep_graph(rows, sec, np.ones(len(rows), bool), [], _own_rows(_MAYBE), _tips((7, 2, 0, 3, 0)))
    (found,) = k.possible(0)
    # Each end is carried straight on to the cut, as a joined one is: 60 Å apart there.
    assert found[:4] == pytest.approx([800, 500, 800, 560])
    assert found[4:] == [pytest.approx(60.0), 7, 2]
    assert k.free_ends(0) == ([(3000.0, 500.0)], [(5000.0, 500.0)])
    (seam,) = k.seam_data()["seams"]
    assert (len(seam["possible"]), len(seam["ends_a"]), len(seam["ends_b"])) == (1, 1, 1)
    assert seam["pairs"] == [] and seam["possible"][0][4:] == [60.0, 7, 2]
    assert k.graph_numbers()["possible"] == 1


def test_without_possible_joins_the_same_ends_are_free():
    rows, sec = _stack(*_MAYBE)
    k = SeamKeeper(["a", "b"])
    k.set_cuts([1000.0])
    k.keep_graph(rows, sec, np.ones(len(rows), bool), [])
    assert k.possible(0) == []
    assert [len(side) for side in k.free_ends(0)] == [2, 2]


def test_a_possible_join_that_lost_an_end_leaves_the_other_one_free():
    parts = _MAYBE[:2] + _MAYBE[3:]  # the clean-up removed filament 2
    rows, sec = _stack(*parts)
    own = np.concatenate([np.arange(6), [3, 4]])
    k = SeamKeeper(["a", "b"])
    k.set_cuts([1000.0])
    k.keep_graph(rows, sec, np.ones(len(rows), bool), [], own, _tips((7, 2, 0, 3, 0)))
    assert k.possible(0) == []
    assert [len(side) for side in k.free_ends(0)] == [2, 1]


def test_an_end_joined_below_can_have_a_possible_join_above():
    """A flat piece whose first point is its end at both faces: the chain runs on through it."""
    parts = [
        _chain_rows(1, 0, [(0, 0, 0), (0, 0, 990)]),
        _chain_rows(1, 1, [(0, 0, 1010), (900, 0, 1005)]),
        _chain_rows(2, 2, [(0, 40, 1030), (0, 40, 2000)]),
    ]
    rows, sec = _stack(*parts)
    k = SeamKeeper(["a", "b", "c"])
    k.keep_joins(rows, sec, [1000.0, 1020.0])
    k.keep_graph(rows, sec, np.ones(len(rows), bool), [], _own_rows(parts), _tips((1, 1, 1, 0, 0)))
    assert len(k.pairs(0)) == 1 and k.pairs(1) == []
    ((_, _, _, _, apart, number, level),) = k.possible(1)
    assert (number, level) == (1, 1) and apart == pytest.approx(40.0, abs=1.0)


def test_section_counts_use_traced_rows_and_removed_sections():
    parts = [
        _chain_rows(1, 0, [(0, 0, 0), (0, 0, 10)]),  # joined 0-1
        _chain_rows(1, 1, [(0, 0, 20), (0, 0, 30)]),
        _chain_rows(2, 0, [(5, 0, 0), (5, 0, 10)]),  # joined 0-2 across section 1
        _chain_rows(2, 1, [(5, 0, 20)]),  # a row drawn through the image, not traced
        _chain_rows(2, 2, [(5, 0, 40), (5, 0, 50)]),
        _chain_rows(3, 2, [(9, 0, 40), (9, 0, 50)]),  # alone
    ]
    rows, sec = _stack(*parts)
    traced = np.ones(len(rows), bool)
    traced[6] = False
    removed = [np.array([1, 1]), np.array([2, 2, 1])]
    k = SeamKeeper(["a", "b", "c"])
    k.keep_graph(rows, sec, traced, removed)
    assert k.section_counts() == [
        {"neighbour": 1, "skip": 1, "none": 0, "removed": 0},
        {"neighbour": 1, "skip": 0, "none": 0, "removed": 2},
        {"neighbour": 0, "skip": 1, "none": 1, "removed": 1},
    ]
    numbers = {"filaments": 3, "points": 11, "across": 2, "through_all": 1, "possible": 0}
    assert k.graph_numbers() == numbers


def test_arrows_lie_inside_the_covered_face_only():
    k = SeamKeeper(["a", "b"])
    k.begin((24, 100, 100), [12, 12], np.uint8, PX)
    field = np.zeros((26, 26, 2))
    field[..., 0] = 3.0  # 3 px along X everywhere
    k.keep_field(0, field, 99 / 25, 99 / 25)
    vol = np.full((24, 100, 100), 100, np.uint8)
    vol[:, :, :50] = 0  # covered only on the right half
    _feed(k, vol)
    seam = k.seam_data()["seams"][0]
    assert seam["arrows"]
    assert all(x >= 50 for x, y, dx, dy in seam["arrows"])
    assert seam["warp_median_A"] == pytest.approx(30.0)
    assert seam["arrow_max"] > 0 and seam["arrow_gain"] > 0


def test_without_a_volume_seams_have_ends_and_no_pictures():
    lower = [(1000, 1000, -200), (1000, 1000, 900)]
    upper = [(1010, 1000, 1100), (1010, 1000, 2000)]
    free = [(3000, 2000, 0), (3000, 2000, 950)]  # one end near the cut
    rows, sec = _stack(_chain_rows(1, 0, lower), _chain_rows(1, 1, upper), _chain_rows(2, 0, free))
    k = SeamKeeper(["a", "b"])
    k.keep_joins(rows, sec, [1000.0])
    k.keep_graph(rows, sec, np.ones(len(rows), bool), [])
    data = k.seam_data()
    (seam,) = data["seams"]
    assert seam["a"] is None and seam["b"] is None and seam["arrows"] == []
    assert len(seam["pairs"]) == 1 and len(seam["ends_a"]) == 1
    assert 0 < data["w"] <= 1000 and 0 < data["h"] <= 1000
    for x, y in seam["ends_a"]:
        assert 0 <= x <= data["w"] and 0 <= y <= data["h"]


def test_a_keeper_with_nothing_kept_has_no_seams():
    assert SeamKeeper(["a", "b"]).seam_data()["seams"] == []


def test_a_shrunk_face_is_the_mean_of_whole_blocks():
    # 123 x 61 pixels shrunk by 3: whole 3 x 3 blocks, the last column of pixels left out.
    k = SeamKeeper(["a", "b"], max_side=50)
    k.begin((24, 61, 123), [12, 12], np.uint8, PX)
    vol = np.random.default_rng(1).integers(1, 250, (24, 61, 123)).astype(np.uint8)
    _feed(k, vol)
    blocks = vol[3:12, :60, :123].astype(float).reshape(9, 20, 3, 41, 3).mean(axis=(0, 2, 4))
    mean = k.face_mean(0, "lower")
    assert mean.shape == (20, 41)
    assert np.abs(mean - blocks).max() <= 0.5  # each slice's block mean rounded to the grey level
    data = k.seam_data()
    assert (data["w"], data["h"]) == (41, 20)


def test_the_frame_maps_angstrom_by_the_whole_shrink_factor():
    k = SeamKeeper(["a", "b"], max_side=50)
    k.begin((24, 61, 123), [12, 12], np.uint8, PX)
    _w, _h, to_px = k._frame()
    assert to_px(3 * PX * 41, 3 * PX * 20) == pytest.approx((41.0, 20.0))


def test_face_pictures_are_encoded_once_when_nothing_changed(monkeypatch):
    from pandorica.stitch.report import seams

    k = SeamKeeper(["a", "b"])
    k.begin((24, 40, 80), [12, 12], np.uint8, PX)
    _feed(k, _z_volume((24, 40, 80)) + 1)
    calls = []
    real = seams._jpeg
    monkeypatch.setattr(seams, "_jpeg", lambda img: calls.append(1) or real(img))
    first = k.seam_data()
    second = k.seam_data()
    assert len(calls) == 2  # two faces, each once
    assert first["seams"][0]["a"] == second["seams"][0]["a"]


def test_face_sums_hold_four_bytes_per_picture_pixel():
    k = SeamKeeper(["a", "b"])
    k.begin((24, 40, 80), [12, 12], np.uint16, PX)
    _feed(k, _z_volume((24, 40, 80), np.uint16) + 1)
    for face in k._faces.values():
        assert face.total.nbytes == 4 * 40 * 80


@pytest.mark.parametrize(
    "with_volume, expected", [(True, [115.0, 235.0, None]), (False, [400.0, None, None])]
)
def test_cut_planes_come_from_the_slices_or_the_rows(with_volume, expected):
    k = SeamKeeper(["a", "b", "c", "d"])
    z_span = {0: (0.0, 300.0), 1: (500.0, 900.0)}  # rows of sections 0 and 1 only
    k.set_cut_planes([12, 12, 0, 10], z_span, PX, with_volume)
    planes = [None if c is None else round(c, 6) for c in k._cuts]
    if with_volume:
        assert planes[:2] == expected[:2]
    else:
        assert planes == expected
