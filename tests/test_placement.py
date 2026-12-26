# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Where a section lies on the one below: from the microtubule ends, the pictures, or both."""

import tracemalloc
from dataclasses import replace

import numpy as np
import pytest

from pandorica.stitch.matching.mt_endpoints import FaceEnds
from pandorica.stitch.matching.placement import (
    JOINS_LIMIT,
    PICTURES_LIMIT,
    FacePictures,
    Placement,
    _Ends,
    _pull,
    place,
)
from pandorica.stitch.transform.solver import IDENTITY, Pose, pose_from_matrix, rotation_matrix
from tests.cut_maker import make_cut, make_pictures

SIZE = 20000.0


def _pose(deg, shift, stretch=(1.0, 1.0)):
    return pose_from_matrix(rotation_matrix(deg) @ np.diag(stretch), np.asarray(shift, float))


def _off(found, cut_or_pose, at):
    """How far (median, Å) the placement puts the upper points from where they belong."""
    pose = getattr(cut_or_pose, "pose", cut_or_pose)
    return float(np.median(np.linalg.norm(found.pose.apply(at) - pose.apply(at), axis=1)))


@pytest.mark.parametrize(
    "deg, shift, stretch",
    [(0, (0, 0), (1, 1)), (137, (52000, -8000), (1, 1)), (-91, (300, 41000), (1.06, 0.97))],
)
def test_the_ends_alone_place_a_section_turned_and_moved_anywhere(deg, shift, stretch):
    cut = make_cut(n=120, size_A=SIZE, pose=_pose(deg, shift, stretch), seed=1)
    found = place(cut.lower, cut.upper)
    assert found.placed and _off(found, cut, cut.upper.xy) < 60


def test_the_pictures_alone_place_a_section():
    pose = _pose(64, (15000, -3000))
    fixed, moving, px = make_pictures(pose, size_A=SIZE, seed=2)
    none = FaceEnds.empty()
    found = place(none, none, fixed, moving, px)
    middle = np.array([[SIZE / 2, SIZE / 2]])
    assert found.placed and found.joins == 0
    assert _off(found, pose, middle) < 150


def test_a_common_lean_does_not_slide_the_section():
    """Microtubules that all lean one way, with height missing at the seam: bringing the ends
    together would move the section by lean × height, 600 Å here. The pictures see it."""
    pose = _pose(20, (6000, -2000))
    cut = make_cut(
        n=150, size_A=SIZE, pose=pose, lean=(2.0, 0.0), lean_sd=0.05, gap_A=300.0, seed=3
    )
    fixed, moving, px = make_pictures(pose, size_A=SIZE, seed=3)
    found = place(cut.lower, cut.upper, fixed, moving, px)
    assert found.placed and _off(found, cut, cut.upper.xy) < 150
    assert found.seam_height > 0


def test_microtubules_leaning_every_way_tell_the_missing_height_themselves():
    cut = make_cut(n=150, size_A=SIZE, pose=_pose(200, (900, 700)), gap_A=300.0, seed=4)
    found = place(cut.lower, cut.upper)
    assert found.seam_height == 300.0 and _off(found, cut, cut.upper.xy) < 60


@pytest.mark.parametrize("what", ["other", "mirrored"])
def test_sections_that_do_not_belong_together_are_not_placed(what):
    cut = make_cut(n=120, size_A=SIZE, seed=5)
    upper = make_cut(n=120, size_A=SIZE, seed=6).upper
    if what == "mirrored":
        flip = np.array([1.0, -1.0, 1.0])
        up = cut.upper
        upper = FaceEnds(up.ids, up.end, up.pos * flip, up.dir * flip, up.zgap)
    found = place(cut.lower, upper)
    assert not found.placed


def test_a_mirrored_section_is_never_turned_over_to_fit():
    """A stretch fitted to few ends could flip the section; such a map is not a placement."""
    flip = np.array([1.0, -1.0, 1.0])
    for seed in range(4):
        cut = make_cut(n=25, unrelated=0, size_A=SIZE, seed=seed)
        up = cut.upper
        mirrored = FaceEnds(up.ids, up.end, up.pos * flip, up.dir * flip, up.zgap)
        assert np.linalg.det(place(cut.lower, mirrored).pose.matrix) > 0


def test_pictures_of_different_places_are_not_placed():
    fixed, _, px = make_pictures(Pose(), size_A=SIZE, seed=7)
    _, moving, _ = make_pictures(Pose(), size_A=SIZE, seed=8)
    none = FaceEnds.empty()
    assert not place(none, none, fixed, moving, px).placed


@pytest.mark.parametrize("n_low, n_up", [(0, 0), (1, 9), (9, 1)])
def test_without_ends_and_pictures_nothing_is_placed(n_low, n_up):
    cut = make_cut(n=10, unrelated=0, seed=9)
    found = place(cut.lower.take(slice(n_low)), cut.upper.take(slice(n_up)))
    assert not found.placed and found.pose == IDENTITY


def test_a_face_without_data_at_its_border_or_anywhere_is_no_error():
    pose = _pose(10, (1000, 500))
    fixed, moving, px = make_pictures(pose, size_A=SIZE, seed=10)
    fixed[:, :60] = 0
    moving[150:] = 0
    none = FaceEnds.empty()
    found = place(none, none, fixed, moving, px)
    assert _off(found, pose, np.array([[SIZE / 2, SIZE / 2]])) < 150
    assert not place(none, none, np.zeros_like(fixed), moving, px).placed


def test_a_tiny_face_is_left_out_of_the_pictures():
    assert not FacePictures.usable(np.ones((40, 200)), np.ones((200, 200)))
    assert not FacePictures.usable(None, np.ones((200, 200)))


def test_the_same_input_gives_the_same_placement():
    cut = make_cut(n=60, size_A=SIZE, pose=_pose(33, (100, 200)), seed=11)
    a, b = place(cut.lower, cut.upper), place(cut.lower, cut.upper)
    assert a == b


def test_a_narrow_strip_of_microtubules_does_not_turn_the_section_over():
    """Ends along a line fit their own mirror image nearly as well: a free linear fit takes it."""
    rng = np.random.default_rng(12)
    n = 20
    at = np.column_stack([1000 * np.arange(n) + rng.normal(0, 200, n), rng.normal(0, 60, n)])
    up = np.column_stack([rng.normal(0, 0.05, (n, 2)), np.ones(n)])
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    ends = lambda xy, d: FaceEnds(  # noqa: E731
        np.arange(n), np.zeros(n), np.column_stack([xy, np.zeros(n)]), d, np.zeros(n)
    )
    found = place(ends(at, up), ends(at * [1, -1], up * [1, -1, 1]))
    assert np.linalg.det(found.pose.matrix) > 0


def test_the_pictures_overrule_a_few_more_joins():
    """Upright microtubules in even rows, one row traced on one side only: a shift by one row
    joins more of them. The pictures show that it is wrong."""
    rng = np.random.default_rng(13)
    x, y = (
        g.ravel() for g in np.meshgrid(np.arange(1500, 18500, 1500), np.arange(1000, 19000, 1500))
    )
    at = np.column_stack([x, y]) + rng.normal(0, 15, (len(x), 2))
    direction = np.column_stack([rng.normal(0, 0.02, (len(x), 2)), np.ones(len(x))])
    ends = lambda k: FaceEnds(  # noqa: E731
        np.flatnonzero(k),
        np.zeros(k.sum()),
        np.column_stack([at[k], np.zeros(k.sum())]),
        direction[k] / np.linalg.norm(direction[k], axis=1, keepdims=True),
        np.zeros(k.sum()),
    )
    lower, upper = ends(x < x.max()), ends(x > x.min())
    fixed, moving, px = make_pictures(Pose(), size_A=SIZE, seed=13, noise=0.3)
    assert _off(place(lower, upper), Pose(), upper.xy) > 1000  # the ends alone go wrong
    assert _off(place(lower, upper, fixed, moving, px), Pose(), upper.xy) < 100


def test_grey_values_around_zero_are_data():
    pose = _pose(25, (4000, -1000))
    fixed, moving, px = make_pictures(pose, size_A=SIZE, seed=14)
    none = FaceEnds.empty()
    found = place(none, none, fixed - 100, moving - 100, px)
    assert found.placed and _off(found, pose, np.array([[SIZE / 2, SIZE / 2]])) < 150


def _about_the_middle(deg, shift):
    middle = np.full(2, SIZE / 2)
    return _pose(deg, middle - rotation_matrix(deg) @ middle + shift)


@pytest.mark.parametrize("deg", [0, 90, 180, 211])
def test_the_pictures_agree_best_exactly_where_the_section_lies(deg):
    """The agreement is taken on halved pictures: their pixels must stand for the same places."""
    pose = _about_the_middle(deg, (900, -700))
    pictures = FacePictures(*make_pictures(pose, size_A=SIZE, seed=15, noise=0.0))
    steps = np.arange(-150.0, 151.0, 25.0)  # Å; a picture's pixel is 100 Å
    for axis in np.eye(2):
        z = [pictures._agreement(pose.matrix, pose.shift + s * axis) for s in steps]
        fit = np.polyfit(steps, z, 2)
        assert abs(-fit[1] / (2 * fit[0])) < 12


def test_the_search_over_the_pictures_lands_within_half_a_pixel():
    """Turned by half a turn: there a coarse pixel's corner and its middle lie furthest apart."""
    for seed in (0, 2):
        shift = np.random.default_rng(seed).uniform(-2000, 2000, 2)
        pose = _about_the_middle(180, shift)
        pictures = FacePictures(*make_pictures(pose, size_A=SIZE, seed=seed, noise=0.0))
        ((M, t),) = pictures.search()
        middle = np.full(2, SIZE / 2)
        assert np.abs(M @ middle + t - pose.apply(middle[None])[0]).max() < 105  # of 200 Å pixels


def _in_a_black_frame(z, deg, cut=0.12):
    """The picture as an aligned tomogram shows it: a turned field, nothing around it."""
    n, yx = len(z), np.mgrid[: len(z), : len(z)] - len(z) / 2
    turned = np.abs(np.tensordot(rotation_matrix(deg), yx, 1)).max(0)
    return np.where(turned < n / 2 * (1 - cut), z, 0.0).astype(np.float32)


@pytest.mark.parametrize("grey", [0.0, 1000.0])
def test_a_black_frame_and_the_grey_level_do_not_hide_that_the_pictures_agree(grey):
    pose = _about_the_middle(20, (900, -700))
    fixed, moving, px = make_pictures(pose, size_A=SIZE, seed=17, noise=2.0)
    whole = FacePictures(fixed, moving, px).z(pose.matrix, pose.shift)
    framed = [_in_a_black_frame(z + grey, deg) for z, deg in ((fixed, 9), (moving, -12))]
    pictures = FacePictures(*framed, px)
    assert pictures.z(pose.matrix, pose.shift) > 0.8 * whole > 10
    near = pose.shift + np.array([600.0, -500.0])
    assert np.linalg.norm(pictures.best_shift(pose.matrix, near) - pose.shift) < 110
    none = FaceEnds.empty()
    found = place(none, none, *framed, px)
    assert found.placed and _off(found, pose, np.full((1, 2), SIZE / 2)) < 150


@pytest.mark.parametrize("seed", range(4))
def test_dense_parallel_bundles_that_do_not_belong_together_are_not_placed(seed):
    """Nearly every end finds some partner there, and another one as good: that says nothing."""
    bundle = {"n": 100, "unrelated": 0, "size_A": 8000.0, "lean_sd": 0.1}
    lower = make_cut(seed=seed, **bundle).lower
    assert not place(lower, make_cut(seed=1000 + seed, **bundle).upper).placed


def test_a_dense_bundle_is_placed_on_its_own_other_half():
    cut = make_cut(n=100, unrelated=5, size_A=12000.0, lean_sd=0.3, pose=_pose(70, (0, 0)), seed=18)
    found = place(cut.lower, cut.upper)
    assert found.placed and _off(found, cut, cut.upper.xy) < 60


def test_microtubules_traced_twice_do_not_fill_the_memory():
    """The grid of the vote is cut by the spacing of the ends: that of copies would be 1 Å."""
    cut = make_cut(n=60, unrelated=0, size_A=1500.0, seed=19)
    twice = lambda e: e.take(np.repeat(np.arange(len(e)), 2))  # noqa: E731
    tracemalloc.start()
    place(twice(cut.lower), twice(cut.upper))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 100e6


def test_the_same_place_is_found_whichever_section_is_the_lower_one():
    """One face with far fewer ends than the other."""
    cut = make_cut(n=200, unrelated=0, size_A=SIZE, pose=_pose(30, (0, 0)), seed=20)
    few = cut.upper.take(np.arange(40))
    # Seen upside down, a microtubule that leans to the right on its way up leans to the left.
    over = lambda e: replace(e, dir=e.dir * [-1, -1, 1])  # noqa: E731
    up, down = place(cut.lower, few), place(over(few), over(cut.lower))
    assert up.placed and down.placed and up.joins == pytest.approx(down.joins, rel=0.05)
    there = down.pose.apply(up.pose.apply(few.xy))
    assert np.median(np.linalg.norm(there - few.xy, axis=1)) < 30


def test_a_section_is_placed_when_the_two_witnesses_together_reach_the_limit():
    seen = lambda joins, z: Placement(
        IDENTITY, joins * JOINS_LIMIT, z * PICTURES_LIMIT
    )  # noqa: E731
    assert seen(1.01, 0.0).placed and seen(0.0, 1.01).placed and seen(0.51, 0.5).placed
    assert not seen(0.98, 0.0).placed and not seen(0.0, 0.98).placed and not seen(0.5, 0.48).placed
    assert not seen(-9.0, 0.9).placed  # a bad witness is no witness, not one against


def test_a_section_is_stretched_as_its_ends_ask_but_not_beyond_the_limit(monkeypatch):
    at = np.random.default_rng(21).uniform(-4000, 4000, (60, 2))
    up = np.tile([0.0, 0.0, 1.0], (60, 1))
    face = lambda xy: FaceEnds(  # noqa: E731
        np.arange(60), np.zeros(60), np.column_stack([xy, np.zeros(60)]), up, np.zeros(60)
    )
    ends = _Ends(face(at * [0.92, 1.0]), face(at), 1000.0, 0.0)
    pulled = lambda: _pull(ends, np.eye(2), np.zeros(2), stretch=True)[0]  # noqa: E731
    np.testing.assert_allclose(pulled(), np.diag([0.92, 1.0]), atol=0.01)
    monkeypatch.setattr("pandorica.stitch.matching.placement._STRETCH", (0.95, 1.05))
    assert np.linalg.svd(pulled(), compute_uv=False)[1] >= 0.95
