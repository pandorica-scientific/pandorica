# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Tests for ``FaceEnds``, the microtubule ends at one section face held as arrays.

``face_endpoints`` returned a list of dicts up to 1.11.0. The reference functions below are
that code, kept here so the array version is checked against it value for value: the stitch
must give byte-identical results.
"""

import copy
import pickle
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from pandorica.stitch.geometry import id_groups
from pandorica.stitch.matching.mt_endpoints import (
    DIR_LEN_A,
    DIR_SKIP_A,
    FACE_ZONE_A,
    FaceEnds,
    _chord,
    face_endpoints,
)
from pandorica.stitch.transform.solver import make_pose, pose_from_matrix
from tests.rounding import assert_same_numbers


def _reference_face_endpoints(coords, face, zone_A=FACE_ZONE_A):
    """``face_endpoints`` as of 1.11.0 (a list of dicts)."""
    coords = np.asarray(coords, dtype=float)
    top = face == "top"
    z_face = coords[:, 3].max() if top else coords[:, 3].min()
    sign = 1.0 if top else -1.0
    out = []
    for g in id_groups(coords[:, 0].astype(int)):
        p = coords[g, 1:4]
        if len(p) < 2:
            continue
        last_is_tip = p[-1, 2] >= p[0, 2] if top else p[-1, 2] <= p[0, 2]
        if last_is_tip:
            p = p[::-1]
        zgap = sign * (z_face - p[0, 2])
        if zgap > zone_A:
            continue
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        d = _chord(p, arc, DIR_SKIP_A, DIR_SKIP_A + DIR_LEN_A)
        if d is None:
            d = _chord(p, arc, 0.0, arc[-1])
        if d is None:
            d = np.array([0.0, 0.0, sign])
        out.append(
            {
                "id": int(coords[g[0], 0]),
                "end": int(last_is_tip),
                "pos": p[0].copy(),
                "dir": sign * d,
                "zgap": float(zgap),
            }
        )
    return out


def _reference_transform(endpoints, pose):
    """``geometry.transform_endpoints`` as of 1.11.0, one end at a time."""
    lin = np.array([[pose.l00, pose.l01], [pose.l10, pose.l11]], float)
    out = []
    for e in endpoints:
        pos = np.array(e["pos"], dtype=float)
        d = np.array(e["dir"], dtype=float)
        pos[:2] = (pos[:2][None, :] @ lin.T + np.array([pose.tx, pose.ty]))[0]
        d[:2] = lin @ d[:2]
        out.append({**e, "pos": pos, "dir": d / max(np.linalg.norm(d), 1e-12)})
    return out


def _random_graph(rng, n_mt=1500, z_top=2000.0):
    """Wavy microtubules with shuffled ids, some short, some far from either face."""
    rows = []
    ids = rng.permutation(np.arange(5, 5 + n_mt))
    for mt_id in ids:
        n = int(rng.integers(1, 12))
        z0 = rng.uniform(-200.0, z_top + 200.0)
        z = z0 + np.cumsum(rng.normal(150.0, 120.0, n)) * rng.choice([-1.0, 1.0])
        xy = rng.uniform(0, 40000, 2) + np.cumsum(rng.normal(0, 60.0, (n, 2)), axis=0)
        rows.extend([mt_id, x, y, zz] for (x, y), zz in zip(xy, z, strict=True))
    return np.array(rows, float)


def _assert_same(ends: FaceEnds, ref: list):
    assert len(ends) == len(ref)
    if not ref:
        return
    np.testing.assert_array_equal(ends.ids, [e["id"] for e in ref])
    np.testing.assert_array_equal(ends.end, [e["end"] for e in ref])
    # Exact with Accelerate; 1.11.0 moved an end with a library matrix product (tests/rounding.py).
    assert_same_numbers(ends.pos, np.array([e["pos"] for e in ref]), atol=1e-9)
    assert_same_numbers(ends.dir, np.array([e["dir"] for e in ref]), atol=1e-12)
    np.testing.assert_array_equal(ends.zgap, [e["zgap"] for e in ref])


@pytest.mark.parametrize("face", ["top", "bottom"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_face_endpoints_equal_the_dict_version_value_for_value(face, seed):
    coords = _random_graph(np.random.default_rng(seed))
    _assert_same(face_endpoints(coords, face), _reference_face_endpoints(coords, face))


def test_face_endpoints_of_an_empty_graph_is_empty():
    ends = face_endpoints(np.empty((0, 4)), "top")
    assert len(ends) == 0
    assert ends.xy.shape == (0, 2)
    assert ends.pos.shape == (0, 3)


def test_xy_is_the_in_plane_part_of_pos():
    ends = face_endpoints(_random_graph(np.random.default_rng(3)), "top")
    np.testing.assert_array_equal(ends.xy, ends.pos[:, :2])


def test_take_keeps_the_given_order_and_every_field():
    ends = face_endpoints(_random_graph(np.random.default_rng(4)), "top")
    idx = np.array([5, 0, 3])
    sub = ends.take(idx)
    for name in ("ids", "end", "pos", "dir", "zgap"):
        np.testing.assert_array_equal(getattr(sub, name), getattr(ends, name)[idx])


@pytest.mark.parametrize(
    "pose",
    [
        make_pose(17.3, 1234.5, -987.25, 1.0),
        make_pose(-131.5, -116.0, 241.0, 0.97),
        pose_from_matrix(np.array([[1.03, 0.02], [-0.01, 0.95]]), np.array([50.0, -70.0])),
    ],
)
def test_moved_equals_moving_one_end_at_a_time(pose):
    coords = _random_graph(np.random.default_rng(5))
    ends = face_endpoints(coords, "bottom")
    _assert_same(
        ends.moved(pose), _reference_transform(_reference_face_endpoints(coords, "bottom"), pose)
    )


def test_index_of_finds_each_id():
    ends = face_endpoints(_random_graph(np.random.default_rng(7)), "top")
    rows = [len(ends) - 1, 0, len(ends) // 2]
    np.testing.assert_array_equal(ends.index_of(ends.ids[rows]), rows)


def test_index_of_an_unknown_id_raises():
    ends = face_endpoints(_random_graph(np.random.default_rng(8)), "top")
    with pytest.raises(KeyError):
        ends.index_of([-1])


def test_with_xy_replaces_only_the_in_plane_position():
    ends = face_endpoints(_random_graph(np.random.default_rng(9)), "top")
    xy = ends.xy + 10.0
    out = ends.with_xy(xy)
    np.testing.assert_array_equal(out.xy, xy)
    np.testing.assert_array_equal(out.pos[:, 2], ends.pos[:, 2])
    np.testing.assert_array_equal(out.dir, ends.dir)


def _all_arrays(ends: FaceEnds):
    names = ("ids", "end", "pos", "dir", "zgap", "xy", "trace")
    return {name: getattr(ends, name) for name in names}


def test_face_ends_cannot_be_changed_in_place():
    # ``xy`` is cached from ``pos``: a write to ``pos`` would leave it stale. What is made from
    # the ends (``moved`` and the rest) are new ends; the ends stay as they were.
    ends = face_endpoints(_random_graph(np.random.default_rng(3), n_mt=20), "top", with_trace=True)
    with pytest.raises(FrozenInstanceError):
        ends.pos = ends.pos.copy()
    before = {name: array.copy() for name, array in _all_arrays(ends).items()}
    made = {
        "face_endpoints": ends,
        "take": ends.take([2, 0]),
        "moved": ends.moved(make_pose(10.0, 5.0, -3.0)),
        "with_xy": ends.with_xy(ends.xy + 1.0),
        "pickled": pickle.loads(pickle.dumps(ends)),
        # Protocol 5 keeps a read-only array read-only by itself; these two need __reduce__.
        "pickled with protocol 4": pickle.loads(pickle.dumps(ends, protocol=4)),
        "deep copy": copy.deepcopy(ends),
    }
    for how, e in made.items():
        for name, array in _all_arrays(e).items():
            with pytest.raises(ValueError, match="read-only"):
                array[...] = 0
            assert not array.flags.writeable, (how, name)
    for name, array in _all_arrays(ends).items():
        np.testing.assert_array_equal(array, before[name], err_msg=name)


def test_face_ends_keep_their_own_copy_of_the_given_arrays():
    pos = np.zeros((2, 3))
    ends = FaceEnds(np.arange(2), np.zeros(2, np.int8), pos, np.ones((2, 3)), np.zeros(2))
    assert ends.xy[0, 0] == 0.0
    pos[0, 0] = 1.0  # the caller's array stays theirs and writable; the ends do not change
    assert ends.pos[0, 0] == 0.0 and ends.xy[0, 0] == 0.0
