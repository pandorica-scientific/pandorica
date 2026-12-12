# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""``Pose``: the same numbers as the pose dictionaries of 1.11.0, bit for bit."""

import json
import pickle

from dataclasses import FrozenInstanceError
from itertools import pairwise

import numpy as np
import pytest

from pandorica.stitch.transform import solver as sv
from pandorica.stitch.transform.solver import IDENTITY, Pose

_KEYS = ["Angle", "Tx", "Ty", "Scale", "L00", "L01", "L10", "L11"]


# 1.11.0, one dictionary per pose --------------------------------------------------------- #
def _ref_from_matrix(L, t):
    L = np.asarray(L, float)
    t = np.asarray(t, float)
    U, _s, Vt = np.linalg.svd(L)
    Rp = U @ Vt
    angle = float(np.degrees(np.arctan2(Rp[1, 0], Rp[0, 0])))
    scale = float(np.sqrt(abs(np.linalg.det(L))))
    return {
        "Angle": angle,
        "Tx": float(t[0]),
        "Ty": float(t[1]),
        "Scale": scale,
        "L00": float(L[0, 0]),
        "L01": float(L[0, 1]),
        "L10": float(L[1, 0]),
        "L11": float(L[1, 1]),
    }


def _ref_L(p):
    return np.array([[p["L00"], p["L01"]], [p["L10"], p["L11"]]], float)


def _ref_apply(p, xy):
    return np.asarray(xy, float) @ _ref_L(p).T + np.array([p["Tx"], p["Ty"]])


def _ref_compose(outer, inner):
    L_o, L_i = _ref_L(outer), _ref_L(inner)
    t = L_o @ np.array([inner["Tx"], inner["Ty"]]) + np.array([outer["Tx"], outer["Ty"]])
    return _ref_from_matrix(L_o @ L_i, t)


def _ref_invert(p):
    Li = np.linalg.inv(_ref_L(p))
    return _ref_from_matrix(Li, -Li @ np.array([p["Tx"], p["Ty"]]))


def _ref_to_pixel(p, px):
    out = dict(p)
    out["Tx"] = p["Tx"] / px
    out["Ty"] = p["Ty"] / px
    return out


def _random_matrices(n=300, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        a = rng.uniform(-180.0, 180.0)
        S = np.diag(rng.uniform(0.8, 1.25, 2))
        R = sv.rotation_matrix(a)
        L = R @ S @ np.array([[1.0, rng.normal(0, 0.05)], [0.0, 1.0]])
        yield L, rng.normal(0, 5000.0, 2)


def _same(pose, ref):
    """Every value equal, the sign of zero included, in the same key order."""
    d = pose.to_dict()
    return list(d) == _KEYS == list(ref) and json.dumps(d) == json.dumps(ref)


# ----------------------------------------------------------------------------------------- #
def test_identity_reads_as_before():
    assert IDENTITY.to_dict() == {
        "Angle": 0.0,
        "Tx": 0.0,
        "Ty": 0.0,
        "Scale": 1.0,
        "L00": 1.0,
        "L01": 0.0,
        "L10": 0.0,
        "L11": 1.0,
    }
    assert json.dumps(IDENTITY.to_dict()).count("-") == 0


def test_from_matrix_and_make_pose_give_the_old_values():
    for L, t in _random_matrices():
        assert _same(Pose.from_matrix(L, t), _ref_from_matrix(L, t))
        assert _same(sv.pose_from_matrix(L, t), _ref_from_matrix(L, t))
    assert _same(
        sv.make_pose(12.5, 3.0, -4.0, 1.1),
        _ref_from_matrix(1.1 * sv.rotation_matrix(12.5), [3.0, -4.0]),
    )


def test_apply_compose_inverse_and_pixels_give_the_old_values():
    xy = np.random.default_rng(1).normal(0, 3000.0, (500, 2))
    mats = list(_random_matrices(seed=2))
    for (La, ta), (Lb, tb) in pairwise(mats):
        a, b = Pose.from_matrix(La, ta), Pose.from_matrix(Lb, tb)
        ra, rb = _ref_from_matrix(La, ta), _ref_from_matrix(Lb, tb)
        assert np.array_equal(a.apply(xy), _ref_apply(ra, xy))
        assert _same(a.compose(b), _ref_compose(ra, rb))
        assert _same(a.inverse(), _ref_invert(ra))
        assert _same(a.to_pixel(23.2), _ref_to_pixel(ra, 23.2))
        assert np.array_equal(a.matrix, _ref_L(ra))


def test_dictionary_round_trip_keeps_every_value():
    for L, t in _random_matrices(n=50, seed=3):
        p = Pose.from_matrix(L, t)
        assert Pose.from_dict(p.to_dict()) == p
        assert Pose.from_dict(json.loads(json.dumps(p.to_dict()))) == p


def test_from_dict_of_a_similarity_without_the_matrix():
    p = Pose.from_dict({"Angle": 30.0, "Tx": 5.0, "Ty": -2.0, "Scale": 1.2})
    assert p == sv.make_pose(30.0, 5.0, -2.0, 1.2)


def test_pose_is_frozen_and_survives_pickling():
    p = sv.make_pose(10.0, 1.0, 2.0)
    with pytest.raises(FrozenInstanceError):
        p.tx = 3.0
    assert pickle.loads(pickle.dumps(p)) == p


def test_shifted_moves_only_the_translation():
    p = sv.make_pose(10.0, 1.0, 2.0)
    q = p.shifted(0.5, -1.5)
    assert (q.tx, q.ty) == (1.5, 0.5)
    assert q.to_dict() | {"Tx": p.tx, "Ty": p.ty} == p.to_dict()
