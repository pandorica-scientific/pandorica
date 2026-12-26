# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
A cut between two sections with a known answer: microtubules that cross it, some that end at
it, the pose of the upper section, the height missing at the seam, and pictures of both faces.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from pandorica.stitch.matching.mt_endpoints import FaceEnds
from pandorica.stitch.transform.solver import Pose, invert_pose


@dataclass
class MadeCut:
    lower: FaceEnds
    upper: FaceEnds  # in the upper section's own frame
    pose: Pose  # upper → lower, the right answer
    pairs: set  # (lower row, upper row) of the microtubules that cross


def _unit(d):
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def make_cut(
    n=150,
    *,
    seed=0,
    pose=None,
    gap_A=0.0,
    lean=(0.0, 0.0),
    lean_sd=0.5,
    size_A=40000.0,
    noise_A=20.0,
    turn=0.03,
    unrelated=20,
    depth_A=60.0,
) -> MadeCut:
    """
    ``n`` microtubules crossing a square face, ``unrelated`` more ends on each side, and the
    upper section moved by the inverse of ``pose``.

    :param gap_A: height lost between the faces: the upper end lies that much further along.
    :param lean / lean_sd: mean and spread of the in-plane travel per Å of height.
    :param noise_A / turn: how far off an end lies in the plane, how much a direction turns.
    :param depth_A: mean distance of an end below its face.
    """
    rng = np.random.default_rng(seed)
    pose = Pose() if pose is None else pose
    total = n + unrelated

    def side():
        slope = np.asarray(lean) + rng.normal(0, lean_sd, (total, 2))
        return rng.uniform(0, size_A, (total, 2)), slope, rng.exponential(depth_A, total)

    at, slope, deep_low = side()
    at_up, slope_up, deep_up = side()
    at_up[:n], slope_up[:n] = at[:n], slope[:n]
    low_xy = at - slope * (gap_A / 2 + deep_low)[:, None] + rng.normal(0, noise_A, (total, 2))
    up_xy = at_up + slope_up * (gap_A / 2 + deep_up)[:, None] + rng.normal(0, noise_A, (total, 2))
    direction = lambda s: _unit(  # noqa: E731
        np.column_stack([s, np.ones(total)]) + rng.normal(0, turn, (total, 3))
    )
    order = rng.permutation(total)
    lower = FaceEnds(
        np.arange(total),
        np.ones(total),
        np.column_stack([low_xy, 3000 - deep_low]),
        direction(slope),
        deep_low,
    )
    upper = FaceEnds(
        np.arange(total),
        np.zeros(total),
        np.column_stack([up_xy, deep_up])[order],
        direction(slope_up)[order],
        deep_up[order],
    ).moved(invert_pose(pose))
    row = np.argsort(order)
    return MadeCut(lower, upper, pose, {(i, int(row[i])) for i in range(n)})


def make_pictures(pose: Pose, *, seed=0, size_A=40000.0, px=100.0, noise=0.6):
    """Two pictures of one texture: the lower face, and the upper face as its own section sees
    it (``pose`` maps the upper frame to the lower one). 0 where a picture has no data."""
    rng = np.random.default_rng(seed)
    side = int(3 * size_A / px)
    texture = cv2.GaussianBlur(rng.normal(size=(side, side)).astype(np.float32), (0, 0), 2.0)
    texture /= texture.std()
    n = int(size_A / px)
    off = np.array([n, n], float)  # the texture's pixel at the lower frame's origin

    def view(M, t):
        A = np.column_stack([M, np.asarray(t) / px + off]).astype(np.float32)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        z = cv2.warpAffine(texture, A, (n, n), flags=flags)
        return (100 + 20 * (z + noise * rng.normal(size=z.shape))).astype(np.float32)

    return view(np.eye(2), np.zeros(2)), view(pose.matrix, pose.shift), px


def make_result(sure=(), possible=(), *, placed=True, pose=None, warp=None, spread=80.0, ends=None):
    """A :class:`.cuts.CutResult` written by hand: ``sure`` as ``(lower, lower_end, upper,
    upper_end)``, ``possible`` as ``((…), level, reason)``."""
    from pandorica.stitch.cuts import CutResult, Join, PossibleJoin
    from pandorica.stitch.matching.joins import JoinWarp, SeamLaw
    from pandorica.stitch.matching.placement import Placement

    pose = Pose() if pose is None else pose
    return CutResult(
        placement=Placement(pose, joins=100.0 if placed else 0.0),
        pose=pose,
        sure=[Join(*j) for j in sure],
        possible=[PossibleJoin(Join(*j), level, reason) for j, level, reason in possible],
        warp=JoinWarp() if warp is None else warp,
        law=SeamLaw(),
        spread=spread,
        ends=(len(sure), len(sure)) if ends is None else ends,
    )
