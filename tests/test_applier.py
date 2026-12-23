# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Tests for the slice-wise volume warp applier (``applier.py``)."""

import numpy as np

from pandorica.stitch.transform import applier
from pandorica.stitch.transform.solver import make_pose


def test_identity_map_roundtrips():
    rng = np.random.default_rng(0)
    vol = rng.integers(0, 256, size=(3, 8, 8), dtype=np.uint8)
    out = applier.warp_volume_slicewise(vol, lambda p: p)
    assert out.dtype == np.float32
    assert np.array_equal(out, vol)


def test_pose_translation_shifts_feature():
    vol = np.zeros((2, 9, 9), dtype=np.uint8)
    vol[1, 3, 2] = 200  # marker at (z=1, y=3, x=2)
    pose = make_pose(0.0, 2.0, 0.0, 1.0)  # moving x -> x + 2
    inv = applier.make_inverse_map(pose)
    out = applier.warp_volume_slicewise(vol, inv)
    # Feature should land at x = 4 in the reference frame.
    assert out[1, 3, 4] == 200
    assert out[1, 3, 2] == 0
