# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Synthetic volumes for the density tests: tubes like microtubules in noise."""

import numpy as np
from scipy.ndimage import gaussian_filter

VOXEL_A = 25.0
BACKGROUND, LUMEN, WALL = 200.0, 150.0, 60.0


class ArrayVolume:
    """An in-memory ``[Z, Y, X]`` array with the cropped read of :class:`RawVolume`."""

    def __init__(self, data: np.ndarray):
        self.data = np.asarray(data)
        self.shape = self.data.shape

    def crop(self, lo_zyx, hi_zyx):
        shape = np.asarray(self.shape)
        lo = np.clip(np.asarray(lo_zyx, dtype=np.int64), 0, shape)
        hi = np.maximum(np.clip(np.asarray(hi_zyx, dtype=np.int64), 0, shape), lo)
        return self.data[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]].copy(), lo


def tube_volume(shape=(64, 64, 128), tubes=(), noise=25.0, seed=0, voxel_A=VOXEL_A):
    """A ``uint8`` volume (z, y, x) of ``shape`` with microtubule-like tubes.

    :param tubes: ``(a, b)`` pairs of points (x, y, z in Å, the volume's origin at 0) between
        which a tube runs: a dark wall from 100 to 125 Å off its axis, a lighter lumen inside.
    :return: the volume, blurred by one voxel and with Gaussian noise, values 0–255.
    """
    z, y, x = np.meshgrid(*(voxel_A * np.arange(n) for n in shape), indexing="ij")
    pts = np.stack([x, y, z], axis=-1)
    vol = np.full(shape, BACKGROUND, dtype=float)
    for a, b in tubes:
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        rel = pts - a
        t = np.clip(rel @ d, 0.0, np.linalg.norm(b - a))
        r = np.linalg.norm(rel - t[..., None] * d, axis=-1)
        vol[r < 100.0] = LUMEN
        vol[(r >= 100.0) & (r <= 125.0)] = WALL
    vol = gaussian_filter(vol, 1.0)
    vol += np.random.default_rng(seed).normal(0.0, noise, size=shape)
    return np.clip(vol, 0, 255).astype(np.uint8)


def line(a, b, step_A=50.0):
    """Points every ``step_A`` from ``a`` to ``b`` (x, y, z in Å), both ends included."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, int(np.ceil(np.linalg.norm(b - a) / step_A)))
    return a + np.linspace(0.0, 1.0, n + 1)[:, None] * (b - a)


def column(x, y, z0, z1, step_A=50.0):
    """Points every ``step_A`` along Z from ``z0`` to ``z1`` at ``(x, y)``, as ``[n, 3]``."""
    return line((x, y, z0), (x, y, z1), step_A)
