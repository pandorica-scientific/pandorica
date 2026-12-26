# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The in-plane resampling of a pose (and an accepted warp), slice by slice.

The serial-section warp is **2-D in-plane and identical across Z** within a
section (EM-confirmed: the warp aligns the XY plane), so the (inverse) sampling
coordinates are computed **once** and reused for every slice. The image pose step and the
image fill use it to draw one section's face on another's frame; the export warps its
volumes with its own slab-wise code (:mod:`pandorica.stitch.stitch`).
"""

from collections.abc import Callable

import numpy as np
from scipy.ndimage import map_coordinates

from pandorica.stitch.transform.solver import (
    Pose,
    apply_pose,
    invert_pose,
)


def make_inverse_map(pose: Pose, warp=None) -> Callable[[np.ndarray], np.ndarray]:
    """
    Build the output→input in-plane sampling map for resampling.

    The forward map (moving → reference) is ``f(x) = warp(pose(x))``. To fill an
    output (reference-frame) pixel ``y`` we need ``f⁻¹(y) = pose⁻¹(warp⁻¹(y))``.
    The pose inverse is analytic; the TPS inverse uses the small-displacement
    approximation ``warp⁻¹(y) ≈ y − u(y)``, good for a small, smooth field; a caller that needs
    the exact inverse passes a warp whose ``y - displacement(y)`` is that (the image fill does).

    :param pose: the section's rigid+scale pose (moving → reference).
    :param warp: optional warp; ignored unless ``warp.accepted``.
    :return: callable mapping ``[M, 2]`` output ``(x, y)`` to input ``(x, y)``.
    """
    inv_pose = invert_pose(pose)

    def inverse_map(out_xy: np.ndarray) -> np.ndarray:
        y = np.asarray(out_xy, dtype=float)
        if warp is not None and warp.accepted:
            y = y - warp.displacement(y)  # warp⁻¹ (small-displacement)
        return apply_pose(inv_pose, y)

    return inverse_map


def warp_volume_slicewise(
    volume,
    inverse_map: Callable[[np.ndarray], np.ndarray],
    out_hw: tuple[int, int] | None = None,
    *,
    order: int = 1,
    dtype=np.float32,
    cval: float = 0.0,
) -> np.ndarray:
    """
    Apply a 2-D in-plane ``inverse_map`` to every Z-slice of a ``[Z, Y, X]`` volume.

    Each slice is resampled in its own type, then cast to ``dtype``.

    :param volume: input ``[Z, Y, X]`` array, read one slice at a time.
    :param inverse_map: callable ``[M, 2]`` output ``(x, y)`` → input ``(x, y)``.
    :param out_hw: output ``(H, W)`` (default: same as input slice).
    :param order: spline interpolation order for ``map_coordinates``.
    :param dtype: output dtype.
    :param cval: fill value outside the input.
    :return: the warped ``[Z, H, W]`` volume.
    """
    z, in_h, in_w = volume.shape
    h, w = out_hw if out_hw is not None else (in_h, in_w)
    output = np.empty((z, h, w), dtype=dtype)

    # Output grid (x, y), mapped once — identical for every slice.
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    out_pts = np.column_stack([xx.ravel(), yy.ravel()])
    src = inverse_map(out_pts)  # input (x, y)
    coords = np.vstack([src[:, 1], src[:, 0]])  # map_coordinates wants (row=y, col=x)

    for k in range(z):
        sl = np.asarray(volume[k])  # one slice into RAM
        warped = map_coordinates(sl, coords, order=order, mode="constant", cval=cval)
        output[k] = warped.reshape(h, w).astype(dtype)
    return output
