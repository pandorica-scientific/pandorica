# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
napari display glue: pose ↔ napari geometry.

The stitching pipeline emits 2-D in-plane poses (``solver.Pose``) on
``[id, x, y, z]`` graphs (physical units); napari shows arrays/points in
``(z, y, x)`` order. These helpers are used only by the napari widgets — they
apply a pose to a graph's XY, reorder coordinates for point layers, build the
napari affine that aligns a volume or face-image layer without resampling, and
pick per-section overlay colors.
"""

from typing import List

import numpy as np

from pandorica.stitch.geometry import id_groups
from pandorica.stitch.transform.solver import Pose, apply_pose, linear_part


def apply_pose_to_coords(pose: Pose, coords: np.ndarray) -> np.ndarray:
    """Return a copy of ``[N, 4]`` (or ``[N, 3]``) with the pose applied to XY."""
    coords = np.asarray(coords, dtype=float)
    if len(coords) == 0:
        return coords.copy()
    out = coords.copy()
    xcol = 1 if coords.shape[1] == 4 else 0
    out[:, xcol : xcol + 2] = apply_pose(pose, coords[:, xcol : xcol + 2])
    return out


def coords_to_points_zyx(coords: np.ndarray) -> np.ndarray:
    """``[N, 4]/[N, 3]`` graph → ``[N, 3]`` point coordinates in napari ``(z, y, x)``."""
    coords = np.asarray(coords, dtype=float)
    if len(coords) == 0:
        return np.empty((0, 3))
    xyz = coords[:, 1:4] if coords.shape[1] == 4 else coords
    return xyz[:, [2, 1, 0]]  # (x, y, z) -> (z, y, x)


def coords_to_paths_zyx(coords: np.ndarray) -> List[np.ndarray]:
    """``[N, 4]`` (id, x, y, z) graph → list of ``[Mi, 3]`` polylines in napari ``(z, y, x)``.

    Each output array is the ordered point sequence of one filament/segment.
    Order is preserved within a segment (the input row order is assumed to
    reflect the along-filament order, matching the convention used by
    ``pandorica.io.amira.read_segmented_points``). Single-point segments are
    dropped — a path needs at least 2 points to render as a line in napari.

    Used by the napari widget to render MT/spatial-graph filaments as splines
    via ``viewer.add_shapes(path)`` instead of unstructured points.
    """
    coords = np.asarray(coords, dtype=float)
    if len(coords) == 0 or coords.shape[1] < 4:
        return []
    # (x, y, z) -> (z, y, x) for napari
    return [coords[g][:, [3, 2, 1]] for g in id_groups(coords[:, 0]) if len(g) >= 2]


def napari_affine(pose: Pose) -> np.ndarray:
    """
    4×4 napari affine (data ``(z, y, x)`` order) equivalent to ``apply_pose`` on XY.

    Used to align a section's **volume** image layer without resampling: set the
    image ``scale = pixel_size`` (voxel → physical) and this ``affine`` (physical
    pose). The Z axis is left identity — the warp is in-plane.

    The linear block is the pose's full 2×2 ``L`` (reordered to napari's (y, x)
    axes), so anisotropy/shear display correctly; for an isotropic pose ``L = Scale·R``
    and this reduces to the rotation+scale form.
    """
    L = linear_part(pose)
    m = np.eye(4)
    # apply_pose: x' = L00·x + L01·y + Tx ; y' = L10·x + L11·y + Ty.  Axes: (z, y, x).
    m[1, 1], m[1, 2], m[1, 3] = L[1, 1], L[1, 0], pose["Ty"]  # y'
    m[2, 1], m[2, 2], m[2, 3] = L[0, 1], L[0, 0], pose["Tx"]  # x'
    return m


def napari_affine_2d(pose: Pose) -> np.ndarray:
    """3×3 napari affine (data ``(y, x)`` order) equivalent to ``apply_pose`` on XY.

    The 2-D analogue of :func:`napari_affine`, for driving a section's boundary-face
    **image** layer live in the GT recorder's 2-D view (set ``scale = pixel_size``,
    then this ``affine``). The linear block is the pose's full 2×2 ``L`` (reordered to
    napari's (y, x) axes), so anisotropy/shear display correctly.
    """
    L = linear_part(pose)
    # apply_pose: x' = L00·x + L01·y + Tx ; y' = L10·x + L11·y + Ty.  Axes: (y, x).
    return np.array(
        [
            [L[1, 1], L[1, 0], pose["Ty"]],  # y'
            [L[0, 1], L[0, 0], pose["Tx"]],  # x'
            [0.0, 0.0, 1.0],
        ]
    )


# Distinct colors cycled per section for the overlay layers.
SECTION_COLORS = [
    "#4e79a7",
    "#f28e2b",
    "#59a14f",
    "#e15759",
    "#b07aa1",
    "#76b7b2",
    "#edc948",
    "#ff9da7",
    "#9c755f",
    "#bab0ac",
]


def section_color(index: int) -> str:
    return SECTION_COLORS[index % len(SECTION_COLORS)]
