# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Geometry helpers for the serial-section stitching pipeline.

The pipeline works on ``[id, x, y, z]`` graphs and 2-D in-plane poses
(``solver.Pose``, physical units). This module:

* lists boundary-face endpoint positions, measures their spacing ρ and maps them
  through a pose,
* projects the boundary slices of a volume to a 2-D face image,
* builds a centroid-anchored pose (coarse seeds and the manual GT recorder), and
* converts a physical-unit pose to the pixel-unit pose the volume applier needs.

The napari-only display glue (pose→napari affine, point reordering, overlay
colors) lives in ``pandorica.napari._geometry``.
"""

from typing import Dict, List

import numpy as np
from scipy.spatial import cKDTree

from pandorica.stitch.transform.solver import (
    Pose,
    apply_pose,
    linear_part,
    pose_from_matrix,
    rotation_matrix,
)


def endpoints_xy(endpoints: List[Dict]) -> np.ndarray:
    """``[M, 2]`` XY positions of boundary endpoints (empty if none)."""
    return (
        np.array([e["pos"][:2] for e in endpoints], dtype=float) if endpoints else np.empty((0, 2))
    )


def id_groups(ids: np.ndarray) -> List[np.ndarray]:
    """Row indices of each filament id, ids ascending.

    The sort is stable, so each group keeps the input row order: a filament's path
    order in an ``[id, x, y, z]`` graph.
    """
    ids = np.asarray(ids)
    order = np.argsort(ids, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(ids[order])) + 1)


def median_nn_spacing(xy: np.ndarray, fallback: float = 1.0) -> float:
    """Median nearest-neighbour distance of a 2-D point set.

    :return: the spacing, or ``fallback`` when there are fewer than two points or
        the spacing is zero (duplicated points).
    """
    xy = np.asarray(xy, dtype=float)
    if len(xy) < 2:
        return fallback
    d, _ = cKDTree(xy).query(xy, k=2)
    return float(np.median(d[:, 1])) or fallback


def endpoint_rho(endpoints: List[Dict]) -> float:
    """
    ρ: the median nearest-neighbour spacing of boundary *endpoints* (not section points).

    Matching operates on one endpoint per MT, so the relevant scale is the
    spacing *between* endpoints — typically thousands of Å — not the dense
    along-spline point spacing (~100 Å) that the full-section ρ would give. Using
    the wrong scale shrinks the matcher's distance gate by ~20× and starves it of
    matches.
    """
    return median_nn_spacing(endpoints_xy(endpoints))


def transform_endpoints(endpoints: List[Dict], pose: Pose) -> List[Dict]:
    """Copy endpoints with ``pos`` mapped by the pose and ``dir`` by its linear part.

    A direction is a tangent, so it follows the pose's 2x2 linear map (rotation and any
    stretch) and is renormalised to a unit 3D vector.
    """
    lin = linear_part(pose)
    out = []
    for e in endpoints:
        pos = np.array(e["pos"], dtype=float)
        d = np.array(e["dir"], dtype=float)
        pos[:2] = apply_pose(pose, pos[:2][None, :])[0]
        d[:2] = lin @ d[:2]
        out.append({**e, "pos": pos, "dir": d / max(np.linalg.norm(d), 1e-12)})
    return out


def pose_to_pixel(pose: Pose, pixel_size: float) -> Pose:
    """Convert a physical-unit pose to pixel units (linear part unchanged).

    Only the translation has length units, so only ``Tx, Ty`` are divided by the
    pixel size. The linear part — rotation, isotropic **or** anisotropic scale, and
    shear — is invariant under uniform pixel scaling, so the ``L*`` keys (and the
    derived ``Angle``/``Scale`` view) are carried through untouched. Carrying ``L``
    is what keeps an anisotropic pose anisotropic through to the volume applier;
    rebuilding from ``Angle``/``Scale`` alone would silently drop ``(sx, sy)``/shear.
    """
    px = pixel_size if pixel_size else 1.0
    out = dict(pose)
    out["Tx"] = pose["Tx"] / px
    out["Ty"] = pose["Ty"] / px
    return out


def face_slab(
    volume: np.ndarray, face: str, n_slices: int = 10, invert_z: bool = False
) -> np.ndarray:
    """
    The ``n_slices`` boundary slices of a ``[Z, Y, X]`` volume at ``face``.

    With the Z-up convention (array index increasing with Z) the **top** face is the
    high-Z end (last slices) and the **bottom** face the low-Z end (first slices).
    ``invert_z`` swaps the two ends for stacks stored high-Z-first.

    ``volume`` may be any array-like with ``shape`` and Z slicing, such as a
    :class:`pandorica.io.amira.LazyAmiraVolume`: only the face slices are read.

    :return: ``[n, Y, X]`` with ``1 <= n <= Z``.
    """
    if not hasattr(volume, "shape"):
        volume = np.asarray(volume)
    n = max(1, min(int(n_slices), volume.shape[0]))
    take_high = (face == "top") == (not invert_z)
    return np.asarray(volume[-n:] if take_high else volume[:n])


def zmax_face(
    volume: np.ndarray, face: str, n_slices: int = 10, invert_z: bool = False
) -> np.ndarray:
    """``[Y, X]`` maximum-intensity projection of :func:`face_slab`."""
    return face_slab(volume, face, n_slices, invert_z).max(axis=0)


def centroid_pose(
    angle_deg: float,
    tx: float,
    ty: float,
    center_xy: np.ndarray,
    scale: float = 1.0,
    sx: float = None,
    sy: float = None,
) -> Pose:
    """
    Pose that scales then rotates by ``angle_deg`` about ``center_xy``, then
    translates by ``(tx, ty)``.

    Rotating and scaling the moving face about its own centroid keeps it near the
    fixed face (so the matcher's distance gate still engages, and the GT recorder's
    operator can dial in angle / scale), then ``(tx, ty)`` nudges it into place.
    Equivalent to ``x' = R · diag(sx, sy) · (x − c) + c + (tx, ty)`` — a centred affine.

    ``sx``/``sy`` default to ``scale`` (isotropic). Pass independent ``sx, sy`` to
    record anisotropic in-plane compression (the linear part becomes
    ``R · diag(sx, sy)``, matching ``napari._geometry``'s aniso convention).
    """
    R = rotation_matrix(angle_deg)
    sx = float(scale) if sx is None else float(sx)
    sy = float(scale) if sy is None else float(sy)
    L = R @ np.diag([sx, sy])
    c = np.asarray(center_xy, dtype=float)
    t = c - L @ c + np.array([tx, ty], dtype=float)
    return pose_from_matrix(L, t)
