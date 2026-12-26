# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Geometry helpers for the serial-section stitching pipeline.

The pipeline works on ``[id, x, y, z]`` graphs and 2-D in-plane poses
(``solver.Pose``, physical units). This module:

* measures the spacing ρ of the microtubule ends at a face (the ends themselves, and moving
  them through a pose, are :class:`.mt_endpoints.FaceEnds`),
* projects the boundary slices of a volume to a 2-D face image,
* builds a centroid-anchored pose (the image poses and hand-recorded poses), and
* converts a physical-unit pose to the pixel-unit pose the volume applier needs.
"""

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from pandorica.stitch.transform.solver import (
    Pose,
    pose_from_matrix,
    rotation_matrix,
)

if TYPE_CHECKING:
    from pandorica.stitch.matching.mt_endpoints import FaceEnds


# The width of a microtubule (Å): two of them cannot lie closer.
MICROTUBULE_WIDTH_A = 250.0


def id_groups(ids: np.ndarray) -> list[np.ndarray]:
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


def endpoint_rho(*faces: "FaceEnds") -> float:
    """
    ρ: the median spacing of the microtubule *ends* at the faces of a cut (Å), that of the denser
    face, so that it does not matter which section is the lower one.

    A cut is stitched on one end per microtubule, so the scale is the spacing between ends, not
    that of the points along the lines. It is at least a microtubule's width: ends closer than
    that are copies of one, traced twice.
    """
    spacings = [median_nn_spacing(f.xy) for f in faces if len(f) >= 2]
    return max(min(spacings, default=0.0), MICROTUBULE_WIDTH_A)


def pose_to_pixel(pose: Pose, pixel_size: float) -> Pose:
    """Convert a physical-unit pose to pixel units (linear part unchanged).

    Only the translation has length units, so only it is divided by the pixel size
    (:meth:`.Pose.to_pixel`). The linear part — rotation, isotropic **or** anisotropic
    scale, and shear — is invariant under uniform pixel scaling, so it (and the derived
    angle/scale view) is carried through untouched. Carrying ``L``
    is what keeps an anisotropic pose anisotropic through to the volume applier;
    rebuilding from ``Angle``/``Scale`` alone would silently drop ``(sx, sy)``/shear.
    """
    return pose.to_pixel(pixel_size if pixel_size else 1.0)


def face_slab(volume: np.ndarray, face: str, n_slices: int = 10) -> np.ndarray:
    """
    The ``n_slices`` boundary slices of a ``[Z, Y, X]`` volume at ``face``.

    With the Z-up convention (array index increasing with Z) the **top** face is the
    high-Z end (last slices) and the **bottom** face the low-Z end (first slices).

    ``volume`` may be any array-like with ``shape`` and Z slicing, such as a
    :class:`pandorica.io.amira.LazyAmiraVolume`: only the face slices are read.

    A float volume's values that are not finite (NaN, ±inf: masked by some processing tools)
    come back as 0, what the image steps read as no data, like the padding of a turned face.

    :return: ``[n, Y, X]`` with ``1 <= n <= Z``.
    """
    if not hasattr(volume, "shape"):
        volume = np.asarray(volume)
    n = max(1, min(int(n_slices), volume.shape[0]))
    slab = np.asarray(volume[-n:] if face == "top" else volume[:n])
    if np.issubdtype(slab.dtype, np.floating):
        bad = ~np.isfinite(slab)
        if bad.any():
            slab = np.where(bad, slab.dtype.type(0), slab)
    return slab


def zmax_face(volume: np.ndarray, face: str, n_slices: int = 10) -> np.ndarray:
    """``[Y, X]`` maximum-intensity projection of :func:`face_slab`."""
    return face_slab(volume, face, n_slices).max(axis=0)


def centroid_pose(
    angle_deg: float,
    tx: float,
    ty: float,
    center_xy: np.ndarray,
    scale: float = 1.0,
    sx: float | None = None,
    sy: float | None = None,
) -> Pose:
    """
    Pose that scales then rotates by ``angle_deg`` about ``center_xy``, then
    translates by ``(tx, ty)``.

    Rotating and scaling the moving face about its own centroid keeps it near the
    fixed face, and a pose recorded by hand reads as an angle and a scale; then
    ``(tx, ty)`` nudges it into place.
    Equivalent to ``x' = R · diag(sx, sy) · (x − c) + c + (tx, ty)`` — a centred affine.

    ``sx``/``sy`` default to ``scale`` (isotropic). Pass independent ``sx, sy`` to
    record anisotropic in-plane compression (the linear part becomes
    ``R · diag(sx, sy)``).
    """
    R = rotation_matrix(angle_deg)
    sx = float(scale) if sx is None else float(sx)
    sy = float(scale) if sy is None else float(sy)
    L = R @ np.diag([sx, sy])
    c = np.asarray(center_xy, dtype=float)
    t = c - L @ c + np.array([tx, ty], dtype=float)
    return pose_from_matrix(L, t)
