# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Least-squares 2-D transforms from matched point pairs.

Both fits take ``(ref_xy, mov_xy)`` and map *mov* onto *ref*, with optional per-pair
weights (for example a block-match confidence) that tilt the fit toward the pairs
most likely to be true correspondences.
"""

import numpy as np


def _weights(n: int, weights) -> np.ndarray:
    """Per-pair weights: uniform when none are given or when they sum to zero."""
    w = np.ones(n) if weights is None else np.clip(np.asarray(weights, float), 0.0, None)
    return w if w.sum() > 0 else np.ones(n)


def fit_rigid_transform_2d(ref_xy, mov_xy, allow_scale=True, weights=None):
    """
    Rigid 2-D transform (rotation + translation + optional isotropic scale) mapping
    ``mov_xy`` onto ``ref_xy``: ``ref ≈ scale · R(angle) · mov + t``.

    Closed-form weighted 2-D Procrustes (Kabsch): the rotation that best aligns the
    centred clouds has ``cos ∝ Σ w (m · r)`` and ``sin ∝ Σ w (m × r)``, always a proper
    rotation (det = +1).

    :param ref_xy: ``[m, 2]`` reference (fixed) XY positions.
    :param mov_xy: ``[m, 2]`` moving XY positions, paired row by row.
    :param allow_scale: estimate an isotropic scale (needs >= 3 pairs), the ratio of
        the weighted RMS spreads of the two clouds.
    :param weights: optional ``[m]`` non-negative per-pair weights.
    :return: ``(angle_deg, tx, ty, scale)``.
    """
    ref = np.asarray(ref_xy, float)
    mov = np.asarray(mov_xy, float)
    assert len(ref) >= 2, f"Need >= 2 matched pairs, got {len(ref)}"
    w = _weights(len(ref), weights)
    ref_mean = w @ ref / w.sum()
    mov_mean = w @ mov / w.sum()
    r, m = ref - ref_mean, mov - mov_mean

    dot = float(w @ (m[:, 0] * r[:, 0] + m[:, 1] * r[:, 1]))
    cross = float(w @ (m[:, 0] * r[:, 1] - m[:, 1] * r[:, 0]))
    norm = np.hypot(dot, cross)
    c, s = (dot / norm, cross / norm) if norm > 0 else (1.0, 0.0)
    R = np.array([[c, -s], [s, c]])

    scale = 1.0
    if allow_scale and len(ref) >= 3:
        mov_var = float(w @ (m**2).sum(1))
        if mov_var > 1e-8:
            scale = float(np.sqrt(w @ (r**2).sum(1) / mov_var))

    t = ref_mean - scale * (R @ mov_mean)
    return float(np.degrees(np.arctan2(s, c))), float(t[0]), float(t[1]), scale


def fit_affine_2d(ref_xy, mov_xy, weights=None):
    """
    Full 2-D affine mapping ``mov_xy`` onto ``ref_xy``: ``ref ≈ L @ mov + t``.

    Unlike the rigid fit this leaves the 2x2 ``L`` free, so anisotropy and shear are
    captured. Needs >= 3 non-collinear pairs.

    :param weights: optional ``[m]`` non-negative per-pair weights.
    :return: ``(L, t)``.
    """
    ref = np.asarray(ref_xy, float)
    mov = np.asarray(mov_xy, float)
    sw = np.sqrt(_weights(len(ref), weights))[:, None]
    M = np.column_stack([mov, np.ones(len(mov))])
    a, *_ = np.linalg.lstsq(M * sw, ref * sw, rcond=None)  # (3, 2): ref ≈ M @ a
    return a[:2].T, a[2]


# How far a placed section may still be off, for a fit that starts from its place: by this much at
# this distance (Å).
PLACED_SD_A = 150.0
PLACED_REACH_A = 1e4


def fit_placed_2d(ref_xy, mov_xy, weights=None) -> tuple[np.ndarray, np.ndarray]:
    """
    The linear map and the shift that take ``mov_xy``, already placed, onto ``ref_xy``.

    The map is held near none, as loosely as a placement may be off (:data:`PLACED_SD_A`): many
    points spread over the section overrule that, points along a line do not and say nothing of a
    stretch across it.

    :return: ``(matrix [2, 2], shift [2])``: ``ref ≈ matrix · mov + shift``.
    """
    ref, mov = np.asarray(ref_xy, float), np.asarray(mov_xy, float)
    w = _weights(len(mov), weights)[:, None]
    middle, there = (w * mov).sum(0) / w.sum(), (w * ref).sum(0) / w.sum()
    x, y = (mov - middle) / PLACED_REACH_A, (ref - there) - (mov - middle)
    root = np.sqrt(w)
    left = y - x @ np.linalg.lstsq(root * x, root * y, rcond=None)[0]
    noise = (w * left**2).sum() / (2 * w.sum())
    held = x.T @ (w * x) + noise / PLACED_SD_A**2 * np.eye(2)
    slope = np.linalg.lstsq(held, x.T @ (w * y), rcond=None)[0].T / PLACED_REACH_A
    matrix = np.eye(2) + slope
    return matrix, there - matrix @ middle
