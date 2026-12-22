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
from scipy.stats import wilcoxon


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


def stretch_predicts_better(
    ref_xy, mov_xy, *, folds: int = 3, seed: int = 0, alpha: float = 1e-3
) -> bool:
    """Whether a full affine predicts held-out pairs better than a rigid fit (rotation and
    shift), both mapping ``mov_xy`` onto ``ref_xy``: each pair's
    miss when held out (``folds`` folds of a fixed random split), the rigid fit's larger by a
    one-sided paired Wilcoxon test at ``alpha``. Compare with what is used when the stretch is
    not: a stretch the pairs only seem to show (the affine's extra terms fitted to noise)
    predicts held-out pairs no better. ``False`` with fewer than 4 pairs a fold, or with no
    difference at all.
    """
    ref, mov = np.asarray(ref_xy, float), np.asarray(mov_xy, float)
    n = len(ref)
    if n < 4 * folds:
        return False
    fold = np.random.default_rng(seed).permutation(n) % folds
    miss_aff, miss_rigid = np.empty(n), np.empty(n)
    for f in range(folds):
        train, test = fold != f, fold == f
        lin, t = fit_affine_2d(ref[train], mov[train])
        miss_aff[test] = np.linalg.norm(mov[test] @ lin.T + t - ref[test], axis=1)
        ang, tx, ty, _ = fit_rigid_transform_2d(ref[train], mov[train], allow_scale=False)
        c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        pred = mov[test] @ np.array([[c, -s], [s, c]]).T + (tx, ty)
        miss_rigid[test] = np.linalg.norm(pred - ref[test], axis=1)
    diff = miss_rigid - miss_aff
    if not np.any(diff != 0):
        return False
    return bool(wilcoxon(diff, alternative="greater").pvalue < alpha)
