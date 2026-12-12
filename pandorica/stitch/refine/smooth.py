# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Jerk smoothing: find the points that stand out from a track's smooth line, and pull them
gently back.

The smooth line of a track is a Gaussian average of its points over arc length. A point's
**deviation** is its distance from that line, measured across the track: the offset from
the smooth point minus its part along the smooth line's tangent, so a straight track has no
deviation however its points are spaced. The threshold is measured once per dataset, from
the deviations of all its tracks, as the median plus ``k`` robust standard deviations (the
median absolute deviation, MAD, scaled by 1.4826), with a floor. A point above it is a jerk.

Points near a jerk move across the track towards the smooth line, so the point count and
order do not change. Points near a track end are never measured or moved: a traced end is
often bent on purpose, and the joins start there.
"""

from collections.abc import Iterable

import numpy as np

from pandorica.stitch.refine.geometry import arc_lengths
from pandorica.stitch.refine.settings import RefineSettings

# The median absolute deviation times this estimates the standard deviation of a normal
# distribution.
MAD_TO_SIGMA = 1.4826
# Rows of the smoothing window gathered at once, to bound memory on long chains.
_CHUNK_CELLS = 1 << 20


def _smooth_line(p: np.ndarray, arc: np.ndarray, sigma_A: float) -> np.ndarray:
    """Gaussian average of the points over arc length (sigma ``sigma_A``, cut at three sigma)."""
    n = len(p)
    cut = 3.0 * sigma_A
    lo = np.searchsorted(arc, arc - cut, side="left")
    hi = np.searchsorted(arc, arc + cut, side="right")
    width = int((hi - lo).max())
    rows = max(1, _CHUNK_CELLS // width)
    out = np.empty_like(p)
    offsets = np.arange(width)
    for start in range(0, n, rows):
        c = slice(start, min(start + rows, n))
        idx = lo[c, None] + offsets[None, :]
        inside = idx < hi[c, None]
        idx = np.minimum(idx, n - 1)
        u = (arc[idx] - arc[c, None]) / sigma_A
        w = np.where(inside, np.exp(-0.5 * u * u), 0.0)
        out[c] = (w[..., None] * p[idx]).sum(axis=1) / w.sum(axis=1)[:, None]
    return out


def _offsets(p: np.ndarray, s: RefineSettings):
    """
    Each point's offset from the smooth line, across the track, and which points count.

    :return: ``(offset [n, 3], measured [n] bool, arc [n])``, or ``None`` when the track is
        too short to be measured (fewer than ``s.smooth_min_points`` points or shorter than
        ``s.smooth_min_length_A``).
    """
    if len(p) < max(s.smooth_min_points, 2):
        return None
    arc = arc_lengths(p)
    total = arc[-1]
    if total < s.smooth_min_length_A:
        return None
    line = _smooth_line(p, arc, s.smooth_sigma_A)
    tangent = np.gradient(line, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1), 1e-12)[:, None]
    r = p - line
    r -= (r * tangent).sum(axis=1)[:, None] * tangent
    measured = (arc > s.smooth_end_A) & (total - arc > s.smooth_end_A)
    return r, measured, arc


def deviations(p: np.ndarray, s: RefineSettings) -> np.ndarray:
    """
    Each point's distance from the track's smooth line, across the track.

    :param p: track ``[n, 3]`` in Å.
    :param s: the clean-up settings.
    :return: ``float64 [n]`` in Å; NaN for points within ``s.smooth_end_A`` of arc length of
        an end, and for every point of a track that is too short to measure.
    """
    p = np.asarray(p, dtype=float)
    dev = np.full(len(p), np.nan)
    got = _offsets(p, s)
    if got is not None:
        r, measured, _ = got
        dev[measured] = np.linalg.norm(r[measured], axis=1)
    return dev


def jerk_threshold(tracks: Iterable[np.ndarray], s: RefineSettings) -> float:
    """
    The deviation above which a point is a jerk, measured over all tracks of a dataset.

    The median plus ``s.smooth_mad_k`` × 1.4826 × the median absolute deviation of all the
    measured deviations, and never less than ``s.smooth_floor_A``.

    :param tracks: the tracks, each ``[n, 3]`` in Å.
    :param s: the clean-up settings.
    :return: the threshold in Å; the floor when no point can be measured.
    """
    devs = [d[np.isfinite(d)] for d in (deviations(p, s) for p in tracks)]
    dev = np.concatenate(devs) if devs else np.zeros(0)
    if len(dev) == 0:
        return float(s.smooth_floor_A)
    med = np.median(dev)
    mad = np.median(np.abs(dev - med))
    return float(max(s.smooth_floor_A, med + s.smooth_mad_k * MAD_TO_SIGMA * mad))


def smooth_jerks(
    p: np.ndarray, threshold: float, s: RefineSettings, only: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pull the jerks of one track towards its smooth line.

    A measured point whose deviation is above ``threshold`` is a jerk. Each point within
    ``s.smooth_widen_A`` of arc length of a jerk moves across the track towards the smooth
    line by a fraction of its deviation: ``s.smooth_strength`` at the jerk, falling linearly
    to 0 at ``s.smooth_widen_A`` from the nearest jerk. No point moves more than
    ``s.smooth_cap_A``, and points within ``s.smooth_end_A`` of an end never move.

    :param p: track ``[n, 3]`` in Å.
    :param threshold: the jerk threshold in Å (:func:`jerk_threshold`).
    :param s: the clean-up settings.
    :param only: optional boolean mask ``[n]`` of the points allowed to move (the seam
        regions after the stitch). A point outside it neither starts a jerk nor moves.
    :return: ``(points, moved)``: the new track ``[n, 3]`` (a copy; rows that did not move
        are the same values) and a boolean mask ``[n]`` of the rows that changed.
    """
    p = np.asarray(p, dtype=float)
    new = p.copy()
    moved = np.zeros(len(p), dtype=bool)
    got = _offsets(p, s)
    if got is None:
        return new, moved
    r, allowed, arc = got
    if only is not None:
        only = np.asarray(only, dtype=bool)
        if only.shape != (len(p),):
            raise ValueError(f"only must be a mask of {len(p)} points; got {only.shape}")
        allowed = allowed & only
    dev = np.linalg.norm(r, axis=1)
    jerk = allowed & (dev > threshold)
    if not jerk.any():
        return new, moved

    # Arc distance from each point to the nearest jerk.
    jerk_arc = arc[jerk]
    k = np.searchsorted(jerk_arc, arc)
    left = jerk_arc[np.maximum(k - 1, 0)]
    right = jerk_arc[np.minimum(k, len(jerk_arc) - 1)]
    dist = np.minimum(np.abs(arc - left), np.abs(arc - right))
    weight = s.smooth_strength * np.clip(1.0 - dist / s.smooth_widen_A, 0.0, 1.0)
    weight[~allowed] = 0.0

    rows = np.flatnonzero(weight > 0.0)
    shift = weight[rows] * dev[rows]
    over = shift > s.smooth_cap_A
    weight[rows[over]] *= s.smooth_cap_A / shift[over]
    new[rows] = p[rows] - weight[rows, None] * r[rows]
    moved = np.any(new != p, axis=1)
    return new, moved
