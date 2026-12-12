# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Geometry shared by the track clean-up and the crossing guard.

A track is a polyline ``[n, 3]`` of ``[x, y, z]`` points in Å, in path order: a piece of
one section graph, a chain of the stitched graph, or a join's path across a cut. The
functions take numpy arrays, return new ones, and change nothing they are given.

* :func:`track_length`, :func:`arc_lengths` and :func:`resample` measure and resample a
  track by arc length.
* :func:`end_direction` and :func:`pair_geometry` describe two track ends that may join;
  :func:`mutual_best` keeps the pairs where each end is the other's best.
* :func:`lies_on` is the overlap rule: a shorter track traced on top of a longer one.
* :func:`x_crossing` is the crossing rule: two nearly parallel tracks that swap sides
  through a close pass, the mark of two swapped joins.
"""

import numpy as np
from scipy.spatial import cKDTree

from pandorica.stitch.refine.settings import RefineSettings

# Chords and offsets shorter than this are treated as having no direction (Å).
_TINY_A = 1e-6


def arc_lengths(p: np.ndarray) -> np.ndarray:
    """
    Arc length of each point from the first, along the path.

    :param p: track ``[n, 3]`` in Å.
    :return: ``float64 [n]``, starting at 0; empty for an empty track.
    """
    p = np.asarray(p, dtype=float)
    if len(p) == 0:
        return np.zeros(0)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def track_length(p: np.ndarray) -> float:
    """
    Arc length of a track.

    :param p: track ``[n, 3]`` in Å.
    :return: the summed segment lengths in Å; 0 for fewer than two points.
    """
    p = np.asarray(p, dtype=float)
    if len(p) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def _points_at(p: np.ndarray, arc: np.ndarray, t) -> np.ndarray:
    """The points at arc lengths ``t`` along ``p`` (linear between points), ``[..., 3]``."""
    return np.stack([np.interp(t, arc, p[:, c]) for c in range(3)], axis=-1)


def resample(p: np.ndarray, step_A: float) -> np.ndarray:
    """
    The track resampled every ``step_A`` of arc length, keeping both ends.

    The points sit at arc lengths ``0, step_A, 2 step_A, ...`` and at the far end, so the last
    step is the remainder (shorter than ``step_A``). The points must be finite: strip any
    padding first.

    :param p: track ``[n, 3]`` in Å.
    :param step_A: spacing along the path in Å (positive).
    :return: ``float64 [m, 3]``; a copy of ``p`` when it has fewer than two points, and its
        first point alone when it has no length.
    """
    if step_A <= 0:
        raise ValueError(f"step_A must be positive; got {step_A}")
    p = np.asarray(p, dtype=float)
    if len(p) < 2:
        return p.copy()
    arc = arc_lengths(p)
    total = arc[-1]
    t = np.arange(0.0, total, step_A)
    # Drop a sample that rounding put on top of the far end, which is added exactly.
    t = t[t < total - _TINY_A * step_A]
    return _points_at(p, arc, np.append(t, total))


def _chord_from_tip(path: np.ndarray, arc: np.ndarray, start: float, stop: float):
    """Unit vector from the point at arc ``stop`` to the one at ``start``; ``None`` if empty.

    ``path[0]`` is the tip and ``arc`` the arc length from it, so the result points out of
    the track at the tip. The same chord as the face tips use.
    """
    stop = min(stop, arc[-1])
    if stop - start < _TINY_A:
        return None
    v = _points_at(path, arc, start) - _points_at(path, arc, stop)
    n = np.linalg.norm(v)
    return v / n if n > _TINY_A else None


def end_direction(
    p: np.ndarray, end: int, skip_A: float = 150.0, len_A: float = 1000.0
) -> np.ndarray:
    """
    The unit direction pointing out of a track at one of its ends.

    The chord over the stretch ``skip_A`` to ``skip_A + len_A`` of path from the end, as the
    face tips use: the last few nanometres, which manual tracing often bends, are skipped.

    :param p: track ``[n, 3]`` in Å.
    :param end: ``0`` for the end at ``p[0]``, ``1`` for the end at ``p[-1]``.
    :param skip_A / len_A: the direction window along the path from the end, in Å. Falls
        back to the chord over the whole track when the track is not longer than ``skip_A``.
    :return: ``float64 [3]``; all zeros when the track has no length.
    """
    if end not in (0, 1):
        raise ValueError(f"end must be 0 or 1; got {end!r}")
    p = np.asarray(p, dtype=float)
    if len(p) < 2:
        return np.zeros(3)
    path = p if end == 0 else p[::-1]
    arc = arc_lengths(path)
    d = _chord_from_tip(path, arc, skip_A, skip_A + len_A)
    if d is None:
        d = _chord_from_tip(path, arc, 0.0, arc[-1])
    return np.zeros(3) if d is None else d


def pair_geometry(
    a_xyz: np.ndarray, a_dir: np.ndarray, b_xyz: np.ndarray, b_dir: np.ndarray
) -> tuple[float, float, float, float]:
    """
    How well two track ends line up for a join.

    :param a_xyz / b_xyz: the two end points ``[3]`` in Å.
    :param a_dir / b_dir: each end's unit outward direction ``[3]`` (:func:`end_direction`).
    :return: ``(gap, facing_deg, sideways, ahead)``: the distance between the ends in Å; the
        angle between ``a_dir`` and the reverse of ``b_dir`` in degrees (0 when the ends
        point straight at each other); the larger of b's distance from a's line and a's
        distance from b's line in Å; and ``min(v·a_dir, -v·b_dir)`` with ``v = b - a``, in Å,
        positive when each end lies ahead of the other.
    """
    a_dir = np.asarray(a_dir, dtype=float)
    b_dir = np.asarray(b_dir, dtype=float)
    v = np.asarray(b_xyz, dtype=float) - np.asarray(a_xyz, dtype=float)
    gap = float(np.linalg.norm(v))
    facing = float(np.degrees(np.arccos(np.clip(-np.dot(a_dir, b_dir), -1.0, 1.0))))
    along_a = float(np.dot(v, a_dir))
    along_b = float(np.dot(v, b_dir))
    side_b = float(np.linalg.norm(v - along_a * a_dir))
    side_a = float(np.linalg.norm(v - along_b * b_dir))
    return gap, facing, max(side_a, side_b), min(along_a, -along_b)


def mutual_best(cands: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
    """
    The candidate pairs in which each end is the other's best.

    :param cands: ``(end_i, end_j, score)`` triples; the ends are any integer keys, and a
        lower score is better. A pair of an end with itself is ignored; between equal scores
        the earlier candidate wins.
    :return: the kept triples, as given, sorted by score (then by their order in ``cands``).
        Each end appears in at most one of them.
    """
    best: dict[int, int] = {}
    for k, (i, j, score) in enumerate(cands):
        if i == j:
            continue
        for e in (i, j):
            b = best.get(e)
            if b is None or score < cands[b][2]:
                best[e] = k
    keep = [k for k in set(best.values()) if best[cands[k][0]] == best[cands[k][1]] == k]
    keep.sort(key=lambda k: (cands[k][2], k))
    return [cands[k] for k in keep]


def _line_angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Angle in degrees between two lines with unit directions ``u`` and ``v`` (sign ignored)."""
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(u, v)), 0.0, 1.0))))


def _unit(v: np.ndarray):
    """``v`` scaled to length 1; ``None`` when it is too short to have a direction."""
    n = np.linalg.norm(v)
    return v / n if n > _TINY_A else None


def lies_on(short: np.ndarray, long: np.ndarray, s: RefineSettings) -> bool:
    """
    Whether the shorter track lies on the longer one (one track traced twice).

    Both tracks are resampled every ``s.overlap_step_A``; each point of the shorter is
    measured to the nearest point of the longer. True when at least ``s.overlap_fraction``
    of the points are within ``s.overlap_near_A``, the median distance is at most
    ``s.overlap_median_A``, and the chord of the shorter's near stretch (its first to its
    last near point) is within ``s.overlap_angle_deg`` of the longer's chord between the
    nearest points to those two (direction sign ignored).

    :param short: the shorter track ``[n, 3]`` in Å.
    :param long: the longer track ``[m, 3]`` in Å.
    :param s: the clean-up settings.
    :return: True when ``short`` lies on ``long``.
    """
    a = resample(short, s.overlap_step_A)
    b = resample(long, s.overlap_step_A)
    if len(a) == 0 or len(b) == 0:
        return False
    dist, nearest = cKDTree(b).query(a)
    near = dist <= s.overlap_near_A
    if not near.any() or near.mean() < s.overlap_fraction:
        return False
    if np.median(dist) > s.overlap_median_A:
        return False
    first, last = np.flatnonzero(near)[[0, -1]]
    u = _unit(a[last] - a[first])
    v = _unit(b[nearest[last]] - b[nearest[first]])
    if u is None or v is None:
        return False
    return _line_angle_deg(u, v) <= s.overlap_angle_deg


def _chord_around(p: np.ndarray, arc: np.ndarray, at_A: float, half_A: float):
    """Unit chord of ``p`` from arc ``at_A - half_A`` to ``at_A + half_A``, clipped to the track."""
    lo = _points_at(p, arc, max(at_A - half_A, 0.0))
    hi = _points_at(p, arc, min(at_A + half_A, arc[-1]))
    return _unit(hi - lo)


def x_crossing(red: np.ndarray, other: np.ndarray, at: int, s: RefineSettings) -> bool:
    """
    Whether ``red`` and ``other`` make an X: nearly parallel tracks that swap sides.

    Three tests, all of which must pass:

    * **angle**: the chords of ``red`` and of ``other`` over ``s.cross_chord_A`` of arc on
      either side of their closest points (``red[at]`` and the point of ``other`` nearest
      to it) are within ``s.cross_angle_deg`` (direction sign ignored);
    * **side by side**: the points of ``red`` from ``s.cross_side_from_A`` to
      ``s.cross_side_to_A`` of arc before ``at``, and those as far after it, each lie at a
      mean distance of at most ``s.cross_side_A`` from their nearest points anywhere on
      ``other``;
    * **sides swap**: the offsets from red's points ``s.cross_swap_at_A`` of arc before and
      after ``at`` to their nearest points on ``other``, perpendicular to red's chord, point
      in opposite directions, and both are longer than 1 Å.

    A test that cannot be measured (``red`` ends too close to ``at``) counts as failed, so
    no X is reported. How close the two come at ``at`` is the caller's test.

    :param red: the track under test ``[n, 3]`` in Å, resampled every ``s.cross_step_A``
        (:func:`resample`), finite.
    :param other: the other track ``[m, 3]``, resampled the same way.
    :param at: red's index of its closest approach to ``other``.
    :param s: the clean-up settings.
    :return: True for an X.
    """
    red = np.asarray(red, dtype=float)
    other = np.asarray(other, dtype=float)
    if len(red) < 2 or len(other) < 2:
        return False
    if not 0 <= at < len(red):
        raise IndexError(f"at={at} is outside red's {len(red)} points")
    arc_r = arc_lengths(red)
    arc_o = arc_lengths(other)
    tree = cKDTree(other)
    at_A = arc_r[at]
    _, j = tree.query(red[at])

    t_red = _chord_around(red, arc_r, at_A, s.cross_chord_A)
    t_other = _chord_around(other, arc_o, arc_o[j], s.cross_chord_A)
    if t_red is None or t_other is None:
        return False
    if _line_angle_deg(t_red, t_other) > s.cross_angle_deg:
        return False

    for sign in (-1.0, 1.0):
        off = sign * (arc_r - at_A)
        side = (off >= s.cross_side_from_A) & (off <= s.cross_side_to_A)
        if not side.any():
            return False
        dist, _ = tree.query(red[side])
        if dist.mean() > s.cross_side_A:
            return False

    offsets = []
    for sign in (-1.0, 1.0):
        t = at_A + sign * s.cross_swap_at_A
        if t < 0.0 or t > arc_r[-1]:
            return False
        q = _points_at(red, arc_r, t)
        _, k = tree.query(q)
        w = other[k] - q
        offsets.append(w - np.dot(w, t_red) * t_red)
    before, after = offsets
    if np.linalg.norm(before) <= 1.0 or np.linalg.norm(after) <= 1.0:
        return False
    return bool(np.dot(before, after) < 0.0)
