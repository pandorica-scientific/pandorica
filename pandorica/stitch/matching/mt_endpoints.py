# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Microtubule ends at a section face, with the direction each microtubule travels there.

Based on the projection approach from Weber et al., PLoS ONE 2014
(github.com/zibamira/microtubulestitching).

Each microtubule is a polyline: the rows of the spatial graph that share an id, in path
order. Its **tip** at a face is the path end nearer that face, found along the path, not by
sorting points by Z: a wavy or flat microtubule can have an interior point closer to the face
than either end, and that point is not an end. The direction is the chord over a stretch of
path just behind the tip, skipping the last few nanometres, which manual tracing often bends.

Lengths are in Å. They describe microtubule geometry, so they are physical constants rather
than multiples of the endpoint spacing ρ.
"""

from typing import Dict, List, Optional

import numpy as np

from pandorica.stitch.geometry import id_groups

# An end deeper than this below the face is not a boundary end (100 nm).
FACE_ZONE_A = 1000.0
# Direction window along the path, measured from the tip: skip the first 15 nm, then take
# the chord over the next 100 nm.
DIR_SKIP_A = 150.0
DIR_LEN_A = 1000.0


def _chord(path: np.ndarray, arc: np.ndarray, start: float, stop: float) -> Optional[np.ndarray]:
    """Unit vector from the path point at arc length ``stop`` to the one at ``start``.

    ``path[0]`` is the tip and ``arc`` the arc length from it, so the result points towards
    the tip. ``None`` when the window is empty or degenerate.
    """
    stop = min(stop, arc[-1])
    if stop - start < 1e-6:
        return None
    a = np.array([np.interp(start, arc, path[:, c]) for c in range(3)])
    b = np.array([np.interp(stop, arc, path[:, c]) for c in range(3)])
    v = a - b
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else None


def face_endpoints(
    coords: np.ndarray,
    face: str,
    zone_A: float = FACE_ZONE_A,
    dir_skip_A: float = DIR_SKIP_A,
    dir_len_A: float = DIR_LEN_A,
) -> List[Dict]:
    """
    Microtubule tips at one Z face of a section.

    :param coords: spatial graph ``[N, >=4]`` (``[id, x, y, z, ...]``); rows sharing ``id``
        form one microtubule, in path order.
    :param face: ``'top'`` (the high-Z face) or ``'bottom'`` (the low-Z face).
    :param zone_A: keep a tip only if it lies within this distance of the face, in Å.
    :param dir_skip_A / dir_len_A: direction window along the path from the tip, in Å. Falls
        back to the chord over the whole path when the path is shorter than ``dir_skip_A``.
    :return: one dict per kept microtubule: ``id``; ``end``, which path end the tip is
        (``0`` the first point, ``1`` the last); ``pos``, the tip ``[x, y, z]``; ``dir``,
        the unit 3D direction of travel, signed so that a microtubule continuing across the
        gap has nearly equal directions on its two sides (its z component is positive unless
        the path turns back just behind the tip);
        ``zgap``, the tip's distance from the face in Å.
    """
    if face not in ("top", "bottom"):
        raise ValueError(f"face must be 'top' or 'bottom'; got {face!r}")
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or len(coords) == 0:
        return []

    top = face == "top"
    z_face = coords[:, 3].max() if top else coords[:, 3].min()
    sign = 1.0 if top else -1.0
    out = []
    for g in id_groups(coords[:, 0].astype(int)):
        p = coords[g, 1:4]
        if len(p) < 2:
            continue
        # Orient the path so that p[0] is the tip at this face.
        last_is_tip = p[-1, 2] >= p[0, 2] if top else p[-1, 2] <= p[0, 2]
        if last_is_tip:
            p = p[::-1]
        zgap = sign * (z_face - p[0, 2])
        if zgap > zone_A:
            continue
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        d = _chord(p, arc, dir_skip_A, dir_skip_A + dir_len_A)
        if d is None:
            d = _chord(p, arc, 0.0, arc[-1])
        if d is None:
            d = np.array([0.0, 0.0, sign])
        out.append(
            {
                "id": int(coords[g[0], 0]),
                "end": int(last_is_tip),
                "pos": p[0].copy(),
                "dir": sign * d,
                "zgap": float(zgap),
            }
        )
    return out
