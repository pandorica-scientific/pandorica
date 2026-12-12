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

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from pandorica.stitch.geometry import id_groups

# An end deeper than this below the face is not a boundary end (100 nm).
FACE_ZONE_A = 1000.0
# Direction window along the path, measured from the tip: skip the first 15 nm, then take
# the chord over the next 100 nm.
DIR_SKIP_A = 150.0
DIR_LEN_A = 1000.0


def _read_only(array) -> np.ndarray:
    """A read-only copy of ``array``; the array given is left as it was."""
    own = np.array(array)
    own.flags.writeable = False
    return own


@dataclass(frozen=True, eq=False)
class FaceEnds:
    """The microtubule tips at one face of a section, one row per microtubule.

    :param ids: microtubule id of each tip (``int64``).
    :param end: which path end the tip is: ``0`` the first point, ``1`` the last (``int8``).
    :param pos: the tip ``[x, y, z]`` in Å (``float64 [n, 3]``).
    :param dir: the unit 3D direction of travel at the tip, signed so that a microtubule
        continuing across the gap has nearly equal directions on its two sides
        (``float64 [n, 3]``).
    :param zgap: the tip's distance from the face in Å (``float64 [n]``).

    The arrays are read-only copies of the ones given, so the cached :attr:`xy` cannot go
    stale; the arrays given stay as they were.
    """

    ids: np.ndarray
    end: np.ndarray
    pos: np.ndarray
    dir: np.ndarray
    zgap: np.ndarray

    def __post_init__(self):
        for name in ("ids", "end", "pos", "dir", "zgap"):
            object.__setattr__(self, name, _read_only(getattr(self, name)))

    def __reduce__(self):
        # Rebuilt through __init__ in a worker, so the copy is read-only too.
        return type(self), (self.ids, self.end, self.pos, self.dir, self.zgap)

    @classmethod
    def empty(cls) -> "FaceEnds":
        """No tips."""
        return cls(
            np.empty(0, np.int64),
            np.empty(0, np.int8),
            np.empty((0, 3)),
            np.empty((0, 3)),
            np.empty(0),
        )

    def __len__(self) -> int:
        return len(self.ids)

    @cached_property
    def xy(self) -> np.ndarray:
        """The in-plane tip positions ``[n, 2]``, a contiguous copy of ``pos[:, :2]``.

        Contiguous like the array the list-of-dicts code built, so sums over it add in the
        same order.
        """
        return _read_only(np.ascontiguousarray(self.pos[:, :2]))

    def take(self, index) -> "FaceEnds":
        """The tips at ``index`` (indices or a boolean mask), in that order."""
        return FaceEnds(
            self.ids[index], self.end[index], self.pos[index], self.dir[index], self.zgap[index]
        )

    def with_xy(self, xy: np.ndarray) -> "FaceEnds":
        """A copy with the in-plane positions replaced; z, directions and the rest kept."""
        pos = self.pos.copy()
        pos[:, :2] = xy
        return replace(self, pos=pos)

    def moved(self, pose) -> "FaceEnds":
        """A copy with positions mapped by ``pose`` and directions by its linear part.

        A direction is a tangent, so it follows the pose's 2x2 linear map (rotation and any
        stretch) and is renormalised to a unit 3D vector. The products are written out
        rather than taken as a matrix product: a batched product rounds differently in the
        last bit, and the stitch is checked to be byte-identical to 1.11.0 on macOS. (1.11.0
        moved one end at a time with a library product, which OpenBLAS fuses on newer
        processors, so there the two can differ in the last bit.)
        """
        l00, l01, l10, l11 = pose.l00, pose.l01, pose.l10, pose.l11
        x, y = self.pos[:, 0], self.pos[:, 1]
        pos = self.pos.copy()
        pos[:, 0] = (x * l00 + y * l01) + pose.tx
        pos[:, 1] = (x * l10 + y * l11) + pose.ty
        dx, dy = self.dir[:, 0], self.dir[:, 1]
        d = self.dir.copy()
        d[:, 0] = dx * l00 + dy * l01
        d[:, 1] = dx * l10 + dy * l11
        d /= np.maximum(np.sqrt((d * d).sum(1)), 1e-12)[:, None]
        return replace(self, pos=pos, dir=d)

    def index_of(self, ids) -> np.ndarray:
        """Row of each id in ``ids``; ``KeyError`` for an id that is not here."""
        row = {int(i): k for k, i in enumerate(self.ids)}
        return np.array([row[int(i)] for i in ids], dtype=np.intp)


def _chord(path: np.ndarray, arc: np.ndarray, start: float, stop: float) -> np.ndarray | None:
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
) -> FaceEnds:
    """
    Microtubule tips at one Z face of a section.

    :param coords: spatial graph ``[N, >=4]`` (``[id, x, y, z, ...]``); rows sharing ``id``
        form one microtubule, in path order.
    :param face: ``'top'`` (the high-Z face) or ``'bottom'`` (the low-Z face).
    :param zone_A: keep a tip only if it lies within this distance of the face, in Å.
    :param dir_skip_A / dir_len_A: direction window along the path from the tip, in Å. Falls
        back to the chord over the whole path when the path is shorter than ``dir_skip_A``.
    :return: the tips, as a :class:`FaceEnds`, in the order of the microtubules in the graph.
    """
    if face not in ("top", "bottom"):
        raise ValueError(f"face must be 'top' or 'bottom'; got {face!r}")
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or len(coords) == 0:
        return FaceEnds.empty()

    top = face == "top"
    z_face = coords[:, 3].max() if top else coords[:, 3].min()
    sign = 1.0 if top else -1.0
    ids, ends, tips, dirs, gaps = [], [], [], [], []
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
        ids.append(int(coords[g[0], 0]))
        ends.append(int(last_is_tip))
        tips.append(p[0])
        dirs.append(sign * d)
        gaps.append(float(zgap))
    if not ids:
        return FaceEnds.empty()
    return FaceEnds(
        np.array(ids, np.int64),
        np.array(ends, np.int8),
        np.array(tips, float),
        np.array(dirs, float),
        np.array(gaps, float),
    )
