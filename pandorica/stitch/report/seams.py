# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
What the report's seam panel shows, kept while the export runs.

For each cut between two sections: a picture of each face (the mean of the outermost slices on
either side, shrunk), the warp the export applied there as arrows, the joined microtubules'
ends at the cut (each end extended straight to the cut plane), the two ends of each possible
join the same way, and the free ends near it. Over the whole graph: how many microtubules of
each section are joined to a neighbouring section, only across a skipped section, or not at all.

The export calls the hooks in its own order: :meth:`SeamKeeper.keep_joins` on the merged rows
(before the end clean-up), :meth:`~SeamKeeper.begin`, :meth:`~SeamKeeper.write` and
:meth:`~SeamKeeper.keep_field` while the volume is written, :meth:`~SeamKeeper.keep_graph` on
the final graph. Coordinates are in Å in the stitched frame (canvas pixel = Å / pixel size).
"""

from __future__ import annotations

import base64
import itertools
import math
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from pandorica.stitch.possible import PossibleTips

FACE_SLICES = 9
MAX_SIDE = 1000  # the longer side of a face picture, pixels
JPEG_QUALITY = 82
ARROWS_ACROSS = 18
FREE_END_A = 600.0  # a chain end this close to the cut plane is drawn
BACK_A = 300.0  # an end's direction: from the point this far back along its piece
EXTEND_MAX_A = 1000.0  # an end is extended to the cut plane at most this far
MIN_Z_PART = 0.1  # ... and only when its direction rises at least this much
HIST_STEP_A = 100.0
HIST_BINS = 10  # 0-1000 Å in 100 Å steps, then one bin "over 1000 Å"
_FIELD_NODES = 200  # a kept warp field is thinned to at most this many nodes across


def _ray_to_plane(pts: np.ndarray, cut_z: float) -> np.ndarray:
    """
    Where a piece's end meets the cut plane, in X, Y.

    :param pts: ``[m, 3]`` the piece's points, from its end at the cut inward.
    :return: the end extended straight (direction from the point about ``BACK_A`` back to the
        end) to ``Z = cut_z`` when that runs forward, is at most ``EXTEND_MAX_A`` long and the
        direction rises at least ``MIN_Z_PART``; otherwise the end point.
    """
    end = pts[0]
    if len(pts) < 2:
        return end[:2].copy()
    steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    reach = np.cumsum(steps)
    j = int(np.searchsorted(reach, BACK_A)) + 1
    j = min(j, len(pts) - 1)
    d = end - pts[j]
    length = float(np.linalg.norm(d))
    if length == 0.0 or abs(d[2]) < MIN_Z_PART * length:
        return end[:2].copy()
    t = (cut_z - end[2]) / d[2]
    if t < 0.0 or t * length > EXTEND_MAX_A:
        return end[:2].copy()
    return (end + t * d)[:2]


def _runs(ids: np.ndarray, section: np.ndarray) -> list[tuple[int, int]]:
    """``[start, stop)`` of each run of rows with the same id and section."""
    if not len(ids):
        return []
    change = np.flatnonzero((np.diff(ids) != 0) | (np.diff(section) != 0)) + 1
    bounds = np.concatenate([[0], change, [len(ids)]])
    return list(zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True))


def _jpeg(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("a face picture could not be encoded")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# Types OpenCV shrinks as they are; others are made float32 first.
_NATIVE = (np.uint8, np.uint16, np.int16, np.float32, np.float64)


class _Face:
    """The running mean of a face's slices, shrunk, and where every slice has data."""

    def __init__(self, z0: int, z1: int):
        self.z0, self.z1 = z0, z1
        self.total: np.ndarray | None = None
        self.covered: np.ndarray | None = None
        self.count = 0
        self.picture: tuple[int, tuple] | None = None  # (count it was made at, picture)

    def add(self, sl: np.ndarray, size: tuple[int, int], shrink: int) -> None:
        """Add one slice, shrunk by whole ``shrink`` x ``shrink`` blocks (the last rows and
        columns that make no whole block are left out): OpenCV's fast path, about 15 times
        faster than a shrink by a fraction. Integer data is rounded to the nearest grey level
        per block."""
        w, h = size
        a = np.asarray(sl)[: h * shrink, : w * shrink]
        if a.dtype.type not in _NATIVE:
            a = a.astype(np.float32)
        if np.issubdtype(a.dtype, np.floating) and not np.isfinite(a).all():
            a = np.where(np.isfinite(a), a, a.dtype.type(0))  # not finite: no data, as 0 is
        small = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
        # 255 where every pixel of the block has data.
        has = cv2.resize(cv2.compare(a, 0, cv2.CMP_NE), size, interpolation=cv2.INTER_AREA) == 255
        if self.total is None:
            # float32: exact for sums of up to 9 slices of 16-bit values, half the memory.
            self.total, self.covered = small.astype(np.float32), has
        else:
            self.total += small
            self.covered &= has
        self.count += 1

    def mean(self) -> np.ndarray | None:
        return None if self.total is None else self.total / self.count


class SeamKeeper:
    """
    Keeps the seam panel's pictures and numbers while the export runs.

    :param names: the sections' names, in stack order.
    """

    def __init__(self, names: Sequence[str], face_slices: int = FACE_SLICES, max_side=MAX_SIDE):
        self.names = list(names)
        self.n_cuts = max(len(self.names) - 1, 0)
        self.face_slices = int(face_slices)
        self.max_side = int(max_side)
        self.enabled = True  # the export switches it off after an error in a hook
        self.seconds = 0.0  # time spent in the hooks (the export adds it up)
        self.px: float | None = None
        self._shape: tuple[int, int, int] | None = None
        self._size: tuple[int, int] | None = None  # face picture (width, height)
        self._shrink = 1  # canvas pixels per picture pixel, in X and in Y
        self._z = 0
        self._faces: dict[tuple[int, str], _Face] = {}
        self._fields: dict[int, tuple[np.ndarray, float, float]] = {}
        self._cuts: list[float | None] = [None] * self.n_cuts
        self._pairs: dict[int, list[list[float]]] = defaultdict(list)
        self._possible: dict[int, list[list[float]]] = defaultdict(list)
        self._ends: list[tuple[float, float, float, int]] = []  # x, y, z, section
        self._counts: list[dict] | None = None
        self._graph: dict | None = None
        self._extent: tuple[float, float, float, float] | None = None

    # -- the volume -------------------------------------------------------------------------- #
    def begin(self, shape_zyx, slices_per_section: Sequence[int], dtype, px: float) -> None:
        """The stitched volume's size, each section's slice count (0 without a volume), in Z
        order, its type and pixel size (Å)."""
        nz, ny, nx = (int(v) for v in shape_zyx)
        self._shape = (nz, ny, nx)
        self.px = float(px)
        shrink = max(1, math.ceil(max(ny, nx) / self.max_side))
        self._shrink = shrink
        self._size = (max(1, nx // shrink), max(1, ny // shrink))
        starts = np.concatenate([[0], np.cumsum(slices_per_section)]).astype(int)
        counts = list(slices_per_section)
        for k in range(self.n_cuts):
            if not counts[k] or not counts[k + 1]:
                continue
            cut = int(starts[k + 1])
            lo = max(cut - self.face_slices, int(starts[k]))
            hi = min(cut + self.face_slices, int(starts[k + 2]))
            self._faces[(k, "lower")] = _Face(lo, cut)
            self._faces[(k, "upper")] = _Face(cut, hi)
        self._z = 0

    def write(self, buf) -> None:
        """The next slices of the stitched volume (one ``[ny, nx]`` or ``[k, ny, nx]``)."""
        if self._shape is None:
            return
        a = np.asarray(buf)
        ny, nx = self._shape[1:]
        a = a.reshape(-1, ny, nx)
        z0, z1 = self._z, self._z + len(a)
        self._z = z1
        for face in self._faces.values():
            lo, hi = max(z0, face.z0), min(z1, face.z1)
            for z in range(lo, hi):
                face.add(a[z - z0], self._size, self._shrink)

    def face_mean(self, k: int, side: str) -> np.ndarray | None:
        """The mean of cut ``k``'s ``"lower"`` or ``"upper"`` face, shrunk (for tests)."""
        face = self._faces.get((k, side))
        return None if face is None else face.mean()

    def keep_field(self, k: int, field: np.ndarray, x_step: float, y_step: float) -> None:
        """Cut ``k``'s warp on the export's node grid, ``[n_y, n_x, 2]`` canvas pixels, node
        ``(j, i)`` at canvas pixel ``(i·x_step, j·y_step)``."""
        f = np.asarray(field, dtype=np.float32)
        stride = max(1, math.ceil(max(f.shape[:2]) / _FIELD_NODES))
        self._fields[k] = (f[::stride, ::stride].copy(), x_step * stride, y_step * stride)

    # -- the microtubules -------------------------------------------------------------------- #
    def set_cuts(self, cut_z_A: Sequence[float | None]) -> None:
        """Each cut plane's Z in the stitched frame (Å), ``None`` where unknown."""
        self._cuts = [None if z is None else float(z) for z in cut_z_A]

    def set_cut_planes(
        self,
        slices_per_section: Sequence[int],
        z_span: dict[int, tuple[float, float]],
        px: float,
        with_volume: bool,
    ) -> None:
        """
        The cut planes from the export's own numbers: with the volume written, half a slice
        below section k + 1's first slice; else midway between section k's highest and section
        k + 1's lowest stitched row (``z_span``: section -> (lowest, highest) Z, Å), ``None``
        where one of them has no rows.
        """
        starts = np.cumsum([0, *slices_per_section])
        cuts: list[float | None] = []
        for k in range(len(slices_per_section) - 1):
            if with_volume:
                cuts.append((float(starts[k + 1]) - 0.5) * float(px))
            elif k in z_span and k + 1 in z_span:
                cuts.append(0.5 * (z_span[k][1] + z_span[k + 1][0]))
            else:
                cuts.append(None)
        self.set_cuts(cuts)

    def keep_joins(self, points: np.ndarray, section: np.ndarray, cut_z_A=None) -> None:
        """
        The merged rows ``[N, ≥4]`` (id, x, y, z), each filament's rows in path order with
        each section's run from its bottom end to its top end, and the section of each row:
        a filament whose run in section ``k`` is followed by one in ``k + 1`` is joined there.
        """
        if cut_z_A is not None:
            self.set_cuts(cut_z_A)
        ids = np.asarray(points[:, 0]).astype(np.int64)
        sec = np.asarray(section).astype(np.int64)
        xyz = np.asarray(points[:, 1:4], dtype=float)
        runs = _runs(ids, sec)
        for (a0, a1), (b0, b1) in itertools.pairwise(runs):
            k = int(sec[a0])
            if ids[a0] != ids[b0] or sec[b0] != k + 1 or k >= self.n_cuts:
                continue
            cut = self._cuts[k]
            if cut is None:
                continue
            lo = _ray_to_plane(xyz[a0:a1][::-1], cut)
            hi = _ray_to_plane(xyz[b0:b1], cut)
            dist = float(np.hypot(*(hi - lo)))
            self._pairs[k].append([float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]), dist])

    def pairs(self, k: int) -> list[list[float]]:
        """Cut ``k``'s joined pairs: ``[x_lower, y_lower, x_upper, y_upper, distance]`` (Å)."""
        return list(self._pairs.get(k, []))

    def keep_graph(
        self,
        points: np.ndarray,
        section: np.ndarray,
        traced: np.ndarray,
        removed_sections: Sequence[np.ndarray],
        row: np.ndarray | None = None,
        possible: PossibleTips | None = None,
    ) -> None:
        """
        The final graph: rows ``[N, ≥4]`` (id, x, y, z) in path order, each row's section,
        which rows were traced (not drawn through the image), and the sections of each track
        the clean-up removed. With ``possible`` (the possible joins by the rows of their ends in
        their sections) and ``row`` (each row's place in its section, -1 for one the clean-up
        added), the two ends of each possible join are kept as such, not as free ends; a join
        that lost an end to the clean-up is not.
        """
        ids = np.asarray(points[:, 0]).astype(np.int64)
        sec = np.asarray(section).astype(np.int64)
        traced = np.asarray(traced, dtype=bool)
        xyz = np.asarray(points[:, 1:4], dtype=float)
        n = len(self.names)
        if len(xyz):
            lo, hi = xyz[:, :2].min(axis=0), xyz[:, :2].max(axis=0)
            self._extent = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
        # Each filament's sections: all rows, and traced rows only.
        all_secs: dict[int, set[int]] = defaultdict(set)
        traced_secs: dict[int, set[int]] = defaultdict(set)
        for f, s, t in zip(ids.tolist(), sec.tolist(), traced.tolist(), strict=True):
            all_secs[f].add(s)
            if t:
                traced_secs[f].add(s)
        counts = [{"neighbour": 0, "skip": 0, "none": 0, "removed": 0} for _ in range(n)]
        for secs in traced_secs.values():
            for k in secs:
                if k - 1 in secs or k + 1 in secs:
                    counts[k]["neighbour"] += 1
                elif k - 2 in secs or k + 2 in secs:
                    counts[k]["skip"] += 1
                else:
                    counts[k]["none"] += 1
        for track in removed_sections:
            for k in np.unique(np.asarray(track)).tolist():
                if 0 <= k < n:
                    counts[int(k)]["removed"] += 1
        self._counts = counts
        self._graph = {
            "filaments": len(all_secs),
            "points": len(ids),
            "across": sum(1 for s in all_secs.values() if len(s) >= 2),
            "through_all": sum(1 for s in all_secs.values() if len(s) == n and n > 1),
        }
        self._possible.clear()
        held = set() if possible is None else self._keep_possible(ids, sec, xyz, row, possible)
        self._graph["possible"] = len(held) // 2
        # The traced ends of each filament: its first and last traced row.
        self._ends = []
        for a0, a1 in _runs(ids, np.zeros_like(ids)):
            rows = np.flatnonzero(traced[a0:a1]) + a0
            if not len(rows):
                continue
            for r in {int(rows[0]), int(rows[-1])} - held:
                self._ends.append((xyz[r, 0], xyz[r, 1], xyz[r, 2], int(sec[r])))

    def _keep_possible(self, ids, sec, xyz, row, tips: PossibleTips) -> set[int]:
        """Keep the possible joins with both ends in the graph; the graph rows of those ends."""
        inward = {}  # (section, its row) -> the graph rows from this end of a piece inward
        for a0, a1 in _runs(ids, sec):
            whole = range(a0, a1)
            for way in (whole, whole[::-1]):
                inward[(int(sec[a0]), int(row[way[0]]))] = way
        held = set()
        for number, level, k, (below, above) in zip(
            tips.number.tolist(), tips.level.tolist(), tips.cut.tolist(), tips.row.tolist(),
            strict=True,
        ):  # fmt: skip
            lower, upper = inward.get((k, below)), inward.get((k + 1, above))
            if lower is None or upper is None:
                continue
            held |= {lower[0], upper[0]}
            cut = self._cuts[k]
            if cut is None:
                continue
            (x1, y1), (x2, y2) = (_ray_to_plane(xyz[list(r)], cut).tolist() for r in (lower, upper))
            self._possible[k].append([x1, y1, x2, y2, math.hypot(x2 - x1, y2 - y1), number, level])
        return held

    def possible(self, k: int) -> list[list[float]]:
        """Cut ``k``'s possible joins: ``[x_lower, y_lower, x_upper, y_upper, distance]`` (Å), as
        :meth:`pairs` gives the joined ones, then the join's number and its level."""
        return list(self._possible.get(k, []))

    def free_ends(self, k: int) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """The chain ends within ``FREE_END_A`` of cut ``k`` that have no partner, not even a
        possible one: in section ``k``, in ``k + 1``."""
        cut = self._cuts[k] if k < len(self._cuts) else None
        below, above = [], []
        if cut is None:
            return below, above
        for x, y, z, s in self._ends:
            if abs(z - cut) > FREE_END_A:
                continue
            if s == k:
                below.append((float(x), float(y)))
            elif s == k + 1:
                above.append((float(x), float(y)))
        return below, above

    def section_counts(self) -> list[dict] | None:
        """Per section: microtubules joined to a neighbouring section, joined only across a
        skipped section, not joined, and tracks the clean-up removed."""
        return self._counts

    def graph_numbers(self) -> dict | None:
        """Filaments, points, filaments in at least two sections, filaments in every one, and
        possible joins."""
        return self._graph

    # -- the page ---------------------------------------------------------------------------- #
    def _frame(self):
        """``(width, height, to_drawing)``: the drawing size and Å -> drawing pixels."""
        if self._shape is not None:
            w, h = self._size
            # A picture pixel is a whole block of shrink x shrink canvas pixels.
            s = 1.0 / (self._shrink * self.px)
            return w, h, lambda x, y: (x * s, y * s)
        if self._extent is None:
            return 0, 0, None
        # No volume: the graph's own extent, with a margin of 2 % of its longer side.
        x0, y0, x1, y1 = self._extent
        margin = 0.02 * max(x1 - x0, y1 - y0, 1.0)
        scale = self.max_side / (max(x1 - x0, y1 - y0, 1.0) + 2 * margin)
        w = max(1, round((x1 - x0 + 2 * margin) * scale))
        h = max(1, round((y1 - y0 + 2 * margin) * scale))
        ox, oy = x0 - margin, y0 - margin
        return w, h, lambda x, y: ((x - ox) * scale, (y - oy) * scale)

    def _picture(self, k: int, side: str) -> tuple[str | None, np.ndarray | None]:
        """The face as a JPEG data URL and where it is covered; made again only after new
        slices (the page is rebuilt after every step)."""
        face = self._faces.get((k, side))
        if face is None:
            return None, None
        if face.picture is None or face.picture[0] != face.count:
            face.picture = (face.count, self._make_picture(face))
        return face.picture[1]

    @staticmethod
    def _make_picture(face: _Face) -> tuple[str | None, np.ndarray | None]:
        mean = face.mean()
        if mean is None or not face.covered.any():
            return None, None
        lo, hi = np.percentile(mean[face.covered], [1, 99])
        scale = 255.0 / (hi - lo) if hi > lo else 0.0
        img = np.clip((mean - lo) * scale, 0, 255) if scale else np.full(mean.shape, 128.0)
        img = img.astype(np.uint8)
        img[~face.covered] = 0
        return _jpeg(img), face.covered

    def _arrows(self, k: int, covered: np.ndarray | None, w: int, h: int) -> dict:
        out = {"arrows": [], "arrow_gain": 1.0, "arrow_max": 0.0}
        out.update(warp_median_A=None, warp_max_A=None)
        if k not in self._fields or self._shape is None:
            return out
        field, x_step, y_step = self._fields[k]
        ny_n, nx_n = field.shape[:2]
        sx, sy = w / self._shape[2], h / self._shape[1]
        jj, ii = np.meshgrid(np.arange(ny_n), np.arange(nx_n), indexing="ij")
        xs, ys = ii * x_step * sx, jj * y_step * sy
        inside = np.ones(field.shape[:2], bool)
        if covered is not None:
            cx = np.clip(np.round(xs).astype(int), 0, w - 1)
            cy = np.clip(np.round(ys).astype(int), 0, h - 1)
            inside = covered[cy, cx]
        mag = np.hypot(field[..., 0], field[..., 1])
        if inside.any():
            out["warp_median_A"] = float(np.median(mag[inside]) * self.px)
            out["warp_max_A"] = float(mag[inside].max() * self.px)
        stride = max(1, round(nx_n / ARROWS_ACROSS))
        pick = np.zeros_like(inside)
        pick[stride // 2 :: stride, stride // 2 :: stride] = True
        pick &= inside
        spacing = stride * x_step * sx
        arrows = [
            [round(float(xs[j, i]), 1), round(float(ys[j, i]), 1),
             round(float(field[j, i, 0] * sx), 2), round(float(field[j, i, 1] * sy), 2)]
            for j, i in zip(*np.nonzero(pick), strict=True)
        ]  # fmt: skip
        lengths = [math.hypot(a[2], a[3]) for a in arrows]
        typical = float(np.percentile(lengths, 90)) if lengths else 0.0
        out["arrows"] = arrows
        out["arrow_gain"] = spacing / typical if typical > 0 else 1.0
        out["arrow_max"] = 2.0 * spacing
        return out

    def seam_data(self) -> dict:
        """The seam panel's data: ``{"w", "h", "seams": [...]}`` in drawing pixels; no seams
        when nothing was kept."""
        w, h, to_px = self._frame()
        if to_px is None or not self.n_cuts:
            return {"w": 0, "h": 0, "seams": []}

        def drawn(found):
            """Each pair's ends in drawing pixels; its distance (Å) and what follows stay."""
            return [
                [round(v, 1) for v in (*to_px(x1, y1), *to_px(x2, y2), d)] + rest
                for x1, y1, x2, y2, d, *rest in found
            ]

        seams = []
        for k in range(self.n_cuts):
            a, cov_a = self._picture(k, "lower")
            b, cov_b = self._picture(k, "upper")
            covered = cov_a & cov_b if cov_a is not None and cov_b is not None else None
            pairs = drawn(self.pairs(k))
            below, above = self.free_ends(k)
            dists = np.array([p[4] for p in pairs])
            hist = np.zeros(HIST_BINS + 1, int)
            for d in dists:
                hist[min(int(d // HIST_STEP_A), HIST_BINS)] += 1
            seam = {
                "label": f"{self.names[k]} → {self.names[k + 1]}",
                "lower": self.names[k],
                "upper": self.names[k + 1],
                "a": a,
                "b": b,
                "pairs": pairs,
                "possible": drawn(self.possible(k)),
                "ends_a": [[round(v, 1) for v in to_px(x, y)] for x, y in below],
                "ends_b": [[round(v, 1) for v in to_px(x, y)] for x, y in above],
                "dist_median_A": float(np.median(dists)) if len(dists) else None,
                "dist_p90_A": float(np.percentile(dists, 90)) if len(dists) else None,
                "hist": hist.tolist(),
                "over": int(hist[-1]),
            }
            seam.update(self._arrows(k, covered, w, h))
            seams.append(seam)
        return {"w": int(w), "h": int(h), "seams": seams}
