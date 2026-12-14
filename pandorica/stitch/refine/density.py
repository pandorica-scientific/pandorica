# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Microtubule density along a straight step, read from the stitched volume (1.14.0).

The clean-up joins two chains across one missing section with a straight step between their
ends. The microtubule runs on through that section, untraced, and seldom exactly along the
step. This module looks at the volume there:

* A **cross-section** at a point is a square grid perpendicular to the step (``u`` sideways,
  ``v`` the rest, mostly depth for a flat microtubule), one voxel apart, averaged along the
  step and standardised.
* The **templates** are the mean cross-sections of traced microtubules in the same volume,
  one for flat and one for steep tracks: a ring about 250 Å across, its wall dark.
* The **score** of a cross-section is its normalised cross-correlation with the template at a
  shift of the step; a map of scores covers every shift within ``density_search_A``.
* The **path** through the slabs (one every ``density_slab_step_A``) is the run of shifts with
  the best total score, changing by at most ``density_max_jump_vox`` voxels per slab and
  paying ``density_jump_penalty`` per voxel of change (dynamic programming). It starts and
  ends on the traced ends: the first and last slabs, half a slab step from them, may be off
  the step by at most half the jump limit (rounded up).

The method was measured on the four test stacks (EXP-018): with a section hidden, the path
lies nearer the traced microtubule than the straight step does. It was measured at full
resolution only (voxels of 23–26 Å).

Every box of the volume the step reads is known before the volume exists
(:func:`density_crops`): the template windows are drawn with a fixed seed from the traced
runs, and a join's box follows from its two rows. The export keeps those boxes from the slices
as it writes the volume, so the step reads nothing back from the file.

Coordinates are ``x, y, z`` in Å in the volume's frame: voxel ``(z, y, x)`` =
``(xyz − origin)[::-1] / voxel``. Sampling is trilinear inside a crop; outside the volume a
sample is NaN.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import map_coordinates

from pandorica.stitch.refine.geometry import _points_at, arc_lengths
from pandorica.stitch.refine.settings import RefineSettings

# Share of a cross-section that may lie outside the data (NaN) or on empty padding (exactly
# 0) before it is not used.
_MAX_BAD = 0.05
# The template windows of each kind whose boxes :func:`density_crops` lists: this many times
# ``density_windows``. A window on empty data is not used and the next one is drawn; past the
# spare ones its box is read from the file.
_SPARE_WINDOWS = 1.5


def frame(d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Unit vectors ``(d, u, v)`` of a direction: ``u`` horizontal and across ``d``, ``v``
    across both with ``v[2] >= 0``. Within about 12° of Z, ``u`` is taken across X instead.
    """
    d = np.asarray(d, dtype=float)
    d = d / np.linalg.norm(d)
    u = np.cross(d, [0.0, 0.0, 1.0])
    if np.linalg.norm(u) < 0.2:
        u = np.cross(d, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    v /= np.linalg.norm(v)
    if v[2] < 0:
        u, v = -u, -v
    return d, u, v


@dataclass(frozen=True)
class Templates:
    """Mean cross-sections of traced microtubules, ``[m, m]`` each (``m`` odd)."""

    flat: np.ndarray
    steep: np.ndarray
    counts: dict[str, int]


@dataclass(frozen=True)
class StepScore:
    """
    The density along one straight step.

    ``straight`` and ``recentred`` are median scores over the slabs used, on the step and
    along the path; ``points`` the path's points (``[n, 3]``, one per slab used, in order from
    the step's first point to its last); ``offsets_A`` their shifts ``(u, v)`` off the step
    (``[n, 2]``, Å); ``slabs`` the number of slabs used.
    """

    straight: float
    recentred: float
    points: np.ndarray
    offsets_A: np.ndarray
    slabs: int


class Probe:
    """
    Cross-sections of a volume.

    :param volume: ``[Z, Y, X]`` volume with ``shape`` and ``crop(lo, hi)`` (as
        :meth:`pandorica.io._raw.RawVolume.crop`).
    :param origin_xyz: position of voxel ``(0, 0, 0)``, ``x, y, z`` in Å.
    :param voxel_A: voxel size in Å (the same on every axis).
    :param s: the clean-up settings.
    :param sections: the sections imaged in the volume (positions in the dataset); ``None``
        for all. A join is measured only where its three sections were imaged.
    """

    def __init__(
        self,
        volume,
        origin_xyz: Sequence[float],
        voxel_A: float,
        s: RefineSettings,
        sections: set[int] | None = None,
    ):
        self.volume = volume
        self.origin = np.asarray(origin_xyz, dtype=float)
        self.voxel_A = float(voxel_A)
        self.s = s
        self.sections = None if sections is None else {int(k) for k in sections}
        # Template and search reach in whole voxels; a cross-section spans both, so index
        # (search_vox, search_vox) of a score map is the unshifted window.
        self.template_vox = round(s.density_template_half_A / self.voxel_A)
        self.search_vox = round(s.density_search_A / self.voxel_A)
        half = self.template_vox + self.search_vox
        self.half_A = half * self.voxel_A
        g = self.voxel_A * np.arange(-half, half + 1)
        self._uu, self._vv = np.meshgrid(g, g, indexing="ij")

    def to_voxel(self, xyz) -> np.ndarray:
        """``(..., 3)`` points ``x, y, z`` (Å) to voxel indices ``z, y, x`` (float)."""
        return (np.asarray(xyz, dtype=float) - self.origin)[..., ::-1] / self.voxel_A

    def crop_box(self, points, margin_A: float) -> tuple[np.ndarray, np.ndarray]:
        """The box ``(lo, hi)`` (voxel indices ``z, y, x``, ``hi`` one past) around ``points``
        (``[n, 3]``, Å) with ``margin_A`` to spare, before clipping to the volume."""
        vz = self.to_voxel(np.atleast_2d(points))
        m = margin_A / self.voxel_A
        lo = np.floor(vz.min(axis=0) - m).astype(np.int64)
        hi = np.ceil(vz.max(axis=0) + m).astype(np.int64) + 1
        return lo, hi

    def crop_box_for(
        self, a: np.ndarray, b: np.ndarray, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The box holding every sample of the cross-sections with axis points on ``a → b``.

        The samples fill the square of half width ``half_A`` across ``u`` and ``v`` swept
        along the axis, so the box of its eight corners holds them all; one voxel more covers
        the trilinear neighbours. A steep axis reads only the slices it crosses.
        """
        h = self.half_A
        ends = np.stack([np.asarray(a, dtype=float), np.asarray(b, dtype=float)])
        square = np.array([su * h * u + sv * h * v for su in (-1, 1) for sv in (-1, 1)])
        return self.crop_box((ends[:, None, :] + square[None]).reshape(-1, 3), self.voxel_A)

    def read(self, box: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """The volume in ``box`` (clipped to the volume) as float32, and its first voxel."""
        block, at = self.volume.crop(*box)
        return np.asarray(block, dtype=np.float32), np.asarray(at)

    def sample(self, crop: np.ndarray, lo: np.ndarray, xyz: np.ndarray) -> np.ndarray:
        """Trilinear samples of ``crop`` (first voxel ``lo``) at ``xyz``; NaN outside it."""
        xyz = np.asarray(xyz, dtype=float)
        if crop.size == 0:
            return np.full(xyz.shape[:-1], np.nan)
        idx = (self.to_voxel(xyz) - lo).reshape(-1, 3).T
        out = map_coordinates(crop, idx, order=1, mode="constant", cval=np.nan)
        return out.reshape(xyz.shape[:-1])

    def cross_section(
        self, crop: np.ndarray, lo: np.ndarray, axis_pts: np.ndarray, u: np.ndarray, v: np.ndarray
    ) -> np.ndarray | None:
        """
        The standardised mean cross-section over ``axis_pts`` (``[t, 3]``), or ``None`` when
        more than 5% of it lies outside the data or on empty padding.
        """
        pts = (
            np.asarray(axis_pts)[:, None, None, :]
            + self._uu[None, :, :, None] * u
            + self._vv[None, :, :, None] * v
        )
        x = self.sample(crop, lo, pts)
        good = np.isfinite(x)
        n = good.sum(axis=0)
        c = np.where(n > 0, np.where(good, x, 0.0).sum(axis=0) / np.maximum(n, 1), np.nan)
        bad = ~np.isfinite(c) | (c == 0)
        if bad.mean() > _MAX_BAD:
            return None
        sd = float(np.std(c[~bad]))
        if sd == 0.0:
            return None
        c = (c - float(np.mean(c[~bad]))) / sd
        c[bad] = 0.0
        return c

    def is_steep(self, d: np.ndarray) -> bool:
        """Whether a direction is a steep one (more than ``density_steep_dz`` along Z)."""
        d = np.asarray(d, dtype=float)
        return abs(d[2]) / np.linalg.norm(d) > self.s.density_steep_dz

    def score_map(self, c: np.ndarray, template: np.ndarray) -> np.ndarray:
        """Normalised cross-correlation of ``template`` with every window of ``c``.

        Index ``(search_vox, search_vox)`` is the unshifted window; a flat window scores -1.
        """
        w = sliding_window_view(c, template.shape)
        t = (template - template.mean()) / template.std()
        wm = w.mean(axis=(2, 3), keepdims=True)
        ws = w.std(axis=(2, 3))
        with np.errstate(invalid="ignore", divide="ignore"):
            m = ((w - wm) * t).mean(axis=(2, 3)) / ws
        return np.nan_to_num(m, nan=-1.0)


def template_windows(
    probe: Probe, runs: Sequence[np.ndarray], s: RefineSettings, seed: int = 0
) -> Iterator[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """
    The template windows, in the order they are drawn: ``(kind, axis points, u, v)``.

    ``density_max_draws`` draws (fixed ``seed``), each a window of ``density_window_len_A``
    inside one of the ``runs`` at least ``density_min_piece_A`` long, at least
    ``density_window_margin_A`` from either end; a draw that fits no window yields nothing.
    The windows depend on the runs and the settings only, not on the image, so the boxes
    they read are known before the volume exists. ``kind`` is ``"steep"`` or ``"flat"``;
    the axis points lie one voxel apart.

    :param runs: traced point arrays (``[n, 3]``, Å), each of one piece and in path order.
    """
    long_runs = []
    for run in runs:
        run = np.asarray(run, dtype=float)
        if len(run) < 2:
            continue
        arc = arc_lengths(run)
        if arc[-1] >= s.density_min_piece_A:
            long_runs.append((run, arc))
    if not long_runs:
        return
    rng = np.random.default_rng(seed)
    margin = s.density_window_margin_A
    for _ in range(s.density_max_draws):
        run, arc = long_runs[int(rng.integers(len(long_runs)))]
        top = arc[-1] - margin - s.density_window_len_A
        if top < margin:
            continue
        s0 = float(rng.uniform(margin, top))
        ax = _points_at(run, arc, np.arange(s0, s0 + s.density_window_len_A + 1e-9, probe.voxel_A))
        d = ax[-1] - ax[0]
        if not np.linalg.norm(d):
            continue
        _, u, v = frame(d)
        yield ("steep" if probe.is_steep(d) else "flat"), ax, u, v


def build_templates(
    probe: Probe, runs: Sequence[np.ndarray], s: RefineSettings, seed: int = 0
) -> Templates | None:
    """
    The mean cross-sections of traced microtubules, flat and steep.

    The windows come from :func:`template_windows`, in order, until each kind holds
    ``density_windows`` or the draws are spent; a window more than 5% outside the data or on
    empty padding is not used. A kind with fewer than ``density_min_windows`` borrows the
    other's template.

    :param runs: traced point arrays (``[n, 3]``, Å), each of one piece and in path order.
    :return: the templates, or ``None`` when neither kind reaches ``density_min_windows``.
    """
    sums = {"flat": None, "steep": None}
    counts = {"flat": 0, "steep": 0}
    for kind, ax, u, v in template_windows(probe, runs, s, seed):
        if min(counts.values()) >= s.density_windows:
            break
        if counts[kind] >= s.density_windows:
            continue
        crop, lo = probe.read(probe.crop_box_for(ax[0], ax[-1], u, v))
        c = probe.cross_section(crop, lo, ax, u, v)
        if c is None:
            continue
        sums[kind] = c if sums[kind] is None else sums[kind] + c
        counts[kind] += 1
    full = {k: sums[k] / counts[k] for k in sums if counts[k] >= s.density_min_windows}
    if not full:
        return None
    flat = full.get("flat", full.get("steep"))
    steep = full.get("steep", flat)
    half = len(flat) // 2
    t = probe.template_vox
    cut = (slice(half - t, half + t + 1),) * 2
    return Templates(flat=flat[cut], steep=steep[cut], counts=counts)


def _best_path(maps: np.ndarray, max_jump: int, penalty: float) -> np.ndarray:
    """
    Index ``(i, j)`` per slab of the path with the best total score, pinned at both ends.

    The path starts and ends at the centre of an extra slab before the first and after the
    last (the traced ends, half a slab step away), so the first and last slabs lie at most
    ``ceil(max_jump / 2)`` voxels per axis from the centre. Between slabs a path changes by at
    most ``max_jump`` voxels per axis and pays ``penalty`` per voxel of change.

    :param maps: ``[n, k, k]`` score maps.
    :return: ``[n, 2]`` indices into each map.
    """
    n, k, _ = maps.shape
    c = k // 2
    end = int(np.ceil(max_jump / 2))
    ii, jj = np.meshgrid(np.arange(k) - c, np.arange(k) - c, indexing="ij")
    near_end = (np.abs(ii) <= end) & (np.abs(jj) <= end)
    leave = np.where(near_end, -penalty * np.hypot(ii, jj), -np.inf)
    moves = [(a, b) for a in range(-max_jump, max_jump + 1) for b in range(-max_jump, max_jump + 1)]
    total = maps[0].astype(float) + leave
    back = np.zeros((n, k, k, 2), dtype=np.int64)
    for i in range(1, n):
        best = np.full((k, k), -np.inf)
        arg = np.zeros((k, k, 2), dtype=np.int64)
        for a, b in moves:  # arrive at (y, z) from (y - a, z - b)
            moved = np.full((k, k), -np.inf)
            moved[max(0, a) : k - max(0, -a), max(0, b) : k - max(0, -b)] = total[
                max(0, -a) : k - max(0, a), max(0, -b) : k - max(0, b)
            ] - penalty * np.hypot(a, b)
            better = moved > best
            best[better] = moved[better]
            arg[better] = (a, b)
        total = best + maps[i]
        back[i] = arg
    total = total + leave  # back to the traced end
    i, j = np.unravel_index(int(np.argmax(total)), total.shape)
    path = [(i, j)]
    for s in range(n - 1, 0, -1):
        a, b = back[s, i, j]
        i, j = i - a, j - b
        path.append((i, j))
    return np.array(path[::-1], dtype=np.int64)


def _step_geometry(probe: Probe, p0: np.ndarray, p1: np.ndarray, s: RefineSettings):
    """``(d, u, v, slab centres, box)`` of the step ``p0 → p1``, or ``None`` when it has fewer
    than 3 slabs (see :func:`score_step`); ``box`` holds every sample of its slabs."""
    length = float(np.linalg.norm(p1 - p0))
    if length == 0.0:
        return None
    d, u, v = frame(p1 - p0)
    slabs = np.arange(s.density_slab_step_A / 2, length, s.density_slab_step_A)
    if len(slabs) < 3:
        return None
    h = s.density_slab_half_A
    box = probe.crop_box_for(p0 + (slabs[0] - h) * d, p0 + (slabs[-1] + h) * d, u, v)
    return d, u, v, slabs, box


def step_box(
    probe: Probe, p0: np.ndarray, p1: np.ndarray, s: RefineSettings
) -> tuple[np.ndarray, np.ndarray] | None:
    """The box :func:`score_step` reads for the step ``p0 → p1``; ``None`` where it reads none."""
    geometry = _step_geometry(probe, np.asarray(p0, dtype=float), np.asarray(p1, dtype=float), s)
    return None if geometry is None else geometry[-1]


def density_crops(
    probe: Probe,
    runs: Sequence[np.ndarray],
    steps: Sequence[tuple[np.ndarray, np.ndarray]],
    s: RefineSettings,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    The boxes the density step reads (:func:`build_templates`, then :func:`score_step` on
    each of ``steps``), known before the volume exists, in order of priority.

    First the boxes of the first ``density_windows`` windows of each kind and of each step
    ``(p0, p1)`` (read in any case), then of the spare windows, up to ``_SPARE_WINDOWS``
    times ``density_windows`` of each kind (read when windows lie on empty data). A box
    listed but not read costs only memory; one read but not listed is read from the file.

    :return: ``(lo, hi)`` per box, as :meth:`Probe.read` asks the volume for it.
    """
    wanted = s.density_windows
    spare = int(np.ceil(_SPARE_WINDOWS * wanted))
    first, extra = [], []
    counts = {"flat": 0, "steep": 0}
    for kind, ax, u, v in template_windows(probe, runs, s, seed):
        if min(counts.values()) >= spare:
            break
        if counts[kind] >= spare:
            continue
        (first if counts[kind] < wanted else extra).append(probe.crop_box_for(ax[0], ax[-1], u, v))
        counts[kind] += 1
    joins = [step_box(probe, p0, p1, s) for p0, p1 in steps]
    return first + [b for b in joins if b is not None] + extra


def score_step(
    probe: Probe, templates: Templates, p0: np.ndarray, p1: np.ndarray, s: RefineSettings
) -> StepScore | None:
    """
    The density along the straight step ``p0 → p1`` and the path through it.

    Slabs are centred every ``density_slab_step_A`` from half a step after ``p0``, each
    averaged over ``±density_slab_half_A`` along the step. A slab outside the data is left
    out.

    :return: the score, or ``None`` when fewer than 3 slabs could be used.
    """
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    geometry = _step_geometry(probe, p0, p1, s)
    if geometry is None:
        return None
    d, u, v, slabs, box = geometry
    template = templates.steep if probe.is_steep(d) else templates.flat
    crop, lo = probe.read(box)
    h = s.density_slab_half_A
    along = np.arange(-h, h + 1e-9, probe.voxel_A)
    centres, maps = [], []
    for c in slabs:
        cs = probe.cross_section(crop, lo, p0 + np.outer(c + along, d), u, v)
        if cs is not None:
            centres.append(c)
            maps.append(probe.score_map(cs, template))
    if len(maps) < 3:
        return None
    maps = np.stack(maps)
    r = probe.search_vox
    path = _best_path(maps, s.density_max_jump_vox, s.density_jump_penalty)
    along_path = maps[np.arange(len(maps)), path[:, 0], path[:, 1]]
    offsets = (path - r) * probe.voxel_A
    centres = np.asarray(centres)
    points = p0 + np.outer(centres, d) + np.outer(offsets[:, 0], u) + np.outer(offsets[:, 1], v)
    return StepScore(
        straight=float(np.median(maps[:, r, r])),
        recentred=float(np.median(along_path)),
        points=points,
        offsets_A=offsets,
        slabs=len(maps),
    )
