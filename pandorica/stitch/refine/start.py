# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The start steps of the track clean-up: on each section graph, before the joins between
sections are decided.

In every section, in this order:

1. **Exact copies.** Two pieces with the same points, rounded to 0.1 Å (in the same or the
   reverse order): the lower id is kept.
2. **Very short pieces.** Arc length under ``start_min_length_A``: removed.
3. **A piece lying on another.** A piece that lies on a longer piece of the same section
   (:func:`~pandorica.stitch.refine.geometry.lies_on`): removed. The longer pieces are
   decided first, and a piece is measured only against pieces still kept.

Then, over the whole dataset:

4. **Jerk smoothing** (when asked): one threshold measured over every piece left in every
   section, then each piece's jerks pulled back
   (:func:`~pandorica.stitch.refine.smooth.smooth_jerks`).
5. **Joins of tracing breaks**, per section: two piece ends that face each other across a
   small gap become one piece (rule in :func:`_break_joins`). Only ends farther than
   :data:`~pandorica.stitch.matching.mt_endpoints.FACE_ZONE_A` from both faces of their
   section take part: those are never offered to the joins between sections, so a join here
   cannot take an end that would join across a cut. A break near a face is left to the end
   steps (:mod:`.end`), which join it on the ends still free after the joins between sections.

A piece removed in one step takes part in no later step. Piece ids are never renumbered: a
merged piece takes the lowest id of its parts, and the section keeps, row for row, the
original Amira edge index of each point, so the stitch record and ``pandorica score`` keep
naming the original edges and ends. Pieces with a single point are left as they are.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from scipy.spatial import cKDTree

from pandorica.stitch.dataset import Dataset, Section
from pandorica.stitch.geometry import id_groups
from pandorica.stitch.matching.mt_endpoints import FACE_ZONE_A
from pandorica.stitch.refine.geometry import (
    arc_lengths,
    end_direction,
    lies_on,
    mutual_best,
    pair_geometry,
    track_length,
)
from pandorica.stitch.refine.settings import RefineSettings
from pandorica.stitch.refine.smooth import jerk_threshold, smooth_jerks

# Row flags (Section.refine_flags), one bit each.
FLAG_SMOOTHED = 1  # moved by jerk smoothing
FLAG_BREAK_JOIN = 2  # one of the two points of a join inside the section

# Why a piece was removed (Section.refine_removed).
REASON_COPY = 1
REASON_SHORT = 2
REASON_OVERLAP = 3

# Exact copies are compared on points rounded to this (Å).
_COPY_ROUND_A = 0.1
# Spacing of the coarse samples used to find which pieces may lie on each other (Å).
_COARSE_STEP_A = 100.0


@dataclass
class StartReport:
    """
    What the start steps changed, in original Amira edge ids and ends.

    ``copies``, ``short`` and ``overlaps`` list the removed pieces as ``[section, id]``;
    ``break_joins`` the joins inside a section as ``[section, id_a, end_a, id_b, end_b]``
    (the lower id first, in the order the joins were made); ``smoothed_points`` counts the
    points moved by jerk smoothing; ``threshold_A`` is the jerk threshold in Å (``None``
    without smoothing); ``face_moved`` lists the sections whose lowest or highest Z the
    removals changed (a removed piece held it; smoothing is not counted). ``section`` is the
    section's position in the dataset.
    """

    copies: list[list[int]] = field(default_factory=list)
    short: list[list[int]] = field(default_factory=list)
    overlaps: list[list[int]] = field(default_factory=list)
    break_joins: list[list[int]] = field(default_factory=list)
    smoothed_points: int = 0
    threshold_A: float | None = None
    face_moved: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        """The report as plain JSON values, for the stitch record."""

        def rows(entries):
            return [[int(v) for v in e] for e in entries]

        return {
            "copies": rows(self.copies),
            "short": rows(self.short),
            "overlaps": rows(self.overlaps),
            "break_joins": rows(self.break_joins),
            "smoothed_points": int(self.smoothed_points),
            "threshold_A": None if self.threshold_A is None else float(self.threshold_A),
            "face_moved": [int(k) for k in self.face_moved],
        }


class _Work:
    """One section during the start steps: its pieces, their points and what was removed."""

    def __init__(self, coords: np.ndarray):
        self.coords = coords
        self.xyz = np.array(coords[:, 1:4], dtype=float)
        self.flags = np.zeros(len(coords), dtype=np.int64)
        ids = coords[:, 0].astype(np.int64)
        # Row indices of each piece, in path order, by ascending id.
        self.rows = {int(ids[g[0]]): g for g in id_groups(ids)}
        self.gone: set[int] = set()
        self.removed: list[tuple[int, np.ndarray, int]] = []

    def points(self, pid: int) -> np.ndarray:
        return self.xyz[self.rows[pid]]

    def live(self) -> list[int]:
        """Ids of the pieces still kept that have at least two points, ascending."""
        return [pid for pid, r in self.rows.items() if pid not in self.gone and len(r) >= 2]

    def remove(self, pid: int, reason: int) -> None:
        self.gone.add(pid)
        self.removed.append((pid, self.points(pid).copy(), reason))


def _remove_copies(work: _Work, sec: int, report: StartReport) -> None:
    """Step 1: of pieces with the same rounded points, in either order, keep the lowest id."""
    seen: set[bytes] = set()
    for pid in work.live():
        q = np.rint(work.points(pid) / _COPY_ROUND_A).astype(np.int64)
        key = min(q.tobytes(), q[::-1].tobytes())
        if key in seen:
            work.remove(pid, REASON_COPY)
            report.copies.append([sec, pid])
        else:
            seen.add(key)


def _remove_short(work: _Work, sec: int, s: RefineSettings, report: StartReport) -> None:
    """Step 2: remove the pieces shorter than ``s.start_min_length_A``."""
    for pid in work.live():
        if track_length(work.points(pid)) < s.start_min_length_A:
            work.remove(pid, REASON_SHORT)
            report.short.append([sec, pid])


def _sample_arcs(total: float, step: float) -> np.ndarray:
    """Arc lengths of the samples :func:`~pandorica.stitch.refine.geometry.resample` takes."""
    t = np.arange(0.0, total, step)
    t = t[t < total - 1e-6 * step]
    return np.append(t, total)


def _overlap_candidates(
    tracks: list[np.ndarray], rank: np.ndarray, s: RefineSettings
) -> dict[int, list[int]]:
    """
    For each track, the higher-ranked tracks it may lie on; a necessary test only.

    Each track is sampled every ``_COARSE_STEP_A`` (h). Every sample
    :func:`~pandorica.stitch.refine.geometry.lies_on` takes (every ``s.overlap_step_A``) is
    counted for its nearest coarse sample, at most h/2 away along the path. A fine sample
    within ``s.overlap_near_A`` of the other track therefore has its coarse sample within
    ``overlap_near_A + h`` of one of the other track's coarse samples. So the fine samples
    within reach are at most the count carried by the coarse samples within that radius,
    and a pair whose count is under ``s.overlap_fraction`` cannot lie on each other.

    :param tracks: the section's pieces, ``[n, 3]`` each, at least two points and ``> 0`` Å.
    :param rank: each track's rank, 0 the longest; a track is tested only against tracks
        ranked before it.
    :param s: the clean-up settings.
    :return: ``{track: [tracks it may lie on, by rank]}``.
    """
    h = _COARSE_STEP_A
    pts, owner, weight = [], [], []
    for k, p in enumerate(tracks):
        arc = arc_lengths(p)
        coarse = _sample_arcs(arc[-1], h)
        fine = _sample_arcs(arc[-1], s.overlap_step_A)
        hi = np.clip(np.searchsorted(coarse, fine), 0, len(coarse) - 1)
        lo = np.maximum(hi - 1, 0)
        nearest = np.where(fine - coarse[lo] <= coarse[hi] - fine, lo, hi)
        weight.append(np.bincount(nearest, minlength=len(coarse)))
        pts.append(np.column_stack([np.interp(coarse, arc, p[:, c]) for c in range(3)]))
        owner.append(np.full(len(coarse), k))
    xyz = np.concatenate(pts)
    own = np.concatenate(owner)
    w = np.concatenate(weight).astype(float)
    n = len(tracks)

    pairs = cKDTree(xyz).query_pairs(s.overlap_near_A + h + 1.0, output_type="ndarray")
    if not len(pairs):
        return {}
    a, b = pairs[:, 0], pairs[:, 1]
    other = own[a] != own[b]
    a, b = a[other], b[other]
    # Each coarse sample with the other tracks it comes near, once per track.
    key = np.unique(np.concatenate([a * n + own[b], b * n + own[a]]))
    pt, near = key // n, key % n
    mine = own[pt]
    lower = rank[mine] > rank[near]
    pt, near, mine = pt[lower], near[lower], mine[lower]
    pair, inv = np.unique(mine * n + near, return_inverse=True)
    close = np.bincount(inv, weights=w[pt])
    total = np.bincount(own, weights=w, minlength=n)
    short_k, long_k = pair // n, pair % n
    # One fine sample of slack, for rounding at the far end of the samples.
    ok = close + 1.0 >= s.overlap_fraction * total[short_k]
    cands: dict[int, list[int]] = defaultdict(list)
    for k, j in zip(short_k[ok].tolist(), long_k[ok].tolist(), strict=True):
        cands[k].append(j)
    for k in cands:
        cands[k].sort(key=lambda j: rank[j])
    return cands


def _remove_overlaps(work: _Work, sec: int, s: RefineSettings, report: StartReport) -> None:
    """
    Step 3: remove each piece that lies on a longer piece still kept.

    Pieces are decided from the longest down (between equal lengths the lower id counts as
    longer), so a piece is measured only against pieces that stay.
    """
    pids = work.live()
    if len(pids) < 2:
        return
    tracks = [work.points(pid) for pid in pids]
    lengths = [track_length(p) for p in tracks]
    order = sorted(range(len(pids)), key=lambda k: (-lengths[k], pids[k]))
    rank = np.empty(len(pids), dtype=np.int64)
    rank[order] = np.arange(len(pids))
    cands = _overlap_candidates(tracks, rank, s)
    gone = np.zeros(len(pids), dtype=bool)
    found = []
    for k in order:
        for j in cands.get(k, ()):
            if not gone[j] and lies_on(tracks[k], tracks[j], s):
                gone[k] = True
                found.append(pids[k])
                work.remove(pids[k], REASON_OVERLAP)
                break
    report.overlaps.extend([sec, pid] for pid in sorted(found))


def _break_joins(
    work: _Work, sec: int, s: RefineSettings, report: StartReport, faces: tuple[float, float]
) -> list[tuple[int, int, int, int]]:
    """
    Step 5: the joins of tracing breaks inside one section, as ``(id_a, end_a, id_b, end_b)``.

    Each piece has two ends, ``0`` at its first point and ``1`` at its last, each with its
    outward direction (:func:`~pandorica.stitch.refine.geometry.end_direction`). Only ends
    farther than :data:`~pandorica.stitch.matching.mt_endpoints.FACE_ZONE_A` in Z from both
    ``faces`` (the section's lowest and highest Z after the removals) take part. Two ends of
    different pieces are a candidate when they are at most ``s.break_gap_A`` apart, face each
    other within ``s.break_facing_deg``, lie at most ``s.break_sideways_A`` sideways of each
    other's line, and each lies ahead of the other
    (:func:`~pandorica.stitch.refine.geometry.pair_geometry`). The score is
    ``gap + 2 × sideways``; a pair is kept when each end is the other's best
    (:func:`~pandorica.stitch.refine.geometry.mutual_best`), so an end joins once. The kept
    pairs are made in score order, so three pieces in a row become one; a pair that would
    close a ring of pieces is skipped, so a piece never joins itself.
    """
    pids = work.live()
    if len(pids) < 2:
        return []
    tracks = [work.points(pid) for pid in pids]
    ends = np.array([p[[0, -1]] for p in tracks]).reshape(-1, 3)  # end 2k + e of piece k
    dirs = np.array(
        [end_direction(p, e, s.dir_skip_A, s.dir_len_A) for p in tracks for e in (0, 1)]
    )
    inner = np.minimum(ends[:, 2] - faces[0], faces[1] - ends[:, 2]) > FACE_ZONE_A
    pairs = cKDTree(ends).query_pairs(s.break_gap_A, output_type="ndarray")
    pairs = pairs[(pairs[:, 0] // 2 != pairs[:, 1] // 2) & inner[pairs].all(axis=1)]
    if not len(pairs):
        return []
    pairs = np.sort(pairs, axis=1)
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    # A cheap first cut on the facing angle, a little wider than the rule; the rule decides.
    cos_min = np.cos(np.radians(s.break_facing_deg) + 1e-6)
    facing = -(dirs[pairs[:, 0]] * dirs[pairs[:, 1]]).sum(axis=1) >= cos_min
    cands = []
    for a, b in pairs[facing].tolist():
        gap, face, side, ahead = pair_geometry(ends[a], dirs[a], ends[b], dirs[b])
        if (
            gap <= s.break_gap_A
            and face <= s.break_facing_deg
            and side <= s.break_sideways_A
            and ahead > 0.0
        ):
            cands.append((a, b, gap + 2.0 * side))

    parent = list(range(len(pids)))

    def root(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    joins = []
    for a, b, _ in mutual_best(cands):
        ra, rb = root(a // 2), root(b // 2)
        if ra == rb:
            continue  # would close a ring
        parent[max(ra, rb)] = min(ra, rb)
        ja = (pids[a // 2], a % 2)
        jb = (pids[b // 2], b % 2)
        (ia, ea), (ib, eb) = sorted([ja, jb])
        joins.append((ia, ea, ib, eb))
        report.break_joins.append([sec, ia, ea, ib, eb])
    return joins


def _walk(adj: dict[int, list[tuple[int, int, int]]], start: int) -> list[tuple[int, bool]]:
    """
    The pieces of one chain of joins in path order, from a piece at one end of the chain.

    :param adj: ``{piece: [(other piece, this piece's end, other's end), ...]}``.
    :param start: a piece with one join.
    :return: ``[(piece, reversed), ...]``: ``reversed`` when the piece's rows run backwards
        in the merged piece, so that the joined ends meet.
    """
    path = []
    prev, cur, enter = None, start, None
    while True:
        back = adj[cur][0][1] == 0 if enter is None else enter == 1
        path.append((cur, back))
        nxt = [(o, oe) for o, _, oe in adj[cur] if o != prev]
        if not nxt:
            return path
        prev, (cur, enter) = cur, nxt[0]


def _merge(
    work: _Work, joins: list[tuple[int, int, int, int]]
) -> tuple[dict[int, np.ndarray], set[int], dict[tuple[int, int], tuple[int, int]]]:
    """
    Merge the joined pieces of a section.

    Each chain of joined pieces becomes one piece with the lowest id of its parts, the parts'
    rows back to back so the joined ends meet. The lowest-id part keeps its direction. The
    two rows of each join get :data:`FLAG_BREAK_JOIN`.

    :return: ``(rows, absorbed, origin)``: the row indices of each merged piece in path
        order, by its id; the ids merged into a lower one; and ``(id, end) -> (original id,
        original end)`` for both ends of every merged piece.
    """
    adj: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for ia, ea, ib, eb in joins:
        adj[ia].append((ib, ea, eb))
        adj[ib].append((ia, eb, ea))
    merged: dict[int, np.ndarray] = {}
    absorbed: set[int] = set()
    origin: dict[tuple[int, int], tuple[int, int]] = {}
    for low in sorted(adj):
        if low in absorbed:
            continue
        comp, todo = {low}, [low]
        while todo:
            for o, _, _ in adj[todo.pop()]:
                if o not in comp:
                    comp.add(o)
                    todo.append(o)
        path = _walk(adj, min(p for p in comp if len(adj[p]) == 1))
        if dict(path)[low]:
            path = [(p, not back) for p, back in reversed(path)]
        parts = [work.rows[p][::-1] if back else work.rows[p] for p, back in path]
        for left, right in pairwise(parts):
            work.flags[left[-1]] |= FLAG_BREAK_JOIN
            work.flags[right[0]] |= FLAG_BREAK_JOIN
        (first, first_back), (last, last_back) = path[0], path[-1]
        origin[(low, 0)] = (first, 1 if first_back else 0)
        origin[(low, 1)] = (last, 0 if last_back else 1)
        merged[low] = np.concatenate(parts)
        absorbed |= comp - {low}
    return merged, absorbed, origin


def _write_back(section: Section, work: _Work, joins: list[tuple[int, int, int, int]]) -> None:
    """Rebuild the section's coords from the kept and merged pieces, and set its refine fields."""
    merged, absorbed, origin = _merge(work, joins)
    blocks, ids = [], []
    for pid, rows in work.rows.items():
        if pid in work.gone or pid in absorbed:
            continue
        r = merged.get(pid, rows)
        blocks.append(r)
        ids.append(np.full(len(r), pid))
    rows = np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.int64)
    new = work.coords[rows].copy()
    new[:, 1:4] = work.xyz[rows]
    if blocks:
        new[:, 0] = np.concatenate(ids)
    section.coords = new
    section.refine_piece = work.coords[rows, 0].astype(np.int64)
    section.refine_flags = work.flags[rows].copy()
    section.refine_origin = origin
    section.refine_removed = work.removed


def _z_range(coords: np.ndarray) -> tuple[float, float] | None:
    return (float(coords[:, 3].min()), float(coords[:, 3].max())) if len(coords) else None


def _kept_z_range(work: _Work) -> tuple[float, float] | None:
    """The section's lowest and highest Z over the pieces kept, as loaded (before smoothing)."""
    kept = [r for pid, r in work.rows.items() if pid not in work.gone]
    return _z_range(work.coords[np.concatenate(kept)]) if kept else None


def refine_sections(dataset: Dataset, s: RefineSettings, smooth: bool) -> StartReport:
    """
    Clean every section graph of a dataset before the joins between sections are decided.

    Runs the start steps (see the module description) and changes the sections in place:
    each section with a graph gets new ``coords`` (rows of one piece together, in path
    order, pieces by ascending id) and its ``refine_flags``, ``refine_piece``,
    ``refine_origin`` and ``refine_removed`` (see :class:`~pandorica.stitch.dataset.Section`).
    Sections without a graph are left as they are. A section the steps empty keeps an empty
    ``[0, 4]`` graph.

    :param dataset: the loaded stack; its sections' coords are replaced.
    :param s: the clean-up settings.
    :param smooth: smooth jerks before the break joins (the threshold is measured over the
        pieces left after the removals in every section).
    :return: the changes, in original ids and ends.
    """
    report = StartReport()
    work: list[tuple[int, Section, _Work, tuple[float, float] | None]] = []
    for i, section in enumerate(dataset.sections):
        coords = section.coords
        if coords is None or not len(coords):
            continue
        w = _Work(np.asarray(coords))
        _remove_copies(w, i, report)
        _remove_short(w, i, s, report)
        _remove_overlaps(w, i, s, report)
        faces = _kept_z_range(w)
        if faces != _z_range(w.coords):
            report.face_moved.append(i)
        work.append((i, section, w, faces))

    if smooth:
        threshold = jerk_threshold((w.points(pid) for _, _, w, _ in work for pid in w.live()), s)
        report.threshold_A = threshold
        for _, _, w, _ in work:
            for pid in w.live():
                new, moved = smooth_jerks(w.points(pid), threshold, s)
                if moved.any():
                    rows = w.rows[pid]
                    w.xyz[rows] = new
                    w.flags[rows[moved]] |= FLAG_SMOOTHED
                    report.smoothed_points += int(moved.sum())

    for i, section, w, faces in work:
        joins = _break_joins(w, i, s, report, faces) if faces is not None else []
        _write_back(section, w, joins)
    return report
