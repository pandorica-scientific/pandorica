# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The end steps of the track clean-up: on the stitched graph, after the joins between sections.

The export hands over its merged rows (column 0 the chain id, the rows of one chain together
and in path order) with what each row came from (:class:`RowInfo`). In this order:

1. **Joins of tracing breaks inside a section.** Two chain ends in the same section that face
   each other across a small gap become one chain, by the start steps' rule (rule in
   :func:`_break_joins`). Only ends still free after the joins between sections take part,
   so these are the breaks the start steps left because they lie near a section face.
2. **Joins across one missing section.** A chain that ends at the top face of section k and
   one that starts at the bottom face of section k + 2, neither with a row in section k + 1,
   become one chain when both cuts were placed with enough sure joins, the two ends line up
   and the straight step between them does not run along a piece traced in section k + 1 (rule
   in :func:`_gap_joins`).
3. **Short chains.** Arc length under ``end_min_length_A``: removed when a chain still kept
   comes within ``end_short_near_A`` of it (rule in :func:`_remove_short`); a short chain on
   its own stays.
4. **A chain lying on another**
   (:func:`~pandorica.stitch.refine.geometry.lies_on`): the shorter is removed. The longer
   chains are decided first, and a chain is measured only against chains still kept and
   with a row in every section it has rows in.
5. **Seam smoothing.** The jerks within ``seam_smooth_A`` of arc length of a joint (a join
   between sections, a join inside a section or a join across a missing section) are pulled
   back (:func:`~pandorica.stitch.refine.smooth.smooth_jerks`).
6. **Density at the joins across a missing section** (with the stitched volume only). The
   straight step of each such join is scored against the mean cross-section of the traced
   microtubules (:mod:`~pandorica.stitch.refine.density`). Where the microtubule shows, the
   join is drawn along it: one new row per slab between the two joined rows. Where it does
   not, the step stays straight and the join is flagged for review (rule in
   :func:`_density_at_gap_joins`). Traced rows are not moved.

:func:`prepare_merged` runs steps 1–5. :meth:`MergedRefine.watch_volume` gets step 6 ready for
the volume the export is about to write: it lists the boxes step 6 will read, and the export
hands it the slices as it writes them. :meth:`MergedRefine.finish` then runs step 6 on the kept
boxes, so it reads nothing back; handed a volume (``finish(density=...)``), it reads that.

A joined chain keeps the lower chain id. A chain removed in one step takes part in no later
step, and a join of steps 1–2 whose chain is removed is reported as removed with it. Every
change is reported in original sections, Amira edge ids and ends, and each row keeps its
section, original piece, row index and flags, so the export can write them as fields.
"""

import time
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import suppress
from os.path import basename
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from pandorica.stitch.geometry import id_groups
from pandorica.stitch.refine.geometry import (
    arc_lengths,
    end_direction,
    lies_on,
    mutual_best,
    pair_geometry,
    resample,
    track_length,
)
from pandorica.stitch.refine.settings import RefineSettings
from pandorica.stitch.refine.smooth import jerk_threshold, smooth_jerks
from pandorica.stitch.refine.start import FLAG_BREAK_JOIN, FLAG_SMOOTHED, _overlap_candidates

if TYPE_CHECKING:
    from pandorica.io._raw import KeptCrops
    from pandorica.stitch.refine.density import Probe

# Row flag (beside start.FLAG_SMOOTHED and start.FLAG_BREAK_JOIN): one of the two points of a
# join across a missing section.
FLAG_GAP_JOIN = 4
# A row added by the density step: a point of a join across a missing section drawn along the
# microtubule; it lies in the missing section and comes from no traced piece.
FLAG_GAP_PATH = 8
# One of the two points of a join across a missing section where no microtubule showed.
FLAG_GAP_WEAK = 16

# Why a chain was removed (after start.REASON_COPY, REASON_SHORT and REASON_OVERLAP).
REASON_SHORT_CHAIN = 4
REASON_OVERLAP_CHAIN = 5

# Names a chain end: (section, row index in the section's coords) -> (original Amira edge id,
# original end), the end 0 for the edge's first point, 1 for its last.
EndNamer = Callable[[int, int], tuple[int, int]]


@dataclass
class RowInfo:
    """
    What each row of the stitched graph came from; every array is row-aligned.

    ``section`` is the section's position in the dataset; ``piece`` the original Amira edge
    index of the row (a piece merged at the start holds rows of several); ``row`` the row's
    index in its section's ``coords`` (after the start steps); ``flags`` the row flags (1
    moved by jerk smoothing, 2 one of the two points of a join inside a section, 4 one of the
    two points of a join across a missing section, 8 a point the density step added, 16 one
    of the two points of such a join where no microtubule showed). A row the density step
    added has ``piece`` and ``row`` −1 and ``section`` the missing section.
    """

    section: np.ndarray
    piece: np.ndarray
    row: np.ndarray
    flags: np.ndarray

    def __len__(self) -> int:
        return len(self.section)

    def take(self, index) -> "RowInfo":
        """The rows at ``index`` (an index array or a boolean mask), as a new :class:`RowInfo`."""
        return RowInfo(self.section[index], self.piece[index], self.row[index], self.flags[index])


@dataclass
class EndReport:
    """
    What the end steps changed.

    ``break_joins`` lists the joins inside a section as ``[section, id_a, end_a, id_b, end_b]``
    (original ids and ends, the lower id first), ``gap_joins`` the joins across a missing
    section as ``[section_a, id_a, end_a, section_b, id_b, end_b]`` (``a`` the lower section);
    both only the joins still in the graph. ``removed_with_chain`` lists the joins of either
    kind whose chain a later step removed, as ``{"kind": "break" or "gap", "join": [...]}``,
    in the order made. ``short`` and
    ``overlaps`` list the removed chains as ``{"chain", "length_A", "pieces"}``, the chain id
    as merged by the export (not an Amira edge index) and ``pieces`` its ``[section, original
    id]`` in path order; a short chain also gives the distance to the nearest chain kept
    (``near_A``), an overlap the chain it lies on (``on_chain``, ``on_pieces``).
    ``short_kept`` lists, the same way, the short chains kept because no chain came within
    ``end_short_near_A`` (``near_A`` ``None`` when no other chain is left) or because an end of
    theirs has a possible join (``possible_join``).
    ``smoothed_points`` counts the points moved near the joints; ``threshold_A`` is the jerk
    threshold used, in Å. ``gap_density`` has one entry per join in ``gap_joins``, in its order:
    ``{"join", "straight", "recentred", "moved", "weak", "slabs", "edge_slabs",
    "median_shift_A", "max_shift_A"}`` (scores are medians over the slabs; ``edge_slabs``
    counts the slabs whose path point lies at the search limit), or ``{"join", "measured":
    False}`` where fewer than 3 slabs lay in imaged data (in a replay, also where the case bundle
    lacks the join's block). ``density`` says what the density
    step used, ``{"voxel_A", "templates": {"flat": n, "steep": n}}`` (the export adds
    ``"volume"``), or why it did not run, ``{"skipped": reason}``. ``removed_joins`` lists
    the joins between sections that were in removed chains, as ``[interface, edge_a, end_a,
    edge_b, end_b]``; ``removed_possible`` the possible joins that lost an end so, the same way
    with the join's number in front. The export fills both.
    """

    break_joins: list[list[int]] = field(default_factory=list)
    gap_joins: list[list[int]] = field(default_factory=list)
    removed_with_chain: list[dict] = field(default_factory=list)
    short: list[dict] = field(default_factory=list)
    short_kept: list[dict] = field(default_factory=list)
    overlaps: list[dict] = field(default_factory=list)
    smoothed_points: int = 0
    threshold_A: float | None = None
    removed_joins: list[list[int]] = field(default_factory=list)
    removed_possible: list[list[int]] = field(default_factory=list)
    gap_density: list[dict] = field(default_factory=list)
    density: dict | None = None
    # Seconds the density step took: for the log only, so the record stays the same from run
    # to run.
    density_s: float | None = None
    # Crops the density step read back from the volume's file (not kept while it was written):
    # for the log only.
    density_read_back: int | None = None

    def to_dict(self) -> dict:
        """The report as plain JSON values, for the stitch record."""

        def chains(entries):
            out = []
            for e in entries:
                d = {
                    "chain": int(e["chain"]),
                    "length_A": float(e["length_A"]),
                    "pieces": [[int(a), int(b)] for a, b in e["pieces"]],
                }
                if "near_A" in e:
                    d["near_A"] = None if e["near_A"] is None else float(e["near_A"])
                if "on_chain" in e:
                    d["on_chain"] = int(e["on_chain"])
                    d["on_pieces"] = [[int(a), int(b)] for a, b in e["on_pieces"]]
                if e.get("possible_join"):
                    d["possible_join"] = True
                out.append(d)
            return out

        return {
            "break_joins": [[int(v) for v in j] for j in self.break_joins],
            "gap_joins": [[int(v) for v in j] for j in self.gap_joins],
            "removed_with_chain": [
                {"kind": str(e["kind"]), "join": [int(v) for v in e["join"]]}
                for e in self.removed_with_chain
            ],
            "short": chains(self.short),
            "short_kept": chains(self.short_kept),
            "overlaps": chains(self.overlaps),
            "smoothed_points": int(self.smoothed_points),
            "threshold_A": None if self.threshold_A is None else float(self.threshold_A),
            "removed_joins": [[int(v) for v in j] for j in self.removed_joins],
            "removed_possible": [[int(v) for v in j] for j in self.removed_possible],
            "gap_density": [_plain_density(e) for e in self.gap_density],
            "density": None if self.density is None else dict(self.density),
        }


def _plain_density(e: dict) -> dict:
    """A ``gap_density`` entry as plain JSON values."""
    out = {"join": [int(v) for v in e["join"]]}
    for k, v in e.items():
        if k == "join":
            continue
        if isinstance(v, bool | np.bool_):
            out[k] = bool(v)
        elif isinstance(v, int | np.integer):
            out[k] = int(v)
        else:
            out[k] = float(v)
    return out


class _Chains:
    """The chains during the end steps: row indices of each chain in path order, by chain id."""

    def __init__(self, xyz: np.ndarray, rows: RowInfo, chain_ids: np.ndarray):
        self.xyz = xyz
        self.rows = rows
        self.of: dict[int, np.ndarray] = {int(chain_ids[g[0]]): g for g in id_groups(chain_ids)}

    def points(self, cid: int) -> np.ndarray:
        return self.xyz[self.of[cid]]

    def pieces(self, cid: int) -> list[list[int]]:
        """``[section, original id]`` of the chain's rows, once each, in path order."""
        r = self.of[cid]
        pairs = zip(self.rows.section[r].tolist(), self.rows.piece[r].tolist(), strict=True)
        return [list(p) for p in dict.fromkeys(pairs)]

    def add_rows(self, xyz: np.ndarray, section: int) -> np.ndarray:
        """
        Append rows the density step made (piece and row −1, :data:`FLAG_GAP_PATH`) to the
        row arrays, in no chain yet; return their indices.
        """
        n0, m = len(self.xyz), len(xyz)
        self.xyz = np.vstack([self.xyz, np.asarray(xyz, dtype=float).reshape(-1, 3)])
        r = self.rows
        self.rows = RowInfo(
            np.r_[r.section, np.full(m, section, dtype=np.int64)],
            np.r_[r.piece, np.full(m, -1, dtype=np.int64)],
            np.r_[r.row, np.full(m, -1, dtype=np.int64)],
            np.r_[r.flags, np.full(m, FLAG_GAP_PATH, dtype=np.int64)],
        )
        return np.arange(n0, n0 + m)

    def span(self, cid: int) -> tuple[int, int]:
        """Lowest and highest section of the chain."""
        sec = self.rows.section[self.of[cid]]
        return int(sec.min()), int(sec.max())


def _namer(chains: _Chains, name_end: EndNamer | None) -> Callable[[int, int], tuple[int, int]]:
    """``(chain, row) -> (original id, original end)`` for a row at one end of a chain."""
    rows = chains.rows

    def name(cid: int, r: int) -> tuple[int, int]:
        if name_end is not None:
            return name_end(int(rows.section[r]), int(rows.row[r]))
        # Without the sections: the end is the piece's first row when no other row of the
        # piece in the chain comes earlier in the section's coords.
        c = chains.of[cid]
        mine = c[(rows.section[c] == rows.section[r]) & (rows.piece[c] == rows.piece[r])]
        return int(rows.piece[r]), int(rows.row[r] != rows.row[mine].min())

    return name


# A join made by the end steps: its kind ("break" or "gap"), its report entry, and its two
# rows (either shows whether the join is still in a kept chain).
_Made = list[tuple[str, list[int], tuple[int, int]]]


def _break_joins(
    chains: _Chains,
    free: np.ndarray,
    s: RefineSettings,
    name: Callable[[int, int], tuple[int, int]],
    report: EndReport,
    made: _Made,
) -> None:
    """
    Step 1: join tracing breaks inside a section, on the chain ends still free (``free``, one
    flag per row).

    The rule of the start steps (:func:`~pandorica.stitch.refine.start._break_joins`) without
    its face limit: two ends of different chains whose end rows lie in the same section are a
    candidate when they are at most ``s.break_gap_A`` apart, face each other within
    ``s.break_facing_deg``, lie at most ``s.break_sideways_A`` sideways of each other's line,
    and each lies ahead of the other; each end's outward direction is taken along its chain.
    The score is ``gap + 2 × sideways``, and a pair is joined when each end is the other's
    best, in score order; a pair that would close a ring of chains is skipped. The lower
    chain id is kept and keeps its direction; the other chain is turned so the joined ends
    meet, and the two joined rows get
    :data:`~pandorica.stitch.refine.start.FLAG_BREAK_JOIN`.
    """
    rows, xyz = chains.rows, chains.xyz
    ends = [
        (cid, e, i) for cid, r in chains.of.items() for e, i in ((0, r[0]), (1, r[-1])) if free[i]
    ]
    if len(ends) < 2:
        return
    at = np.array([i for *_, i in ends])
    sec = rows.section[at]
    owner = np.array([c for c, *_ in ends])
    pairs = cKDTree(xyz[at]).query_pairs(s.break_gap_A, output_type="ndarray")
    if not len(pairs):
        return
    pairs = np.sort(pairs, axis=1)
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    pairs = pairs[
        (sec[pairs[:, 0]] == sec[pairs[:, 1]]) & (owner[pairs[:, 0]] != owner[pairs[:, 1]])
    ]
    dirs: dict[int, np.ndarray] = {}

    def direction(k: int) -> np.ndarray:
        if k not in dirs:
            cid, e, _ = ends[k]
            dirs[k] = end_direction(chains.points(cid), e, s.dir_skip_A, s.dir_len_A)
        return dirs[k]

    cands = []
    for a, b in pairs.tolist():
        gap, face, side, ahead = pair_geometry(xyz[at[a]], direction(a), xyz[at[b]], direction(b))
        if (
            gap <= s.break_gap_A
            and face <= s.break_facing_deg
            and side <= s.break_sideways_A
            and ahead > 0.0
        ):
            cands.append((a, b, gap + 2.0 * side))

    parent = {cid: cid for cid in chains.of}

    def root(c: int) -> int:
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    for a, b, _ in mutual_best(cands):
        ca, cb = root(ends[a][0]), root(ends[b][0])
        if ca == cb:
            continue  # would close a ring
        ia, ib = int(at[a]), int(at[b])
        # Both rows are still ends of their chains (an end joins once); which end each is now.
        ea, eb = int(chains.of[ca][0] != ia), int(chains.of[cb][0] != ib)
        (ja, ea, ia), (jb, eb, ib) = sorted([(ca, ea, ia), (cb, eb, ib)])
        na, nb = sorted([name(ja, ia), name(jb, ib)])
        entry = [int(sec[a]), *na, *nb]
        ra, rb = chains.of.pop(ja), chains.of.pop(jb)
        turned = rb if eb == 1 - ea else rb[::-1]
        chains.of[ja] = np.concatenate([ra, turned] if ea == 1 else [turned, ra])
        parent[jb] = ja
        rows.flags[[ia, ib]] |= FLAG_BREAK_JOIN
        report.break_joins.append(entry)
        made.append(("break", entry, (ia, ib)))


def _traced(chains: _Chains, sec: int, step_A: float) -> cKDTree | None:
    """
    A KD-tree on what was traced in one section: each chain's runs of rows in the section,
    resampled every ``step_A`` of path (a lone row as itself); ``None`` when there is none.
    """
    pts = []
    for r in chains.of.values():
        at = np.flatnonzero(chains.rows.section[r] == sec)
        runs = np.split(at, np.flatnonzero(np.diff(at) > 1) + 1)
        pts.extend(resample(chains.xyz[r[run]], step_A) for run in runs if len(run))
    return cKDTree(np.vstack(pts)) if pts else None


def _gap_joins(
    chains: _Chains,
    free: np.ndarray,
    faces: dict[int, tuple[float, float]],
    sure_cuts: Sequence[bool],
    s: RefineSettings,
    name: Callable[[int, int], tuple[int, int]],
    report: EndReport,
    made: _Made,
) -> None:
    """
    Step 2: join chains across one missing section.

    For each section k whose cuts k → k + 1 and k + 1 → k + 2 are both ``sure_cuts``, the candidates
    are the free chain ends (``free``, one flag per row) in section k within ``s.gap_face_zone_A``
    of its top face (``faces[k][1]``), of chains with no row above section k, and the chain ends in
    section k + 2 within that distance of its bottom face (``faces[k + 2][0]``), of chains with no
    row below section k + 2. Each end has its outward direction along its chain
    (:func:`~pandorica.stitch.refine.geometry.end_direction`). A lower end and an upper end are a
    candidate pair when they are at most ``s.gap_gap_A`` apart, face each other within
    ``s.gap_facing_deg``, lie at most ``s.gap_sideways_A`` sideways of each other's line and each
    lies ahead of the other, and the straight step between them passes clear of section k + 1: no
    row of that section (of any chain, the path between rows resampled every ``s.overlap_step_A``)
    comes within ``s.gap_clear_A`` of the step's points in that section's Z range, the step sampled
    every ``s.overlap_step_A``. Where something is traced along the step, even a short stub, the
    section is not missing; the joins at its cuts were. The score is
    ``gap + 2 × sideways``, and a pair is joined when each end is the other's best. A chain
    joins at most once per k. The lower chain is
    turned to end on its joined end and the upper to start on its own, so the joined chain
    runs up through the stack; it keeps the lower chain id, and its two joined rows get
    :data:`FLAG_GAP_JOIN`. The sections are taken in order, so a chain joined at k can be
    joined again at k + 2.
    """
    rows, xyz = chains.rows, chains.xyz
    zone = s.gap_face_zone_A
    spans = {cid: chains.span(cid) for cid in chains.of}

    def direction(cid: int, e: int) -> np.ndarray:
        return end_direction(chains.points(cid), e, s.dir_skip_A, s.dir_len_A)

    def over_piece(a: np.ndarray, b: np.ndarray, k: int, traced: cKDTree | None) -> bool:
        """Whether the straight step a → b passes near a row traced in section k + 1."""
        if traced is None:
            return False
        step = resample(np.array([a, b]), s.overlap_step_A)
        lo, hi = faces[k + 1]
        inside = step[(step[:, 2] >= lo) & (step[:, 2] <= hi)]
        if not len(inside):
            return False
        dist, _ = traced.query(inside)
        return bool(np.any(dist <= s.gap_clear_A))

    for k in range(len(sure_cuts) - 1):
        if not (sure_cuts[k] and sure_cuts[k + 1]) or k not in faces or k + 2 not in faces:
            continue
        top, bottom = faces[k][1], faces[k + 2][0]
        low: list[tuple[int, int, int]] = []  # (chain, end, row)
        high: list[tuple[int, int, int]] = []
        for cid, r in chains.of.items():
            lo, hi = spans[cid]
            if hi == k:
                low += [
                    (cid, e, i)
                    for e, i in ((0, r[0]), (1, r[-1]))
                    if free[i] and rows.section[i] == k and top - xyz[i, 2] <= zone
                ]
            elif lo == k + 2:
                high += [
                    (cid, e, i)
                    for e, i in ((0, r[0]), (1, r[-1]))
                    if free[i] and rows.section[i] == k + 2 and xyz[i, 2] - bottom <= zone
                ]
        if not low or not high:
            continue
        low_dir = [direction(c, e) for c, e, _ in low]
        high_dir = [direction(c, e) for c, e, _ in high]
        near = cKDTree(xyz[[i for *_, i in high]]).query_ball_point(
            xyz[[i for *_, i in low]], s.gap_gap_A
        )
        traced = _traced(chains, k + 1, s.overlap_step_A) if k + 1 in faces else None
        cands = []
        for a, js in enumerate(near):
            for b in sorted(js):
                gap, face, side, ahead = pair_geometry(
                    xyz[low[a][2]], low_dir[a], xyz[high[b][2]], high_dir[b]
                )
                if (
                    gap <= s.gap_gap_A
                    and face <= s.gap_facing_deg
                    and side <= s.gap_sideways_A
                    and ahead > 0.0
                    and not over_piece(xyz[low[a][2]], xyz[high[b][2]], k, traced)
                ):
                    cands.append((a, len(low) + b, gap + 2.0 * side))

        used: set[int] = set()
        for a, b, _ in mutual_best(cands):
            (ca, ea, ia), (cb, eb, ib) = low[a], high[b - len(low)]
            if ca in used or cb in used:
                continue
            used |= {ca, cb}
            entry = [k, *name(ca, ia), k + 2, *name(cb, ib)]
            ra, rb = chains.of.pop(ca), chains.of.pop(cb)
            joined = min(ca, cb)
            chains.of[joined] = np.concatenate(
                [ra[::-1] if ea == 0 else ra, rb[::-1] if eb == 1 else rb]
            )
            spans[joined] = (spans.pop(ca)[0], spans.pop(cb)[1])
            rows.flags[[ia, ib]] |= FLAG_GAP_JOIN
            report.gap_joins.append(entry)
            made.append(("gap", entry, (ia, ib)))


def _remove(
    chains: _Chains, cid: int, reason: int, removed: list[tuple[np.ndarray, RowInfo, int]]
) -> dict:
    """Take a chain out; return its report entry."""
    entry = {
        "chain": cid,
        "length_A": track_length(chains.points(cid)),
        "pieces": chains.pieces(cid),
    }
    r = chains.of.pop(cid)
    removed.append((chains.xyz[r].copy(), chains.rows.take(r), reason))
    return entry


def _remove_short(
    chains: _Chains,
    free: np.ndarray,
    s: RefineSettings,
    report: EndReport,
    removed: list[tuple[np.ndarray, RowInfo, int]],
) -> None:
    """
    Step 3: remove each short chain that lies next to a chain still kept.

    The chains under ``s.end_min_length_A`` are taken from the shortest up (between equal
    lengths the lower id first). Each is measured against every other chain still kept, all
    resampled every ``s.overlap_step_A`` of path, and the nearest distance goes to its report
    entry as ``near_A``. Within ``s.end_short_near_A`` the chain is removed
    (``report.short``); otherwise it stays (``report.short_kept``): a short track on its own
    is most often the stub of a real microtubule. So does a chain with an end that is not
    ``free``, whatever is near it: that may be the microtubule it belongs to. On Robert's
    review of 1.13.0 the real short pieces lay 241 Å or more from any track and the junk ones
    next to a track within 150 Å of it; junk pieces far from any track stay too.
    """
    lengths = {cid: track_length(chains.points(cid)) for cid in chains.of}
    short = sorted((lengths[c], c) for c in chains.of if lengths[c] < s.end_min_length_A)
    if not short:
        return
    paths = {c: resample(chains.points(c), s.overlap_step_A) for _, c in short}
    long_ids = sorted(c for c in chains.of if lengths[c] >= s.end_min_length_A)
    long_tree = (
        cKDTree(np.vstack([resample(chains.points(c), s.overlap_step_A) for c in long_ids]))
        if long_ids
        else None
    )
    trees = {c: cKDTree(p) for c, p in paths.items()}
    alive = {c for _, c in short}
    for _, cid in short:
        near = np.inf if long_tree is None else float(long_tree.query(paths[cid])[0].min())
        for other in sorted(alive - {cid}):
            near = min(near, float(trees[other].query(paths[cid])[0].min()))
        possible = not free[chains.of[cid]].all()
        if near <= s.end_short_near_A and not possible:
            entry = _remove(chains, cid, REASON_SHORT_CHAIN, removed)
            entry["near_A"] = near
            report.short.append(entry)
            alive.discard(cid)
        else:
            report.short_kept.append(
                {
                    "chain": cid,
                    "length_A": lengths[cid],
                    "pieces": chains.pieces(cid),
                    "near_A": None if np.isinf(near) else near,
                    "possible_join": possible,
                }
            )


def _remove_overlaps(
    chains: _Chains,
    s: RefineSettings,
    report: EndReport,
    removed: list[tuple[np.ndarray, RowInfo, int]],
) -> None:
    """
    Step 4: remove each chain that lies on a longer chain still kept.

    Chains are decided from the longest down (between equal lengths the lower id counts as
    longer); the pairs to test come from the start steps' coarse KD-tree filter. A chain with
    rows in a section where the longer chain has none is never removed for it: there it can
    lie only along the longer chain's straight step across a missing section, where nothing of
    the longer chain was traced.
    """
    cids = [cid for cid in sorted(chains.of) if track_length(chains.points(cid)) > 0.0]
    if len(cids) < 2:
        return
    tracks = [chains.points(cid) for cid in cids]
    lengths = [track_length(p) for p in tracks]
    order = sorted(range(len(cids)), key=lambda k: (-lengths[k], cids[k]))
    rank = np.empty(len(cids), dtype=np.int64)
    rank[order] = np.arange(len(cids))
    cands = _overlap_candidates(tracks, rank, s)
    sections = [set(chains.rows.section[chains.of[cid]].tolist()) for cid in cids]
    gone: dict[int, int] = {}
    for k in order:
        for j in cands.get(k, ()):
            if j in gone or not sections[k] <= sections[j]:
                continue
            if lies_on(tracks[k], tracks[j], s):
                gone[k] = j
                break
    for k in sorted(gone, key=lambda k: cids[k]):
        on = cids[gone[k]]
        entry = {"on_chain": on, "on_pieces": chains.pieces(on)}
        report.overlaps.append({**_remove(chains, cids[k], REASON_OVERLAP_CHAIN, removed), **entry})


def _drop_removed_joins(chains: _Chains, made: _Made, report: EndReport) -> None:
    """Move the joins of steps 1–2 whose chain was removed to ``report.removed_with_chain``."""
    kept = np.zeros(len(chains.rows), dtype=bool)
    for r in chains.of.values():
        kept[r] = True
    gone = [(kind, entry) for kind, entry, (row, _) in made if not kept[row]]
    if not gone:
        return
    ids = {id(entry) for _, entry in gone}
    report.break_joins = [e for e in report.break_joins if id(e) not in ids]
    report.gap_joins = [e for e in report.gap_joins if id(e) not in ids]
    report.removed_with_chain += [{"kind": kind, "join": entry} for kind, entry in gone]


def _near_joints(p: np.ndarray, rows: RowInfo, reach_A: float) -> np.ndarray:
    """
    Rows of one chain within ``reach_A`` of arc length of a joint.

    A joint is where two consecutive rows change section or original piece, or a row that
    carries :data:`~pandorica.stitch.refine.start.FLAG_BREAK_JOIN` or :data:`FLAG_GAP_JOIN`.
    """
    change = (rows.section[1:] != rows.section[:-1]) | (rows.piece[1:] != rows.piece[:-1])
    joint = (rows.flags & (FLAG_BREAK_JOIN | FLAG_GAP_JOIN)) != 0
    joint[1:] |= change
    joint[:-1] |= change
    if not joint.any():
        return joint
    arc = arc_lengths(p)
    at = arc[joint]
    k = np.searchsorted(at, arc)
    left = at[np.maximum(k - 1, 0)]
    right = at[np.minimum(k, len(at) - 1)]
    return np.minimum(np.abs(arc - left), np.abs(arc - right)) <= reach_A


def _smooth(chains: _Chains, threshold: float, s: RefineSettings, report: EndReport) -> None:
    """Step 5: pull back the jerks near the joints."""
    rows = chains.rows
    for cid in sorted(chains.of):
        r = chains.of[cid]
        p = chains.xyz[r]
        only = _near_joints(p, rows.take(r), s.seam_smooth_A)
        if not only.any():
            continue
        new, moved = smooth_jerks(p, threshold, s, only=only)
        if moved.any():
            chains.xyz[r] = new
            rows.flags[r[moved]] |= FLAG_SMOOTHED
            report.smoothed_points += int(moved.sum())


def _traced_runs(chains: _Chains) -> list[np.ndarray]:
    """The kept chains' runs of rows of one traced piece in one section, in chain id order."""
    runs = []
    rows = chains.rows
    for cid in sorted(chains.of):
        r = chains.of[cid]
        sec, piece = rows.section[r], rows.piece[r]
        cut = np.flatnonzero((sec[1:] != sec[:-1]) | (piece[1:] != piece[:-1])) + 1
        runs += [
            chains.xyz[part]
            for part in np.split(r, cut)
            if len(part) >= 2 and rows.piece[part[0]] >= 0
        ]
    return runs


def _gap_steps(chains: _Chains, gaps: Sequence[tuple[list[int], int, int]], probe: "Probe"):
    """
    Per join ``(entry, row_a, row_b)`` across a missing section, in order: ``(entry, chain id,
    after, first row, second row, measured)``: ``first, second`` the two rows in the chain's
    own order, ``after`` the place of ``first`` in the chain's rows, and ``measured`` whether
    the two rows are neighbours and the join's three sections were imaged.
    """
    owner = np.full(len(chains.xyz), -1, dtype=np.int64)
    for cid, r in chains.of.items():
        owner[r] = cid
    out = []
    for entry, ia, ib in gaps:
        cid = int(owner[ia])
        r = chains.of[cid]
        pa, pb = int(np.flatnonzero(r == ia)[0]), int(np.flatnonzero(r == ib)[0])
        k = int(entry[0])
        imaged = probe.sections is None or {k, k + 1, k + 2} <= probe.sections
        first, second = (ia, ib) if pa < pb else (ib, ia)
        out.append((entry, cid, min(pa, pb), first, second, imaged and abs(pa - pb) == 1))
    return out


def _density_at_gap_joins(
    chains: _Chains,
    gaps: Sequence[tuple[list[int], int, int]],
    probe: "Probe",
    s: RefineSettings,
    report: EndReport,
) -> None:
    """
    Step 6: draw each join across a missing section along the microtubule, where it shows.

    The templates come from the kept chains' traced runs
    (:func:`~pandorica.stitch.refine.density.build_templates`). For each join
    ``(entry, row_a, row_b)``, in order, the straight step between its two rows, taken in the
    chain's own order, is scored
    (:func:`~pandorica.stitch.refine.density.score_step`). Where fewer than 3 slabs lie in
    imaged data, or the join's three sections were not all imaged, it is not measured and
    left as it is. So it is where a case bundle's replay lacks the join's block, and without the
    templates' blocks the step is skipped: a bundle holds what its own run read, and that run may
    have made other joins. A median score along the path of at least ``s.gap_density_min``: one new
    row per slab is put between the two joined rows, at the path's points (section the
    missing one, :data:`FLAG_GAP_PATH`). Under it: the step stays straight and both joined
    rows get :data:`FLAG_GAP_WEAK`. Each join gets its ``report.gap_density`` entry.
    """
    from pandorica.share.errors import MissingBundleData
    from pandorica.stitch.refine.density import build_templates, score_step

    if not gaps:
        report.density = {"skipped": "no joins across a missing section"}
        return
    try:
        templates = build_templates(probe, _traced_runs(chains), s)
    except MissingBundleData:
        report.density = {"skipped": "the case bundle lacks blocks the templates need"}
        return
    if templates is None:
        report.density = {"skipped": "too few long traced pieces for the templates"}
        return
    report.density = {"voxel_A": probe.voxel_A, "templates": dict(templates.counts)}
    inserts: dict[int, list[tuple[int, np.ndarray]]] = {}  # chain -> (after row, new rows)
    for entry, cid, after, first, second, measured in _gap_steps(chains, gaps, probe):
        k = int(entry[0])
        sc = None
        if measured:
            with suppress(MissingBundleData):
                sc = score_step(probe, templates, chains.xyz[first], chains.xyz[second], s)
        if sc is None:
            report.gap_density.append({"join": entry, "measured": False})
            continue
        shift = np.hypot(sc.offsets_A[:, 0], sc.offsets_A[:, 1])
        at_edge = np.abs(sc.offsets_A).max(axis=1) >= probe.search_vox * probe.voxel_A - 1e-6
        weak = sc.recentred < s.gap_density_min
        report.gap_density.append(
            {
                "join": entry,
                "straight": sc.straight,
                "recentred": sc.recentred,
                "moved": not weak,
                "weak": weak,
                "slabs": sc.slabs,
                "edge_slabs": int(at_edge.sum()),
                "median_shift_A": float(np.median(shift)),
                "max_shift_A": float(shift.max()),
            }
        )
        if weak:
            chains.rows.flags[[first, second]] |= FLAG_GAP_WEAK
        else:
            new = chains.add_rows(sc.points, k + 1)
            inserts.setdefault(cid, []).append((after, new))
    for cid, items in inserts.items():
        r = chains.of[cid]
        for after, new in sorted(items, key=lambda t: -t[0]):
            r = np.concatenate([r[: after + 1], new, r[after + 1 :]])
        chains.of[cid] = r


def prepare_merged(
    merged: np.ndarray,
    rows: RowInfo,
    faces: dict[int, tuple[float, float]],
    sure_cuts: Sequence[bool],
    s: RefineSettings,
    threshold_A: float | None,
    name_end: EndNamer | None = None,
    held: Collection[tuple[int, int]] = (),
) -> "MergedRefine":
    """
    Run the end steps 1–5 on the stitched graph; step 6 and the output come from
    :meth:`MergedRefine.finish`.

    :param merged: ``[N, 4]`` ``[chain id, x, y, z]`` in Å, in the stitched frame; the rows of
        one chain together and in path order, every chain with at least two rows.
    :param rows: what each row came from (:class:`RowInfo`), row-aligned with ``merged``.
    :param faces: ``{section: (z_low, z_high)}``, each section's lowest and highest Z in the
        stitched frame (its faces).
    :param sure_cuts: one flag per cut ``k → k + 1``: True when it has enough sure joins for
        chains to be joined across a section it bounds.
    :param s: the clean-up settings.
    :param threshold_A: the jerk threshold measured at the start, in Å; ``None`` measures it
        here, over the chains left after steps 1–4.
    :param name_end: names a chain end ``(section, row) -> (original id, original end)``, with
        ``row`` the end's index in the section's coords; without it the end is named by the
        row's original piece and its place among the chain's rows of that section (right
        when no piece was merged at the start).
    :param held: the ends ``(section, row)`` that may be joined to something else already (a
        possible join): no step joins them.
    """
    merged = np.asarray(merged)
    rows = RowInfo(
        np.asarray(rows.section, dtype=np.int64),
        np.asarray(rows.piece, dtype=np.int64),
        np.asarray(rows.row, dtype=np.int64),
        np.array(rows.flags, dtype=np.int64),
    )
    chains = _Chains(np.array(merged[:, 1:4], dtype=float), rows, merged[:, 0].astype(np.int64))
    report = EndReport()
    removed: list[tuple[np.ndarray, RowInfo, int]] = []

    name = _namer(chains, name_end)
    made: _Made = []
    held = set(held)
    free = np.array(
        [at not in held for at in zip(rows.section.tolist(), rows.row.tolist(), strict=True)],
        dtype=bool,
    )
    _break_joins(chains, free, s, name, report, made)
    _gap_joins(chains, free, faces, sure_cuts, s, name, report, made)
    _remove_short(chains, free, s, report, removed)
    _remove_overlaps(chains, s, report, removed)
    _drop_removed_joins(chains, made, report)
    if threshold_A is None:
        threshold_A = jerk_threshold((chains.points(cid) for cid in sorted(chains.of)), s)
    report.threshold_A = float(threshold_A)
    _smooth(chains, report.threshold_A, s, report)
    kept = {id(e) for e in report.gap_joins}
    gaps = [(e, a, b) for kind, e, (a, b) in made if kind == "gap" and id(e) in kept]
    return MergedRefine(chains, report, removed, gaps, s)


class MergedRefine:
    """
    The stitched graph after the end steps 1–5 (:func:`prepare_merged`).

    :meth:`watch_volume` gets step 6 ready for the volume the export is about to write;
    :meth:`finish` runs step 6 and returns the result.
    """

    def __init__(self, chains: _Chains, report: EndReport, removed: list, gaps: list, s):
        self._chains = chains
        self._report = report
        self._removed = removed
        self._gaps = gaps
        self._s = s
        self._volume = None  # (probe, kept crops, file name) once watch_volume readied one
        self._skipped = "no volume"  # why step 6 has no volume, for the report
        self.density_boxes: list[tuple[np.ndarray, np.ndarray]] = []  # told to the crops

    def watch_volume(
        self,
        path: str | None,
        shape_zyx,
        dtype,
        voxel_A: float,
        downscale: int,
        imaged,
        crops=None,
        on_crop=None,
    ) -> "KeptCrops | None":
        """
        Get step 6 ready for the stitched volume the export is about to write.

        The volume lies in the graph's frame (voxel ``(0, 0, 0)`` at the origin, ``voxel_A``
        Å per voxel). Step 6 reads it through a :class:`~pandorica.io._raw.KeptCrops`, told
        here the boxes it will read (:meth:`density_crops`); the export hands it each slice
        as it writes it, so step 6 reads none back from the file. The method was measured at
        full resolution only, so a decimated volume is not measured.

        :param path: the volume's file; ``None`` when none is written.
        :param shape_zyx: the volume's size; ``dtype``: the type its reader gives.
        :param imaged: one flag per section: True when the volume holds its slices.
        :param crops: what step 6 reads its boxes from instead of a new
            :class:`~pandorica.io._raw.KeptCrops` (a replay's, with ``shape``, ``dtype``,
            ``keep``, ``crop`` and ``read_back``); it is told the boxes as a ``KeptCrops`` is.
        :param on_crop: given to the new ``KeptCrops`` (see there); not used with ``crops``.
        :return: the kept crops to hand the slices to, or ``None`` when step 6 will not run
            (the report then says why). :attr:`density_boxes` then lists the boxes told.
        """
        if path is None:
            self._skipped = "no volume written"
            return None
        if downscale != 1:
            self._skipped = f"downscale {downscale}: measured at full resolution only"
            return None
        from pandorica.io._raw import KeptCrops
        from pandorica.stitch.refine.density import Probe

        kept = KeptCrops(shape_zyx, dtype, path, on_crop=on_crop) if crops is None else crops
        sections = {i for i, on in enumerate(imaged) if on}
        probe = Probe(kept, (0.0, 0.0, 0.0), voxel_A, self._s, sections=sections)
        self.density_boxes = list(self.density_crops(probe))
        kept.keep(self.density_boxes)
        self._volume = (probe, kept, basename(path))
        return kept

    def density_crops(self, probe: "Probe") -> list[tuple[np.ndarray, np.ndarray]]:
        """The boxes ``(lo, hi)`` step 6 reads from ``probe``'s volume, in order of priority
        (:func:`~pandorica.stitch.refine.density.density_crops`); none without a join across
        a missing section."""
        from pandorica.stitch.refine.density import density_crops

        if not self._gaps:
            return []
        chains = self._chains
        steps = [
            (chains.xyz[first], chains.xyz[second])
            for *_, first, second, measured in _gap_steps(chains, self._gaps, probe)
            if measured
        ]
        return density_crops(probe, _traced_runs(chains), steps, self._s)

    def finish(
        self, density: "Probe | None" = None, density_skipped: str | None = None
    ) -> tuple[np.ndarray, RowInfo, EndReport, list[tuple[np.ndarray, RowInfo, int]]]:
        """
        Step 6 and the output. Once only.

        :param density: the volume to measure
            (:class:`~pandorica.stitch.refine.density.Probe`, in the stitched frame); by
            default the one :meth:`watch_volume` readied, and then the report also names its
            file and counts the boxes read back. With neither, step 6 is skipped.
        :param density_skipped: why there is no volume, for the report; by default the reason
            :meth:`watch_volume` found, else ``"no volume"``.
        :return: ``(merged, rows, report, removed)``: the new ``[M, 4]`` rows, chains by
            ascending id, each in path order; their :class:`RowInfo`; the :class:`EndReport`;
            and the removed chains as ``(points [n, 3], their RowInfo, reason)``, in the order
            removed.
        """
        chains, report, s = self._chains, self._report, self._s
        watched = self._volume if density is None else None
        self._volume = None  # the kept boxes go with the step
        if watched is not None:
            density = watched[0]
        if density is None:
            report.density = {"skipped": density_skipped or self._skipped}
        else:
            t0 = time.perf_counter()
            _density_at_gap_joins(chains, self._gaps, density, s, report)
            report.density_s = time.perf_counter() - t0
        if watched is not None:
            report.density_read_back = watched[1].read_back
            if "skipped" not in report.density:
                report.density = {"volume": watched[2], **report.density}

        rows = chains.rows
        cids = sorted(chains.of)
        if not cids:
            return np.zeros((0, 4)), rows.take(np.zeros(0, dtype=np.int64)), report, self._removed
        order = np.concatenate([chains.of[cid] for cid in cids])
        ids = np.repeat(np.asarray(cids, dtype=float), [len(chains.of[cid]) for cid in cids])
        out = np.column_stack([ids, chains.xyz[order]])
        return out, rows.take(order), report, self._removed


def refine_fields(
    merged: np.ndarray, rows: RowInfo
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    The clean-up's fields of the stitched graph.

    :param merged: ``[N, 4]`` rows after the end steps (chains together, in path order).
    :param rows: their :class:`RowInfo`.
    :return: ``(point_int, edge_int)``: per point ``PieceId`` (original Amira edge index,
        −1 at a point the density step added), ``Smoothed`` (1 where smoothing moved the
        point) and ``RefineJoin`` (1 at the two points of a join inside a section, 2 at those
        of a join across a missing section, 3 at those of such a join where no microtubule
        showed, 4 at the points the density step added); per chain, in order of first
        appearance, ``BreakJoins``, ``GapJoins`` and ``WeakGapJoins`` (counts).
    """
    gid = np.asarray(merged)[:, 0].astype(np.int64)
    first = np.r_[True, gid[1:] != gid[:-1]] if len(gid) else np.zeros(0, dtype=bool)
    chain = np.cumsum(first) - 1
    n_chains = int(first.sum())
    f = np.asarray(rows.flags, dtype=np.int64)
    sec, piece = rows.section, rows.piece
    inside = ~first[1:]
    same_sec = sec[1:] == sec[:-1]

    def both(bit: int) -> np.ndarray:
        return ((f[1:] & bit) != 0) & ((f[:-1] & bit) != 0)

    brk = inside & same_sec & (piece[1:] != piece[:-1]) & both(FLAG_BREAK_JOIN)
    # The two points of a join across a missing section are neighbours unless the density
    # step put rows between them; each such join flags two points of its chain.
    gap = (f & FLAG_GAP_JOIN) != 0
    weak = gap & ((f & FLAG_GAP_WEAK) != 0)
    added = (f & FLAG_GAP_PATH) != 0
    join = np.select(
        [added, weak, gap, (f & FLAG_BREAK_JOIN) != 0], [4, 3, 2, 1], default=0
    ).astype(np.int32)
    point = {
        "PieceId": np.asarray(piece, dtype=np.int32),
        "Smoothed": ((f & FLAG_SMOOTHED) != 0).astype(np.int32),
        "RefineJoin": join,
    }
    edge = {
        "BreakJoins": np.bincount(chain[1:][brk], minlength=n_chains).astype(np.int32),
        "GapJoins": (np.bincount(chain[gap], minlength=n_chains) // 2).astype(np.int32),
        "WeakGapJoins": (np.bincount(chain[weak], minlength=n_chains) // 2).astype(np.int32),
    }
    return point, edge


def removed_graph(
    tracks: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray, int]],
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]] | None:
    """
    The removed tracks as one graph, for ``stitched_spatialGraph_removed.am``.

    :param tracks: ``(points [n, 3], section [n], original piece [n], reason)`` per track, in
        the stitched frame. Tracks of fewer than two points are left out (no Amira edge).
    :return: ``(coords [M, 4], point_int, edge_int)``: one edge per track, ids ``0, 1, ...``;
        per point ``SectionIdx`` and ``PieceId``, per edge ``RemovedReason``. ``None`` when no
        track is left.
    """
    kept = [t for t in tracks if len(t[0]) >= 2]
    if not kept:
        return None
    coords = np.vstack(
        [np.column_stack([np.full(len(p), float(k)), p]) for k, (p, *_) in enumerate(kept)]
    )
    point = {
        "SectionIdx": np.concatenate([t[1] for t in kept]).astype(np.int32),
        "PieceId": np.concatenate([t[2] for t in kept]).astype(np.int32),
    }
    edge = {"RemovedReason": np.array([t[3] for t in kept], dtype=np.int32)}
    return coords, point, edge
