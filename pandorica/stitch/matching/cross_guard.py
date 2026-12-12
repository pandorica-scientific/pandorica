# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The crossing guard: a join that makes an X with a parallel neighbour is corrected or refused.

Two parallel microtubules a few hundred Å apart can be joined the wrong way round at a cut,
each reference end to the other microtubule's moving end. The two chains then swap sides at
the cut and make an X. The guard looks for this mark in the join decision, before the final
warp is fitted on the joins, and corrects it: it swaps the two partners back, or gives the
join to a free tip whose track it crosses, or, when the new joins would break the decision's
gates or still make an X, refuses the join. Closeness alone is no fault: stacked flat
microtubules pass close to each other at the face.

The guard reads the path each face tip carries (``FaceEnds.trace``, see
:func:`.mt_endpoints.face_endpoints`). All tracks share one frame: x and y as the decision saw
them (the moving ends brought onto the reference section), and z measured from the cut,
negative in the reference section and positive in the moving one. A join's **step** is the
straight segment from its reference tip to its moving tip; its **track** is the reference
trace from its far end to the tip, the step, and the moving trace from the tip on.

Without traces the guard does nothing. Lengths are in Å.
"""

import numpy as np
from scipy.spatial import cKDTree

from pandorica.stitch.matching.matcher import MatchResult
from pandorica.stitch.matching.mt_endpoints import FaceEnds
from pandorica.stitch.refine.geometry import resample, x_crossing
from pandorica.stitch.refine.settings import RefineSettings

_REF, _MOV, _JOIN = 0, 1, 2  # what a track belongs to: a free tip on either side, or a join


def _no_actions() -> dict:
    return {"swapped": [], "reassigned": [], "refused": []}


def _cut_tracks(ends: FaceEnds, face_sign: float) -> list[np.ndarray]:
    """Each tip's trace in the cut frame, tip first, NaN rows dropped.

    The face lies at the tip's z plus ``face_sign`` × its distance from the face: ``+1`` for
    the reference tips (the face is above them), ``-1`` for the moving tips. The first point
    is the tip itself, so a join's step runs exactly from tip to tip.
    """
    face = ends.pos[:, 2] + face_sign * ends.zgap
    tips = ends.pos.copy()
    tips[:, 2] -= face
    tracks = []
    for k in range(len(ends)):
        rest = ends.trace[k, 1:].copy()
        rest[:, 2] -= face[k]
        tracks.append(np.vstack([tips[k], rest[np.isfinite(rest).all(axis=1)]]))
    return tracks


def _unit_rows(d: np.ndarray) -> np.ndarray:
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)


def _closest(points: np.ndarray, track: np.ndarray) -> tuple[float, int]:
    """The smallest distance from ``points`` to ``track``, and the index of that point."""
    dist, _ = cKDTree(track).query(points)
    k = int(np.argmin(dist))
    return float(dist[k]), k


class _Cut:
    """The tips of one cut in the cut frame, and the guard's tests on them."""

    def __init__(self, ref: FaceEnds, mov: FaceEnds, s: RefineSettings):
        self.s = s
        self.ref, self.mov = ref, mov
        self.tracks = (_cut_tracks(ref, 1.0), _cut_tracks(mov, -1.0))
        self.dirs = (_unit_rows(ref.dir), _unit_rows(mov.dir))
        self._free = {}
        # The crossing rule's answer for a (join, other track) pair, by their keys: a join is
        # (_JOIN, r, m), a free tip (side, k). Tracks do not change between passes.
        self.crossings: dict[tuple, bool] = {}

    def free(self, side: int, k: int) -> np.ndarray:
        """Tip ``k``'s trace on ``side``, resampled for the crossing rule."""
        key = (side, k)
        if key not in self._free:
            self._free[key] = resample(self.tracks[side][k], self.s.cross_step_A)
        return self._free[key]

    def track(self, r: int, m: int) -> np.ndarray:
        """The track of the join of reference tip ``r`` and moving tip ``m``, resampled."""
        joined = np.vstack([self.tracks[_REF][r][::-1], self.tracks[_MOV][m]])
        return resample(joined, self.s.cross_step_A)

    def step(self, r: int, m: int) -> np.ndarray:
        """Points along the step of the join, from tip to tip, as finely as the tracks."""
        ends = np.stack([self.tracks[_REF][r][0], self.tracks[_MOV][m][0]])
        return resample(ends, self.s.cross_step_A)

    def passes_gates(self, r: int, m: int) -> bool:
        """The decision's gates: in-plane distance and angle between the tips' directions."""
        d = self.ref.xy[r] - self.mov.xy[m]
        if float(np.sqrt((d * d).sum())) > self.s.guard_max_xy_A:
            return False
        cos = float(np.clip(np.dot(self.dirs[_REF][r], self.dirs[_MOV][m]), -1.0, 1.0))
        return float(np.degrees(np.arccos(cos))) <= self.s.guard_max_angle_deg

    def makes_x(self, join: tuple[int, int], other: np.ndarray) -> bool:
        """Whether the track of ``join`` (``(r, m)``) makes an X with the track ``other``.

        The rule is read at the point of the join's track nearest to the step sample that
        comes closest to ``other``, as for the joins of the decision.
        """
        step, red = self.step(*join), self.track(*join)
        _, k = _closest(step, other)
        at = int(np.argmin(((red - step[k]) ** 2).sum(axis=1)))
        return x_crossing(red, other, at, self.s)

    def swap_holds(self, a: tuple[int, int], b: tuple[int, int]) -> bool:
        """Whether the joins ``a`` and ``b`` (``(r, m)``) can replace two crossing joins:
        both keep the gates and neither track makes an X with the other."""
        if not (self.passes_gates(*a) and self.passes_gates(*b)):
            return False
        return not (self.makes_x(a, self.track(*b)) or self.makes_x(b, self.track(*a)))

    def reassign_holds(self, new: tuple[int, int], freed_side: int, freed: int) -> bool:
        """Whether the join ``new`` can replace one whose tip ``freed`` it leaves free: it
        keeps the gates and makes no X with that tip's trace."""
        if not self.passes_gates(*new):
            return False
        return not self.makes_x(new, self.free(freed_side, freed))


class _Tracks:
    """Every track of one pass: the joins' tracks and the free tips' traces, in one KD-tree.

    :param keys: what each track is: ``(_JOIN, r, m)`` or ``(side, k)`` for a free tip.
    """

    def __init__(self, cut: _Cut, keys: list[tuple]):
        self.keys = keys
        self.polys = [cut.track(*k[1:]) if k[0] == _JOIN else cut.free(*k) for k in keys]
        self.points = np.vstack(self.polys)
        self.owner = np.repeat(np.arange(len(keys)), [len(p) for p in self.polys])
        self.tree = cKDTree(self.points)


def _find_x(cut: _Cut, tracks: _Tracks, me: int):
    """The nearest track that the join of track ``me`` makes an X with; ``None`` if none.

    A track is a candidate when the join's step comes within ``guard_near_A`` of it; the
    candidates are tried from the closest. Returns an index into ``tracks.keys``.
    """
    near_A = cut.s.guard_near_A
    step = cut.step(*tracks.keys[me][1:])
    hits = tracks.tree.query_ball_point(step, r=near_A)
    sizes = [len(h) for h in hits]
    if not sum(sizes):
        return None
    point = np.concatenate([np.asarray(h, dtype=np.intp) for h in hits])
    sample = np.repeat(np.arange(len(step)), sizes)
    dist = np.sqrt(((tracks.points[point] - step[sample]) ** 2).sum(axis=1))
    owner = tracks.owner[point]
    keep = (owner != me) & (dist < near_A)
    if not keep.any():
        return None
    dist, owner, sample = dist[keep], owner[keep], sample[keep]
    # The closest approach to each candidate track: its nearest step sample.
    order = np.lexsort((dist, owner))
    first = order[np.r_[True, owner[order][1:] != owner[order][:-1]]]
    red = tracks.polys[me]
    for _, o, k in sorted(zip(dist[first], owner[first], sample[first], strict=True)):
        pair = (tracks.keys[me], tracks.keys[o])
        if pair not in cut.crossings:
            at = int(np.argmin(((red - step[k]) ** 2).sum(axis=1)))
            cut.crossings[pair] = x_crossing(red, tracks.polys[o], at, cut.s)
        if cut.crossings[pair]:
            return int(o)
    return None


def guard_crossings(
    ref_eps: FaceEnds, mov_eps: FaceEnds, out: MatchResult, s: RefineSettings
) -> tuple[MatchResult, dict]:
    """
    Correct or refuse the joins of a decision that make an X with a parallel neighbour.

    For every join, every other track whose closest approach to the join's step is under
    ``s.guard_near_A`` is tested with the crossing rule (:func:`.refine.geometry.x_crossing`):
    the track of another join, or the trace of a tip with no join. The joins are taken from
    the highest cost (the least sure) down. On an X:

    * with another join: the two swap partners, each new join costing the mean of the two;
    * with a free tip: that tip takes the join's end on its own side, at the old cost, and the
      join's former end there is left free;
    * the new joins must keep the decision's gates (in-plane distance at most
      ``s.guard_max_xy_A``, tip directions within ``s.guard_max_angle_deg``), and must not
      make an X themselves: a swapped join with the other, a reassigned join with the trace of
      the tip it leaves free (both ways round for a swap); otherwise the join is refused and
      both its ends are left free.

    Each pass tests the tracks as they were at its start; a join whose partner track changed
    in the pass waits for the next. Passes repeat until one acts on nothing, at most
    ``s.guard_passes`` times.

    :param ref_eps: the reference tips, with traces, in the decision's frame.
    :param mov_eps: the moving tips, with traces, in the same frame.
    :param out: the decision, its ``id_pairs`` by microtubule id; each id names one tip.
    :param s: the guard's thresholds.
    :return: ``(result, actions)``. ``actions`` holds ``"swapped"`` (``[ref_a, mov_a, ref_b,
        mov_b]``, the two joins before the swap), ``"reassigned"`` (``[ref, mov, new_ref,
        new_mov]``, the join before and after) and ``"refused"`` (``[ref, mov]``), in
        microtubule ids. With no action ``result`` is ``out`` itself. Otherwise it is a new
        decision whose ``id_pairs``, ``ref_xy`` and ``mov_xy`` are rebuilt row for row from
        the tips (a changed join keeps its row, a refused one is dropped); ``matches`` keeps
        only the rows the guard left unchanged; the confidence has ``n_matches``,
        ``mean_cost`` and ``match_fraction`` (scaled by the new over the old number of
        joins) recomputed and ``join_guard`` set to ``actions``.
    """
    actions = _no_actions()
    if ref_eps.trace is None or mov_eps.trace is None or not out.id_pairs:
        return out, actions

    cut = _Cut(ref_eps, mov_eps, s)
    ref_ids, mov_ids = ref_eps.ids, mov_eps.ids
    rows_r = ref_eps.index_of([a for a, _, _ in out.id_pairs])
    rows_m = mov_eps.index_of([b for _, b, _ in out.id_pairs])
    # One entry per row of the decision: [ref tip, moving tip, cost, unchanged]; None once
    # refused.
    joins = [
        [int(r), int(m), float(c), True]
        for r, m, (_, _, c) in zip(rows_r, rows_m, out.id_pairs, strict=True)
    ]

    def ids(r, m):
        return [int(ref_ids[r]), int(mov_ids[m])]

    for _ in range(s.guard_passes):
        live = [i for i, j in enumerate(joins) if j is not None]
        used = (
            {j[0] for j in joins if j is not None},
            {j[1] for j in joins if j is not None},
        )
        # Join i's track is tracks.keys[n] for i = live[n]; the free tips' traces follow.
        keys = [(_JOIN, joins[i][0], joins[i][1]) for i in live]
        keys += [(_REF, k) for k in range(len(ref_eps)) if k not in used[_REF]]
        keys += [(_MOV, k) for k in range(len(mov_eps)) if k not in used[_MOV]]
        tracks = _Tracks(cut, keys)
        own = {i: n for n, i in enumerate(live)}
        join_of = {n: i for i, n in own.items()}

        touched, taken = set(), set()
        acted = False
        for i in sorted(live, key=lambda i: (-joins[i][2], i)):
            if i in touched:
                continue
            o = _find_x(cut, tracks, own[i])
            if o is None:
                continue
            side = keys[o][0]
            k = join_of[o] if side == _JOIN else keys[o][1]  # the other join, or the free tip
            r, m, cost, _ = joins[i]
            if side == _JOIN:
                if k in touched:
                    continue  # its track changed in this pass: test again in the next
                r2, m2, cost2, _ = joins[k]
                if cut.swap_holds((r, m2), (r2, m)):
                    mean = 0.5 * (cost + cost2)
                    joins[i] = [r, m2, mean, False]
                    joins[k] = [r2, m, mean, False]
                    actions["swapped"].append(ids(r, m) + ids(r2, m2))
                    touched.update((i, k))
                    acted = True
                    continue
            else:
                if (side, k) in taken:
                    continue
                new = (k, m) if side == _REF else (r, k)
                freed = (_REF, r) if side == _REF else (_MOV, m)
                if cut.reassign_holds(new, *freed):
                    joins[i] = [new[0], new[1], cost, False]
                    actions["reassigned"].append(ids(r, m) + ids(*new))
                    touched.add(i)
                    taken.add((side, k))
                    acted = True
                    continue
            joins[i] = None
            actions["refused"].append(ids(r, m))
            touched.add(i)
            acted = True
        if not acted:
            break

    if not any(actions.values()):
        return out, actions
    kept = [(row, j) for row, j in enumerate(joins) if j is not None]
    r = np.array([j[0] for _, j in kept], dtype=np.intp)
    m = np.array([j[1] for _, j in kept], dtype=np.intp)
    costs = [j[2] for _, j in kept]
    id_pairs = [(int(ref_ids[a]), int(mov_ids[b]), c) for a, b, c in zip(r, m, costs, strict=True)]
    n_old, n_new = len(out.id_pairs), len(kept)
    conf = {
        **out.confidence,
        "n_matches": n_new,
        "mean_cost": float(np.mean(costs)) if costs else np.inf,
        "match_fraction": float(out.confidence.get("match_fraction", 0.0)) * n_new / n_old,
        "join_guard": actions,
    }
    matches = [out.matches[row] for row, j in kept if j[3]]
    result = MatchResult(
        matches, ref_eps.xy[r].reshape(-1, 2), mov_eps.xy[m].reshape(-1, 2), conf, id_pairs
    )
    return result, actions
