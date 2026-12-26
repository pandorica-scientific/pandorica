# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Which microtubules continue across a cut, and the smooth field that brings them together.

**The seam step.** At a cut some material is missing and a tracer stops short of the face, so the
two ends of one microtubule lie apart *along* the microtubule: by its slope times the height
between them, ``g + b × depth`` (``g`` the height missing between the faces, ``depth`` how far
the two ends lie below their faces, ``b`` how much of that depth counts). That is geometry, not
a shift or a bend of the section. So every end is first **carried** along its own direction by
its share of the step (:func:`carry`), and everything below works on carried ends.

**A decision** (:func:`join_log_odds`, :func:`assign`) compares, for every pair of ends within
reach, "one microtubule" with "two unrelated ones" and picks the one-to-one set of pairs with
the largest summed log odds. The model of a right pair is fitted on the cut itself: how far off
its partner lies, how that grows with depth, how much the direction turns, how the neighbours
moved, and how often an end at a given depth continues at all.

**Sure and possible.** A join's **lead** is its log odds less those of the best other partner of
either end, or of "two microtubules" (0). From :data:`SURE_LEAD` on (20 to 1) it is *sure*. Every
other pair of the decision is *possible*: labelled with a level and a reason, and used for
nothing.

**The frame.** :func:`decide` makes :data:`DECISIONS` decisions. Between two of them the seam law
(``g``, ``b``) and one smooth field are fitted on the sure joins alone, so a doubtful join never
moves a section. The last field is the warp of the cut. Where all microtubules lean the same way
the joins cannot tell a missing height from a shift of the section; the placement can (from the
pictures), so the fit starts from its height and leaves it only as far as the joins ask.
"""

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from pandorica.stitch.geometry import endpoint_rho
from pandorica.stitch.matching.mt_endpoints import FaceEnds
from pandorica.stitch.transform.pair_fits import PLACED_REACH_A, PLACED_SD_A, fit_placed_2d
from pandorica.stitch.transform.solver import Pose, pose_from_matrix

# A partner is looked for within this distance in the plane (Å) and this turn of the direction
# (degrees, in 3D).
REACH_A = 2500.0
MAX_TURN_DEG = 60.0
# The lead of a sure join: e³ = 20 to 1.
SURE_LEAD = 3.0
# Decisions of one cut. After five, few cuts still change more than 1% of their sure joins.
DECISIONS = 5
# The seam law and the linear map fitted beside it have 8 unknowns.
MIN_FRAME_JOINS = 8
# How far the placement may be off, for the fit of the seam law beside a linear map of the cut:
# its missing height (Å), its share of the depth, and its shift (Å, there and 1 µm away).
_LAW_SD = (150.0, 0.5)
# A slope is taken with at least this z part of the direction: at most 4 Å sideways per Å of height.
MIN_RISE = 0.25
# An end deeper than this below its face is named as the reason a join is only possible (Å).
DEEP_A = 300.0

# How often an end continues, by its depth below the face (Å), before the cut's own ends are
# counted; it weighs as much as PRIOR_WEIGHT ends.
_FACE_BINS_A = (150.0, 300.0, 500.0, 750.0)
_PRIOR_CONTINUE = (0.8, 0.75, 0.15, 0.05, 0.05)
_PRIOR_WEIGHT = 20.0
_DEPTH_BINS_A = (150.0, 300.0, 600.0, 1000.0)  # summed depth of a pair: how its spread grows
T_DOF = 4.0  # Student-t degrees of freedom of the offset (heavy tails)
_ROUNDS = 15
_ANGLE_BINS = 12
_MIN_INPLANE = 0.25  # mean in-plane direction shorter than this: no "along"
_NEIGHBOUR_START = 2  # the round from which the neighbours' shift is used
_NEIGHBOUR_WIDTHS_RHO = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
_NEIGHBOUR_SHRINKS = (0.5, 1.0, 2.0, 4.0, 8.0)
_SMOOTHINGS = (0.0, 1.0, 5.0, 20.0, 100.0, 500.0, 2500.0, 12500.0)


def slopes(directions: np.ndarray) -> np.ndarray:
    """In-plane travel per Å of height ``[n, 2]`` of unit directions, at most ``1 / MIN_RISE``. A
    direction that dips (a hooked or wavy end) keeps its travel in the plane."""
    return directions[:, :2] / np.maximum(np.abs(directions[:, 2]), MIN_RISE)[:, None]


@dataclass(frozen=True)
class SeamLaw:
    """The step between the two ends of a microtubule: ``(g + b × depth) × slope``. By geometry
    alone the whole depth counts (``b`` = 1); how much of it does is a property of the tracing."""

    g: float = 0.0
    b: float = 1.0


def carry(lower: FaceEnds, upper: FaceEnds, law: SeamLaw) -> tuple[np.ndarray, np.ndarray]:
    """The in-plane positions of both faces' ends where their microtubules meet half way:
    the lower ends carried forward, the upper ends back, each along its own direction."""
    forward = (law.g / 2 + law.b * lower.zgap)[:, None] * slopes(lower.dir)
    back = (law.g / 2 + law.b * upper.zgap)[:, None] * slopes(upper.dir)
    return lower.xy + forward, upper.xy - back


class _Pairs:
    """The candidate pairs of a decision and sums over them per lower or upper end."""

    def __init__(self, P, Q, U, V, za, zb):
        near = cKDTree(Q).query_ball_point(P, REACH_A) if len(P) and len(Q) else []
        i = np.repeat(np.arange(len(P)), [len(x) for x in near]).astype(np.intp)
        j = np.array([m for x in near for m in sorted(x)], dtype=np.intp)
        turn = np.degrees(np.arccos(np.clip((U[i] * V[j]).sum(1), -1.0, 1.0)))
        keep = turn <= MAX_TURN_DEG
        self.i, self.j, self.turn = i[keep], j[keep], turn[keep]
        self.n, self.m = len(P), len(Q)
        self.offset = Q[self.j] - P[self.i]
        self.depth = za[self.i] + zb[self.j]
        mean = 0.5 * (U[self.i, :2] + V[self.j, :2])
        length = np.linalg.norm(mean, axis=1)
        self.tilted = length > _MIN_INPLANE
        self.along = np.where(self.tilted[:, None], mean / np.maximum(length, 1e-9)[:, None], 0.0)

    def __len__(self) -> int:
        return len(self.i)

    def rows(self, v: np.ndarray) -> np.ndarray:
        """Sums of ``v`` (one value or one vector a pair) over the pairs of each lower end."""
        if v.ndim == 1:
            return np.bincount(self.i, v, self.n)
        return np.column_stack([np.bincount(self.i, v[:, c], self.n) for c in range(v.shape[1])])

    def cols(self, v: np.ndarray) -> np.ndarray:
        """Sums of ``v`` over the pairs of each upper end."""
        return np.bincount(self.j, v, self.m)


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1 - p))


class _Model:
    """The model of a right pair, fitted on the candidate pairs of one cut by rounds of
    expectation and maximisation (see the module's text)."""

    def __init__(self, pairs: _Pairs, P: np.ndarray, za, zb, rho: float):
        self.pairs, self.rho = pairs, rho
        self.spread, self.growth, self.turn_sd, self.ratio = 300.0, 0.2, 12.0, 2.0
        self.offset = pairs.offset
        self.reached = np.ones(len(pairs), dtype=bool)
        self._sq = cdist(P, P, "sqeuclidean")
        # Unrelated pairs: how dense the partners lie around each end, and how their directions
        # differ.
        area = np.pi * REACH_A**2
        self.crowd_lower = np.log(np.maximum(np.bincount(pairs.i, minlength=pairs.n), 1) / area)
        self.crowd_upper = np.log(np.maximum(np.bincount(pairs.j, minlength=pairs.m), 1) / area)
        hist, edges = np.histogram(
            pairs.turn, bins=_ANGLE_BINS, range=(0.0, MAX_TURN_DEG), density=True
        )
        bin_of = np.clip(np.digitize(pairs.turn, edges) - 1, 0, _ANGLE_BINS - 1)
        self.unrelated_turn = np.log(np.maximum(hist, 1e-4))[bin_of]
        self.bin_lower, self.bin_upper = np.digitize(za, _FACE_BINS_A), np.digitize(
            zb, _FACE_BINS_A
        )
        n_bins = len(_PRIOR_CONTINUE)
        self.ends_in_bin = np.bincount(self.bin_lower, minlength=n_bins) + np.bincount(
            self.bin_upper, minlength=n_bins
        )
        self.continues = np.asarray(_PRIOR_CONTINUE)
        self.depth_bin = np.digitize(pairs.depth, _DEPTH_BINS_A)
        self._kernel = self._shrink = None

    def variance(self, depth) -> np.ndarray:
        return self.spread**2 + (self.growth * depth) ** 2

    def distance(self) -> np.ndarray:
        """How far off each pair's partner lies, with the slack along the microtubule reduced by
        ``ratio``."""
        p = self.pairs
        along = (self.offset * p.along).sum(1)
        across2 = np.maximum((self.offset**2).sum(1) - along**2, 0.0)
        return np.sqrt(across2 + (along / np.where(p.tilted, self.ratio, 1.0)) ** 2)

    def log_likelihood(self) -> np.ndarray:
        """Log density of each pair as a right one, less that of its turn as an unrelated one."""
        p, var = self.pairs, self.variance(self.pairs.depth)
        return (
            -(T_DOF / 2 + 1) * np.log1p(self.distance() ** 2 / (T_DOF * var))
            - np.log(2 * np.pi * var)
            - np.where(p.tilted, np.log(self.ratio), 0.0)
            - p.turn**2 / (2 * self.turn_sd**2)
            - np.log(np.sqrt(np.pi / 2) * self.turn_sd)
            - self.unrelated_turn
        )

    def _chances(self):
        """The chance of each pair to be a join, seen from its lower and from its upper end."""
        p, base = self.pairs, self.log_likelihood()

        def side(crowd, continues, index, total):
            w = np.where(self.reached, np.exp(np.clip(base - crowd[index], -50, 50)), 0.0)
            w = w * continues[index]
            return w / ((1 - continues)[index] + total(w)[index])

        lower = side(self.crowd_lower, self.continues[self.bin_lower], p.i, p.rows)
        upper = side(self.crowd_upper, self.continues[self.bin_upper], p.j, p.cols)
        return lower, upper

    def _choose_neighbourhood(self, chance: np.ndarray) -> None:
        """How far around an end its neighbours' shift is read, and how strongly it is trusted:
        the pair of values that predicts each candidate's offset best from the other ends."""
        p, best = self.pairs, None
        moved, weight = p.rows(chance[:, None] * p.offset), p.rows(chance)
        for width in _NEIGHBOUR_WIDTHS_RHO:
            kernel = np.exp(-self._sq / (2.0 * (width * self.rho) ** 2))
            np.fill_diagonal(kernel, 0.0)
            num, den = kernel @ moved, kernel @ weight
            for shrink in _NEIGHBOUR_SHRINKS:
                left = p.offset - (num / (den + shrink)[:, None])[p.i]
                miss = float((chance * (left**2).sum(1)).sum())
                if best is None or miss < best:
                    best, self._kernel, self._shrink = miss, kernel, shrink

    def _fit_spread(self, chance: np.ndarray) -> None:
        """The spread of a right pair and its growth with depth, from the misses per depth bin."""
        p, dist, floor2 = self.pairs, self.distance(), (0.05 * self.rho) ** 2
        rows = []
        for b in range(len(_DEPTH_BINS_A) + 1):
            k = self.reached & (self.depth_bin == b)
            w = chance[k].sum()
            if w >= 5:
                tail = (T_DOF + 2) / (T_DOF + dist[k] ** 2 / self.variance(p.depth[k]))
                rows.append(
                    (
                        (chance[k] * p.depth[k]).sum() / w,
                        (chance[k] * tail * dist[k] ** 2).sum() / (2 * w),
                        w,
                    )
                )
        if len(rows) >= 2:
            depth, var, w = np.array(rows).T
            root = np.sqrt(w)
            design = np.column_stack([np.ones(len(depth)), depth**2]) * root[:, None]
            at0, grow = np.linalg.lstsq(design, var * root, rcond=None)[0]
            self.growth = float(np.clip(np.sqrt(max(grow, 1e-4)), 0.0, 1.0))
        elif rows:
            at0 = rows[0][1] - (self.growth * rows[0][0]) ** 2
        else:
            return
        self.spread = float(np.clip(np.sqrt(max(at0, floor2)), 30.0, 600.0))

    def fit(self) -> None:
        """All rounds. Each re-estimates every number of the model from the pairs' chances."""
        p = self.pairs
        for turn in range(_ROUNDS):
            lower, upper = self._chances()
            chance = 0.5 * (lower + upper)
            if turn == _NEIGHBOUR_START:
                self._choose_neighbourhood(chance)
            if turn >= _NEIGHBOUR_START:
                around = self._kernel @ p.rows(chance[:, None] * p.offset)
                weight = self._kernel @ p.rows(chance) + self._shrink
                self.offset = p.offset - (around / weight[:, None])[p.i]
                self.reached = np.linalg.norm(self.offset, axis=1) <= REACH_A
            if turn >= 1:
                k = self.reached & p.tilted
                if chance[k].sum() > 10:
                    along = (self.offset * p.along).sum(1)
                    across2 = np.maximum((self.offset**2).sum(1) - along**2, 0.0)
                    slack = (chance[k] * along[k] ** 2).sum()
                    slack /= max((chance[k] * across2[k]).sum(), 1e-9)
                    self.ratio = float(np.clip(np.sqrt(slack), 1.0, 4.0))
            self._fit_spread(chance)
            r = self.reached
            turn2 = (chance[r] * p.turn[r] ** 2).sum() / max(chance[r].sum(), 1e-9)
            self.turn_sd = float(np.clip(np.sqrt(turn2), 3.0, 30.0))
            n_bins = len(_PRIOR_CONTINUE)
            found = np.bincount(self.bin_lower, p.rows(lower), n_bins) + np.bincount(
                self.bin_upper, p.cols(upper), n_bins
            )
            prior = np.asarray(_PRIOR_CONTINUE)
            self.continues = np.clip(
                (found + _PRIOR_WEIGHT * prior) / (self.ends_in_bin + _PRIOR_WEIGHT), 0.02, 0.98
            )

    def log_odds(self) -> np.ndarray:
        """The log odds of each pair, "one microtubule" against "two"."""
        p = self.pairs
        a, b = self.continues[self.bin_lower], self.continues[self.bin_upper]
        crowd = 0.5 * (self.crowd_lower[p.i] + self.crowd_upper[p.j])
        both_continue = 0.5 * (_logit(a)[p.i] + _logit(b)[p.j])
        # An end at a depth where few continue makes the pair less likely, whatever its partner.
        depth = 0.5 * (np.log(a[p.i] / a.mean()) + np.log(b[p.j] / b.mean()))
        return self.log_likelihood() - crowd + both_continue + depth


def join_log_odds(P, Q, U, V, za, zb, rho: float) -> tuple[np.ndarray, _Model | None]:
    """
    The log odds "one microtubule" against "two" for every pair of ends, and the fitted model.

    :param P / Q: in-plane positions of the lower and upper ends (Å), in one frame.
    :param U / V: their unit directions, both pointing up through the cut.
    :param za / zb: how far each end lies below its face (Å).
    :param rho: the spacing of the ends, that of the denser face.
    :return: ``[len(P), len(Q)]``, minus infinity where a pair is no candidate; the model is
        ``None`` without candidates.
    """
    out = np.full((len(P), len(Q)), -np.inf)
    pairs = _Pairs(P, Q, U, V, za, zb)
    if not len(pairs):
        return out, None
    model = _Model(pairs, P, za, zb, rho)
    model.fit()
    k = model.reached
    out[pairs.i[k], pairs.j[k]] = model.log_odds()[k]
    return out, model


def assign(log_odds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The one-to-one pairs ``[n, 2]`` (lower row, upper row) with the largest summed log odds,
    only pairs above 0, and the lead of each."""
    gain = np.where(np.isfinite(log_odds) & (log_odds > 0), log_odds, 0.0)
    if not gain.any():
        return np.empty((0, 2), dtype=np.intp), np.empty(0)
    r, c = linear_sum_assignment(gain, maximize=True)
    k = gain[r, c] > 0
    r, c = r[k], c[k]
    return np.column_stack([r, c]), np.array(
        [log_odds[i, j] - _best_other(log_odds, i, j) for i, j in zip(r, c, strict=True)]
    )


def _best_other(log_odds: np.ndarray, i: int, j: int) -> float:
    """The log odds of the best thing a join could be instead: another partner of either end, or
    no join (0)."""
    row, col = log_odds[i].copy(), log_odds[:, j].copy()
    row[j] = col[i] = -np.inf
    return max(float(row.max()), float(col.max()), 0.0)


@dataclass(frozen=True, eq=False)
class JoinWarp:
    """The smooth field of a cut: where a point of the upper section, already placed, goes.

    ``displacement(x)`` is one shift plus one term per join that grows with the distance from it
    (kernel ``-r``); the terms cancel far away, so outside its joins the field levels off instead
    of running on as a thin-plate spline does. Without joins it is zero everywhere.

    ``turned`` is the plain map that a pose has taken over from the field (:meth:`split`).
    """

    centre: np.ndarray = field(default_factory=lambda: np.zeros(2))
    scale: float = 1.0
    nodes: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    weights: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))
    smoothing: float | None = None
    turned: Pose | None = None

    @property
    def is_identity(self) -> bool:
        return not len(self.nodes)

    @property
    def accepted(self) -> bool:
        """Whether there is a field to apply (the export and the fill ask this of every warp)."""
        return not self.is_identity

    def displacement(self, xy: np.ndarray) -> np.ndarray:
        """The shift ``[n, 2]`` (Å) at the points ``xy``."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if self.is_identity:
            return np.zeros_like(xy)
        at = xy if self.turned is None else self.turned.inverse().apply(xy)
        x = (at - self.centre) / self.scale
        out = np.tile(self.offset, (len(x), 1))
        step = max(1, 2**25 // len(self.nodes))  # a whole canvas at once would not fit in memory
        for lo in range(0, len(x), step):
            out[lo : lo + step] -= cdist(x[lo : lo + step], self.nodes) @ self.weights
        return out + (at - xy)

    def split(self, at: np.ndarray) -> "tuple[Pose, JoinWarp]":
        """The field as a plain map (rotation, shift and stretch, the best at the points ``at``)
        and what is left to bend after it. Applied one after the other they are the field.
        """
        plain = pose_from_matrix(*fit_placed_2d(at + self.displacement(at), at))
        return plain, replace(self, turned=plain)


def fit_field(at: np.ndarray, shift: np.ndarray, scale: float) -> JoinWarp:
    """The :class:`JoinWarp` through the shifts at the points ``at``, with the smoothing that
    leaves the smallest median miss at a point when the field is fitted without it."""
    centre = at.mean(0)
    x = (at - centre) / scale
    n, best = len(x), None
    kernel, one = -cdist(x, x), np.ones((n, 1))
    for smoothing in _SMOOTHINGS:
        system = np.block([[kernel + smoothing * np.eye(n), one], [one.T, np.zeros((1, 1))]])
        try:
            inverse = np.linalg.inv(system)
        except np.linalg.LinAlgError:
            continue
        coef, diagonal = inverse[:, :n] @ shift, np.diag(inverse)[:n]
        if not np.isfinite(coef).all() or (np.abs(diagonal) <= 1e-12).any():
            continue
        # Leaving a point out misses it by its coefficient over the inverse's diagonal.
        miss = float(np.median(np.linalg.norm(coef[:n] / diagonal[:, None], axis=1)))
        if best is None or miss < best[0]:
            best = (miss, smoothing, coef)
    if best is None:
        return JoinWarp()
    _, smoothing, coef = best
    return JoinWarp(centre, float(scale), x, coef[:n], coef[n], smoothing)


def fit_seam_law(lower: FaceEnds, upper: FaceEnds, pairs: np.ndarray, start: SeamLaw) -> SeamLaw:
    """
    ``g`` and ``b`` of the seam step from the joins ``pairs`` (rows of the two faces, both in the
    lower section's frame): upper end − lower end = one linear map of the cut + the step.

    Robust: a pair far off the fit weighs less (Huber). The map is held near none and the law near
    ``start``, as loosely as a placement may be off: enough joins that lean different ways
    overrule both, joins that all lean the same way cannot tell them apart. A slope is measured
    with an error, which would pull ``g`` and ``b`` towards 0; how large it is shows in how much
    the slopes of a pair's two ends differ, and that much is taken out of the fit.
    """
    a, b = pairs.T
    below, above = slopes(lower.dir[a]), slopes(upper.dir[b])
    slope, error2 = (below + above) / 2, ((below - above) / 2) ** 2
    depth = lower.zgap[a] + upper.zgap[b]
    x = (lower.xy[a] - lower.xy[a].mean(0)) / PLACED_REACH_A
    gap, n = upper.xy[b] - lower.xy[a], len(a)
    linear, none = np.column_stack([x, np.ones(n)]), np.zeros((n, 3))
    reach = np.column_stack([np.ones(n), depth])  # the step per slope: g + b × depth
    design = np.block([[linear, none, slope[:, :1] * reach], [none, linear, slope[:, 1:] * reach]])
    y, reach, error2 = gap.T.ravel(), np.tile(reach, (2, 1)), error2.T.ravel()
    held = 1 / np.array([PLACED_SD_A] * 6 + list(_LAW_SD)) ** 2
    toward = np.array([0.0] * 6 + [start.g, start.b])
    coef = toward
    for _ in range(20):
        left = y - design @ coef
        sd = 1.4826 * np.median(np.abs(left - np.median(left))) + 1e-9
        w = np.minimum(1.0, 1.345 * sd / np.maximum(np.abs(left), 1e-9))
        # The estimate without the slopes' error solves  true @ coef = seen; its uncertainty,
        # sd² true⁻¹ known true⁻¹, grows without bound where the joins cannot tell, and there
        # the placement decides.
        known = design.T @ (design * w[:, None]) + 1e-9 * np.eye(8)
        true, seen = known.copy(), design.T @ (w * y)
        true[6:, 6:] -= reach.T @ (reach * (w * error2)[:, None])
        weight = np.linalg.solve(known, true).T / sd**2
        coef = np.linalg.solve(weight @ true + np.diag(held), weight @ seen + held * toward)
    return SeamLaw(float(coef[6]), float(coef[7]))


@dataclass(frozen=True)
class Possible:
    """A possible join: its rows at the two faces, its level (3 best, 1 weakest) and why it is
    not sure."""

    lower: int
    upper: int
    level: int
    reason: str


@dataclass(frozen=True, eq=False)
class CutJoins:
    """What :func:`decide` found at one cut, in rows of the two faces' ends.

    ``sure`` is ``[n, 2]``. ``warp`` maps the placed upper section onto the lower one and was
    fitted on ``sure`` alone. ``spread`` (Å) is how far a right partner at its face lies off,
    ``None`` where no pair of ends was within reach."""

    sure: np.ndarray
    possible: list[Possible]
    warp: JoinWarp
    law: SeamLaw
    spread: float | None


def _why(log_odds: np.ndarray, i: int, j: int, deep: bool) -> str:
    rival = _best_other(log_odds, i, j) > 0
    why = "another partner is nearly as good" if rival else "hardly better than unrelated ends"
    return why + ("; an end lies deep below its face" if deep else "")


def decide(lower: FaceEnds, upper: FaceEnds, seam_height: float = 0.0) -> CutJoins:
    """
    The joins of a cut and its warp.

    :param lower: the ends at the lower section's top face.
    :param upper: the ends at the upper section's bottom face, already placed in the lower
        section's frame (:meth:`.FaceEnds.moved`).
    :param seam_height: the height missing at the seam as the placement found it (Å).
    """
    start = SeamLaw(seam_height)
    none = np.empty((0, 2), dtype=np.intp)
    if len(lower) < 2 or len(upper) < 1:
        return CutJoins(none, [], JoinWarp(), start, None)
    rho = endpoint_rho(lower, upper)
    law, warp = start, JoinWarp()
    P, Q = carry(lower, upper, law)
    for _ in range(DECISIONS):
        moved = Q + warp.displacement(Q)
        odds, model = join_log_odds(P, moved, lower.dir, upper.dir, lower.zgap, upper.zgap, rho)
        pairs, lead = assign(odds)
        sure = pairs[lead >= SURE_LEAD]
        if len(sure) >= MIN_FRAME_JOINS:
            law = fit_seam_law(lower, upper, sure, start)
            P, Q = carry(lower, upper, law)
            warp = fit_field(Q[sure[:, 1]], P[sure[:, 0]] - Q[sure[:, 1]], rho)
        else:  # too few to move anything: back to the placement
            law, warp = start, JoinWarp()
            P, Q = carry(lower, upper, law)
    possible = []
    for (i, j), margin in zip(pairs, lead, strict=True):
        if margin < SURE_LEAD:
            level = 3 if margin >= 2 else 2 if margin >= 1 else 1
            deep = max(lower.zgap[i], upper.zgap[j]) > DEEP_A
            possible.append(Possible(int(i), int(j), level, _why(odds, i, j, deep)))
    return CutJoins(
        sure=sure,
        possible=possible,
        warp=warp,
        law=law,
        spread=None if model is None else model.spread,
    )
