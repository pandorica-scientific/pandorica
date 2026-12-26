# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Where a section lies on the one below: rotation, shift and stretch of one cut.

Two witnesses are used, each alone when the other is missing: the microtubule **ends** at the
two faces, and the **pictures** of the two faces.

1. *Proposals*: the three rotations and shifts at which most pairs of ends with like directions
   meet, and the best pose of a plain picture search over all rotations.
2. *Improvement*: pairs of ends pull the placement together, each with a weight that falls off
   with its distance, over a width that narrows from half an end spacing to an eighth
   (:func:`_pull`), once for rotation and shift and once with a stretch. No join is decided.
3. *The seam step*: material is missing at a cut, so the ends of one microtubule lie apart along
   it (see :mod:`.joins`). Where all microtubules lean the same way, bringing the ends together
   would slide the whole section back along them. So the missing height is one more unknown: the
   improvement runs for each of :data:`SEAM_HEIGHTS_A`, with the ends carried along their own
   directions first.
4. *Choice*: the candidate with the largest log odds, those of its sure joins plus ``z² / 2`` for
   its pictures (``z``: their agreement in standard deviations over wrong placements). Ends alone
   cannot tell a slide along a common lean from a missing height; the pictures can, so the best
   candidate is moved to the shift where they agree best and pulled by the ends again, as long as
   that makes it better.

The cut is **placed** when ``joins / JOINS_LIMIT + z / PICTURES_LIMIT`` reaches 1. Each limit is
twice the highest value seen on faces that cannot match (EXP-026): for the joins 2,485 pairs, whole
faces with one of them mirrored, small dense windows of them, and made faces; for the pictures the
101 mirrored pairs. Below that no placement is to be trusted, and the caller must say so.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from pandorica.stitch.geometry import endpoint_rho
from pandorica.stitch.matching.joins import SURE_LEAD, SeamLaw, assign, carry, join_log_odds
from pandorica.stitch.matching.mt_endpoints import DIR_SKIP_A, FaceEnds
from pandorica.stitch.transform.pair_fits import fit_placed_2d
from pandorica.stitch.transform.solver import IDENTITY, Pose, pose_from_matrix, rotation_matrix

# The heights missing at the seam that are tried (Å).
SEAM_HEIGHTS_A = (0.0, 150.0, 300.0, 450.0)
# Twice the highest values seen on pairs of faces that cannot match (see the module's text).
JOINS_LIMIT = 61.0
PICTURES_LIMIT = 22.0

_KEEP = 3  # proposals from the ends, and candidates improved further
_LIKE_DEG = 30.0  # two directions are like within this angle
_WIDTHS_RHO = (0.5, 0.25, 0.125)
_WIDTH_FLOOR_A = DIR_SKIP_A  # tracing bends the last stretch of a microtubule by about this
_PULLS = 12
_STRETCH = (0.75, 1.33)
_VOTE_STEP_DEG = 2.0
_VOTE_ENDS = 500  # ends of a face in the coarse vote
_SEARCH_STEP_DEG = 3.0
_SEARCH_PX_A = (400.0, 200.0)  # coarse and fine picture search
_SHIFT_REACH_A = 2500.0  # how far the pictures may move a candidate
_WRONG = 30  # wrong placements that give the pictures' yardstick
_MIN_FACE_PX = 64
_POLISH = 5  # at most this many last steps, pictures and ends in turn


@dataclass(frozen=True)
class Placement:
    """One candidate, or the one chosen.

    :param pose: upper section → lower section (Å).
    :param joins: the summed log odds of the sure joins one decision makes there.
    :param pictures: ``z`` of the pictures (0 without them).
    :param seam_height: the height missing at the seam that fits best (Å).
    :param source: where the candidate came from, for the log.
    """

    pose: Pose
    joins: float = 0.0
    pictures: float = 0.0
    seam_height: float = 0.0
    source: str = "none"

    @property
    def log_odds(self) -> float:
        return max(self.joins, 0.0) + max(self.pictures, 0.0) ** 2 / 2

    @property
    def score(self) -> float:
        return max(self.joins, 0.0) / JOINS_LIMIT + max(self.pictures, 0.0) / PICTURES_LIMIT

    @property
    def placed(self) -> bool:
        return self.score >= 1.0


def _band_pass(z: np.ndarray, low: float, high: float) -> np.ndarray:
    return cv2.GaussianBlur(z, (0, 0), low) - cv2.GaussianBlur(z, (0, 0), high)


def _level(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A picture with its mean taken out and 0 where it has no data, so that no filter sees a step
    at the border of the data; and 1 where it has data (a pixel of exactly 0 has none)."""
    z = np.asarray(z, dtype=np.float32)
    data = z != 0
    mean = z[data].mean() if data.any() else 0.0
    return np.where(data, z - mean, 0.0).astype(np.float32), data.astype(np.float32)


def _inside(data: np.ndarray, erode: int) -> np.ndarray:
    """1 where there is data and none is missing nearby."""
    kernel = np.ones((erode, erode), np.uint8)
    return cv2.erode((data > 0.99).astype(np.uint8), kernel).astype(np.float32)


class _Shrunk:
    """Both pictures at a coarser pixel, band-passed, for the search over rotations."""

    def __init__(self, raw, data, px: float, target_px: float):
        self.by = max(1, round(target_px / px))
        self.px = px * self.by
        self.fixed, self.fixed_in = self._prepare(raw[0], data[0])
        self.moving, self.moving_in = self._prepare(raw[1], data[1])

    def _prepare(self, z, data):
        size = (z.shape[1] // self.by, z.shape[0] // self.by)
        small, data = (cv2.resize(a, size, interpolation=cv2.INTER_AREA) for a in (z, data))
        mask = _inside(data, 5)
        return _band_pass(small, 1.0, 8.0) * mask, mask

    def best_shift(self, M: np.ndarray, t: np.ndarray, reach_A: float):
        """The largest agreement over the shifts within ``reach_A`` of ``t``, and that shift;
        ``None`` where the pictures overlap too little everywhere."""
        s = int(np.ceil(reach_A / self.px))
        h, w = self.fixed.shape
        canvas = (w + 2 * s, h + 2 * s)
        middle = np.full(2, (self.by - 1) / 2 / self.by)  # of a coarse pixel, seen from its corner
        A = np.column_stack([M, np.asarray(t) / self.px + M @ middle - middle + s])
        A = A.astype(np.float32)
        warp = lambda z: cv2.warpAffine(z, A, canvas, flags=cv2.INTER_LINEAR)  # noqa: E731
        inside = (warp(self.moving_in) > 0.99).astype(np.float32)
        moving = warp(self.moving) * inside
        pad = lambda z: cv2.copyMakeBorder(z, s, s, s, s, cv2.BORDER_CONSTANT)  # noqa: E731
        agree = _masked_ncc(pad(self.fixed), pad(self.fixed_in), moving, inside, s, 0.35)
        if not np.isfinite(agree).any():
            return None
        iy, ix = np.unravel_index(np.nanargmax(agree), agree.shape)
        return float(agree[iy, ix]), np.asarray(t) + np.array([ix - s, iy - s]) * self.px


def _masked_ncc(f, f_in, g, g_in, reach: int, min_overlap: float) -> np.ndarray:
    """The correlation of two masked pictures for every shift of ``g`` up to ``reach`` pixels,
    ``[2 reach + 1, 2 reach + 1]`` as ``[dy, dx]``; NaN where they share less than
    ``min_overlap`` of the smaller one. ``f`` has an empty border of ``reach`` pixels, so no
    shift wraps around."""
    shape = tuple(cv2.getOptimalDFTSize(n) for n in f.shape)
    fwd = lambda z: np.fft.rfft2(z, shape)  # noqa: E731
    Ff, Ff2, Fm = fwd(f), fwd(f * f), fwd(f_in)
    Gg, Gg2, Gm = (np.conj(fwd(z)) for z in (g, g * g, g_in))
    cc = lambda a, b: np.fft.irfft2(a * b, shape)  # noqa: E731
    n = np.maximum(cc(Fm, Gm), 1e-6)
    sf, sg = cc(Ff, Gm), cc(Fm, Gg)
    var_f = np.maximum(cc(Ff2, Gm) - sf**2 / n, 0.0)
    var_g = np.maximum(cc(Fm, Gg2) - sg**2 / n, 0.0)
    ncc = (cc(Ff, Gg) - sf * sg / n) / np.maximum(np.sqrt(var_f * var_g), 1e-9)
    ncc[n < min_overlap * min(f_in.sum(), g_in.sum())] = np.nan
    at = np.arange(-reach, reach + 1)
    return ncc[np.ix_(at % shape[0], at % shape[1])]


class FacePictures:
    """The two face pictures of a cut and how well they agree under a placement.

    :param fixed / moving: the lower section's top face and the upper section's bottom face
        ``[Y, X]``; 0 is no data.
    :param px: their pixel size (Å). A point ``xy`` lies at pixel ``xy / px``.
    """

    def __init__(self, fixed: np.ndarray, moving: np.ndarray, px: float):
        self.px = float(px)
        self.raw, self.data = zip(_level(fixed), _level(moving), strict=True)
        self.inside = tuple(_inside(d, 9) for d in self.data)
        self.fixed, self.moving = (_band_pass(z, 1.0, 12.0) for z in self.raw)
        size = (self.fixed.shape[1] // 2, self.fixed.shape[0] // 2)
        half = lambda z: cv2.resize(z, size, interpolation=cv2.INTER_AREA)  # noqa: E731
        self._half_in = (half(self.inside[0]) > 0.99).astype(np.float32)
        self._half = half(self.fixed * self.inside[0]) * self._half_in
        self._mean, self._sd = self._yardstick()

    @staticmethod
    def usable(fixed, moving) -> bool:
        """Whether there are two pictures large enough to compare."""
        return all(z is not None and min(z.shape) >= _MIN_FACE_PX for z in (fixed, moving))

    def _middle(self) -> tuple[np.ndarray, np.ndarray]:
        return tuple(np.array(z.shape[::-1]) * self.px / 2 for z in self.raw)

    def _agreement(self, M: np.ndarray, t: np.ndarray) -> float:
        """The correlation of the two pictures at one placement (at two pixels a side), NaN
        where they share under a tenth of the smaller one."""
        # A pixel of the halved picture stands for the middle of the two it was made from.
        A = np.column_stack([M, np.asarray(t) / self.px - 0.5]).astype(np.float32) / 2
        size = self._half.shape[::-1]
        g = cv2.warpAffine(self.moving, A, size, flags=cv2.INTER_AREA)
        g_in = cv2.warpAffine(self.inside[1], A, size, flags=cv2.INTER_LINEAR) > 0.99
        both = g_in & (self._half_in > 0)
        if both.sum() < max(0.1 * min(self._half_in.sum(), g_in.sum()), 10):
            return float("nan")
        a, b = self._half[both], g[both]
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-9))

    def _yardstick(self) -> tuple[float, float]:
        """Mean and spread of the agreement over wrong placements: random rotations, middle on
        middle, moved by up to a fifth of the picture."""
        rng = np.random.default_rng(0)
        low, up = self._middle()
        seen = []
        for _ in range(_WRONG):
            M = rotation_matrix(rng.uniform(0, 360))
            seen.append(self._agreement(M, low - M @ up + rng.uniform(-0.2, 0.2, 2) * 2 * low))
        seen = np.array(seen)[np.isfinite(seen)]
        if len(seen) <= 5:
            return float("nan"), float("nan")
        return float(seen.mean()), max(float(seen.std()), 1e-6)

    def z(self, M: np.ndarray, t: np.ndarray) -> float:
        """How far the agreement stands above wrong placements, in their standard deviations; 0
        where it cannot be told."""
        z = (self._agreement(M, t) - self._mean) / self._sd
        return z if np.isfinite(z) else 0.0

    def best_shift(self, M: np.ndarray, t: np.ndarray) -> np.ndarray:
        """``t`` moved, by at most :data:`_SHIFT_REACH_A`, to where the pictures agree best."""
        h, w = self.fixed.shape
        A = np.column_stack([M, np.asarray(t) / self.px]).astype(np.float32)
        raw, data = (cv2.warpAffine(z[1], A, (w, h)) for z in (self.raw, self.data))
        both = _inside(self.data[0] * data, 9)
        if both.sum() < 500:
            return np.asarray(t)
        a, b = self.fixed * both, _band_pass(raw, 1.0, 12.0) * both
        a, b = (z - z.sum() / both.sum() * both for z in (a, b))
        n = int(_SHIFT_REACH_A / self.px)
        shape = (h + 2 * n, w + 2 * n)
        cc = np.fft.irfft2(np.fft.rfft2(a, shape) * np.conj(np.fft.rfft2(b, shape)), shape)
        cc = np.roll(cc, (n, n), (0, 1))[: 2 * n + 1, : 2 * n + 1]
        iy, ix = np.unravel_index(cc.argmax(), cc.shape)
        return np.asarray(t) + np.array([ix - n, iy - n]) * self.px

    def search(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """The best rotation and shift of the pictures alone, over all rotations."""
        low, up = self._middle()
        coarse, fine = (_Shrunk(self.raw, self.data, self.px, px) for px in _SEARCH_PX_A)
        reach = float(max(*low, *up))
        found = []
        for deg in np.arange(0.0, 360.0, _SEARCH_STEP_DEG):
            M = rotation_matrix(deg)
            best = coarse.best_shift(M, low - M @ up, reach)
            if best is not None:
                found.append((best[0], deg, best[1]))
        if not found:
            return []
        _, deg, t = max(found, key=lambda f: f[0])
        middle, out = rotation_matrix(deg) @ up + t, None
        for turn in np.arange(-_SEARCH_STEP_DEG, _SEARCH_STEP_DEG + 0.01, 0.5):
            M = rotation_matrix(deg + turn)
            best = fine.best_shift(M, middle - M @ up, 4 * coarse.px)
            if best is not None and (out is None or best[0] > out[0]):
                out = (best[0], M, best[1])
        return [] if out is None else [(out[1], out[2])]


class _Ends:
    """The ends of both faces, each carried to where its microtubule meets the cut."""

    def __init__(self, lower: FaceEnds, upper: FaceEnds, rho: float, seam_height: float):
        self.lower, self.upper = carry(lower, upper, SeamLaw(seam_height))
        self.lower_dir, self.upper_dir, self.rho = lower.dir, upper.dir, rho

    def turned(self, M: np.ndarray) -> np.ndarray:
        """The upper ends' directions under the linear part ``M``."""
        d = self.upper_dir.copy()
        d[:, :2] = d[:, :2] @ M.T
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)

    def near_pairs(self, M, t, radius: float) -> tuple[np.ndarray, np.ndarray]:
        """Rows of the pairs within ``radius`` under (M, t) whose directions are alike."""
        near = cKDTree(self.upper @ M.T + t).query_ball_tree(cKDTree(self.lower), radius)
        j = np.repeat(np.arange(len(near)), [len(x) for x in near]).astype(np.intp)
        i = np.array([x for y in near for x in y], dtype=np.intp)
        like = (self.lower_dir[i] * self.turned(M)[j]).sum(1) >= np.cos(np.radians(_LIKE_DEG))
        return i[like], j[like]


def _vote(ends: _Ends, M: np.ndarray, cell: float, some=None) -> tuple[float, np.ndarray]:
    """How many like pairs meet at the best shift for the linear part ``M``, counted over 3 × 3
    cells, and that shift."""
    a, b = (slice(None), slice(None)) if some is None else some
    like = ends.lower_dir[a] @ ends.turned(M)[b].T >= np.cos(np.radians(_LIKE_DEG))
    i, j = np.nonzero(like)
    if not len(i):
        return 0.0, np.zeros(2)
    gap = ends.lower[a][i] - ends.upper[b][j] @ M.T
    start = gap.min(0) - cell
    size = np.maximum(np.ceil((gap.max(0) + cell - start) / cell).astype(int), 3)
    at = np.floor((gap - start) / cell).astype(int)
    votes = np.bincount(at[:, 0] * size[1] + at[:, 1], minlength=size[0] * size[1])
    votes = votes.reshape(size).astype(float)
    around = cv2.boxFilter(votes, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    x, y = np.unravel_index(around.argmax(), around.shape)
    near = (np.abs(at - np.array([x, y])) <= 1).all(1)
    centre = at[near].mean(0) + 0.5
    return float(around[x, y]), start + centre * cell


def _end_proposals(ends: _Ends) -> list[tuple[np.ndarray, np.ndarray]]:
    """The rotations and shifts at which most like pairs of ends meet, best first."""
    rng = np.random.default_rng(0)
    some = tuple(rng.permutation(len(e))[:_VOTE_ENDS] for e in (ends.lower, ends.upper))
    degrees = np.arange(0.0, 360.0, _VOTE_STEP_DEG)
    votes = np.array([_vote(ends, rotation_matrix(d), ends.rho / 2, some)[0] for d in degrees])
    picks: list[float] = []
    for d in degrees[np.argsort(-votes, kind="stable")]:
        if all(abs((d - p + 180) % 360 - 180) >= 6 for p in picks):
            picks.append(d)
        if len(picks) == _KEEP:
            break
    out = []
    for d in picks:
        fine = d + np.arange(-_VOTE_STEP_DEG, _VOTE_STEP_DEG + 0.01, 0.25)
        tried = [(*_vote(ends, rotation_matrix(a), ends.rho / 4), a) for a in fine]
        count, t, a = max(tried, key=lambda x: x[0])
        out.append((count, rotation_matrix(a), t))
    out.sort(key=lambda x: -x[0])
    return [(M, t) for _, M, t in out]


def _pull(ends: _Ends, M: np.ndarray, t: np.ndarray, stretch: bool):
    """The placement after the pairs of ends have pulled it together (see the module's text).
    Without ``stretch`` the one the placement has is kept."""
    M, t = np.asarray(M, float).copy(), np.asarray(t, float).copy()
    start = M
    for width in _WIDTHS_RHO:
        sd = max(width * ends.rho, _WIDTH_FLOOR_A)
        for _ in range(_PULLS):
            i, j = ends.near_pairs(M, t, 3 * sd)
            if len(i) < 3:
                break
            P, Q = ends.lower[i], ends.upper[j]
            w = np.exp(-((P - Q @ M.T - t) ** 2).sum(1) / (2 * sd**2))
            total = w.sum()
            if total < 3:
                break
            if stretch and total >= 6:
                change, t_new = fit_placed_2d(P, Q @ start.T, w)
                M_new = change @ start
                s = np.linalg.svd(M_new, compute_uv=False)
                if s[1] < _STRETCH[0] or s[0] > _STRETCH[1]:
                    break
            else:
                M_new, t_new = _turn_and_shift(P, Q, w, M)
            moved = np.abs(ends.upper @ (M_new - M).T + t_new - t).max()
            M, t = M_new, t_new
            if moved < 0.02 * sd:
                break
    return M, t


def _turn_and_shift(P, Q, w, M):
    """The weighted best rotation and shift of ``Q`` onto ``P``, keeping the stretch of ``M``."""
    _, s, Vt = np.linalg.svd(M)
    S = Vt.T @ np.diag(s) @ Vt
    Q = Q @ S.T
    p0, q0 = np.average(P, axis=0, weights=w), np.average(Q, axis=0, weights=w)
    U, _, Vt = np.linalg.svd(((Q - q0) * w[:, None]).T @ (P - p0))
    R = Vt.T @ np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R @ S, p0 - R @ q0


def _joins_at(lower: FaceEnds, upper: FaceEnds, pose: Pose, rho: float, height: float) -> float:
    """The summed log odds of the sure joins one decision makes at ``pose``, the ends carried to
    where their microtubules meet. The other joins do not count: in a dense bundle nearly every end
    finds some partner at any placement, and another one as good."""
    placed = upper.moved(pose)
    P, Q = carry(lower, placed, SeamLaw(height))
    odds, _ = join_log_odds(P, Q, lower.dir, placed.dir, lower.zgap, placed.zgap, rho)
    pairs, lead = assign(odds)
    return float(sum(odds[i, j] for i, j in pairs[lead >= SURE_LEAD]))


def _distinct(candidates: Sequence[Placement], at: np.ndarray, apart: float) -> list[Placement]:
    """The best candidates that put the points ``at`` more than ``apart`` from each other."""
    kept: list[tuple[Placement, np.ndarray]] = []
    for c in sorted(candidates, key=lambda c: -c.log_odds):
        put = c.pose.apply(at)
        if all(np.median(np.linalg.norm(put - other, axis=1)) > apart for _, other in kept):
            kept.append((c, put))
        if len(kept) == _KEEP:
            break
    return [c for c, _ in kept]


def place(
    lower: FaceEnds,
    upper: FaceEnds,
    fixed: np.ndarray | None = None,
    moving: np.ndarray | None = None,
    px: float = 1.0,
) -> Placement:
    """
    Place the upper section of a cut on the lower one.

    :param lower / upper: the ends at the lower section's top face and at the upper section's
        bottom face, each in its own section's frame.
    :param fixed / moving / px: the pictures of the same two faces and their pixel size (Å), or
        ``None`` (see :class:`FacePictures`).
    :return: the best :class:`Placement`; ask its ``placed`` whether to trust it. Without two
        ends a face and without pictures it is the identity, not placed.
    """
    with_ends = len(lower) >= 2 and len(upper) >= 2
    pictures = FacePictures(fixed, moving, px) if FacePictures.usable(fixed, moving) else None
    if not with_ends and pictures is None:
        return Placement(IDENTITY)
    rho = endpoint_rho(lower, upper) if with_ends else float("nan")
    ends = {h: _Ends(lower, upper, rho, h) for h in SEAM_HEIGHTS_A} if with_ends else {}

    def judge(M, t, height: float, source: str) -> Placement:
        pose = pose_from_matrix(M, t)
        joins = _joins_at(lower, upper, pose, rho, height) if with_ends else 0.0
        return Placement(pose, joins, pictures.z(M, t) if pictures else 0.0, height, source)

    def improve(M, t, height: float, source: str) -> list[Placement]:
        out = [judge(M, t, height, source)]
        if with_ends:
            rigid = _pull(ends[height], M, t, stretch=False)
            out.append(judge(*rigid, height, f"{source}, turned"))
            out.append(
                judge(*_pull(ends[height], *rigid, stretch=True), height, f"{source}, stretched")
            )
        return out

    starts = [(M, t, "ends") for M, t in _end_proposals(ends[0.0])] if with_ends else []
    if pictures is not None:
        starts += [(M, t, "pictures") for M, t in pictures.search()]
    found = [c for M, t, source in starts for c in improve(M, t, 0.0, source)]
    if not found:
        return Placement(IDENTITY)
    if with_ends:
        best = _distinct(found, upper.xy, rho / 2)
        starts = [(c.pose.matrix, c.pose.shift, c.source) for c in best]
        for height in SEAM_HEIGHTS_A[1:]:
            found += [c for M, t, source in starts for c in improve(M, t, height, source)]
    # One that may be trusted before one that may not.
    rank = lambda c: (c.placed, c.log_odds)  # noqa: E731
    best = max(found, key=rank)
    for _ in range(_POLISH if with_ends and pictures is not None else 0):
        M, t = best.pose.matrix, best.pose.shift
        height, source = best.seam_height, f"{best.source.split(', again')[0]}, again"
        better = max(improve(M, pictures.best_shift(M, t), height, source), key=rank)
        if rank(better) <= rank(best):
            break
        best = better
    return best
