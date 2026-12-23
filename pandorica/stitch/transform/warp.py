# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Guarded thin-plate-spline warp for serial-section stitching.

It replaces Amira's rigid-MLS — the whirlpool source — with a regularised TPS
that is *guarded* by the field diagnostics.

A TPS/RBF displacement field is fit from matched correspondences (mov -> ref).
The field is then checked against the diffeomorphism invariant: **det J ≥ ε AND
|curl u| ≤ Ω_max**, in units of ρ, on a grid over the data and, because a spline
can twist between two close correspondences far inside one grid cell, also at
every correspondence, every edge midpoint and every triangle centre of their
Delaunay mesh. If it
violates the invariant, the smoothing is escalated and the field re-fit; if no
smoothing in the allowed ladder yields a safe field, the warp is **rejected**
(``accepted=False``) — an unsafe warp is never applied. On request (``soften``), a field
the ladder refuses is first given a second chance: only the few correspondences that break
it are followed less closely (see :func:`_soften_locally`).

The vorticity bound matters as much as det J: a swirl can keep det J > 0 yet be
pathological (see ``test_diagnostics``), so both gates are enforced.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import Delaunay, QhullError, cKDTree

from pandorica.stitch.geometry import median_nn_spacing
from pandorica.stitch.transform.diagnostics import FieldCertificate, curl, jacobian_det, padded_grid

# Smoothing ladder, in ρ-normalised units (see fit_guarded_warp). 0 = exact
# interpolation; escalate toward smoother (more diffeomorphism-friendly) fits if
# the guard trips. The ladder is **capped**: a genuine foldover/vortex needs far
# more smoothing than this to satisfy the vorticity bound (it would have to be
# flattened away entirely), so it is rejected rather than silently over-smoothed.
_DEFAULT_SMOOTHINGS = (0.0, 1.0, 5.0, 20.0, 100.0)


@dataclass
class GuardedWarp:
    """
    A fitted, guard-checked TPS displacement field (mov -> ref).

    :param certificate: the diffeomorphism certificate of the accepted (or
        last-tried) field.
    :param smoothing: the TPS smoothing that produced this field.
    :param accepted: whether a field satisfying the invariant was found.
    """

    certificate: FieldCertificate
    smoothing: float
    accepted: bool
    _rbf: RBFInterpolator | None = None
    _center: np.ndarray | None = None  # ρ-normalisation centre
    _scale: float = 1.0  # ρ-normalisation scale
    # Pairs the field follows less closely than ``smoothing`` (see :func:`_soften_locally`);
    # 0 for a field from the smoothing ladder.
    softened: int = 0

    @property
    def is_identity(self) -> bool:
        """No field: the identity (fewer than 4 pairs, or an empty fit)."""
        return self._rbf is None

    def displacement(self, xy: np.ndarray) -> np.ndarray:
        """Displacement ``u(x)`` at ``[M, 2]`` points (zero if identity warp)."""
        xy = np.asarray(xy, dtype=float)
        if self._rbf is None:
            return np.zeros_like(xy)
        # Fit lives in ρ-normalised coordinates; map in, evaluate, scale back out.
        return self._rbf((xy - self._center) / self._scale) * self._scale


def _identity_warp() -> GuardedWarp:
    cert = FieldCertificate(
        min_det_j=1.0,
        max_abs_vorticity=0.0,
        ow_min=0.0,
        eps=0.0,
        omega_max=np.inf,
        passed=True,
    )
    return GuardedWarp(
        certificate=cert,
        smoothing=0.0,
        accepted=True,
        _rbf=None,
        _center=np.zeros(2),
        _scale=1.0,
    )


def _mesh_check_points(pts: np.ndarray) -> np.ndarray:
    """
    Where a thin-plate spline can fold between its data: the points themselves, the
    midpoints of their Delaunay edges and the centroids of the triangles. Two close
    correspondences that ask for very different displacements twist the spline in
    between them, at a scale the certificate grid (~1–2 ρ per cell on a full
    section) cannot resolve; the mesh puts a check point there.
    """
    if len(pts) < 3:
        return pts
    try:
        tri = Delaunay(pts)
    except (QhullError, ValueError):  # collinear or duplicated points
        return pts
    s = tri.simplices
    edges = np.unique(np.sort(np.vstack([s[:, [0, 1]], s[:, [1, 2]], s[:, [0, 2]]]), 1), axis=0)
    return np.vstack([pts, pts[edges].mean(1), pts[s].mean(1)])


def _det_j_and_curl_at(rbf, pts: np.ndarray, h: float = 0.02):
    """det J and curl of the field ``rbf`` at scattered points (central differences, step h ρ)."""
    off = np.array([[h, 0.0], [-h, 0.0], [0.0, h], [0.0, -h]])
    u = rbf((pts[:, None, :] + off[None]).reshape(-1, 2)).reshape(len(pts), 4, 2)
    du_dx = (u[:, 0] - u[:, 1]) / (2.0 * h)
    du_dy = (u[:, 2] - u[:, 3]) / (2.0 * h)
    det_j = (1.0 + du_dx[:, 0]) * (1.0 + du_dy[:, 1]) - du_dy[:, 0] * du_dx[:, 1]
    return det_j, du_dx[:, 1] - du_dy[:, 0]


def _tangent_augment(srcn, dstn, src_tan, dst_tan, weight, step, min_xy):
    """Extra (src→dst) correspondences that make matched MT stubs continue more smoothly
    across the seam ("minimise stairs"). For each pair with a RELIABLE in-plane tangent on
    BOTH sides (``|tan_xy| > min_xy`` — near-vertical stubs have no usable in-plane direction
    and are skipped), step a short distance (``step``, ρ-normalised) along the moving stub's
    tangent and map it to the same step along a tangent pulled partway (by ``weight``) toward
    the reference stub's direction. A TPS fit through these extra points rotates the local
    Jacobian so the warped moving tangent swings toward the reference's. The pull is SOFT
    (``weight`` < 1) and the result still rides the vorticity/detJ guard — so it never forces a
    whirlpool, and it never fully erases a kink (a wrongly-matched pair keeps a residual stair
    rather than being smoothed into a convincing fake). Returns ``(aug_srcn, aug_dispn,
    owner)``, where ``owner`` is the index of the pair each extra point belongs to.
    """
    none = np.empty((0, 2)), np.empty((0, 2)), np.empty(0, dtype=np.intp)
    if src_tan is None or dst_tan is None or weight <= 0.0:
        return none
    st = np.asarray(src_tan, dtype=float)[:, :2]
    dt = np.asarray(dst_tan, dtype=float)[:, :2]
    sn = np.linalg.norm(st, axis=1)
    dn = np.linalg.norm(dt, axis=1)
    ok = (sn > min_xy) & (dn > min_xy)
    if not ok.any():
        return none
    su = st[ok] / sn[ok, None]
    du = dt[ok] / dn[ok, None]
    tgt = (1.0 - weight) * su + weight * du
    tgt = tgt / (np.linalg.norm(tgt, axis=1, keepdims=True) + 1e-12)
    aug_src = srcn[ok] + step * su
    aug_dst = dstn[ok] + step * tgt
    return aug_src, aug_dst - aug_src, np.nonzero(ok)[0]


# Local softening of a refused field (see _soften_locally): how much a pair's smoothing grows
# per round, its cap, how many refits are tried, and which pairs may be softened for a check
# point over the limit (its nearest few, within a few ρ; the nearest is always a candidate).
_SOFTEN_FACTOR = 10.0
_SOFTEN_CAP = 1e5
_SOFTEN_ROUNDS = 10
_SOFTEN_NEAREST = 6
_SOFTEN_NEAR_RHO = 3.0
# At most this many pairs, and at most this share of them (rounded up), may be softened: more
# would no longer be a few local outliers but a field that does not fit the pairs.
_SOFTEN_MAX_PAIRS = 20
_SOFTEN_MAX_SHARE = 0.05


def _certify(rbf, grid_pts, dx, dy, grid_n, mesh_pts, eps, omega_max) -> FieldCertificate:
    """The field's certificate: on the padded grid and at the mesh check points."""
    U = rbf(grid_pts).reshape(grid_n, grid_n, 2)
    cert = FieldCertificate.from_field(U, dx, dy, eps=eps, omega_max=omega_max)
    det_m, curl_m = _det_j_and_curl_at(rbf, mesh_pts)
    mdj = min(cert.min_det_j, float(det_m.min()))
    vmax = max(cert.max_abs_vorticity, float(np.abs(curl_m).max()))
    return FieldCertificate(
        mdj, vmax, cert.ow_min, eps, omega_max, (mdj >= eps) and (vmax <= omega_max)
    )


def _points_over_the_limit(rbf, grid_pts, dx, dy, grid_n, mesh_pts, eps, omega_max) -> np.ndarray:
    """The check points where the field breaks the limit, as :func:`_certify` judges them:
    grid points by the grid's own differences (its border dropped, as the certificate drops
    it), mesh points by their point differences."""
    U = rbf(grid_pts).reshape(grid_n, grid_n, 2)
    bad = (jacobian_det(U, dx, dy) < eps) | (np.abs(curl(U, dx, dy)) > omega_max)
    bad[0, :] = bad[-1, :] = bad[:, 0] = bad[:, -1] = False
    det_m, curl_m = _det_j_and_curl_at(rbf, mesh_pts)
    over = (det_m < eps) | (np.abs(curl_m) > omega_max)
    return np.vstack([grid_pts[bad.ravel()], mesh_pts[over]])


def _soften_locally(srcn, dispn, fit_srcn, fit_dispn, owner, start, refused, check, eps, omega_max):
    """Make a refused field pass by following only the pairs that break it less closely.

    The smoothing ladder smooths every pair alike, so a few pairs whose displacement
    disagrees with their neighbours' can refuse a whole field that is safe everywhere else.
    Here every pair starts at the last rung's smoothing ``start``; each round, every check
    point over the limit picks, among its nearest pairs, the one whose displacement differs
    most from the median of its own nearest pairs, and that pair's smoothing is multiplied by
    :data:`_SOFTEN_FACTOR`. The pairs stay pairs; the field just follows them less. It gives up
    when no point is over the limit while the certificate still fails, when no pair is left to
    soften, when more pairs are softened than :data:`_SOFTEN_MAX_PAIRS` or
    :data:`_SOFTEN_MAX_SHARE` of them, or after :data:`_SOFTEN_ROUNDS` refits.

    :param srcn / dispn: the pairs (ρ-normalised source points and displacements).
    :param fit_srcn / fit_dispn / owner: every point of the fit (the pairs, then the tangent
        points) and the pair each one belongs to.
    :param refused: the ladder's last field (smoothing ``start`` for every point).
    :param check: ``(grid_pts, dx, dy, grid_n, mesh_pts)`` of the certificate.
    :return: ``(rbf, certificate, softened)`` of a field that passes, or ``None``.
    """
    n = len(srcn)
    most = min(_SOFTEN_MAX_PAIRS, int(np.ceil(_SOFTEN_MAX_SHARE * n)))
    k = min(_SOFTEN_NEAREST + 1, n)
    tree = cKDTree(srcn)
    nb = tree.query(srcn, k=k)[1][:, 1:]
    dev = np.linalg.norm(dispn - np.median(dispn[nb], axis=1), axis=1)
    lam = np.full(n, float(start))
    rbf = refused
    for _ in range(_SOFTEN_ROUNDS):
        over = _points_over_the_limit(rbf, *check, eps, omega_max)
        if not len(over):  # the certificate fails, but no single point is over: give up
            return None
        dist, near = tree.query(over, k=min(_SOFTEN_NEAREST, n))
        dist, near = dist.reshape(len(over), -1), near.reshape(len(over), -1)
        pick = set()
        for dd, jj in zip(dist, near, strict=True):
            cand = [
                j
                for d, j in zip(dd, jj, strict=True)
                if lam[j] < _SOFTEN_CAP and (d <= _SOFTEN_NEAR_RHO or d == dd[0])
            ]
            if cand:
                pick.add(max(cand, key=lambda j: dev[j]))  # ties: the nearer pair
        if not pick:
            return None
        rows = sorted(pick)
        lam[rows] = np.minimum(lam[rows] * _SOFTEN_FACTOR, _SOFTEN_CAP)
        if (lam > start).sum() > most:
            return None
        try:
            rbf = RBFInterpolator(
                fit_srcn, fit_dispn, kernel="thin_plate_spline", smoothing=lam[owner]
            )
        except np.linalg.LinAlgError:
            return None
        cert = _certify(rbf, *check, eps, omega_max)
        if cert.passed:
            return rbf, cert, int((lam > start).sum())
    return None


@dataclass(frozen=True)
class WarpSettings:
    """The settings of the microtubule warp (see :func:`fit_guarded_warp`), as one object.

    ``tangent_weight`` acts only on a fit given tangents: the join search refits its warps
    without them.
    """

    eps: float = 0.05
    omega_max: float = 1.0
    grid_n: int = 48
    pad: float = 0.1
    tangent_weight: float = 0.0

    def fit(
        self,
        src_xy: np.ndarray,
        dst_xy: np.ndarray,
        rho: float | None,
        src_tan: np.ndarray | None = None,
        dst_tan: np.ndarray | None = None,
        soften: bool = False,
        smoothings: Sequence[float] = _DEFAULT_SMOOTHINGS,
    ) -> "GuardedWarp":
        """:func:`fit_guarded_warp` with these settings."""
        return fit_guarded_warp(
            src_xy,
            dst_xy,
            rho=rho,
            eps=self.eps,
            omega_max=self.omega_max,
            grid_n=self.grid_n,
            pad=self.pad,
            smoothings=smoothings,
            src_tan=src_tan,
            dst_tan=dst_tan,
            tangent_weight=self.tangent_weight,
            soften=soften,
        )


# The smoothing of a final microtubule warp is chosen by cross-validation of its pairs
# (:func:`cross_validated_smoothing`): the candidates, the most pairs used (a fixed random
# choice, so a run repeats exactly) and the folds.
_CV_SMOOTHINGS = (0.0, 1.0, 5.0, 20.0, 100.0, 500.0)
# When the last candidate wins, the search goes on in steps of _CV_STEP while the held-out miss
# still falls (500 is a ceiling most stacks reach), to at most _CV_MAX_SMOOTHING (so 312,500,
# 500 × 5⁴), where the fit is all but affine.
_CV_STEP = 5.0
_CV_MAX_SMOOTHING = 1e6
_CV_MAX_PAIRS = 800
_CV_FOLDS = 3
_CV_SEED = 0


def cross_validated_smoothing(
    src_xy: np.ndarray, dst_xy: np.ndarray, rho: float | None = None
) -> float:
    """The smoothing (ρ-normalised, as :func:`fit_guarded_warp` uses it) that predicts held-out
    pairs best.

    At most :data:`_CV_MAX_PAIRS` pairs, chosen at random with a fixed seed, are split into
    :data:`_CV_FOLDS` folds. For each candidate of :data:`_CV_SMOOTHINGS`, a thin-plate spline
    fitted on all folds but one predicts the displacement of the pairs of that fold; the
    candidate with the lowest median miss over all folds wins (ties: the smaller). When the last
    candidate wins, larger ones (:data:`_CV_STEP` times each) are tried while the miss still falls,
    up to :data:`_CV_MAX_SMOOTHING`. The guard is not involved: this picks how closely the field
    should follow its pairs. The guard's ladder then starts here (:func:`ladder_from`), so it
    can raise the smoothing only from a choice below 100; from 100 up, a field the guard refuses
    is softened or refused. A candidate that cannot be fitted on a fold (too few or collinear
    pairs) misses by infinity; when every candidate does, the answer is the first, 0.

    :param rho: the length scale of the fit (default: median nearest-neighbour spacing).
    """
    src = np.asarray(src_xy, dtype=float)
    dst = np.asarray(dst_xy, dtype=float)
    n = len(src)
    if n < _CV_FOLDS:
        return _CV_SMOOTHINGS[0]
    scale = float(rho) if rho else median_nn_spacing(src)
    pick = np.random.default_rng(_CV_SEED).permutation(n)[:_CV_MAX_PAIRS]
    srcn = (src[pick] - src[pick].mean(0)) / scale
    dispn = (dst[pick] - src[pick]) / scale
    fold = np.arange(len(pick)) % _CV_FOLDS

    def held_out_miss(s: float) -> float:
        misses = []
        for f in range(_CV_FOLDS):
            train, test = fold != f, fold == f
            try:
                rbf = RBFInterpolator(
                    srcn[train], dispn[train], kernel="thin_plate_spline", smoothing=s
                )
            except (np.linalg.LinAlgError, ValueError):
                return np.inf
            misses.append(np.linalg.norm(rbf(srcn[test]) - dispn[test], axis=1))
        return float(np.median(np.concatenate(misses)))

    best, best_miss = _CV_SMOOTHINGS[0], np.inf
    for s in _CV_SMOOTHINGS:
        miss = held_out_miss(s)
        if miss < best_miss:
            best, best_miss = s, miss
    s = _CV_SMOOTHINGS[-1]
    while best == s and s * _CV_STEP <= _CV_MAX_SMOOTHING:
        s *= _CV_STEP
        miss = held_out_miss(s)
        if miss < best_miss:
            best, best_miss = s, miss
    return float(best)


def ladder_from(smoothing: float, ladder: Sequence[float] = _DEFAULT_SMOOTHINGS) -> tuple:
    """The rungs of ``ladder`` at or above ``smoothing``; ``(smoothing,)`` when none is."""
    return tuple(s for s in ladder if s >= smoothing) or (float(smoothing),)


def fit_guarded_warp(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    rho: float | None = None,
    eps: float = 0.05,
    omega_max: float = 1.0,
    grid_n: int = 48,
    pad: float = 0.1,
    smoothings: Sequence[float] = _DEFAULT_SMOOTHINGS,
    src_tan: np.ndarray | None = None,
    dst_tan: np.ndarray | None = None,
    tangent_weight: float = 0.0,
    tangent_step: float = 0.2,
    tangent_min_xy: float = 0.2,
    soften: bool = False,
    exact: np.ndarray | None = None,
) -> GuardedWarp:
    """
    Fit a foldover/vorticity-guarded TPS warp mapping ``src_xy`` onto ``dst_xy``.

    The fit is done in **ρ-normalised, centred coordinates** (divide by ρ, the
    correspondence spacing). This is essential: in raw coordinates (which may be
    ~10⁵ Å) the thin-plate-spline kernel is enormous and the ``smoothing``
    parameter is negligible, so the regularisation ladder does nothing. Working
    in ρ units makes smoothing meaningful. det J / curl are scale-invariant, so
    the certificate computed on the normalised grid is valid for the real map.

    :param src_xy: ``[m, 2]`` source (moving) correspondence points.
    :param dst_xy: ``[m, 2]`` destination (reference) correspondence points.
    :param rho: correspondence length scale for normalisation (default: median
        nearest-neighbour spacing of ``src_xy``).
    :param eps: det J floor (diffeomorphism invariant).
    :param omega_max: vorticity bound (diffeomorphism invariant).
    :param grid_n: grid resolution for sampling the field's diagnostics.
    :param pad: bounding-box padding fraction for the diagnostic grid.
    :param smoothings: ascending smoothing ladder (ρ-normalised); first safe wins.
    :param src_tan / dst_tan: ``[m, 2]`` in-plane tangents of the matched moving / reference
        stubs (same order as ``src_xy`` / ``dst_xy``) for the optional tangent-continuity term.
        ``None`` disables it.
    :param tangent_weight: strength of the tangent pull (``0`` = off; ~``0.5`` = gentle). Soft,
        so it never forces a whirlpool past the guard nor fully erases a kink.
    :param tangent_step: tangent-step length as a fraction of ρ (the Jacobian lever; ~``0.2``).
    :param tangent_min_xy: minimum in-plane tangent magnitude to use a pair (skips near-vertical
        stubs, whose in-plane direction is unreliable).
    :param soften: when no rung of the ladder passes, try to pass by following only the pairs
        that break the field less closely (:func:`_soften_locally`). A field that passes on the
        ladder is returned as without it.
    :param exact: ``[m]`` booleans: the points the field passes through exactly on every rung
        (smoothing 0 on them, the rung's on the rest), such as the image fill's pins at the
        joins. ``None``: every point takes the rung's smoothing. Not with ``soften``, which
        would smooth them again.
    :return: a ``GuardedWarp``. ``accepted=False`` means no safe field was found
        within the (capped) ladder and the warp must not be applied.
    """
    src = np.asarray(src_xy, dtype=float)
    dst = np.asarray(dst_xy, dtype=float)
    # Thin-plate-spline in 2-D needs >= 3 non-degenerate points; below that a
    # warp is not identifiable — fall back to identity (trivially safe).
    if len(src) < 4:
        return _identity_warp()

    scale = float(rho) if rho else median_nn_spacing(src)
    center = src.mean(0)
    srcn = (src - center) / scale
    dstn = (dst - center) / scale
    dispn = dstn - srcn

    # Optional tangent-continuity term: extra correspondences (fit only — they do not enter
    # the diagnostic grid or the query) that pull reliable in-plane tangents toward continuity.
    fit_srcn, fit_dispn = srcn, dispn
    aug_src, aug_disp, aug_owner = _tangent_augment(
        srcn, dstn, src_tan, dst_tan, tangent_weight, tangent_step, tangent_min_xy
    )
    if len(aug_src):
        fit_srcn = np.vstack([srcn, aug_src])
        fit_dispn = np.vstack([dispn, aug_disp])

    # Diagnostic grid over the padded (normalised) source bounding box (original points only).
    grid_pts, dx, dy, _, _ = padded_grid(srcn.min(0), srcn.max(0), grid_n, pad)
    mesh_pts = _mesh_check_points(fit_srcn)
    check = (grid_pts, dx, dy, grid_n, mesh_pts)

    held = None  # per fitted point (tangent extras are never held)
    if exact is not None:
        exact = np.asarray(exact, bool)
        if exact.shape != (len(srcn),):
            raise ValueError(f"exact has shape {exact.shape}, not one flag per point ({len(srcn)})")
    if exact is not None and exact.any():
        if soften:
            raise ValueError("exact points cannot be softened: pass exact or soften, not both")
        held = np.r_[exact, np.zeros(len(fit_srcn) - len(srcn), bool)]
    last: GuardedWarp | None = None
    for s in smoothings:
        # Degenerate correspondences (≥4 points but ~collinear / duplicated) make the
        # TPS system singular. A higher smoothing adds diagonal regularisation and may
        # resolve it, so skip to the next rung rather than crashing; if every rung is
        # singular the warp is not identifiable -> identity (trivially safe).
        try:
            rbf = RBFInterpolator(
                fit_srcn,
                fit_dispn,
                kernel="thin_plate_spline",
                smoothing=s if held is None else np.where(held, 0.0, s),
            )
        except np.linalg.LinAlgError:
            continue
        cert = _certify(rbf, *check, eps, omega_max)
        last = GuardedWarp(
            certificate=cert,
            smoothing=float(s),
            accepted=cert.passed,
            _rbf=rbf,
            _center=center,
            _scale=scale,
        )
        if cert.passed:
            return last
    if soften and last is not None and last.smoothing == float(smoothings[-1]) > 0:
        owner = np.concatenate([np.arange(len(srcn)), aug_owner])
        soft = _soften_locally(
            srcn,
            dispn,
            fit_srcn,
            fit_dispn,
            owner,
            last.smoothing,
            last._rbf,
            check,
            eps,
            omega_max,
        )
        if soft is not None:
            rbf, cert, n_soft = soft
            return GuardedWarp(cert, last.smoothing, True, rbf, center, scale, softened=n_soft)
    return last if last is not None else _identity_warp()
