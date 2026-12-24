# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Microtubule end matching across a section gap: a search matcher and a join decision.

Two matchers, for two jobs:

* :func:`match_sections` — the **search matcher**, used while the alignment is still being
  found (warp bootstrap, rotation search, seed scoring). An *enhanced Hungarian* assignment
  with ρ-normalised distance gates (clamped to physical bounds), a sign-agnostic direction
  term ``1 - |cos Δθ|``, a fold-back gate, and outlier/duplicate rejection *before* any warp
  (clustered or duplicate correspondences were the Amira whirlpool trigger). Its one-to-one
  assignment pairs as many ends as the gates allow, which suits a search: more pairs, a
  better-supported warp.

* :func:`decide_joins` — the **join decision**, used once the alignment is set. Pairing as
  many ends as possible is wrong here: many ends near a face are real microtubule ends with
  no partner. It scores every candidate pair with a likelihood ratio from a two-component
  mixture (*same microtubule* vs *unrelated end nearby*), fitted per interface by soft
  expectation-maximisation, so no threshold is tuned to one dataset. A pair is joined only
  when the model prefers *same microtubule*. The model:

  - offset: a heavy-tailed (Student-t) 2D spread that grows with the two tips' distance from
    the face, with more slack *along* the microtubule than *sideways* (tips over- or
    under-extend along the fibre; the sideways offset is alignment error). The ratio is
    learned per interface, clipped to 1–4;
  - depth slope: a microtubule tilted against the section normal, whose tips sit below the
    two faces, travels ``tan(tilt) × depth`` in-plane between them (``depth``: the two tips'
    summed distance from their faces), so its partner is expected further along its
    direction of travel. The offset is measured against a fraction of that distance, fitted
    per interface (0–1) from the pairs the model takes for joins. The fraction stays 0
    unless the fit is precise and its evidence is spread over the equivalent of at least 20
    pairs;
  - neighbours: each offset is measured against the mean offset of the neighbouring ends'
    likely partners, so a shared local residual shift does not count against a pair;
  - angle: a half-normal on the 3D angle between the two travel directions;
  - continuation prior: the chance that an end continues at all, per face-distance bin,
    learned with a Beta prior (a tip 80 nm below the face rarely continues);
  - background: the local density of candidate ends and their angle histogram.

Both return a :class:`MatchResult`, a named tuple ``(matches, ref_xy, mov_xy, confidence,
id_pairs)`` with a confidence record (match fraction, mean cost, shift coherence) for the QC gate.
"""

from dataclasses import asdict, dataclass
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment

from pandorica.stitch.matching.mt_transform import (
    fit_rigid_transform_2d,
)
from pandorica.stitch.matching.mt_endpoints import FaceEnds
from pandorica.stitch.transform.solver import rotation_matrix

# A k-d tree finds the candidates within a gate; the radius is widened by this fraction so a
# pair whose distance equals the gate up to rounding is still a candidate. The gate itself is
# then decided by the same arithmetic as the one-pair-at-a-time code it replaced.
_GATE_SLACK = 1e-9


def _vmf_direction_cost(d1: np.ndarray, d2: np.ndarray) -> float:
    """
    von Mises-Fisher-style direction cost for two (in-plane) tangents.

    Returns ``1 - |cos Δθ|`` in ``[0, 1]``: 0 when (anti-)parallel, 1 when
    perpendicular. Sign-agnostic because MT polarity is not meaningful here.
    """
    a, b = d1[:2], d2[:2]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    cos_a = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
    return 1.0 - abs(cos_a)


def _inplane_cos_rows(a: np.ndarray, b: np.ndarray):
    """Row-wise in-plane cosine of two ``[k, >=2]`` direction arrays, and both lengths.

    The same arithmetic as :func:`_vmf_direction_cost` per row (a 2-vector's length as
    ``sqrt(x² + y²)`` and its dot product as ``(a * b).sum``, which equal ``np.linalg.norm``
    and ``np.dot`` exactly). Rows with a zero length give ``nan`` cosines.
    """
    a, b = a[:, :2], b[:, :2]
    na, nb = np.sqrt((a * a).sum(1)), np.sqrt((b * b).sum(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = np.clip((a * b).sum(1) / (na * nb), -1.0, 1.0)
    return cos, na, nb


def _pairs_within(ref_xy: np.ndarray, mov_xy: np.ndarray, radius: float):
    """Index arrays ``(i, j)`` of every ref/mov pair closer than ``radius`` (slightly widened).

    A superset of the pairs within ``radius``: callers decide the gate with their own
    arithmetic. Pairs come in row-major order (``i`` ascending, then ``j`` ascending).
    """
    if not len(ref_xy) or not len(mov_xy) or radius <= 0.0:
        return np.empty(0, np.intp), np.empty(0, np.intp)
    near = cKDTree(mov_xy).query_ball_point(ref_xy, r=radius * (1.0 + _GATE_SLACK))
    i = np.repeat(np.arange(len(ref_xy)), [len(js) for js in near])
    j = np.concatenate([np.sort(np.asarray(js, np.intp)) for js in near]) if len(i) else i
    return i.astype(np.intp), j.astype(np.intp)


# Two ends further apart than the width of a microtubule (25 nm) can be two microtubules side by
# side, however sparse the face; nearer, they are one traced twice.
_DUP_MAX_A = 250.0


def dedupe_endpoints(ends: FaceEnds, rho: float, dup_frac: float = 0.1) -> FaceEnds:
    """
    Greedily drop near-coincident endpoints (within ``dup_frac * rho``, at most
    :data:`_DUP_MAX_A`).

    Clustered/duplicate landmarks are the whirlpool trigger; removing them up
    front is W1's cheapest, highest-value step. The ends are taken in order; an end is
    kept when every end kept before it lies further than that away.
    """
    if not len(ends):
        return ends
    thresh = min(dup_frac * rho, _DUP_MAX_A)
    xy = ends.xy
    near = cKDTree(xy).query_ball_point(xy, r=thresh * (1.0 + _GATE_SLACK))
    kept = np.zeros(len(ends), dtype=bool)
    for i, js in enumerate(near):
        earlier = [j for j in js if j < i and kept[j]]
        if earlier:
            d = xy[i] - xy[earlier]
            if not (np.sqrt((d * d).sum(1)) > thresh).all():
                continue
        kept[i] = True
    return ends.take(np.flatnonzero(kept))


def _resolve_max_dist(
    rho: float,
    max_dist_rho: float,
    min_dist_A: float,
    max_dist_A: float,
) -> float:
    """Compute the effective XY distance gate in physical units (Å).

    ``rho`` is the median nearest-neighbour spacing of endpoints, in Å. The
    raw ρ-scaled gate ``max_dist_rho * rho`` adapts to local density but is
    unbounded; in dense bundles it can land within neighbour-confusion
    territory, and in sparse regions it can grow to physically impossible
    values (a microtubule does not continue micrometres laterally between
    serial sections). The clamp ``[min_dist_A, max_dist_A]`` keeps the gate
    within physically plausible MT-continuation distances regardless of
    local density.
    """
    return float(np.clip(max_dist_rho * rho, min_dist_A, max_dist_A))


def _cost_matrix(
    ref: FaceEnds,
    mov: FaceEnds,
    rho,
    max_dist,
    max_angle_deg,
    w_dist,
    sign_min_xy=0.2,
    sign_min_cos=0.0,
):
    """Pairwise cost; np.inf where the distance/angle/orientation gates are exceeded.

    ``max_dist`` is in the same units as the endpoint positions (Å in the
    pipeline). Resolve it via :func:`_resolve_max_dist` before calling.

    The ``max_angle_deg`` gate is sign-agnostic (``|cos|``), so it accepts a
    fold-back (anti-parallel) pair as "aligned". A continuous fiber does not reverse
    direction across the gap, so the additional ORIENTATION gate rejects pairs whose
    signed in-plane cosine is below ``sign_min_cos`` when both tangents are reliable
    (in-plane magnitude ≥ ``sign_min_xy``). Near-vertical pairs (unreliable in-plane
    sign) are exempt. Set ``sign_min_cos`` very negative to disable.

    Only pairs within ``max_dist`` are scored (found with a k-d tree); the rest stay
    ``inf``.
    """
    cost = np.full((len(ref), len(mov)), np.inf)
    if max_dist <= 0.0:
        return cost
    i, j = _pairs_within(ref.xy, mov.xy, max_dist)
    v = ref.xy[i] - mov.xy[j]
    d = np.sqrt((v * v).sum(1))
    cos, na, nb = _inplane_cos_rows(ref.dir[i], mov.dir[j])
    dir_cost = np.where((na < 1e-8) | (nb < 1e-8), 0.0, 1.0 - np.abs(cos))
    reliable = (na >= sign_min_xy) & (nb >= sign_min_xy)
    angle_gate = 1.0 - np.cos(np.deg2rad(max_angle_deg))
    ok = (d <= max_dist) & (dir_cost <= angle_gate) & ~(reliable & (cos < sign_min_cos))
    cost[i[ok], j[ok]] = w_dist * (d[ok] / max_dist) + (1.0 - w_dist) * dir_cost[ok]
    return cost


def _assign(cost) -> list[tuple[int, int, float]]:
    """Hungarian one-to-one assignment, keeping only finite-cost pairs."""
    finite = cost[np.isfinite(cost)]
    if finite.size == 0:
        return []
    big = finite.max() * 10 + 100
    filled = np.where(np.isfinite(cost), cost, big)
    row, col = linear_sum_assignment(filled)
    return [
        (int(r), int(c), float(cost[r, c]))
        for r, c in zip(row, col, strict=True)
        if np.isfinite(cost[r, c])
    ]


def _segments_cross_2d(p1, p2, q1, q2) -> bool:
    """True iff open segments p1p2 and q1q2 properly cross in 2D.

    Used by the uncrosser to spot the "rung swap": two close MT stubs whose
    Hungarian assignment is the X-cross rather than the parallel pairing.
    """

    def _orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1 = _orient(p1, p2, q1)
    o2 = _orient(p1, p2, q2)
    o3 = _orient(q1, q2, p1)
    o4 = _orient(q1, q2, p2)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def _pair_direction_cost(r_dir, m_dir) -> float:
    """Plain ``1 - |cos Δθ|`` between two 2D tangents (0 = best, 1 = worst).

    Same metric the matcher already uses; reused here at the per-pair level.
    """
    return _vmf_direction_cost(np.asarray(r_dir), np.asarray(m_dir))


def uncross_pairs(matches, ref, mov, rho, neighbour_rho=2.0, dir_veto_margin=0.2):
    """
    Locally uncross X-crossed Hungarian pairs, geometry-first.

    Hungarian minimises *total* cost; near-coincident pairs can come out crossed
    (A↔B', B↔A') because the swap raises the sum elsewhere. This pass examines each
    pair against close neighbours (within ``neighbour_rho * rho``), checks whether
    their connecting segments cross in XY, and if so **uncrosses by default** — a
    detected X-cross is the rung-swap pathology unless the matched tangents *clearly*
    prefer the crossed pairing. The earlier version swapped only when the
    direction-only cost strictly improved, which never fired for the common case of
    **parallel** stubs (direction can't tell crossed from uncrossed), so those
    crossings survived to be discarded downstream. We now swap whenever the swap's
    direction cost is within ``dir_veto_margin`` of the current — i.e. uncross unless
    direction *vetoes* it (a genuine crossing, where the crossed pairing is clearly
    better by tangent). Distance is still not used as the score (it was Hungarian's
    fooled tiebreaker); the geometry signal is the *crossing itself*.

    :param matches: list of ``(ref_idx, mov_idx, cost)`` from Hungarian, indexing
        the deduped ends ``ref`` / ``mov``.
    :param ref / mov: the deduped ends.
    :param rho: median endpoint NN spacing.
    :param neighbour_rho: search radius in ρ for cross checks.
    :param dir_veto_margin: how much *worse* (in direction cost) the uncrossed
        pairing may be and still be taken. ``0`` reproduces the old strict rule;
        larger uncrosses parallel rung-swaps that direction alone cannot resolve.
    :return: an uncrossed match list (same length, indices possibly reassigned).
    """
    if len(matches) < 2:
        return list(matches)

    out = [list(m) for m in matches]
    radius = neighbour_rho * rho
    radius2 = radius * radius
    # The reference end of a pair never changes (a swap trades moving ends), so the pairs
    # whose reference ends lie within the radius of each other are known up front: the scan
    # below visits only those, in the same order as a scan over every later pair. The squared
    # distance uses array squares (x * x), which are exactly rounded and the same on every
    # platform; 1.11.0 took scalar powers through the C library's pow, which on macOS is one
    # unit in the last place off for about 1 value in 800. Only a pair that close to the
    # radius can be decided differently from 1.11.0.
    ref_rows = np.array([m[0] for m in out], dtype=np.intp)
    pxy = ref.xy[ref_rows]
    near = cKDTree(pxy).query_ball_point(pxy, r=radius * (1.0 + _GATE_SLACK))
    later = []
    for i, js in enumerate(near):
        js = np.sort(np.asarray(js, np.intp))
        js = js[js > i]
        d = pxy[js] - pxy[i]
        later.append(js[~((d[:, 0] ** 2 + d[:, 1] ** 2) > radius2)])
    changed = True
    iters = 0
    # Bounded iteration: a single swap can unlock its neighbours, but the
    # process is monotone in direction-cost so it converges quickly. Two passes
    # are enough on real data; cap at four to be defensive.
    while changed and iters < 4:
        changed = False
        iters += 1
        for i in range(len(out)):
            ri, mi, _ = out[i]
            p_r = ref.pos[ri, :2]
            p_m = mov.pos[mi, :2]
            for j in later[i]:
                rj, mj, _ = out[j]
                q_r = ref.pos[rj, :2]
                q_m = mov.pos[mj, :2]
                if not _segments_cross_2d(p_r, p_m, q_r, q_m):
                    continue
                # Direction-only cost of the two configurations.
                cur = _pair_direction_cost(ref.dir[ri], mov.dir[mi]) + _pair_direction_cost(
                    ref.dir[rj], mov.dir[mj]
                )
                swp = _pair_direction_cost(ref.dir[ri], mov.dir[mj]) + _pair_direction_cost(
                    ref.dir[rj], mov.dir[mi]
                )
                # Uncross by default: take the swap unless the tangents clearly
                # prefer staying crossed (a genuine crossing) by > dir_veto_margin.
                if swp < cur + dir_veto_margin:
                    out[i][1], out[j][1] = mj, mi
                    # Costs become stale after swap — recompute from the
                    # matcher's full distance + direction metric so callers
                    # see a coherent number. Mirror ``_cost_matrix``.
                    out[i][2] = _swap_cost(ref, ri, mov, mj, rho)
                    out[j][2] = _swap_cost(ref, rj, mov, mi, rho)
                    # Pair i now holds mj: read its moving tip again, or a later swap of
                    # pair i in this pass would hand out the tip it has already given away.
                    mi = out[i][1]
                    p_m = mov.pos[mi, :2]
                    changed = True
    return [tuple(m) for m in out]


def _swap_cost(ref: FaceEnds, r: int, mov: FaceEnds, m: int, rho):
    """Distance+direction cost for the pair of ``ref`` row ``r`` and ``mov`` row ``m``, in
    the same units the cost matrix uses (without the gate). Used to refresh costs after an
    uncross swap; does not affect outlier rejection (which uses the rigid residual).
    """
    d = float(np.linalg.norm(ref.pos[r, :2] - mov.pos[m, :2]))
    dir_c = _pair_direction_cost(ref.dir[r], mov.dir[m])
    # Match the default weighting in ``_cost_matrix`` (w_dist=0.7) at the
    # nominal max_dist; this is a sanity number, not a gate.
    return 0.7 * (d / (5.0 * rho)) + 0.3 * dir_c


def filter_pair_smoothness(
    matches,
    ref,
    mov,
    *,
    rho: float = 1.0,
    max_tangent_deg: float = 30.0,
    max_chord_tangent_deg: float = 45.0,
    chord_check_rho: float = 0.5,
    min_xy: float = 0.2,
):
    """
    Drop pairs that would join their MTs at an implausible angle.

    Two XY-plane gates (both must pass, both sign-agnostic):

    * **tangent ↔ tangent** — ``|cos Δθ_tt| ≥ cos(max_tangent_deg)``. Two
      stubs whose local tangents disagree are not the same fiber.

    * **chord ↔ tangent** — the chord ``mov_pos − ref_pos`` (the line we'd
      actually draw to connect the two endpoints) must also lie along the
      natural continuation of each stub: ``|cos Δ_chord| ≥
      cos(max_chord_tangent_deg)`` against both tangents. This catches the
      sideways-offset failure mode that tangent-tangent alone misses — two
      stubs with **parallel** tangents but at different lateral positions
      have a chord that is **perpendicular** to those tangents, requiring a
      sharp lateral jump to chain. The chord threshold is intentionally
      *looser* than tangent-tangent so genuinely curved MTs survive (the
      chord deviates from each local tangent by the curvature accumulated
      between the two stubs' sampling windows).

    The chord check is only applied when the chord is at least
    ``chord_check_rho * rho`` long. Short chords (near-coincident stubs after
    coarse alignment, or genuine same-MT continuations across a thin cut) have
    a chord *direction* that is dominated by tracing noise — applying an
    angular gate there would drop legitimate matches. The matcher's distance
    gate already trusts those pairs as close enough; tangent-tangent is the
    only signal we add at that scale.

    Near-vertical pairs — both XY-tangents below ``min_xy`` — are skipped:
    the in-plane signal is too noisy to give a verdict, and the matcher's
    cost gate is the only available judge in that regime.

    :param matches: list of ``(ref_idx, mov_idx, cost)``.
    :param ref / mov: the deduped ends.
    :param rho: median NN spacing of the boundary endpoints (sets the chord
        length unit).
    :param max_tangent_deg: max acceptable angle between matched XY tangents.
    :param max_chord_tangent_deg: max acceptable angle between the chord and
        *either* tangent. Higher = more MT curvature allowed.
    :param chord_check_rho: minimum chord length, in ρ, for the chord–tangent
        gate to be applied. Below this the chord is treated as noise-dominated
        and the chord check is skipped.
    :param min_xy: minimum XY-tangent magnitude on *both* sides for either
        verdict to be considered reliable.
    :return: filtered list of matches.
    """
    if not matches:
        return list(matches)
    cos_max_tt = float(np.cos(np.deg2rad(max_tangent_deg)))
    cos_max_ct = float(np.cos(np.deg2rad(max_chord_tangent_deg)))
    chord_check_thresh = float(chord_check_rho) * float(rho)
    r = np.array([m[0] for m in matches], dtype=np.intp)
    c = np.array([m[1] for m in matches], dtype=np.intp)
    rd, md = ref.dir[r, :2], mov.dir[c, :2]
    cos_tt, nr, nm = _inplane_cos_rows(rd, md)
    # Near-vertical on at least one side: both verdicts are uninformative; trust
    # Hungarian's cost gate.
    vertical = (nr < min_xy) | (nm < min_xy)
    # Chord direction (XY): mov endpoint relative to ref endpoint.
    chord = mov.pos[c, :2] - ref.pos[r, :2]
    chord_norm = np.sqrt((chord * chord).sum(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_cr = np.abs((chord * rd).sum(1)) / (chord_norm * nr)
        cos_cm = np.abs((chord * md).sum(1)) / (chord_norm * nm)
    # Short chord: direction is noise-dominated. Trust the matcher's distance gate and the
    # tangent ↔ tangent check.
    short = chord_norm < chord_check_thresh
    keep = vertical | (
        (np.abs(cos_tt) >= cos_max_tt) & (short | ((cos_cr >= cos_max_ct) & (cos_cm >= cos_max_ct)))
    )
    return [m for m, k in zip(matches, keep, strict=True) if k]


def reject_outliers(ref_xy, mov_xy, rho, max_resid_rho=2.0, iters=2):
    """
    Robust geometric outlier rejection via the rigid-fit residual.

    Fits a rigid transform, drops matches whose residual exceeds
    ``max_resid_rho * rho``, and refits. Returns a boolean keep-mask.
    """
    keep = np.ones(len(ref_xy), dtype=bool)
    if len(ref_xy) < 3:
        return keep
    thresh = max_resid_rho * rho
    for _ in range(iters):
        if keep.sum() < 3:
            break
        a, tx, ty, sc = fit_rigid_transform_2d(ref_xy[keep], mov_xy[keep])
        pred = sc * (mov_xy @ rotation_matrix(a).T) + (tx, ty)
        resid = np.linalg.norm(pred - ref_xy, axis=1)
        new_keep = resid <= thresh
        if new_keep.sum() == keep.sum() and np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return keep


def _confidence(ref_xy, mov_xy, costs, n_ref, n_mov, rho) -> dict:
    """Confidence signals for the QC gate (all cheap, threshold downstream)."""
    n = len(ref_xy)
    denom = max(1, min(n_ref, n_mov))
    shifts = ref_xy - mov_xy
    incoherence = float(np.linalg.norm(np.std(shifts, axis=0)) / rho) if n > 1 else np.inf
    return {
        "n_matches": int(n),
        "match_fraction": float(n / denom),
        "mean_cost": float(np.mean(costs)) if n else np.inf,
        "shift_incoherence_rho": incoherence,
    }


def match_sections(
    ref_endpoints: FaceEnds,
    mov_endpoints: FaceEnds,
    rho: float,
    max_dist_rho: float = 5.0,
    min_dist_A: float = 500.0,
    max_dist_A: float = 2500.0,
    max_angle_deg: float = 30.0,
    w_dist: float = 0.7,
    sign_min_xy: float = 0.2,
    sign_min_cos: float = 0.0,
    dup_frac: float = 0.1,
    max_resid_rho: float = 2.0,
    uncross_neighbour_rho: float = 2.0,
    uncross_dir_veto_margin: float = 0.2,
    smoothness_max_tangent_deg: float = 45.0,
    smoothness_max_chord_tangent_deg: float = 60.0,
    smoothness_chord_check_rho: float = 1.0,
    smoothness_min_xy: float = 0.2,
):
    """
    Match two boundary-endpoint sets with ρ-scaled gates, vMF direction, and W1.

    Pipeline inside this function::

        dedupe → Hungarian → uncross (rung swap) → per-pair smoothness gate
               → rigid-residual outlier rejection

    Uncross and smoothness sit *before* outlier rejection on purpose: they fix wrong
    correspondences before the rigid fit sees them. These matches drive the alignment
    (warp search, rotation search, seed scoring); which ends are joined is decided by
    :func:`decide_joins`.

    :param ref_endpoints / mov_endpoints: the ends of the two faces (see
        :func:`mt_endpoints.face_endpoints`).
    :param rho: median NN spacing of the section (length unit for all gates).
    :param max_dist_rho: ρ-scaled XY distance gate. The *effective* gate is
        ``clip(max_dist_rho * rho, min_dist_A, max_dist_A)`` — pure
        ρ-scaling can be physically unreasonable both in very dense bundles
        (loose, neighbour-confusion territory) and very sparse regions
        (micrometres of lateral drift between sections, impossible). The
        clamp bounds it to plausible MT-continuation distances.
    :param min_dist_A: physical floor for the distance gate, in Å. Default
        500 Å (50 nm, ≈ 2 MT diameters) — comfortable margin for tracing
        noise + warp residual in dense data.
    :param max_dist_A: physical ceiling for the distance gate, in Å. Default
        2500 Å (250 nm, ≈ 10 MT diameters) — a real same-MT continuation
        should land within this even if warp residual is sizeable.
    :param max_angle_deg: max tangent angle difference (sign-agnostic).
    :param w_dist: weight of the distance term vs the direction term.
    :param sign_min_xy: minimum in-plane tangent magnitude (both sides) for the
        orientation gate to apply — near-vertical stubs have no reliable in-plane sign.
    :param sign_min_cos: reject a pair whose signed in-plane cosine is below this
        (a fold-back: anti-parallel tangents, two different MTs). ``0`` rejects the
        anti-parallel half; set very negative to disable the orientation gate.
    :param dup_frac: dedupe radius as a fraction of ρ (at most :data:`_DUP_MAX_A`).
    :param max_resid_rho: outlier residual gate, in ρ.
    :param uncross_neighbour_rho: local radius (ρ) for the X-cross check.
    :param uncross_dir_veto_margin: uncross a detected X-cross unless the tangents
        prefer the crossed pairing by more than this (resolves parallel rung-swaps).
    :param smoothness_max_tangent_deg: per-pair tangent-vs-tangent gate (deg).
    :param smoothness_max_chord_tangent_deg: per-pair chord-vs-tangent gate
        (deg). Higher = more MT curvature allowed across the cut. The default
        (60°) is looser than the tangent-vs-tangent gate (45°) so genuinely
        bending MTs survive while sideways-offset misjoins are still rejected.
    :param smoothness_chord_check_rho: minimum chord length (in ρ) for the
        chord–tangent gate to fire. Short chords are noise-dominated and only
        the tangent–tangent gate applies.
    :param smoothness_min_xy: minimum XY-tangent magnitude for the smoothness
        verdict to be considered reliable (near-vertical pairs are skipped).
    :return: a :class:`MatchResult`. Its ``matches`` index the *deduplicated* ends; its
        ``id_pairs`` carry the same pairs by microtubule id, for the chain building.
    """
    ref = dedupe_endpoints(ref_endpoints, rho, dup_frac)
    mov = dedupe_endpoints(mov_endpoints, rho, dup_frac)
    if len(ref) == 0 or len(mov) == 0:
        return _result([], ref, mov, rho)

    max_dist = _resolve_max_dist(rho, max_dist_rho, min_dist_A, max_dist_A)
    cost = _cost_matrix(
        ref,
        mov,
        rho,
        max_dist,
        max_angle_deg,
        w_dist,
        sign_min_xy=sign_min_xy,
        sign_min_cos=sign_min_cos,
    )
    matches = _assign(cost)
    if not matches:
        return _result([], ref, mov, rho)

    matches = uncross_pairs(
        matches,
        ref,
        mov,
        rho,
        neighbour_rho=uncross_neighbour_rho,
        dir_veto_margin=uncross_dir_veto_margin,
    )
    matches = filter_pair_smoothness(
        matches,
        ref,
        mov,
        rho=rho,
        max_tangent_deg=smoothness_max_tangent_deg,
        max_chord_tangent_deg=smoothness_max_chord_tangent_deg,
        chord_check_rho=smoothness_chord_check_rho,
        min_xy=smoothness_min_xy,
    )
    if matches:
        ref_xy = ref.xy[[r for r, _, _ in matches]]
        mov_xy = mov.xy[[c for _, c, _ in matches]]
        keep = reject_outliers(ref_xy, mov_xy, rho, max_resid_rho)
        matches = [m for m, k in zip(matches, keep, strict=True) if k]
    return _result(matches, ref, mov, rho)


class MatchResult(NamedTuple):
    """What :func:`match_sections` and :func:`decide_joins` return.

    :param matches: ``(ref_row, mov_row, cost)`` into the deduplicated ends.
    :param ref_xy / mov_xy: ``[m, 2]`` positions of the matched ends, row for row.
    :param confidence: the interface's match statistics (``match_fraction``, ``n_matches``, ...).
    :param id_pairs: ``(ref_mt_id, mov_mt_id, cost)``, the same pairs by microtubule id.
    """

    matches: list[tuple[int, int, float]]
    ref_xy: np.ndarray
    mov_xy: np.ndarray
    confidence: dict
    id_pairs: list[tuple[int, int, float]]


@dataclass(frozen=True)
class MatchSettings:
    """The settings of :func:`match_sections`, carried as one object through the pipeline.

    The defaults are those of :func:`match_sections`, where each setting is described. A
    misspelt setting fails when the object is made, not deep inside a run.
    """

    max_dist_rho: float = 5.0
    min_dist_A: float = 500.0
    max_dist_A: float = 2500.0
    max_angle_deg: float = 30.0
    w_dist: float = 0.7
    sign_min_xy: float = 0.2
    sign_min_cos: float = 0.0
    dup_frac: float = 0.1
    max_resid_rho: float = 2.0
    uncross_neighbour_rho: float = 2.0
    uncross_dir_veto_margin: float = 0.2
    smoothness_max_tangent_deg: float = 45.0
    smoothness_max_chord_tangent_deg: float = 60.0
    smoothness_chord_check_rho: float = 1.0
    smoothness_min_xy: float = 0.2

    def match(self, ref: FaceEnds, mov: FaceEnds, rho: float) -> MatchResult:
        """:func:`match_sections` with these settings."""
        return match_sections(ref, mov, rho, **asdict(self))


def _result(matches, ref, mov, rho) -> MatchResult:
    """The :class:`MatchResult` of ``matches``, indices into ``ref`` / ``mov``."""
    rows = np.array([r for r, _, _ in matches], dtype=np.intp)
    cols = np.array([c for _, c, _ in matches], dtype=np.intp)
    ref_xy = ref.xy[rows].reshape(-1, 2)
    mov_xy = mov.xy[cols].reshape(-1, 2)
    costs = [c for _, _, c in matches]
    conf = _confidence(ref_xy, mov_xy, costs, len(ref), len(mov), rho)
    id_pairs = [
        (int(a), int(b), float(c_))
        for a, b, (_, _, c_) in zip(ref.ids[rows], mov.ids[cols], matches, strict=True)
    ]
    return MatchResult(list(matches), ref_xy, mov_xy, conf, id_pairs)


# --------------------------------------------------------------------------------------------
# Join decision: a two-component mixture over candidate pairs (same microtubule vs unrelated).
# Lengths are in Å: they describe microtubule geometry, not the sampling.
# --------------------------------------------------------------------------------------------
# Face-distance bins of the continuation prior, given by their lower edges in Å (the last is
# open-ended), and the prior chance that an end in each bin continues across the gap. The
# prior counts as this many ends per bin (a Beta prior), so a bin with few ends stays near its
# prior and a well-populated bin follows the data.
_FACE_BINS_A = (0.0, 150.0, 300.0, 500.0, 750.0)
_PRIOR_CONTINUE = (0.8, 0.75, 0.15, 0.05, 0.05)
_PRIOR_WEIGHT = 20.0
# Depth bins (sum of both tips' face distances; lower edges in Å, the last open-ended) for
# fitting how the offset spread grows with depth.
_DEPTH_BINS_A = (0.0, 150.0, 300.0, 600.0, 1000.0)
_T_DOF = 4.0  # Student-t degrees of freedom of the offset (heavy tails)
_EM_ITERATIONS = 15
_ANGLE_BINS = 12  # background angle histogram
_MIN_INPLANE = 0.25  # mean in-plane direction shorter than this: no "along" axis
_ALONG_START, _ALONG_BOUNDS = 2.0, (1.0, 4.0)
_NEIGHBOUR_START = 2  # EM iteration from which the neighbour shift is used
# The neighbourhood's width and shrink (a pseudo-count pulling the neighbour shift towards zero)
# are chosen, at _NEIGHBOUR_START, as the pair that predicts each candidate's offset best from
# the other ends' (leave one out), over these widths (in spacings) and shrinks.
_NEIGHBOUR_WIDTHS_RHO = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
_NEIGHBOUR_SHRINKS = (0.5, 1.0, 2.0, 4.0, 8.0)
# Depth slope. A straight microtubule tilted against the section normal travels
# tan(tilt) × depth in-plane between two tips that lie ``depth`` apart in z (their summed
# distance from the faces): the pair's "reach". The partner is expected a fitted fraction of
# the reach further along the direction of travel.
_REACH_MAX_TAN = 6.0  # about 80° from the normal; beyond it tan(tilt) is mostly tracing error
_SLOPE_BOUNDS = (0.0, 1.0)  # 0: no effect; 1: the geometric value
_SLOPE_MIN_RESP = 0.5  # lowest responsibility (chance of being a join) of a pair in the fit
_SLOPE_MAX_SE = 0.25  # used only when its standard error is below a quarter of its range ...
_SLOPE_MIN_PAIRS = 20.0  # ... and its evidence is spread over the equivalent of this many pairs


def _offset_distance(disp, along_unit, tilted, ratio):
    """Offset length with the along-microtubule component divided by ``ratio``.

    ``disp`` and ``along_unit`` hold one 2-vector per pair in their last axis.
    """
    along = (disp * along_unit).sum(-1)
    side2 = np.maximum((disp**2).sum(-1) - along**2, 0.0)
    return np.sqrt(side2 + (along / np.where(tilted, ratio, 1.0)) ** 2)


class _PairSums:
    """Sums over whole rows or columns of an ``[n, m]`` grid that is zero off the given pairs.

    The pairs' values are written into a grid of zeros, so every sum runs over the whole row
    or column in the same order as it would over a dense array and rounds the same way.
    """

    def __init__(self, i: np.ndarray, j: np.ndarray, n: int, m: int):
        self._i, self._j = i, j
        self._grid = np.zeros((n, m))
        self._grid2 = np.zeros((n, m, 2))

    def _sum(self, grid, values, axis):
        grid[self._i, self._j] = values
        out = grid.sum(axis)
        grid[self._i, self._j] = 0.0
        return out

    def rows(self, values: np.ndarray) -> np.ndarray:
        """``[n]`` row sums of one value per pair, or ``[n, 2]`` of one 2-vector per pair."""
        return self._sum(self._grid if values.ndim == 1 else self._grid2, values, 1)

    def cols(self, values: np.ndarray) -> np.ndarray:
        """``[m]`` column sums of one value per pair."""
        return self._sum(self._grid, values, 0)


def _depth_slope(reach, along, weight, ratio):
    """Fraction of its reach by which a pair is offset along the microtubule.

    Weighted least squares through the origin of the along offsets on the reaches, one entry
    per pair. Each pair's lever is ``weight × reach²``.

    :param reach: ``tan(tilt) × depth`` of each pair, in Å.
    :param along: each pair's offset along the microtubule, in Å.
    :param weight: the offset model's weight of each pair (responsibility × heavy-tail weight
        ÷ variance), so ``ratio / sqrt(sum of levers)`` is the slope's standard error.
    :param ratio: the along/sideways slack ratio.
    :return: ``(fitted, determined)``. ``fitted`` is clipped to :data:`_SLOPE_BOUNDS` (0
        without any lever). ``determined``: the standard error is below
        :data:`_SLOPE_MAX_SE` and the levers are spread over the equivalent of at least
        :data:`_SLOPE_MIN_PAIRS` pairs (``(Σ lever)² / Σ lever²``: 1 when one pair carries
        everything, N when N pairs carry equal shares).
    """
    lever = weight * reach**2
    total, squares = float(lever.sum()), float((lever**2).sum())
    if total <= 0.0 or squares <= 0.0:  # no lever, or levers too small to count
        return 0.0, False
    fitted = float(np.clip((weight * reach * along).sum() / total, *_SLOPE_BOUNDS))
    worth = total**2 / squares
    return fitted, bool(ratio / np.sqrt(total) < _SLOPE_MAX_SE and worth >= _SLOPE_MIN_PAIRS)


def _choose_neighbourhood(neighbour_kernel, rho, sums, resp, disp0, ri):
    """The neighbourhood kernel and shrink whose shift, from the other reference ends' joins
    (the kernel's diagonal is zero), predicts each candidate's offset best, weighted by how
    likely the candidate is a join: over :data:`_NEIGHBOUR_WIDTHS_RHO` (spacings) and
    :data:`_NEIGHBOUR_SHRINKS`. Ties go to the first, the narrowest and least shrunk."""
    best = None
    w_disp = sums.rows(resp[:, None] * disp0)
    w_resp = sums.rows(resp)
    for width in _NEIGHBOUR_WIDTHS_RHO:
        kern = neighbour_kernel(width * rho)
        num, den = kern @ w_disp, kern @ w_resp
        for s in _NEIGHBOUR_SHRINKS:
            shift = num / (den + s)[:, None]
            miss = float((resp * ((disp0 - shift[ri]) ** 2).sum(1)).sum())
            if best is None or miss < best[0]:
                best = (miss, kern, s)
    return best[1], best[2]


def _continuation_log_ratio(ref, mov, rho, search_radius_A, max_angle_deg):
    """Log likelihood ratio *same microtubule* vs *unrelated* for every (ref, mov) pair.

    Fitted by soft expectation-maximisation on this interface alone. Each end may also have
    no partner, so the parameters come from all candidates weighted by how likely each is a
    continuation, not from a hard pairing truncated at a decision boundary.

    The depth slope (see :func:`_depth_slope`) is 0 until a round finds it determined. From
    then on the switch stays on and every remaining round uses its own fitted value, which
    can itself be 0. If no round finds it determined, the result is the one without the term.

    :return: ``(log_ratio, along_ratio, depth_slope, offset_sd, offset_growth)`` (the last two:
        the fitted offset spread at the face, Å, and its growth per Å of summed tip depth,
        ``s(depth)^2 = offset_sd^2 + (offset_growth * depth)^2``); ``log_ratio`` is ``-inf``
        outside the candidate set (in-plane offset above ``search_radius_A`` or 3D angle above
        ``max_angle_deg``).
    """
    n, m = len(ref), len(mov)
    P, Q = ref.xy, mov.xy
    Dr = ref.dir.copy()
    Dm = mov.dir.copy()
    Dr /= np.maximum(np.linalg.norm(Dr, axis=1, keepdims=True), 1e-12)
    Dm /= np.maximum(np.linalg.norm(Dm, axis=1, keepdims=True), 1e-12)
    za = ref.zgap
    zb = mov.zgap

    # Candidate pairs (row-major, ``ri`` the reference end, ``mi`` the moving end): in-plane
    # offset within the search radius and 3D angle within ``max_angle_deg``. Every other
    # pair has no say in the result, so each quantity below is one value per candidate.
    ri, mi = _pairs_within(P, Q, search_radius_A)
    disp_raw = Q[mi] - P[ri]  # raw offset ref -> mov
    cosine = (Dr @ Dm.T)[ri, mi]
    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))  # both directions point +Z
    near = (np.linalg.norm(disp_raw, axis=1) <= search_radius_A) & (angle <= max_angle_deg)
    if not near.any():
        return np.full((n, m), -np.inf), _ALONG_START, 0.0, np.nan, np.nan  # nothing fitted
    ri, mi, disp_raw, angle = ri[near], mi[near], disp_raw[near], angle[near]
    sums = _PairSums(ri, mi, n, m)

    depth = za[ri] + zb[mi]
    mean_dir = 0.5 * (Dr[ri, :2] + Dm[mi, :2])
    md_norm = np.linalg.norm(mean_dir, axis=1)
    tilted = md_norm > _MIN_INPLANE
    along_unit = np.where(tilted[:, None], mean_dir / np.maximum(md_norm, 1e-9)[:, None], 0.0)
    mean_z = 0.5 * np.abs(Dr[ri, 2] + Dm[mi, 2])
    tan_tilt = np.minimum(md_norm / np.maximum(mean_z, 1e-3), _REACH_MAX_TAN)
    reach = np.where(tilted, tan_tilt * depth, 0.0)

    # Background: candidate density around each end, and the angle histogram of candidates.
    area = np.pi * search_radius_A**2
    ln_bg_ref = np.log(np.maximum(np.bincount(ri, minlength=n), 1) / area)
    ln_bg_mov = np.log(np.maximum(np.bincount(mi, minlength=m), 1) / area)
    hist, edges = np.histogram(angle, bins=_ANGLE_BINS, range=(0.0, max_angle_deg), density=True)
    ln_bg_angle = np.log(np.maximum(hist, 1e-4))[
        np.clip(np.digitize(angle, edges) - 1, 0, _ANGLE_BINS - 1)
    ]

    q_prior = np.asarray(_PRIOR_CONTINUE)
    q = q_prior.copy()
    bin_a = np.digitize(za, _FACE_BINS_A[1:])  # face-distance bin of every end
    bin_b = np.digitize(zb, _FACE_BINS_A[1:])
    n_bins = len(_FACE_BINS_A)
    total = np.bincount(bin_a, minlength=n_bins) + np.bincount(bin_b, minlength=n_bins)
    depth_bin = np.digitize(depth, _DEPTH_BINS_A[1:])

    # Neighbour kernel over the reference ends (leave-one-out: zero diagonal).
    sq = ((P[:, None, :] - P[None, :, :]) ** 2).sum(2)

    def neighbour_kernel(width):
        k_ = np.exp(-sq / (2.0 * width**2))
        np.fill_diagonal(k_, 0.0)
        return k_

    kernel = shrink = None  # chosen at _NEIGHBOUR_START

    s0, kappa, s_angle, ratio = 300.0, 0.2, 12.0, _ALONG_START
    slope, use_slope = 0.0, False
    shift = np.zeros((n, 2))
    disp0 = disp_raw  # the raw offset less the depth prediction
    disp = disp0
    cand = np.ones(len(ri), bool)  # still a candidate once the neighbour shift is taken off
    dist = _offset_distance(disp, along_unit, tilted, ratio)
    nu = _T_DOF

    def pair_terms():
        var = s0**2 + (kappa * depth) ** 2
        # The along axis of a tilted pair is stretched by ``ratio``; the density keeps unit mass.
        ln_offset = (
            -(nu / 2 + 1) * np.log1p(dist**2 / (nu * var))
            - np.log(2 * np.pi * var)
            - np.where(tilted, np.log(ratio), 0.0)
        )
        ln_angle = -(angle**2) / (2 * s_angle**2) - np.log(np.sqrt(np.pi / 2) * s_angle)
        return ln_offset + ln_angle - ln_bg_angle

    for it in range(_EM_ITERATIONS):
        # E-step: responsibilities per reference end (row) and per moving end (column),
        # each with a "no partner" option, averaged.
        base = pair_terms()
        qa, qb = q[bin_a], q[bin_b]
        wr = np.where(cand, np.exp(np.clip(base - ln_bg_ref[ri], -50, 50)), 0.0) * qa[ri]
        resp_r = wr / ((1 - qa)[ri] + sums.rows(wr)[ri])
        wc = np.where(cand, np.exp(np.clip(base - ln_bg_mov[mi], -50, 50)), 0.0) * qb[mi]
        resp_c = wc / ((1 - qb)[mi] + sums.cols(wc)[mi])
        resp = 0.5 * (resp_r + resp_c)

        if it >= 1:
            # Depth slope, from the pairs the model takes for joins, with the offset model's
            # own weights (as the spread below).
            k = cand & tilted & (resp >= _SLOPE_MIN_RESP)
            var = s0**2 + (kappa * depth[k]) ** 2
            weight = resp[k] * (nu + 2) / (nu + dist[k] ** 2 / var) / var
            along = ((disp_raw[k] - shift[ri[k]]) * along_unit[k]).sum(1)
            fitted, determined = _depth_slope(reach[k], along, weight, ratio)
            use_slope = use_slope or determined
            if use_slope:
                slope = fitted
                disp0 = disp_raw - slope * reach[:, None] * along_unit
        if it == _NEIGHBOUR_START:
            kernel, shrink = _choose_neighbourhood(neighbour_kernel, rho, sums, resp, disp0, ri)
        if it >= _NEIGHBOUR_START:
            # Offset relative to the neighbours' expected shift (shrunk towards zero).
            num = kernel @ sums.rows(resp[:, None] * disp0)
            shift = num / (kernel @ sums.rows(resp) + shrink)[:, None]
            disp = disp0 - shift[ri]
            cand = np.linalg.norm(disp, axis=1) <= search_radius_A
        else:
            disp = disp0
        if it >= 1:
            # Along/sideways slack ratio = ratio of the two offset standard deviations.
            k = cand & tilted
            if resp[k].sum() > 10:
                along = (disp * along_unit).sum(1)
                side2 = np.maximum((disp**2).sum(1) - along**2, 0.0)
                ratio = float(
                    np.clip(
                        np.sqrt(
                            (resp[k] * along[k] ** 2).sum() / max((resp[k] * side2[k]).sum(), 1e-9)
                        ),
                        *_ALONG_BOUNDS,
                    )
                )
        dist = _offset_distance(disp, along_unit, tilted, ratio)

        # M-step: offset spread s(depth)^2 = s0^2 + (kappa * depth)^2, robust (Student-t) fit:
        # one variance estimate per depth bin, at the bin's weighted mean depth.
        rows = []
        for b in range(len(_DEPTH_BINS_A)):
            k = cand & (depth_bin == b)
            w = resp[k].sum()
            if w >= 5:
                t_w = (nu + 2) / (nu + dist[k] ** 2 / (s0**2 + (kappa * depth[k]) ** 2))
                rows.append(
                    (
                        (resp[k] * depth[k]).sum() / w,
                        (resp[k] * t_w * dist[k] ** 2).sum() / (2 * w),
                        w,
                    )
                )
        s0_floor2 = (0.05 * rho) ** 2
        if len(rows) >= 2:
            rows = np.array(rows)
            wt = np.sqrt(rows[:, 2])
            A = np.column_stack([np.ones(len(rows)), rows[:, 0] ** 2]) * wt[:, None]
            sol, *_ = np.linalg.lstsq(A, rows[:, 1] * wt, rcond=None)
            s0 = float(np.clip(np.sqrt(max(sol[0], s0_floor2)), 30.0, 600.0))
            kappa = float(np.clip(np.sqrt(max(sol[1], 1e-4)), 0.0, 1.0))
        elif rows:
            # One populated depth bin cannot separate the spread at the face from its growth
            # with depth: keep kappa and fit the spread at the face.
            d_bar, v, _ = rows[0]
            s0 = float(np.clip(np.sqrt(max(v - (kappa * d_bar) ** 2, s0_floor2)), 30.0, 600.0))
        s_angle = float(
            np.clip(
                np.sqrt((resp[cand] * angle[cand] ** 2).sum() / max(resp[cand].sum(), 1e-9)),
                3.0,
                30.0,
            )
        )
        cont = np.bincount(bin_a, weights=sums.rows(resp_r), minlength=n_bins) + np.bincount(
            bin_b, weights=sums.cols(resp_c), minlength=n_bins
        )
        q = np.clip((cont + _PRIOR_WEIGHT * q_prior) / (total + _PRIOR_WEIGHT), 0.02, 0.98)

    qa, qb = q[bin_a], q[bin_b]
    log_ratio = (
        pair_terms()
        - 0.5 * (ln_bg_ref[ri] + ln_bg_mov[mi])
        + 0.5 * (np.log(qa / (1 - qa))[ri] + np.log(qb / (1 - qb))[mi])
    )
    out = np.full((n, m), -np.inf)
    out[ri[cand], mi[cand]] = log_ratio[cand]
    return out, ratio, slope, s0, kappa


def _assign_positive(log_ratio) -> list[tuple[int, int, float]]:
    """One-to-one pairs maximising the summed log ratio; pairs with ratio ≤ 1 stay unmatched.

    Every end may stay unmatched at no cost, so this is a maximum-weight matching on the
    positive scores (a rectangular assignment with non-positive entries set to zero). The
    returned cost is ``-log_ratio`` (lower = better), as in :func:`match_sections`.
    """
    w = np.where(np.isfinite(log_ratio) & (log_ratio > 0), log_ratio, 0.0)
    if not w.any():
        return []
    rows, cols = linear_sum_assignment(w, maximize=True)
    return [
        (int(r), int(c), float(-log_ratio[r, c]))
        for r, c in zip(rows, cols, strict=True)
        if w[r, c] > 0
    ]


def decide_joins(
    ref_endpoints: FaceEnds,
    mov_endpoints: FaceEnds,
    rho: float,
    *,
    search_radius_A: float = 2500.0,
    max_angle_deg: float = 60.0,
):
    """
    Decide which boundary ends continue across the gap (see the module docstring).

    Call it in the final, already aligned frame: it assumes the remaining offsets are small
    and smooth. Ends are as :func:`mt_endpoints.face_endpoints` returns them: the reference
    ends from the lower section's top face, the moving ends from
    the upper section's bottom face. The depth slope reads the direction of travel from that
    order and from the directions' sign; with the sides swapped or the directions reversed
    it is fitted as 0 and does nothing. Directions need not be unit length.

    :param rho: endpoint spacing; sets the dedupe radius and a floor on the offset spread.
    :param search_radius_A: candidate partners lie within this in-plane distance (Å).
    :param max_angle_deg: and within this 3D angle between travel directions.
    :return: a :class:`MatchResult` as :func:`match_sections`; its ``confidence`` also
        carries ``along_ratio``, the learned along/sideways slack ratio, and
        ``depth_slope``, the fraction of ``tan(tilt) ×`` the two tips' summed depth by
        which partners were expected further along the microtubule in the last round (0 when
        no round found it determined, or when the last fit was not above 0), and the fitted
        offset spread ``offset_sd`` (Å at the face) with its growth with depth
        ``offset_growth``. All are absent when a side has no ends; the spread is also absent
        when no pair is in reach.
    """
    ref = dedupe_endpoints(ref_endpoints, rho)
    mov = dedupe_endpoints(mov_endpoints, rho)
    if not len(ref) or not len(mov):
        return _result([], ref, mov, rho)
    log_ratio, along_ratio, depth_slope, offset_sd, offset_growth = _continuation_log_ratio(
        ref, mov, rho, search_radius_A, max_angle_deg
    )
    out = _result(_assign_positive(log_ratio), ref, mov, rho)
    out.confidence["along_ratio"] = float(along_ratio)
    out.confidence["depth_slope"] = float(depth_slope)
    if np.isfinite(offset_sd) and np.isfinite(offset_growth):
        out.confidence["offset_sd"] = float(offset_sd)
        out.confidence["offset_growth"] = float(offset_growth)
    return out
