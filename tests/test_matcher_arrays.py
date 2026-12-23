# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The matcher's array code against the one-pair-at-a-time code it replaced in 1.12.0.

The reference functions are the 1.11.0 code, on lists of end dicts. The stitch must stay
byte-identical, so every comparison is exact: the same kept ends, the same pairs and the same
costs to the last bit.
"""

import numpy as np
import pytest

from pandorica.stitch.matching import matcher
from pandorica.stitch.matching.mt_endpoints import FaceEnds
from tests.rounding import assert_same_numbers


# --------------------------------------------------------------------------- #
# The 1.11.0 code, one end or pair at a time
# --------------------------------------------------------------------------- #
def _ref_dedupe(endpoints, rho, dup_frac=0.1):
    thresh = dup_frac * rho
    kept, kept_xy = [], []
    for ep in endpoints:
        xy = ep["pos"][:2]
        if all(np.linalg.norm(xy - k) > thresh for k in kept_xy):
            kept.append(ep)
            kept_xy.append(xy)
    return kept


def _ref_vmf(d1, d2):
    a, b = d1[:2], d2[:2]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return 1.0 - abs(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _ref_signed_cos(d1, d2, min_xy):
    a, b = d1[:2], d2[:2]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < min_xy or nb < min_xy:
        return None
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _ref_cost_matrix(ref, mov, max_dist, max_angle_deg, w_dist, sign_min_xy=0.2, sign_min_cos=0.0):
    cost = np.full((len(ref), len(mov)), np.inf)
    if max_dist <= 0.0:
        return cost
    angle_gate = 1.0 - np.cos(np.deg2rad(max_angle_deg))
    for i, r in enumerate(ref):
        for j, m in enumerate(mov):
            d = np.linalg.norm(r["pos"][:2] - m["pos"][:2])
            if d > max_dist:
                continue
            dir_cost = _ref_vmf(r["dir"], m["dir"])
            if dir_cost > angle_gate:
                continue
            sc = _ref_signed_cos(r["dir"], m["dir"], sign_min_xy)
            if sc is not None and sc < sign_min_cos:
                continue
            cost[i, j] = w_dist * (d / max_dist) + (1.0 - w_dist) * dir_cost
    return cost


def _ref_swap_cost(r, m, rho):
    d = float(np.linalg.norm(r["pos"][:2] - m["pos"][:2]))
    return 0.7 * (d / (5.0 * rho)) + 0.3 * _ref_vmf(np.asarray(r["dir"]), np.asarray(m["dir"]))


def _ref_uncross(matches, ref, mov, rho, neighbour_rho=2.0, dir_veto_margin=0.2):
    if len(matches) < 2:
        return list(matches)
    out = [list(m) for m in matches]
    radius2 = (neighbour_rho * rho) ** 2
    changed, iters = True, 0
    while changed and iters < 4:
        changed = False
        iters += 1
        for i in range(len(out)):
            ri, mi, _ = out[i]
            p_r, p_m = ref[ri]["pos"][:2], mov[mi]["pos"][:2]
            for j in range(i + 1, len(out)):
                rj, mj, _ = out[j]
                q_r = ref[rj]["pos"][:2]
                if (p_r[0] - q_r[0]) ** 2 + (p_r[1] - q_r[1]) ** 2 > radius2:
                    continue
                q_m = mov[mj]["pos"][:2]
                if not matcher._segments_cross_2d(p_r, p_m, q_r, q_m):
                    continue
                cur = _ref_vmf(ref[ri]["dir"], mov[mi]["dir"]) + _ref_vmf(
                    ref[rj]["dir"], mov[mj]["dir"]
                )
                swp = _ref_vmf(ref[ri]["dir"], mov[mj]["dir"]) + _ref_vmf(
                    ref[rj]["dir"], mov[mi]["dir"]
                )
                if swp < cur + dir_veto_margin:
                    out[i][1], out[j][1] = mj, mi
                    out[i][2] = _ref_swap_cost(ref[ri], mov[mj], rho)
                    out[j][2] = _ref_swap_cost(ref[rj], mov[mi], rho)
                    mi = out[i][1]
                    p_m = mov[mi]["pos"][:2]
                    changed = True
    return [tuple(m) for m in out]


def _ref_smoothness(matches, ref, mov, rho, max_tt=45.0, max_ct=60.0, chord_rho=1.0, min_xy=0.2):
    cos_max_tt, cos_max_ct = np.cos(np.deg2rad(max_tt)), np.cos(np.deg2rad(max_ct))
    out = []
    for r, c, cost in matches:
        rd, md = np.asarray(ref[r]["dir"])[:2], np.asarray(mov[c]["dir"])[:2]
        nr, nm = float(np.linalg.norm(rd)), float(np.linalg.norm(md))
        if nr < min_xy or nm < min_xy:
            out.append((r, c, cost))
            continue
        if abs(float(np.clip(np.dot(rd, md) / (nr * nm), -1.0, 1.0))) < cos_max_tt:
            continue
        chord = np.asarray(mov[c]["pos"])[:2] - np.asarray(ref[r]["pos"])[:2]
        chord_norm = float(np.linalg.norm(chord))
        if chord_norm < chord_rho * rho:
            out.append((r, c, cost))
            continue
        cos_cr = abs(float(np.dot(chord, rd))) / (chord_norm * nr)
        cos_cm = abs(float(np.dot(chord, md))) / (chord_norm * nm)
        if cos_cr >= cos_max_ct and cos_cm >= cos_max_ct:
            out.append((r, c, cost))
    return out


# --------------------------------------------------------------------------- #
# Test ends: dense, with duplicates, near-vertical tips and fold-backs
# --------------------------------------------------------------------------- #
RHO = 600.0


def _directions(rng, n):
    """Unit directions, a fifth of them near-vertical (in-plane length below 0.15)."""
    tilt = rng.uniform(0.0, np.deg2rad(80.0), n)
    vertical = rng.random(n) < 0.2
    tilt[vertical] = rng.uniform(0.0, np.deg2rad(8.0), int(vertical.sum()))
    az = rng.uniform(0.0, 2 * np.pi, n)
    return np.column_stack([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])


def _ends(rng, n=250, side=9600.0, dup_share=0.08):
    xy = rng.uniform(0.0, side, (n, 2))
    dup = rng.random(n) < dup_share
    src = rng.integers(0, n, int(dup.sum()))
    xy[dup] = xy[src] + rng.normal(0.0, 0.06 * RHO, (int(dup.sum()), 2))
    pos = np.column_stack([xy, rng.uniform(1500.0, 2000.0, n)])
    return FaceEnds(
        rng.permutation(np.arange(10, 10 + n)).astype(np.int64),
        rng.integers(0, 2, n).astype(np.int8),
        pos,
        _directions(rng, n),
        rng.uniform(0.0, 900.0, n),
    )


def _partner_ends(rng, ref: FaceEnds, keep=0.8):
    """Moving ends: most reference ends shifted a little, some fold-backs, plus strangers."""
    n = len(ref)
    take = rng.random(n) < keep
    xy = ref.xy[take] + rng.normal(0.0, 250.0, (int(take.sum()), 2)) + (300.0, -150.0)
    d = ref.dir[take] + rng.normal(0.0, 0.1, (int(take.sum()), 3))
    flip = rng.random(len(d)) < 0.1
    d[flip, :2] *= -1.0
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    strangers = _ends(rng, n=n // 4)
    pos = np.vstack([np.column_stack([xy, rng.uniform(0.0, 500.0, len(xy))]), strangers.pos])
    m = len(pos)
    order = rng.permutation(m)
    return FaceEnds(
        rng.permutation(np.arange(5000, 5000 + m)).astype(np.int64),
        rng.integers(0, 2, m).astype(np.int8),
        pos[order],
        np.vstack([d, strangers.dir])[order],
        rng.uniform(0.0, 900.0, m),
    )


def _records(ends: FaceEnds):
    return [
        {"id": int(i), "end": int(e), "pos": p.copy(), "dir": d.copy(), "zgap": float(z)}
        for i, e, p, d, z in zip(ends.ids, ends.end, ends.pos, ends.dir, ends.zgap, strict=True)
    ]


def _gate_cases(ref: FaceEnds, mov: FaceEnds, max_dist, max_angle_deg, sign_min_xy=0.2):
    """The pairs within both gates that the orientation gate judges: fold-backs (both
    directions reliable, opposed in-plane), refused; near-vertical opposed pairs, exempt."""
    near = np.linalg.norm(ref.xy[:, None] - mov.xy[None], axis=2) <= max_dist
    a, b = ref.dir[:, None, :2], mov.dir[None, :, :2]
    na, nb = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2)
    cos = (a * b).sum(2) / (na * nb)
    aligned = np.abs(cos) >= np.cos(np.deg2rad(max_angle_deg))
    reliable = (na >= sign_min_xy) & (nb >= sign_min_xy)
    opposed = near & aligned & (cos < 0.0)
    return int((opposed & reliable).sum()), int((opposed & ~reliable).sum())


# Each set: 250 ends over 9,600 Å, about 40 candidates within the 2,500 Å gate of an end.
SEEDS = [0, 1]


@pytest.mark.parametrize("seed", SEEDS)
def test_dedupe_keeps_the_same_ends(seed):
    # The larger set: seed 0 holds a chain of duplicates (an end next to a dropped end but to
    # no kept one), which the smaller sets lack.
    ends = _ends(np.random.default_rng(seed), n=700, side=16000.0)
    kept = matcher.dedupe_endpoints(ends, RHO, 0.1)
    ref = _ref_dedupe(_records(ends), RHO, 0.1)
    assert len(ref) < len(ends)  # the test set has duplicates
    np.testing.assert_array_equal(kept.ids, [e["id"] for e in ref])


def test_dedupe_decides_a_pair_at_the_threshold_as_before():
    """A pair whose distance equals the threshold within rounding: the old ``>`` decides."""
    thresh = 0.1 * RHO
    xy = np.array(
        [[0.0, 0.0], [thresh, 0.0], [5 * thresh, 0.0], [5 * thresh, np.nextafter(thresh, 0)]]
    )
    xy = np.vstack([xy, [[9 * thresh, 0.0], [9 * thresh + np.nextafter(thresh, np.inf), 0.0]]])
    n = len(xy)
    ends = FaceEnds(
        np.arange(n, dtype=np.int64),
        np.zeros(n, np.int8),
        np.column_stack([xy, np.zeros(n)]),
        np.tile([0.0, 0.0, 1.0], (n, 1)),
        np.zeros(n),
    )
    ref = _ref_dedupe(_records(ends), RHO, 0.1)
    np.testing.assert_array_equal(
        matcher.dedupe_endpoints(ends, RHO, 0.1).ids, [e["id"] for e in ref]
    )


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("max_angle_deg", [30.0, 60.0])
def test_cost_matrix_is_identical(seed, max_angle_deg):
    rng = np.random.default_rng(seed)
    ref = matcher.dedupe_endpoints(_ends(rng), RHO)
    mov = matcher.dedupe_endpoints(_partner_ends(rng, ref), RHO)
    max_dist = matcher._resolve_max_dist(RHO, 5.0, 500.0, 2500.0)
    new = matcher._cost_matrix(ref, mov, RHO, max_dist, max_angle_deg, 0.7)
    old = _ref_cost_matrix(_records(ref), _records(mov), max_dist, max_angle_deg, 0.7)
    assert np.isfinite(old).sum() > 100
    fold_backs, near_vertical = _gate_cases(ref, mov, max_dist, max_angle_deg)
    assert fold_backs > 100 and near_vertical > 100  # the orientation gate refuses and exempts
    assert_same_numbers(new, old, atol=1e-12)  # 1.11.0 used the library's dot (rounding.py)


def _assigned(seed):
    rng = np.random.default_rng(seed)
    ref = matcher.dedupe_endpoints(_ends(rng), RHO)
    mov = matcher.dedupe_endpoints(_partner_ends(rng, ref), RHO)
    max_dist = matcher._resolve_max_dist(RHO, 5.0, 500.0, 2500.0)
    pairs = matcher._assign(matcher._cost_matrix(ref, mov, RHO, max_dist, 30.0, 0.7))
    return ref, mov, pairs


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("margin", [0.0, 0.2])
def test_uncross_makes_the_same_swaps(seed, margin):
    ref, mov, pairs = _assigned(seed)
    new = matcher.uncross_pairs(pairs, ref, mov, RHO, neighbour_rho=2.0, dir_veto_margin=margin)
    old = _ref_uncross(pairs, _records(ref), _records(mov), RHO, 2.0, margin)
    assert old != list(pairs)  # the test set has crossings to swap
    assert new == old


@pytest.mark.parametrize("seed", SEEDS)
def test_smoothness_keeps_the_same_pairs(seed):
    ref, mov, pairs = _assigned(seed)
    new = matcher.filter_pair_smoothness(
        pairs,
        ref,
        mov,
        rho=RHO,
        max_tangent_deg=45.0,
        max_chord_tangent_deg=60.0,
        chord_check_rho=1.0,
        min_xy=0.2,
    )
    old = _ref_smoothness(pairs, _records(ref), _records(mov), RHO)
    assert len(old) < len(pairs)
    assert new == old


# The join evidence of 1.11.0: dense [n, m] arrays over every ref/mov pair.
def _xy(ends):
    return np.array([e["pos"][:2] for e in ends], float).reshape(-1, 2)


def _ref_offset_distance(disp, along_unit, tilted, ratio):
    along = (disp * along_unit).sum(2)
    side2 = np.maximum((disp**2).sum(2) - along**2, 0.0)
    return np.sqrt(side2 + (along / np.where(tilted, ratio, 1.0)) ** 2)


_FIXED_SHRINK = 2.0  # the neighbour shift's pseudo-count before 1.17.0


def _ref_continuation_log_ratio(ref, mov, rho, search_radius_A, max_angle_deg, neighbour_width_A):
    n, m = len(ref), len(mov)
    P, Q = _xy(ref), _xy(mov)
    Dr = np.array([e["dir"] for e in ref], float)
    Dm = np.array([e["dir"] for e in mov], float)
    Dr /= np.maximum(np.linalg.norm(Dr, axis=1, keepdims=True), 1e-12)
    Dm /= np.maximum(np.linalg.norm(Dm, axis=1, keepdims=True), 1e-12)
    za = np.array([e["zgap"] for e in ref], float)
    zb = np.array([e["zgap"] for e in mov], float)

    disp_raw = Q[None, :, :] - P[:, None, :]  # raw offset ref -> mov
    angle = np.degrees(np.arccos(np.clip(Dr @ Dm.T, -1.0, 1.0)))  # both directions point +Z
    depth = za[:, None] + zb[None, :]
    mean_dir = 0.5 * (Dr[:, None, :2] + Dm[None, :, :2])
    md_norm = np.linalg.norm(mean_dir, axis=2)
    tilted = md_norm > matcher._MIN_INPLANE
    along_unit = np.where(tilted[..., None], mean_dir / np.maximum(md_norm, 1e-9)[..., None], 0.0)
    mean_z = 0.5 * np.abs(Dr[:, None, 2] + Dm[None, :, 2])
    tan_tilt = np.minimum(md_norm / np.maximum(mean_z, 1e-3), matcher._REACH_MAX_TAN)
    reach = np.where(tilted, tan_tilt * depth, 0.0)

    cand0 = (np.linalg.norm(disp_raw, axis=2) <= search_radius_A) & (angle <= max_angle_deg)
    if not cand0.any():
        return np.full((n, m), -np.inf), matcher._ALONG_START, 0.0

    # Background: candidate density around each end, and the angle histogram of candidates.
    area = np.pi * search_radius_A**2
    ln_bg_ref = np.log(np.maximum(cand0.sum(1), 1) / area)
    ln_bg_mov = np.log(np.maximum(cand0.sum(0), 1) / area)
    hist, edges = np.histogram(
        angle[cand0], bins=matcher._ANGLE_BINS, range=(0.0, max_angle_deg), density=True
    )
    ln_bg_angle = np.log(np.maximum(hist, 1e-4))[
        np.clip(np.digitize(angle, edges) - 1, 0, matcher._ANGLE_BINS - 1)
    ]

    q_prior = np.asarray(matcher._PRIOR_CONTINUE)
    q = q_prior.copy()
    bin_a = np.digitize(za, matcher._FACE_BINS_A[1:])  # face-distance bin of every end
    bin_b = np.digitize(zb, matcher._FACE_BINS_A[1:])
    n_bins = len(matcher._FACE_BINS_A)
    total = np.bincount(bin_a, minlength=n_bins) + np.bincount(bin_b, minlength=n_bins)
    depth_bin = np.digitize(depth, matcher._DEPTH_BINS_A[1:])

    # Neighbour kernel over the reference ends (leave-one-out: zero diagonal).
    sq = ((P[:, None, :] - P[None, :, :]) ** 2).sum(2)
    kernel = np.exp(-sq / (2.0 * neighbour_width_A**2))
    np.fill_diagonal(kernel, 0.0)

    s0, kappa, s_angle, ratio = 300.0, 0.2, 12.0, matcher._ALONG_START
    slope, use_slope = 0.0, False
    shift = np.zeros((n, 2))
    disp0 = disp_raw  # the raw offset less the depth prediction
    disp, cand = disp0, cand0
    dist = _ref_offset_distance(disp, along_unit, tilted, ratio)
    nu = matcher._T_DOF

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

    for it in range(matcher._EM_ITERATIONS):
        # E-step: responsibilities per reference end (row) and per moving end (column),
        # each with a "no partner" option, averaged.
        base = pair_terms()
        qa, qb = q[bin_a], q[bin_b]
        wr = np.where(cand, np.exp(np.clip(base - ln_bg_ref[:, None], -50, 50)), 0.0) * qa[:, None]
        resp_r = wr / ((1 - qa)[:, None] + wr.sum(1, keepdims=True))
        wc = np.where(cand, np.exp(np.clip(base - ln_bg_mov[None, :], -50, 50)), 0.0) * qb[None, :]
        resp_c = wc / ((1 - qb)[None, :] + wc.sum(0, keepdims=True))
        resp = 0.5 * (resp_r + resp_c)

        if it >= 1:
            # Depth slope, from the pairs the model takes for joins, with the offset model's
            # own weights (as the spread below).
            i, j = np.nonzero(cand & tilted & (resp >= matcher._SLOPE_MIN_RESP))
            var = s0**2 + (kappa * depth[i, j]) ** 2
            weight = resp[i, j] * (nu + 2) / (nu + dist[i, j] ** 2 / var) / var
            along = ((disp_raw[i, j] - shift[i]) * along_unit[i, j]).sum(1)
            fitted, determined = matcher._depth_slope(reach[i, j], along, weight, ratio)
            use_slope = use_slope or determined
            if use_slope:
                slope = fitted
                disp0 = disp_raw - slope * reach[..., None] * along_unit
        if it >= matcher._NEIGHBOUR_START:
            # Offset relative to the neighbours' expected shift (shrunk towards zero).
            num = kernel @ (resp[..., None] * disp0).sum(1)
            shift = num / (kernel @ resp.sum(1) + _FIXED_SHRINK)[:, None]
            disp = disp0 - shift[:, None, :]
            cand = cand0 & (np.linalg.norm(disp, axis=2) <= search_radius_A)
        else:
            disp = disp0
        if it >= 1:
            # Along/sideways slack ratio = ratio of the two offset standard deviations.
            k = cand & tilted
            if resp[k].sum() > 10:
                along = (disp * along_unit).sum(2)
                side2 = np.maximum((disp**2).sum(2) - along**2, 0.0)
                ratio = float(
                    np.clip(
                        np.sqrt(
                            (resp[k] * along[k] ** 2).sum() / max((resp[k] * side2[k]).sum(), 1e-9)
                        ),
                        *matcher._ALONG_BOUNDS,
                    )
                )
        dist = _ref_offset_distance(disp, along_unit, tilted, ratio)

        # M-step: offset spread s(depth)^2 = s0^2 + (kappa * depth)^2, robust (Student-t) fit:
        # one variance estimate per depth bin, at the bin's weighted mean depth.
        rows = []
        for b in range(len(matcher._DEPTH_BINS_A)):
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
        cont = np.bincount(bin_a, weights=resp_r.sum(1), minlength=n_bins) + np.bincount(
            bin_b, weights=resp_c.sum(0), minlength=n_bins
        )
        q = np.clip(
            (cont + matcher._PRIOR_WEIGHT * q_prior) / (total + matcher._PRIOR_WEIGHT), 0.02, 0.98
        )

    qa, qb = q[bin_a], q[bin_b]
    log_ratio = (
        pair_terms()
        - 0.5 * (ln_bg_ref[:, None] + ln_bg_mov[None, :])
        + 0.5 * (np.log(qa / (1 - qa))[:, None] + np.log(qb / (1 - qb))[None, :])
    )
    return np.where(cand, log_ratio, -np.inf), ratio, slope


def _sloped_partners(rng, ref: FaceEnds, slope=0.6):
    """Moving ends offset along their microtubule by ``slope`` × tan(tilt) × depth."""
    zb = rng.uniform(0.0, 900.0, len(ref))
    d = ref.dir
    inplane = np.linalg.norm(d[:, :2], axis=1)
    unit = d[:, :2] / np.maximum(inplane, 1e-9)[:, None]
    reach = np.minimum(inplane / np.maximum(np.abs(d[:, 2]), 1e-3), 6.0) * (ref.zgap + zb)
    xy = ref.xy + slope * reach[:, None] * unit + rng.normal(0.0, 120.0, (len(ref), 2))
    return FaceEnds(
        np.arange(5000, 5000 + len(ref)).astype(np.int64),
        np.zeros(len(ref), np.int8),
        np.column_stack([xy, np.full(len(ref), 100.0)]),
        d + rng.normal(0.0, 0.03, d.shape),
        zb,
    )


def _same_evidence(monkeypatch, ref, mov, radius, angle, width):
    # The neighbourhood is pinned to one width and shrink (the rule before 1.17.0), so the
    # loop implementation needs no choice of its own.
    monkeypatch.setattr(
        matcher, "_choose_neighbourhood", lambda make, *a: (make(width), _FIXED_SHRINK)
    )
    new = matcher._continuation_log_ratio(ref, mov, RHO, radius, angle)
    old = _ref_continuation_log_ratio(_records(ref), _records(mov), RHO, radius, angle, width)
    assert new[0].dtype == old[0].dtype and new[0].shape == old[0].shape
    assert new[0].tobytes() == old[0].tobytes()
    assert (new[1], new[2]) == (old[1], old[2])
    return new[:3]  # the fitted offset spread (new[3:], 1.17.0) is not in the reference


# The fixed neighbourhood these pin was replaced in 1.17.0: they guard the rest of the
# estimation loop, on one set each.
def test_join_evidence_is_identical(monkeypatch):
    rng = np.random.default_rng(0)
    ref = matcher.dedupe_endpoints(_ends(rng), RHO)
    mov = matcher.dedupe_endpoints(_partner_ends(rng, ref), RHO)
    log_ratio, _, _ = _same_evidence(monkeypatch, ref, mov, 2500.0, 60.0, 2000.0)
    assert np.isfinite(log_ratio).sum() > len(ref)  # a real candidate set


def test_join_evidence_is_identical_with_the_depth_slope_on(monkeypatch):
    rng = np.random.default_rng(0)
    ref = matcher.dedupe_endpoints(_ends(rng, n=500, side=30000.0, dup_share=0.0), RHO)
    ends = _sloped_partners(rng, ref)
    _, _, slope = _same_evidence(monkeypatch, ref, ends, 2500.0, 60.0, 2000.0)
    assert slope > 0.0


def test_join_evidence_is_identical_with_few_or_no_candidates(monkeypatch):
    rng = np.random.default_rng(7)
    ref = _ends(rng, n=3, dup_share=0.0)
    _same_evidence(monkeypatch, ref, _partner_ends(rng, ref), 2500.0, 60.0, 2000.0)
    far = FaceEnds(ref.ids, ref.end, ref.pos + np.array([1e6, 0.0, 0.0]), ref.dir, ref.zgap)
    log_ratio, _ratio, slope = _same_evidence(monkeypatch, ref, far, 2500.0, 60.0, 2000.0)
    assert np.isneginf(log_ratio).all() and slope == 0.0


# --------------------------------------------------------------------------- #
# the neighbourhood of the shared shift is chosen by leaving one out (D29, 1.17.0)
# --------------------------------------------------------------------------- #
def _chosen_width(wavelength_rho):
    # One join per reference end; their offsets follow a shift field plus noise.
    rng = np.random.default_rng(4)
    rho, n = 600.0, 900
    P = rng.uniform(0.0, 30 * rho, (n, 2))
    lam = wavelength_rho * rho
    field = 400.0 * np.c_[np.sin(2 * np.pi * P[:, 0] / lam), np.cos(2 * np.pi * P[:, 1] / lam)]
    disp0 = field + rng.normal(0.0, 60.0, (n, 2))
    ri = np.arange(n)
    sums = matcher._PairSums(ri, ri, n, n)
    sq = ((P[:, None, :] - P[None, :, :]) ** 2).sum(2)

    def kernel(width):
        k = np.exp(-sq / (2.0 * width**2))
        np.fill_diagonal(k, 0.0)
        return k

    got, shrink = matcher._choose_neighbourhood(kernel, rho, sums, np.ones(n), disp0, ri)
    assert shrink in matcher._NEIGHBOUR_SHRINKS
    (width,) = [w for w in matcher._NEIGHBOUR_WIDTHS_RHO if np.array_equal(got, kernel(w * rho))]
    return width


def test_neighbourhood_follows_how_fast_the_shift_changes():
    # A field that turns within a few spacings needs a narrow neighbourhood; one that changes
    # slowly is predicted better by a wider one.
    fast, slow = _chosen_width(6.0), _chosen_width(400.0)
    assert fast == 1.0 and slow >= 4.0
