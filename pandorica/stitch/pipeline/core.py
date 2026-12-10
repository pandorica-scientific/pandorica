# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Registration core (faithful, no-landmark automation).

Wires the stages into an end-to-end **automatic, no-landmark, whirlpool-safe**
serial-section stitcher, operating on spatial graphs
(``[N, 4]`` ``[id, x, y, z]`` per section):

    image-coarse path (default):  coarse pose from the image → per interface:
        boundary ends → stage 1, warp search (search matcher + guarded TPS bootstrap)
        → stage 2, join decision (continuation model) → final warp → QC
    graph-only path:  coarse (spline-PCA + oriented ICP) → search match → relative rigid
        fit → the same two stages from the posed ends → final warp → QC → global pose
        refinement (with priors)

There is one warp at any time: every warp, in the search, in the decision and for the
export, is fitted from the ends as the pose left them, onto the partners of the moment
(:func:`_refit_frame`). No warp is applied on top of another.

For each consecutive interface it matches the **top face of section n to the
bottom face of section n+1**. Which ends are *joined* (one microtubule across the gap)
is decided separately from how the sections are *aligned*: the search matcher pairs as
many ends as its gates allow, which is what a warp search needs, and the join decision
(:func:`matcher.decide_joins`) then keeps only the pairs a fitted continuation model
prefers, in the final frame. Volume warping is a separate step
(``applier.warp_volume_slicewise``); this module produces the transforms, joins and QC.

**Input requirement / convention (Z-up):** all tomograms are assumed *correctly
flipped* so that increasing Z is "up" and the stack advances with section number.
Under that convention a section's **top face = high-Z** and **bottom face =
low-Z**, and the physically-adjacent pair across the gap between section n and
n+1 is ``top(n) ↔ bottom(n+1)``. (Empirically validated on sec09-13: this pairing
gives the best cross-gap MT-tangent continuity.)
"""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from pandorica.stitch import geometry as geo
from pandorica.stitch.matching.matcher import decide_joins, match_sections
from pandorica.stitch.matching.mt_endpoints import FACE_ZONE_A, face_endpoints
from pandorica.stitch.transform.warp import (
    fit_guarded_warp,
    GuardedWarp,
)
from pandorica.stitch.pipeline.qc import (
    assess_interface,
    InterfaceQC,
    tangent_discontinuity_deg,
)
from pandorica.stitch.transform.solver import (
    Pose,
    IDENTITY,
    apply_pose,
    invert_pose,
    compose_poses,
    global_pose_refine,
    make_pose,
    linear_part,
    pose_from_matrix,
)
from pandorica.stitch.matching.mt_transform import fit_affine_2d, fit_rigid_transform_2d
from pandorica.stitch.coarse.rotation_search import global_rotation_search


@dataclass
class InterfaceResult:
    """Per-interface outcome (section k → k+1).

    ``id_pairs`` carries the surviving MT correspondences for this interface as
    ``(ref_mt_id, mov_mt_id, cost)`` — the input by which the downstream chain
    builder joins per-section spline IDs into single cross-section filaments.
    Empty when the interface failed or was rejected.
    """

    coarse: Pose
    relative: Pose
    warp: GuardedWarp
    qc: InterfaceQC
    confidence: dict
    id_pairs: List[Tuple[int, int, float]] = field(default_factory=list)


@dataclass
class StitchResult:
    """Full registration-core result over a section stack."""

    poses: List[Pose]  # absolute per-section poses (section 0 = identity)
    interfaces: List[InterfaceResult]
    accepted: bool = field(default=False)


def _dirs_for(xy: np.ndarray, endpoints) -> np.ndarray:
    """Look up the tangent of each matched point by exact-nearest endpoint."""
    if len(xy) == 0 or not endpoints:
        return np.empty((0, 2))
    dirs = np.array([e["dir"][:2] for e in endpoints])
    _, idx = cKDTree(geo.endpoints_xy(endpoints)).query(xy)
    return dirs[idx]


def _centroid_rotation_seed(angle, mov_eps, ref_eps=None) -> Pose:
    """A seed pose that rotates mov endpoints by ``angle`` about their centroid.

    Used to inject an image-derived coarse rotation: rotating in place keeps the
    cloud near the reference so the MT matcher's distance gate still engages, then
    matching recovers the residual translation. With ``ref_eps`` the rotated cloud is
    also moved onto the reference centroid, as the rotation search aligns them: for
    sections whose own frames are offset by more than the matcher's distance gate.
    """
    mc = geo.endpoints_xy(mov_eps).mean(0)
    shift = (0.0, 0.0) if ref_eps is None else geo.endpoints_xy(ref_eps).mean(0) - mc
    return geo.centroid_pose(float(angle), *shift, mc)


def _evaluate_seed(seed, ref_eps, mov_eps, rho, allow_scale, match_kwargs, fit=True):
    """
    Match under a coarse ``seed`` and return its quality + relative transform.

    Returns a dict with ``score`` (post-rigid residual + MT-tangent break),
    ``residual`` (ρ), ``match_fraction``, the matched points, and the recovered
    relative rigid ``rel`` (mov-local → ref-local). ``None`` if too few matches.

    ``fit`` (default ``True``) re-fits a rigid/similarity ``rel`` from the MT
    correspondences. Pass ``fit=False`` to keep the supplied ``seed`` *as* the
    committed relative pose — used by the image-coarse path, where ``seed`` is
    the per-interface image pose (translation + rotation + anisotropic scale in
    its L-matrix) and the MT residual belongs in the warp, not in a re-fit rigid
    (fitting one from MT endpoints overfits the spatially-varying baking field —
    see project_coarse_fine_architecture).
    """
    mov_c = geo.transform_endpoints(mov_eps, seed)
    _, rx, mxc, cf, _ = match_sections(ref_eps, mov_c, rho, **match_kwargs)
    if len(rx) < 3:
        return None
    b_local = apply_pose(invert_pose(seed), mxc)
    if fit:
        ang, tx, ty, sc = fit_rigid_transform_2d(rx, b_local, allow_scale=allow_scale)
        rel = make_pose(ang, tx, ty, sc)
    else:
        rel = dict(seed)
    residual = float(np.sqrt(((apply_pose(rel, b_local) - rx) ** 2).sum(1).mean()) / rho)
    # mov_c's directions already carry the seed; rotate by what rel adds on top of it.
    rot = make_pose(rel["Angle"] - seed["Angle"])
    tang = tangent_discontinuity_deg(_dirs_for(rx, ref_eps), apply_pose(rot, _dirs_for(mxc, mov_c)))
    return {
        "score": residual + tang / 45.0,
        "residual": residual,
        "match_fraction": cf["match_fraction"],
        "seed": seed,
        "rx": rx,
        "mxc": mxc,
        "cf": cf,
        "rel": rel,
    }


def _failed_interface(reason: str) -> InterfaceResult:
    from pandorica.stitch.transform.diagnostics import FieldCertificate

    cert = FieldCertificate(0.0, np.inf, 0.0, 0.05, 1.0, passed=False)
    qc = InterfaceQC(
        accepted=False,
        chainable=False,
        match_fraction=0.0,
        shift_incoherence_rho=np.inf,
        tangent_discontinuity_deg=0.0,
        reasons=[reason],
    )
    return InterfaceResult(
        dict(IDENTITY), dict(IDENTITY), GuardedWarp(cert, 0.0, False, None), qc, {}, []
    )


def _warpless_interface(rel: Pose) -> InterfaceResult:
    """An interface the image coarse aligns but the MTs don't match across.

    Unlike :func:`_failed_interface` this is **not** a failure: the global pose is
    already set by the image coarse, so the interface's QC passes (``accepted``);
    there is simply no MT residual warp here, and the image-fill stage covers the
    fine deformation. The warp is left un-accepted (``_rbf`` ``None`` → zero
    displacement) so the exporter ignores it and uses the image-fill warp instead.
    """
    from pandorica.stitch.transform.diagnostics import FieldCertificate

    cert = FieldCertificate(1.0, 0.0, 0.0, 0.05, 1.0, passed=False)
    qc = InterfaceQC(
        accepted=True,
        chainable=False,
        match_fraction=0.0,
        shift_incoherence_rho=0.0,
        tangent_discontinuity_deg=0.0,
        reasons=["image-coarse only (no MT match)"],
    )
    return InterfaceResult(dict(rel), dict(rel), GuardedWarp(cert, 0.0, False, None), qc, {}, [])


# Near-vertical stubs (|in-plane tangent| below this) have no usable in-plane direction, so
# split_chains cannot judge whether they continue — it judges by direction. A wrong such match
# is two different MTs joined by a lateral jog. We catch those by POSITION instead.
_CUT_VERTICAL_MIN_XY = 0.2


def _cut_vertical_jog(id_pairs, mov_xy, ref_xy, mov_dirs, ref_dirs, rho, jog_rho, k=8):
    """Drop near-vertical matched pairs whose coarse displacement DISAGREES with its local
    neighbourhood by more than ``jog_rho`` × ρ — the split-blind wrong matches.

    A wrong match (two different MTs joined) is a LOCAL OUTLIER: its coarse displacement
    ``mov − ref`` deviates from the smooth field its neighbours follow. The *absolute* jog does
    NOT separate wrong from right — a true pair in a deformed region also has a large coarse jog
    (and the warp bootstrap recovers it), so cutting on absolute jog also cuts good pairs (even
    on healthy stacks). Only the deviation from the LOCAL consensus is specific to a bad match.
    Restricted to NEAR-VERTICAL pairs, which have no reliable in-plane tangent to judge them by.
    Conservative; ``jog_rho <= 0`` disables it.
    """
    n = len(id_pairs)
    if jog_rho <= 0 or n < k + 2 or len(mov_xy) != n or len(ref_xy) != n:
        return id_pairs
    ref = np.asarray(ref_xy, float)
    disp = (np.asarray(mov_xy, float) - ref) / max(rho, 1e-9)
    _, idx = cKDTree(ref).query(ref, k=k + 1)
    resid = np.array(
        [np.linalg.norm(disp[i] - np.median(disp[idx[i, 1:]], axis=0)) for i in range(n)]
    )
    sv = np.linalg.norm(np.asarray(mov_dirs, float), axis=1) if len(mov_dirs) == n else np.ones(n)
    dv = np.linalg.norm(np.asarray(ref_dirs, float), axis=1) if len(ref_dirs) == n else np.ones(n)
    drop = ((sv < _CUT_VERTICAL_MIN_XY) | (dv < _CUT_VERTICAL_MIN_XY)) & (resid > jog_rho)
    return [ip for ip, d in zip(id_pairs, drop) if not d]


def register_section_stack(
    coords_list,
    coarse_angles: List[float],
    allow_scale: bool = False,
    lambda_scale: float = 1.0,
    face_zone_A: float = FACE_ZONE_A,
    warp_eps: float = 0.05,
    warp_omega_max: float = 1.0,
    warp_tangent_weight: float = 0.0,
    cut_vertical_jog_rho: float = 2.0,
    warp_grid_n: int = 48,
    warp_pad: float = 0.1,
    qc_min_match_fraction: float = 0.3,
    qc_max_shift_incoherence_rho: float = 2.5,
    progress: Optional[Callable[[int, int], None]] = None,
    **match_kwargs,
) -> StitchResult:
    """
    Run the registration core over a list of section spatial graphs.

    :param coords_list: list of ``[N, 4]`` ``[id, x, y, z]`` section graphs, in
        stack order.
    :param coarse_angles: per-interface coarse rotations (deg, length
        ``len(coords_list)-1``; see :func:`.coarse_hybrid.hybrid_coarse`). The matcher is
        seeded with that rotation; the identity seed is the fallback when it fails to match.
    :param allow_scale / lambda_scale: passed to the global solve.
    :param face_zone_A: an end counts as a boundary end within this distance of the
        face, in Å (see :func:`mt_endpoints.face_endpoints`).
    :param progress: optional ``(k, n_interfaces)`` callback fired at the start of
        each interface's solve, so a long stack can stream live progress.
    :param match_kwargs: forwarded to ``matcher.match_sections`` (e.g. thresholds).
    :return: a ``StitchResult`` with absolute poses, per-interface records, and an
        overall accept flag (all interfaces certified).
    """
    n = len(coords_list)
    if n < 2:
        return StitchResult(poses=[dict(IDENTITY)] * max(n, 1), interfaces=[], accepted=n <= 1)

    solver_interfaces = []
    weights: List[float] = []
    results: List[InterfaceResult] = []

    for k in range(n - 1):
        if progress is not None:
            progress(k, n - 1)
        # Convention: top face of section k ↔ bottom face of section k+1.
        ref_eps = face_endpoints(coords_list[k], "top", face_zone_A)
        mov_eps = face_endpoints(coords_list[k + 1], "bottom", face_zone_A)
        if len(ref_eps) < 2 or len(mov_eps) < 2:
            results.append(_failed_interface("too few boundary endpoints"))
            solver_interfaces.append((np.empty((0, 2)), np.empty((0, 2))))
            weights.append(0.0)
            continue

        rho_k = geo.endpoint_rho(ref_eps)
        # The effective distance gate is now clipped to physical (Å) bounds —
        # see ``matcher._resolve_max_dist``. No pipeline-level override is
        # needed; the matcher's defaults are calibrated for MT physiology.

        # Seed with the coarse rotation (the arbiter for large / rotationally ambiguous
        # interfaces the MT endpoints can't resolve cold); MT matching refines the
        # translation, but only within the matcher's distance gate (at most 2,500 Å). So the
        # rotation is tried in place and with the face centroids aligned (for section frames
        # offset by more than the gate: 1.5-4.9 µm on Monopoles); the seed that matches more
        # ends wins. Fall back to identity only if neither matches.
        best = None
        for seed in (
            _centroid_rotation_seed(coarse_angles[k], mov_eps),
            _centroid_rotation_seed(coarse_angles[k], mov_eps, ref_eps),
        ):
            ev = _evaluate_seed(seed, ref_eps, mov_eps, rho_k, allow_scale, match_kwargs)
            if ev and (best is None or ev["match_fraction"] > best["match_fraction"]):
                best = ev
        if best is None or best["match_fraction"] < 0.3:
            ident = _evaluate_seed(
                dict(IDENTITY), ref_eps, mov_eps, rho_k, allow_scale, match_kwargs
            )
            if ident and (best is None or ident["match_fraction"] > best["match_fraction"]):
                best = ident

        if best is None:
            results.append(_failed_interface("too few matches"))
            solver_interfaces.append((np.empty((0, 2)), np.empty((0, 2))))
            weights.append(0.0)
            continue

        coarse_pose = best["seed"]
        ref_xy, mov_xy_c, conf, rel = best["rx"], best["mxc"], best["cf"], best["rel"]
        if len(ref_xy) < 2:
            results.append(_failed_interface("too few matches"))
            solver_interfaces.append((np.empty((0, 2)), np.empty((0, 2))))
            weights.append(0.0)
            continue

        # Matched moving points back to section k+1 local coordinates.
        B = apply_pose(invert_pose(coarse_pose), mov_xy_c)
        A = ref_xy
        solver_interfaces.append((A, B))
        # Confidence weight: a low-match / incoherent interface should not impose
        # its (possibly ambiguous) transform as strongly in the global solve.
        weights.append(conf.get("match_fraction", 0.0) ** 2)

        ref_dirs = _dirs_for(ref_xy, ref_eps)
        mov_rel = geo.transform_endpoints(mov_eps, rel)
        mov_dirs_aligned = _dirs_for(apply_pose(rel, B), mov_rel)

        # Residual warp on top of the selected relative rigid (with the gentle, guarded
        # tangent-continuity term on reliable shallow-MT stubs).
        warp = fit_guarded_warp(
            apply_pose(rel, B),
            A,
            rho=rho_k,
            eps=warp_eps,
            omega_max=warp_omega_max,
            grid_n=warp_grid_n,
            pad=warp_pad,
            src_tan=mov_dirs_aligned,
            dst_tan=ref_dirs,
            tangent_weight=warp_tangent_weight,
        )

        # The search matches above aligned the sections. The joins are found from the posed
        # ends as on the image-coarse path: search and refit the warp, then decide (see
        # _find_joins).
        warp_kw = dict(eps=warp_eps, omega_max=warp_omega_max, grid_n=warp_grid_n, pad=warp_pad)
        _, j_conf, id_pairs, _, _ = _find_joins(ref_eps, mov_rel, rho_k, match_kwargs, warp_kw)
        ref_by = {int(e["id"]): e for e in ref_eps}
        mov_by = {int(e["id"]): e for e in mov_rel}
        j_ref = np.array([ref_by[a]["pos"][:2] for a, _, _ in id_pairs]).reshape(-1, 2)
        j_mov = np.array([mov_by[b]["pos"][:2] for _, b, _ in id_pairs]).reshape(-1, 2)
        j_ref_dirs = np.array([ref_by[a]["dir"][:2] for a, _, _ in id_pairs]).reshape(-1, 2)
        j_mov_dirs = np.array([mov_by[b]["dir"][:2] for _, b, _ in id_pairs]).reshape(-1, 2)
        # The warp for the export and the QC is refitted on the decided joins, from the posed
        # ends, as on the image-coarse path: the warp above knows only the pairs of the one
        # search pass that the rigid fit used. An interface without joins keeps that warp.
        if len(id_pairs) >= 2:
            warp = fit_guarded_warp(
                j_mov,
                j_ref,
                rho=rho_k,
                src_tan=j_mov_dirs,
                dst_tan=j_ref_dirs,
                tangent_weight=warp_tangent_weight,
                **warp_kw,
            )
        # Shift spread on the real residual (before the warp), as on the image-coarse path.
        shifts = j_ref - j_mov
        j_conf = {
            **j_conf,
            "shift_incoherence_rho": (
                float(np.linalg.norm(np.std(shifts, axis=0)) / rho_k) if len(shifts) > 1 else np.inf
            ),
        }

        qc = assess_interface(
            warp.certificate,
            j_conf,
            j_ref_dirs,
            j_mov_dirs,
            min_match_fraction=qc_min_match_fraction,
            max_shift_incoherence_rho=qc_max_shift_incoherence_rho,
        )
        cut_pairs = _cut_vertical_jog(
            id_pairs,
            j_mov,
            j_ref,
            j_mov_dirs,
            j_ref_dirs,
            rho_k,
            cut_vertical_jog_rho,
        )
        results.append(InterfaceResult(coarse_pose, rel, warp, qc, j_conf, cut_pairs))

    poses = global_pose_refine(
        solver_interfaces,
        allow_scale=allow_scale,
        lambda_scale=lambda_scale,
        weights=weights,
    )
    accepted = all(r.qc.accepted for r in results)
    return StitchResult(poses=poses, interfaces=results, accepted=accepted)


_BOOTSTRAP_MAX_PASSES = 6
_BOOTSTRAP_MIN_GAIN = 0.01
# Join decisions in stage 2: decide, refit the warp on the decided pairs and decide again,
# until the joins repeat. This many decisions at most.
_JOIN_MAX_ROUNDS = 25


def _apply_warp_to_eps(endpoints, warp):
    """Copy boundary endpoints with their xy displaced by a fitted warp (id/dir kept)."""
    out = []
    for e in endpoints:
        pos = e["pos"].copy()
        pos[:2] = pos[:2] + warp.displacement(pos[:2][None, :])[0]
        out.append({**e, "pos": pos})
    return out


def _refit_frame(start_eps, id_pairs, ref_xy, rho, warp_kw):
    """The unwarped moving ends, moved by ONE guarded warp fitted on the given pairs.

    There is one warp at any time. It is fitted from where the paired moving ends lie in
    ``start_eps`` (before any warp) onto their partners ``ref_xy``, so a new warp replaces
    the one before it and is never applied on top of it: an end that is newly paired, or no
    longer paired, changes the whole field. Warps applied one on another pull the paired
    ends onto each other a little more with every pass, which the join decision then reads
    as a tighter offset spread than the data have.

    :param start_eps: all moving ends at their unwarped positions; ids are unique.
    :param id_pairs: ``(ref_id, mov_id, cost)`` of the pairs, row for row with ``ref_xy``.
    :return: the moved copy of ``start_eps``, or ``None`` when no safe warp exists.
    """
    start_xy = {int(e["id"]): e["pos"][:2] for e in start_eps}
    src = np.array([start_xy[int(b)] for _, b, _ in id_pairs]).reshape(-1, 2)
    warp = fit_guarded_warp(src, ref_xy, rho=rho, **warp_kw)
    return _apply_warp_to_eps(start_eps, warp) if warp.accepted else None


def _decide_in_frame(ref_eps, frame, start_eps, rho, warp_kw):
    """Stage 2 of :func:`_find_joins`: decide the joins, starting in an aligned frame.

    Runs the join decision in ``frame``, refits the warp on the decided pairs (see
    :func:`_refit_frame`) and decides again in that frame, until one of four things ends it:

    * ``"repeat"``: the decision returned joins that an earlier one returned. Nothing changes
      any more, or the joins go round in a loop;
    * ``"few joins"``: fewer than four joins, which cannot pin a warp;
    * ``"warp refused"``: no safe warp exists on the joins, so the frame cannot follow them;
    * ``"limit"``: :data:`_JOIN_MAX_ROUNDS` decisions were made.

    :param frame: the moving ends in the frame of the first decision.
    :param start_eps: the same ends before any warp.
    :return: ``decide_joins``' result tuple from the last decision; its confidence also
        carries ``join_rounds``, the number of decisions made, and ``join_stop``, which of
        the four ended the loop.
    """
    seen = []
    for rounds in range(1, _JOIN_MAX_ROUNDS + 1):
        out = decide_joins(ref_eps, frame, rho)
        _, rx, _, _, id_pairs = out
        joins = frozenset((a, b) for a, b, _ in id_pairs)
        if joins in seen:
            stop = "repeat"
        elif len(rx) < 4:
            stop = "few joins"
        elif rounds == _JOIN_MAX_ROUNDS:
            stop = "limit"
        else:
            seen.append(joins)
            refit = _refit_frame(start_eps, id_pairs, rx, rho, warp_kw)
            if refit is not None:
                frame = refit
                continue
            stop = "warp refused"
        break
    out[3].update(join_rounds=rounds, join_stop=stop)
    return out


def _find_joins(ref_eps, mov_c0, rho, match_kwargs, warp_kw):
    """Find the cross-gap joins of one interface in two stages.

    **Stage 1 — warp search.** When the coarse pose leaves a spatially varying residual, a
    single match drops displaced but true pairs: the search matcher's gates expect partners
    within about 1 ρ, and the uneven shrink leaves some 2–3 ρ apart. So each pass refits the
    guarded TPS warp on the pairs it found (see :func:`_refit_frame`), moves the unwarped
    moving ends by it and matches again with the same gates. A false neighbour is not pulled
    along coherently by a smooth field, so it still fails. The loop stops when the match
    fraction stops improving, when no safe warp exists, or after
    :data:`_BOOTSTRAP_MAX_PASSES`; the frame of the best pass is kept.

    **Stage 2 — join decision.** Starting in that frame :func:`matcher.decide_joins` decides
    which ends continue (see :func:`_decide_in_frame`). The search matcher pairs as many ends
    as its gates allow, which a warp needs but which also joins real microtubule ends to
    unrelated neighbours; the decision keeps a pair only when the continuation model
    prefers it.

    Returns ``(ref_xy, conf, id_pairs, first_frac, best_frac)``: the stage-2 joins, their
    confidence, and two stage-1 search fractions for the alignment checks. ``first_frac``
    (the first pass) lets the rotation rescue see a collapse that the bootstrap would lift
    above its gate; ``best_frac`` (the best pass) scores a pose for the scale gate and the
    rescue's stretch recovery, which were tuned on the search matcher.
    """
    start = [dict(e) for e in mov_c0]
    frame, best, best_frac, prev, first_frac = start, start, -1.0, -1.0, 0.0
    for i in range(_BOOTSTRAP_MAX_PASSES):
        _, rx, _, conf, id_pairs = match_sections(ref_eps, frame, rho, **match_kwargs)
        frac = conf.get("match_fraction", 0.0)
        if i == 0:
            first_frac = frac
        if frac > best_frac:
            best_frac, best = frac, frame
        if len(rx) < 4 or frac - prev < _BOOTSTRAP_MIN_GAIN:
            break
        prev = frac
        refit = _refit_frame(start, id_pairs, rx, rho, warp_kw)
        if refit is None:
            break
        frame = refit
    _, rx, _, conf, id_pairs = _decide_in_frame(ref_eps, best, start, rho, warp_kw)
    return rx, conf, id_pairs, first_frac, max(best_frac, 0.0)


def register_warps_to_coarse(
    coords_list,
    coarse_poses: List[Pose],
    face_zone_A: float = FACE_ZONE_A,
    warp_eps: float = 0.05,
    warp_omega_max: float = 1.0,
    warp_grid_n: int = 48,
    warp_pad: float = 0.1,
    qc_min_match_fraction: float = 0.3,
    qc_max_shift_incoherence_rho: float = 2.5,
    warp_tangent_weight: float = 0.0,
    cut_vertical_jog_rho: float = 2.0,
    progress: Optional[Callable[[int, int], None]] = None,
    **match_kwargs,
) -> StitchResult:
    """
    Fit the per-interface MT residual warp RELATIVE to a supplied coarse pose chain.

    This is the *fine* half of the coarse→fine pipeline (see
    project_coarse_fine_architecture). The image coarse
    (:func:`.image_pose.image_only_poses`) already fixes every section's **global**
    pose — translation + rotation + anisotropic scale, carried in the L-matrix —
    and that one pose is applied to BOTH the volume and the microtubule graph. This
    stage adds only the spatially-varying remainder: for each gap it matches the
    boundary MTs *in the already-coarse-aligned frame* and fits a foldover-guarded
    TPS warp on the leftover (the baking deformation a single global affine cannot
    represent).

    Crucially, **no rigid/affine is re-fit from the MT correspondences** — fitting
    one would force the spatially-varying field into a global transform and overfit
    the anisotropy (MTs don't carry the global aniso — the image does). The committed relative
    pose IS the image coarse, so the absolute poses returned are exactly
    ``coarse_poses``; the matched moving MTs land in the reference frame through that
    pose and the warp captures their residual displacement onto the reference MTs.

    :param coords_list: per-section spatial graphs ``[N, 4]`` ``[id, x, y, z]``.
    :param coarse_poses: absolute per-section image-coarse poses (length ``n``;
        section 0 = gauge). Applied to image and MTs alike upstream.
    :param warp_* / qc_*: TPS-warp and per-interface QC thresholds (as
        :func:`register_section_stack`).
    :param progress: optional ``(k, n_interfaces)`` callback fired per interface.
    :param match_kwargs: forwarded to ``matcher.match_sections``.
    :return: a ``StitchResult`` whose ``poses`` are ``coarse_poses`` unchanged and
        whose per-interface ``warp`` holds the MT residual. MT-free interfaces get a
        warp-less (but pose-accepted) record — the image-fill stage covers them.
    """
    n = len(coords_list)
    if n < 2:
        base = [dict(p) for p in coarse_poses] if coarse_poses else [dict(IDENTITY)]
        return StitchResult(poses=base, interfaces=[], accepted=n <= 1)

    rels = [compose_poses(invert_pose(coarse_poses[k]), coarse_poses[k + 1]) for k in range(n - 1)]
    results: List[InterfaceResult] = []
    for k in range(n - 1):
        if progress is not None:
            progress(k, n - 1)
        rel = rels[k]
        ref_eps = face_endpoints(coords_list[k], "top", face_zone_A)
        mov_eps = face_endpoints(coords_list[k + 1], "bottom", face_zone_A)
        if len(ref_eps) < 2 or len(mov_eps) < 2:
            results.append(_warpless_interface(rel))
            continue

        rho_k = geo.endpoint_rho(ref_eps)
        mov_c0 = geo.transform_endpoints(mov_eps, rel)
        warp_kw = dict(eps=warp_eps, omega_max=warp_omega_max, grid_n=warp_grid_n, pad=warp_pad)
        # Match in the already-coarse-aligned frame: stage 1 bootstraps the warp so a
        # spatially varying residual doesn't cost real cross-gap pairs, stage 2 decides the
        # joins in that frame (see _find_joins).
        ref_xy, conf, id_pairs, first_frac, search_frac = _find_joins(
            ref_eps, mov_c0, rho_k, match_kwargs, warp_kw
        )
        if len(ref_xy) < 2:
            results.append(_warpless_interface(rel))
            continue

        # Re-fit ONE guard-safe warp from the joined pairs in the ORIGINAL coarse
        # frame (map each match back to its rel-posed moving position by MT id), so the
        # export carries a single field per interface — the two stages only DISCOVER
        # the pairs; the warp and QC are then computed on the true, un-pre-warped
        # residual. ref endpoints are never pre-warped, so ref_xy is already correct.
        id_to_xy = {int(e["id"]): np.asarray(e["pos"][:2], float) for e in mov_c0}
        mov_xy_c = np.array([id_to_xy[int(ip[1])] for ip in id_pairs])
        # In the pre-warped frame the matched shift is ~0 (it would trivially pass the
        # incoherence gate); recompute it on the real residual instead.
        shifts = ref_xy - mov_xy_c
        conf = {
            **conf,
            "match_fraction_single": float(first_frac),
            "match_fraction_search": float(search_frac),
            "shift_incoherence_rho": (
                float(np.linalg.norm(np.std(shifts, axis=0)) / rho_k) if len(ref_xy) > 1 else np.inf
            ),
        }
        ref_dirs = _dirs_for(ref_xy, ref_eps)
        mov_dirs = _dirs_for(mov_xy_c, mov_c0)  # already posed by rel

        # The tangent-continuity term (gentle, guarded) nudges matched shallow-MT stubs toward
        # continuity across the seam; near-vertical stubs (unreliable in-plane tangent) are
        # skipped inside fit_guarded_warp, and the vorticity/detJ guard stays authoritative.
        warp = fit_guarded_warp(
            mov_xy_c,
            ref_xy,
            rho=rho_k,
            src_tan=mov_dirs,
            dst_tan=ref_dirs,
            tangent_weight=warp_tangent_weight,
            **warp_kw,
        )

        qc = assess_interface(
            warp.certificate,
            conf,
            ref_dirs,
            mov_dirs,
            min_match_fraction=qc_min_match_fraction,
            max_shift_incoherence_rho=qc_max_shift_incoherence_rho,
        )
        # Cut split-blind wrong matches: near-vertical pairs with a large residual lateral jog
        # (split_chains can't judge them by direction). Conservative — only the genuine outliers.
        id_pairs = _cut_vertical_jog(
            id_pairs,
            mov_xy_c,
            ref_xy,
            mov_dirs,
            ref_dirs,
            rho_k,
            cut_vertical_jog_rho,
        )
        results.append(InterfaceResult(dict(rel), dict(rel), warp, qc, conf, id_pairs))

    accepted = all(r.qc.accepted for r in results)
    return StitchResult(
        poses=[dict(p) for p in coarse_poses], interfaces=results, accepted=accepted
    )


# Anisotropy recovery in the MT rescue. When the image coarse FAILED on an interface (so it
# never fit that interface's per-axis stretch — unlike every interface where the image
# committed aniso=(sx,sy)), the dense MTs are the only remaining source. If the MTs show a
# residual stretch above this gate, recover an anisotropic affine from the correspondences and
# adopt it (the symmetric inverse of gate_coarse_scale, which DROPS a bad image scale). Gated
# high so a healthy residual never trips it: where the image already applied its aniso the
# residual is ~unit (ratio ~1.01 on Monopoles); only a genuine missed stretch (rescued
# sec01->sec02, ratio ~1.10, closes ~72% of the boundary gap) clears it.
_RESCUE_ANISO_GATE = 0.05
_RESCUE_ANISO_MIN_PAIRS = 12


def _rescue_relative(coords_ref, coords_mov, face_zone_A, search_kwargs, match_kwargs):
    """Re-estimate one interface's relative pose from the MTs (rotation search +
    rigid fit, then optional anisotropy recovery), to rescue an interface where the
    image coarse rotation failed.

    Adoption is decided by the DIRECT criterion — does the re-estimated rotation make
    the MTs actually match (its post-fit match fraction, the caller's gate) — not by
    the rotation search's own ``confident`` flag, which is an unreliable proxy here: on
    the real Monopoles sec01→sec02 the CPD angle was flagged *not* confident
    (flip_ratio 1.00) yet it produced the best production match and was the correct
    rescue. A wrong rotation cannot produce a good MT match, so the gate is the safety.

    Returns ``(rel, match_fraction, mt_angle)`` or ``None`` when too few endpoints or
    the search yields no usable fit. (The decoy-robust multi-seed CPD is the default
    search; the full gated sweep is left out — it is prohibitively slow on a
    thousand-endpoint bundle and the match gate already rejects a bad estimate.)
    """
    ref_eps = face_endpoints(coords_ref, "top", face_zone_A)
    mov_eps = face_endpoints(coords_mov, "bottom", face_zone_A)
    if len(ref_eps) < 3 or len(mov_eps) < 3:
        return None
    rho = geo.endpoint_rho(ref_eps)
    est = global_rotation_search(ref_eps, mov_eps, rho, **(search_kwargs or {"use_cpd": True}))
    seed = _centroid_rotation_seed(est.angle, mov_eps)
    best = _evaluate_seed(seed, ref_eps, mov_eps, rho, False, match_kwargs, fit=True)
    if best is None:
        return None
    rel, mf, aniso = best["rel"], float(best["match_fraction"]), None
    # Recover this interface's anisotropy from the MTs (the image coarse failed, so it never
    # could). The stretch lives in the PERIPHERAL MTs, which only match once the warp bootstrap
    # pulls them in — the single-pass rescue match is the central, near-aligned subset and
    # under-reads the aniso (sec01->sec02: 1.02 single-pass vs 1.10 dense). So fit the affine on
    # the DENSE register_warps_to_coarse correspondences, and adopt it only when the stretch is
    # genuine (> gate) AND it does not hurt the (bootstrapped) match — a spurious affine
    # overfitting the spatially-varying field would not hold its match when re-applied.
    rr = register_warps_to_coarse(
        [coords_ref, coords_mov],
        [dict(IDENTITY), dict(rel)],
        face_zone_A=face_zone_A,
        **match_kwargs,
    )
    pairs = rr.interfaces[0].id_pairs if rr.interfaces else []
    if len(pairs) >= _RESCUE_ANISO_MIN_PAIRS:
        ref_by = {int(e["id"]): np.asarray(e["pos"][:2], float) for e in ref_eps}
        mov_by = {int(e["id"]): np.asarray(e["pos"][:2], float) for e in mov_eps}
        pr = [ref_by[int(ri)] for ri, mi, _ in pairs if int(ri) in ref_by and int(mi) in mov_by]
        pm = [mov_by[int(mi)] for ri, mi, _ in pairs if int(ri) in ref_by and int(mi) in mov_by]
        if len(pr) >= _RESCUE_ANISO_MIN_PAIRS:
            lin, t = fit_affine_2d(pr, pm)  # mov-local -> ref-local
            sv = np.linalg.svd(lin, compute_uv=False)
            m_cur = float(rr.interfaces[0].confidence.get("match_fraction_search", mf))
            if sv[1] > 1e-9 and sv[0] / sv[1] - 1.0 > _RESCUE_ANISO_GATE:
                rel_aff = pose_from_matrix(lin, t)
                m_aff = _seed_match_fraction(
                    coords_ref, coords_mov, rel_aff, face_zone_A, match_kwargs
                )
                if m_aff >= m_cur:
                    rel, mf, aniso = rel_aff, m_aff, (float(sv[0]), float(sv[1]))
    return rel, mf, float(est.angle), aniso


def rescue_coarse_poses(
    coords_list,
    coarse_poses,
    match_fractions,
    *,
    face_zone_A: float = FACE_ZONE_A,
    match_gate: float = 0.3,
    search_kwargs=None,
    **match_kwargs,
):
    """Rescue interfaces where the image coarse rotation failed, using the MTs.

    The image-driven coarse is reliable almost everywhere, but on an occasional
    hard interface (large drift, low overlap, and — on MT-bundle samples — no
    nuclear contour to cross-check) it can commit a grossly wrong rotation. The MT
    match fraction is the detector: *a wrong rotation collapses the match*. Where
    that match is below ``match_gate``, this re-estimates the rotation from the
    (dense) MTs and **adopts it only when the MT estimate is confident AND it
    clears the gate AND it beats the image's match** — so a rescue can never make
    an interface worse. A genuinely sparse interface, or a correct large rotation
    that already matched well, is left untouched.

    :param match_fractions: per-interface MT match fraction from a first
        :func:`register_warps_to_coarse` pass (length ``n-1``).
    :param search_kwargs: forwarded to :func:`global_rotation_search` (e.g.
        ``{"use_cpd": True, ...}`` for the decoy-robust multi-seed search).
    :return: ``(poses, rescues)`` — the corrected absolute pose chain (unchanged
        where nothing was rescued) and a list of
        ``(k, image_angle, mt_angle, image_match, mt_match, aniso)`` for logging,
        where ``aniso`` is the recovered ``(sx, sy)`` or ``None``.
    """
    n = len(coords_list)
    if n < 2:
        return [dict(p) for p in coarse_poses], []
    rels = [compose_poses(invert_pose(coarse_poses[k]), coarse_poses[k + 1]) for k in range(n - 1)]
    rescues = []
    for k in range(n - 1):
        if k >= len(match_fractions) or match_fractions[k] >= match_gate:
            continue
        out = _rescue_relative(
            coords_list[k],
            coords_list[k + 1],
            face_zone_A,
            search_kwargs,
            match_kwargs,
        )
        if out is None:
            continue
        rel_mt, mf_mt, ang_mt, aniso_mt = out
        if mf_mt >= match_gate and mf_mt > match_fractions[k]:
            img_ang = float(rels[k].get("Angle", 0.0))
            rels[k] = rel_mt
            rescues.append((k, img_ang, ang_mt, float(match_fractions[k]), mf_mt, aniso_mt))
    if not rescues:
        return [dict(p) for p in coarse_poses], []
    new_poses = [dict(coarse_poses[0])]
    for k in range(n - 1):
        new_poses.append(compose_poses(new_poses[-1], rels[k]))
    return new_poses, rescues


# Below this singular-value deviation from 1 a relative pose carries no meaningful scale,
# so the scale-gate skips it (the ~unit-scale majority of interfaces costs nothing). The
# floor clears the real per-axis stretch of the *helpful* aniso interfaces on Monopoles
# (max dev ~0.083) so those still get scored — and kept, because the full pose wins.
_SCALE_GATE_MIN_SV_DEV = 0.05
# Rotation-only must beat the full image scale by at least this MT-match margin to drop
# the scale — well clear of match noise, so a genuinely helpful aniso is never dropped.
_SCALE_GATE_MARGIN = 0.10


def _seed_match_fraction(coords_ref, coords_mov, seed, face_zone_A, match_kwargs):
    """Stage-1 search match fraction of one interface under a relative ``seed`` pose.

    Scores through the SAME path the export uses —
    :func:`register_warps_to_coarse` on the two sections, reading the best pass of the warp
    **bootstrap** (``match_fraction_search``) — not a single match, and not the decided
    joins, which answer a different question. This matters: a single match badly
    under-reads rotation-only (it keeps the scale-fit translation and never recovers the
    residual), so a single-pass comparison would wrongly favour the overfit scale; the
    bootstrap recovers the residual and reveals rotation-only's true quality. ``0.0`` when
    the interface yields no warp.
    """
    r = register_warps_to_coarse(
        [coords_ref, coords_mov],
        [dict(IDENTITY), dict(seed)],
        face_zone_A=face_zone_A,
        **match_kwargs,
    )
    if not r.interfaces:
        return 0.0
    return float(r.interfaces[0].confidence.get("match_fraction_search", 0.0))


def gate_coarse_scale(
    coords_list,
    coarse_poses,
    *,
    face_zone_A: float = FACE_ZONE_A,
    match_gate: float = 0.3,
    scale_margin: float = _SCALE_GATE_MARGIN,
    min_sv_dev: float = _SCALE_GATE_MIN_SV_DEV,
    full_match_fractions=None,
    **match_kwargs,
):
    """Drop an interface's image-coarse scale where the dense MTs match clearly better
    WITHOUT it.

    The image coarse is reliable almost everywhere, but on an occasional interface the
    affine refine can overfit a stretch the section does not have (a registration artifact)
    that warps the volume corner by thousands of Å. Real sections can differ in area by up
    to 17% (FemalePN), so the size of a stretch alone does not tell. The MTs are the
    detector: *a wrong scale collapses
    the match while rotation-only recovers it*. For each interface whose relative pose
    carries a non-trivial scale (singular-value deviation > ``min_sv_dev``), this scores
    the MT match under the full image pose vs rotation-only; when rotation-only clears
    ``match_gate`` AND beats the full pose by ``scale_margin`` it drops the scale to
    rotation-only (translation kept) and re-accumulates the absolute chain. A genuine
    aniso — which makes the FULL pose match better — is left untouched, so the gate can
    never make an interface worse. This is the SCALE analogue of
    :func:`rescue_coarse_poses` (which rescues a wrong rotation); the two target disjoint
    interfaces (rescue: match below gate; gate: rotation-only beats a committed scale).

    :param full_match_fractions: optional per-interface ``match_fraction_search`` from the first
        :func:`register_warps_to_coarse` pass, reused as the full-pose score (``None`` per
        entry forces a fresh score — pass ``None`` for any rescued interface whose rel
        changed). Saves one bootstrap registration per scored interface, exactly.
    :return: ``(poses, gated)`` — the corrected absolute pose chain (unchanged where
        nothing was gated) and a list of ``(k, det_before, full_match, rot_match)`` for
        logging.
    """
    n = len(coords_list)
    if n < 2:
        return [dict(p) for p in coarse_poses], []
    rels = [compose_poses(invert_pose(coarse_poses[k]), coarse_poses[k + 1]) for k in range(n - 1)]
    gated = []
    for k in range(n - 1):
        rel = rels[k]
        sv = np.linalg.svd(linear_part(rel), compute_uv=False)
        if max(abs(sv[0] - 1.0), abs(sv[1] - 1.0)) <= min_sv_dev:
            continue  # ~unit scale: nothing to gate
        # Rotation-only seed = rotate the moving cloud IN PLACE about its centroid (the
        # rescue's seed). Keeping the scale-fit translation instead misplaces the section
        # (that translation was fit FOR the bad scale); rotating in place lets the
        # register recover the true translation, the same way the export will.
        mov_eps = face_endpoints(coords_list[k + 1], "bottom", face_zone_A)
        if len(mov_eps) < 3:
            continue
        rot_rel = _centroid_rotation_seed(float(rel["Angle"]), mov_eps)
        # The "full pose" match under this interface's (unchanged) rel was already computed by
        # the first register_warps_to_coarse pass — reuse it instead of re-registering. The
        # caller passes None for any interface whose rel changed upstream (a rescue), forcing a
        # fresh score there. Same number, ~half the gate's registrations.
        m_full = (
            full_match_fractions[k]
            if full_match_fractions is not None and full_match_fractions[k] is not None
            else _seed_match_fraction(
                coords_list[k], coords_list[k + 1], rel, face_zone_A, match_kwargs
            )
        )
        m_rot = _seed_match_fraction(
            coords_list[k], coords_list[k + 1], rot_rel, face_zone_A, match_kwargs
        )
        if m_rot >= match_gate and m_rot > m_full + scale_margin:
            gated.append((k, float(np.linalg.det(linear_part(rel))), m_full, m_rot))
            rels[k] = rot_rel
    if not gated:
        return [dict(p) for p in coarse_poses], []
    new_poses = [dict(coarse_poses[0])]
    for k in range(n - 1):
        new_poses.append(compose_poses(new_poses[-1], rels[k]))
    return new_poses, gated
