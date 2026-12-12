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

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from pandorica.stitch import geometry as geo
from pandorica.stitch.matching.cross_guard import guard_crossings
from pandorica.stitch.matching.matcher import (
    MatchResult,
    MatchSettings,
    decide_joins,
    dedupe_endpoints,
)
from pandorica.stitch.matching.mt_endpoints import FACE_ZONE_A, FaceEnds, face_endpoints
from pandorica.stitch.transform.warp import GuardedWarp, WarpSettings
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
from pandorica.stitch.pipeline.parallel import SERIAL, CutPool
from pandorica.stitch.refine.settings import RefineSettings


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
    id_pairs: list[tuple[int, int, float]] = field(default_factory=list)


@dataclass
class StitchResult:
    """Full registration-core result over a section stack."""

    poses: list[Pose]  # absolute per-section poses (section 0 = identity)
    interfaces: list[InterfaceResult]
    accepted: bool = field(default=False)


@dataclass(frozen=True)
class CutSettings:
    """The settings of one cut's microtubule stage: how far from the face an end may lie, the
    matcher, the warp, the interface check and the jog cut. The defaults are those of
    :func:`register_warps_to_coarse`."""

    face_zone_A: float = FACE_ZONE_A
    match: MatchSettings = field(default_factory=MatchSettings)
    warp: WarpSettings = field(default_factory=WarpSettings)
    qc_min_match_fraction: float = 0.3
    qc_max_shift_incoherence_rho: float = 2.5
    cut_vertical_jog_rho: float = 2.0


class SeedFit(NamedTuple):
    """How well the moving ends match under one coarse seed (see :func:`_evaluate_seed`)."""

    score: float  # post-rigid residual (ρ) plus the tangent break / 45°
    residual: float
    match_fraction: float
    seed: Pose
    ref_xy: np.ndarray
    mov_xy: np.ndarray  # under the seed
    confidence: dict
    rel: Pose  # mov-local -> ref-local


class JoinSearch(NamedTuple):
    """What :func:`_find_joins` found at one cut: the decided joins, their confidence, and two
    match fractions of the warp search (its first pass and its best)."""

    ref_xy: np.ndarray
    confidence: dict
    id_pairs: list[tuple[int, int, float]]
    first_fraction: float
    best_fraction: float


class RescueFit(NamedTuple):
    """A relative pose re-estimated from the microtubules (see :func:`_rescue_relative`)."""

    rel: Pose
    match_fraction: float
    mt_angle: float
    aniso: tuple[float, float] | None  # recovered (sx, sy), or None


def _dirs_for(xy: np.ndarray, ends: FaceEnds) -> np.ndarray:
    """Look up the in-plane tangent of each matched point by its exact-nearest end."""
    if len(xy) == 0 or not len(ends):
        return np.empty((0, 2))
    _, idx = cKDTree(ends.xy).query(xy)
    return ends.dir[idx, :2]


def _centroid_rotation_seed(angle, mov_eps, ref_eps=None) -> Pose:
    """A seed pose that rotates mov endpoints by ``angle`` about their centroid.

    Used to inject an image-derived coarse rotation: rotating in place keeps the
    cloud near the reference so the MT matcher's distance gate still engages, then
    matching recovers the residual translation. With ``ref_eps`` the rotated cloud is
    also moved onto the reference centroid, as the rotation search aligns them: for
    sections whose own frames are offset by more than the matcher's distance gate.
    """
    mc = mov_eps.xy.mean(0)
    shift = (0.0, 0.0) if ref_eps is None else ref_eps.xy.mean(0) - mc
    return geo.centroid_pose(float(angle), *shift, mc)


def _evaluate_seed(
    seed, ref_eps, mov_eps, rho, allow_scale, match: MatchSettings, fit=True
) -> SeedFit | None:
    """
    Match under a coarse ``seed`` and return its quality + relative transform.

    Returns a :class:`SeedFit`: the score (post-rigid residual + MT-tangent break), the
    residual (ρ), the match fraction, the matched points, and the recovered relative rigid
    ``rel`` (mov-local → ref-local). ``None`` if too few matches.

    ``fit`` (default ``True``) re-fits a rigid/similarity ``rel`` from the MT
    correspondences. Pass ``fit=False`` to keep the supplied ``seed`` *as* the
    committed relative pose — used by the image-coarse path, where ``seed`` is
    the per-interface image pose (translation + rotation + anisotropic scale in
    its L-matrix) and the MT residual belongs in the warp, not in a re-fit rigid
    (fitting one from MT endpoints overfits the spatially-varying baking field —
    see project_coarse_fine_architecture).
    """
    mov_c = mov_eps.moved(seed)
    found = match.match(ref_eps, mov_c, rho)
    rx, mxc, cf = found.ref_xy, found.mov_xy, found.confidence
    if len(rx) < 3:
        return None
    b_local = apply_pose(invert_pose(seed), mxc)
    if fit:
        ang, tx, ty, sc = fit_rigid_transform_2d(rx, b_local, allow_scale=allow_scale)
        rel = make_pose(ang, tx, ty, sc)
    else:
        rel = seed
    residual = float(np.sqrt(((apply_pose(rel, b_local) - rx) ** 2).sum(1).mean()) / rho)
    # mov_c's directions already carry the seed; rotate by what rel adds on top of it.
    rot = make_pose(rel.angle - seed.angle)
    tang = tangent_discontinuity_deg(_dirs_for(rx, ref_eps), apply_pose(rot, _dirs_for(mxc, mov_c)))
    return SeedFit(residual + tang / 45.0, residual, cf["match_fraction"], seed, rx, mxc, cf, rel)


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
    return InterfaceResult(IDENTITY, IDENTITY, GuardedWarp(cert, 0.0, False, None), qc, {}, [])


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
    return InterfaceResult(rel, rel, GuardedWarp(cert, 0.0, False, None), qc, {}, [])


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
    return [ip for ip, d in zip(id_pairs, drop, strict=True) if not d]


def register_section_stack(
    coords_list,
    coarse_angles: list[float],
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
    progress: Callable[[int, int], None] | None = None,
    pool: CutPool = SERIAL,
    section_names: Sequence[str] | None = None,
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
    :param progress: optional ``(k, n_interfaces)`` callback fired as interface ``k`` is
        finished, so a long stack can stream live progress.
    :param section_names: the names of the sections, so that a cut that fails is named as
        the log names it (``"a->b"``); by default it is named by its index.
    :param pool: the processes that register the cuts (see :func:`.parallel.cut_pool`); by
        default every cut is registered in this process.
    :param match_kwargs: settings of :class:`.MatchSettings` (the thresholds of
        :func:`matcher.match_sections`).
    :return: a ``StitchResult`` with absolute poses, per-interface records, and an
        overall accept flag (all interfaces certified).
    """
    n = len(coords_list)
    check_section_names(section_names, n)
    if n < 2:
        return StitchResult(poses=[IDENTITY] * max(n, 1), interfaces=[], accepted=n <= 1)

    cut = CutSettings(
        face_zone_A=face_zone_A,
        match=MatchSettings(**match_kwargs),
        warp=WarpSettings(warp_eps, warp_omega_max, warp_grid_n, warp_pad, warp_tangent_weight),
        qc_min_match_fraction=qc_min_match_fraction,
        qc_max_shift_incoherence_rho=qc_max_shift_incoherence_rho,
        cut_vertical_jog_rho=cut_vertical_jog_rho,
    )
    # Convention: top face of section k ↔ bottom face of section k+1. The ends carry their
    # traces for the crossing guard in the join decision.
    tasks = [
        (
            face_endpoints(coords_list[k], "top", face_zone_A, with_trace=True),
            face_endpoints(coords_list[k + 1], "bottom", face_zone_A, with_trace=True),
            coarse_angles[k],
            allow_scale,
            cut,
        )
        for k in range(n - 1)
    ]
    cuts = pool.map(
        _register_cut,
        tasks,
        labels=[_cut_label(k, section_names) for k in range(n - 1)],
        done=(lambda k: progress(k, n - 1)) if progress is not None else None,
    )
    results = [c.interface for c in cuts]
    solver_interfaces = [c.solver_pairs for c in cuts]
    weights = [c.weight for c in cuts]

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
# The crossing guard's thresholds, run on the last decision of stage 2.
_GUARD = RefineSettings()


class RegisteredCut(NamedTuple):
    """One cut of :func:`register_section_stack`: its record, the matched points for the
    global solve (reference points, moving points in their own section's frame) and the
    cut's weight in that solve."""

    interface: InterfaceResult
    solver_pairs: tuple[np.ndarray, np.ndarray]
    weight: float


def _failed_cut(reason: str) -> RegisteredCut:
    return RegisteredCut(_failed_interface(reason), (np.empty((0, 2)), np.empty((0, 2))), 0.0)


def check_section_names(section_names: Sequence[str] | None, n: int) -> None:
    """Raise a ``ValueError`` unless ``section_names`` is ``None`` or names all ``n`` sections."""
    if section_names is not None and len(section_names) != n:
        raise ValueError(f"{len(section_names)} section names for {n} sections")


def _cut_label(k: int, names: Sequence[str] | None = None) -> str:
    if names is not None:
        return f"{names[k]}->{names[k + 1]}"
    return f"the cut between sections {k} and {k + 1}"


def _register_cut(
    ref_eps: FaceEnds, mov_eps: FaceEnds, coarse_angle: float, allow_scale: bool, cut: CutSettings
) -> RegisteredCut:
    """One cut of :func:`register_section_stack`: seed, match and fit the relative pose, find
    the joins and fit the warp on them."""
    if len(ref_eps) < 2 or len(mov_eps) < 2:
        return _failed_cut("too few boundary endpoints")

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
        _centroid_rotation_seed(coarse_angle, mov_eps),
        _centroid_rotation_seed(coarse_angle, mov_eps, ref_eps),
    ):
        ev = _evaluate_seed(seed, ref_eps, mov_eps, rho_k, allow_scale, cut.match)
        if ev and (best is None or ev.match_fraction > best.match_fraction):
            best = ev
    if best is None or best.match_fraction < 0.3:
        ident = _evaluate_seed(IDENTITY, ref_eps, mov_eps, rho_k, allow_scale, cut.match)
        if ident and (best is None or ident.match_fraction > best.match_fraction):
            best = ident

    if best is None:
        return _failed_cut("too few matches")

    coarse_pose = best.seed
    ref_xy, mov_xy_c, conf, rel = best.ref_xy, best.mov_xy, best.confidence, best.rel
    if len(ref_xy) < 2:
        return _failed_cut("too few matches")

    # Matched moving points back to section k+1 local coordinates.
    B = apply_pose(invert_pose(coarse_pose), mov_xy_c)
    A = ref_xy
    # Confidence weight: a low-match / incoherent interface should not impose
    # its (possibly ambiguous) transform as strongly in the global solve.
    weight = conf.get("match_fraction", 0.0) ** 2

    ref_dirs = _dirs_for(ref_xy, ref_eps)
    mov_rel = mov_eps.moved(rel)
    mov_dirs_aligned = _dirs_for(apply_pose(rel, B), mov_rel)

    # Residual warp on top of the selected relative rigid (with the gentle, guarded
    # tangent-continuity term on reliable shallow-MT stubs).
    warp = cut.warp.fit(apply_pose(rel, B), A, rho_k, src_tan=mov_dirs_aligned, dst_tan=ref_dirs)

    # The search matches above aligned the sections. The joins are found from the posed
    # ends as on the image-coarse path: search and refit the warp, then decide (see
    # _find_joins).
    found = _find_joins(ref_eps, mov_rel, rho_k, cut.match, cut.warp)
    j_conf, id_pairs = found.confidence, found.id_pairs
    ref_rows = ref_eps.index_of([a for a, _, _ in id_pairs])
    mov_rows = mov_rel.index_of([b for _, b, _ in id_pairs])
    j_ref = ref_eps.xy[ref_rows].reshape(-1, 2)
    j_mov = mov_rel.xy[mov_rows].reshape(-1, 2)
    j_ref_dirs = ref_eps.dir[ref_rows, :2].reshape(-1, 2)
    j_mov_dirs = mov_rel.dir[mov_rows, :2].reshape(-1, 2)
    # The warp for the export and the QC is refitted on the decided joins, from the posed
    # ends, as on the image-coarse path: the warp above knows only the pairs of the one
    # search pass that the rigid fit used. An interface without joins keeps that warp.
    if len(id_pairs) >= 2:
        warp = cut.warp.fit(j_mov, j_ref, rho_k, src_tan=j_mov_dirs, dst_tan=j_ref_dirs)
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
        min_match_fraction=cut.qc_min_match_fraction,
        max_shift_incoherence_rho=cut.qc_max_shift_incoherence_rho,
    )
    cut_pairs = _cut_vertical_jog(
        id_pairs,
        j_mov,
        j_ref,
        j_mov_dirs,
        j_ref_dirs,
        rho_k,
        cut.cut_vertical_jog_rho,
    )
    return RegisteredCut(
        InterfaceResult(coarse_pose, rel, warp, qc, j_conf, cut_pairs), (A, B), weight
    )


def _apply_warp_to_eps(ends: FaceEnds, warp) -> FaceEnds:
    """A copy of the ends with their xy displaced by a fitted warp.

    The warp is evaluated one end at a time: a batched evaluation rounds differently in the
    last bit, and the stitch is checked to be byte-identical across versions.
    """
    xy = np.array([p + warp.displacement(p[None, :])[0] for p in ends.xy]).reshape(-1, 2)
    return ends.with_xy(xy)


def _refit_frame(start_eps, id_pairs, ref_xy, rho, warp: WarpSettings):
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
    src = start_eps.xy[start_eps.index_of([b for _, b, _ in id_pairs])].reshape(-1, 2)
    fitted = warp.fit(src, ref_xy, rho)
    return _apply_warp_to_eps(start_eps, fitted) if fitted.accepted else None


def _decide_in_frame(ref_eps, frame, start_eps, rho, warp: WarpSettings) -> MatchResult:
    """Stage 2 of :func:`_find_joins`: decide the joins, starting in an aligned frame.

    Runs the join decision in ``frame``, refits the warp on the decided pairs (see
    :func:`_refit_frame`) and decides again in that frame, until one of four things ends it:

    * ``"repeat"``: the decision returned joins that an earlier one returned. Nothing changes
      any more, or the joins go round in a loop;
    * ``"few joins"``: fewer than four joins, which cannot pin a warp;
    * ``"warp refused"``: no safe warp exists on the joins, so the frame cannot follow them;
    * ``"limit"``: :data:`_JOIN_MAX_ROUNDS` decisions were made.

    The crossing guard (:func:`.cross_guard.guard_crossings`) then corrects or refuses the
    joins of the last decision that make an X with a parallel neighbour, in that decision's
    frame and among the ends it saw (deduplicated as it deduplicates them), so the caller
    fits its final warp on the corrected joins. The guard needs the ends' traces; without
    them it changes nothing.

    :param frame: the moving ends in the frame of the first decision.
    :param start_eps: the same ends before any warp.
    :return: the :class:`.MatchResult` of the last decision, after the guard; its confidence
        also carries ``join_rounds``, the number of decisions made, ``join_stop``, which of
        the four ended the loop, and ``join_guard`` when the guard changed a join.
    """
    seen = []
    for rounds in range(1, _JOIN_MAX_ROUNDS + 1):
        out = decide_joins(ref_eps, frame, rho)
        joins = frozenset((a, b) for a, b, _ in out.id_pairs)
        if joins in seen:
            stop = "repeat"
        elif len(out.ref_xy) < 4:
            stop = "few joins"
        elif rounds == _JOIN_MAX_ROUNDS:
            stop = "limit"
        else:
            seen.append(joins)
            refit = _refit_frame(start_eps, out.id_pairs, out.ref_xy, rho, warp)
            if refit is not None:
                frame = refit
                continue
            stop = "warp refused"
        break
    out.confidence.update(join_rounds=rounds, join_stop=stop)
    out, _ = guard_crossings(
        dedupe_endpoints(ref_eps, rho), dedupe_endpoints(frame, rho), out, _GUARD
    )
    return out


def _find_joins(ref_eps, mov_c0, rho, match: MatchSettings, warp: WarpSettings) -> JoinSearch:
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

    Returns a :class:`JoinSearch`: the stage-2 joins, their confidence, and two stage-1 search
    fractions for the alignment checks. ``first_fraction`` (the first pass) lets the rotation
    rescue see a collapse that the bootstrap would lift above its gate; ``best_fraction`` (the
    best pass) scores a pose for the scale gate and the rescue's stretch recovery, which were
    tuned on the search matcher.
    """
    start = mov_c0
    frame, best, best_frac, prev, first_frac = start, start, -1.0, -1.0, 0.0
    for i in range(_BOOTSTRAP_MAX_PASSES):
        found = match.match(ref_eps, frame, rho)
        frac = found.confidence.get("match_fraction", 0.0)
        if i == 0:
            first_frac = frac
        if frac > best_frac:
            best_frac, best = frac, frame
        if len(found.ref_xy) < 4 or frac - prev < _BOOTSTRAP_MIN_GAIN:
            break
        prev = frac
        refit = _refit_frame(start, found.id_pairs, found.ref_xy, rho, warp)
        if refit is None:
            break
        frame = refit
    joins = _decide_in_frame(ref_eps, best, start, rho, warp)
    return JoinSearch(
        joins.ref_xy, joins.confidence, joins.id_pairs, first_frac, max(best_frac, 0.0)
    )


def register_warps_to_coarse(
    coords_list,
    coarse_poses: list[Pose],
    face_zone_A: float = FACE_ZONE_A,
    warp_eps: float = 0.05,
    warp_omega_max: float = 1.0,
    warp_grid_n: int = 48,
    warp_pad: float = 0.1,
    qc_min_match_fraction: float = 0.3,
    qc_max_shift_incoherence_rho: float = 2.5,
    warp_tangent_weight: float = 0.0,
    cut_vertical_jog_rho: float = 2.0,
    progress: Callable[[int, int], None] | None = None,
    pool: CutPool = SERIAL,
    section_names: Sequence[str] | None = None,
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
    :param progress: optional ``(k, n_interfaces)`` callback fired as interface ``k`` is
        finished.
    :param section_names: the names of the sections, so that a cut that fails is named as
        the log names it (``"a->b"``); by default it is named by its index.
    :param pool: the processes that warp the cuts (see :func:`.parallel.cut_pool`); by default
        every cut is warped in this process.
    :param match_kwargs: settings of :class:`.MatchSettings` (the thresholds of
        :func:`matcher.match_sections`).
    :return: a ``StitchResult`` whose ``poses`` are ``coarse_poses`` unchanged and
        whose per-interface ``warp`` holds the MT residual. MT-free interfaces get a
        warp-less (but pose-accepted) record — the image-fill stage covers them.
    """
    n = len(coords_list)
    check_section_names(section_names, n)
    if n < 2:
        base = list(coarse_poses) if coarse_poses else [IDENTITY]
        return StitchResult(poses=base, interfaces=[], accepted=n <= 1)

    cut = CutSettings(
        face_zone_A=face_zone_A,
        match=MatchSettings(**match_kwargs),
        warp=WarpSettings(warp_eps, warp_omega_max, warp_grid_n, warp_pad, warp_tangent_weight),
        qc_min_match_fraction=qc_min_match_fraction,
        qc_max_shift_incoherence_rho=qc_max_shift_incoherence_rho,
        cut_vertical_jog_rho=cut_vertical_jog_rho,
    )
    results = warp_cuts(coords_list, coarse_poses, range(n - 1), cut, pool, progress, section_names)
    accepted = all(r.qc.accepted for r in results)
    return StitchResult(poses=list(coarse_poses), interfaces=results, accepted=accepted)


def warp_cuts(
    coords_list,
    coarse_poses: list[Pose],
    cuts,
    cut: CutSettings,
    pool: CutPool = SERIAL,
    progress: Callable[[int, int], None] | None = None,
    section_names: Sequence[str] | None = None,
) -> list[InterfaceResult]:
    """The warp stage of :func:`register_warps_to_coarse` for the cuts ``cuts`` only (cut
    ``k`` lies between sections ``k`` and ``k + 1``), in that order.

    :param progress: optional ``(k, n_cuts)`` callback fired as cut ``k`` is finished.
    :param section_names: the names of the sections, so that a cut that fails is named as
        the log names it (``"a->b"``); by default it is named by its index.
    """
    check_section_names(section_names, len(coords_list))
    cuts = list(cuts)
    # The ends carry their traces for the crossing guard in the join decision.
    tasks = [
        (
            face_endpoints(coords_list[k], "top", cut.face_zone_A, with_trace=True),
            face_endpoints(coords_list[k + 1], "bottom", cut.face_zone_A, with_trace=True),
            compose_poses(invert_pose(coarse_poses[k]), coarse_poses[k + 1]),
            cut,
        )
        for k in cuts
    ]
    return pool.map(
        _warp_cut,
        tasks,
        labels=[_cut_label(k, section_names) for k in cuts],
        done=(lambda i: progress(cuts[i], len(cuts))) if progress is not None else None,
    )


def _warp_cut(ref_eps: FaceEnds, mov_eps: FaceEnds, rel: Pose, cut: CutSettings) -> InterfaceResult:
    """The microtubule stage of one cut under its coarse relative pose ``rel`` (see
    :func:`register_warps_to_coarse`): the joins, and one guarded warp fitted on them."""
    if len(ref_eps) < 2 or len(mov_eps) < 2:
        return _warpless_interface(rel)

    rho = geo.endpoint_rho(ref_eps)
    mov_c0 = mov_eps.moved(rel)
    # Match in the already-coarse-aligned frame: stage 1 bootstraps the warp so a spatially
    # varying residual doesn't cost real cross-gap pairs, stage 2 decides the joins in that
    # frame (see _find_joins).
    found = _find_joins(ref_eps, mov_c0, rho, cut.match, cut.warp)
    ref_xy, id_pairs = found.ref_xy, found.id_pairs
    if len(ref_xy) < 2:
        return _warpless_interface(rel)

    # Re-fit ONE guard-safe warp from the joined pairs in the ORIGINAL coarse frame (map each
    # match back to its rel-posed moving position by MT id), so the export carries a single
    # field per interface — the two stages only DISCOVER the pairs; the warp and QC are then
    # computed on the true, un-pre-warped residual. ref endpoints are never pre-warped, so
    # ref_xy is already correct.
    mov_xy_c = mov_c0.xy[mov_c0.index_of([ip[1] for ip in id_pairs])]
    # In the pre-warped frame the matched shift is ~0 (it would trivially pass the
    # incoherence gate); recompute it on the real residual instead.
    shifts = ref_xy - mov_xy_c
    conf = {
        **found.confidence,
        "match_fraction_single": float(found.first_fraction),
        "match_fraction_search": float(found.best_fraction),
        "shift_incoherence_rho": (
            float(np.linalg.norm(np.std(shifts, axis=0)) / rho) if len(ref_xy) > 1 else np.inf
        ),
    }
    ref_dirs = _dirs_for(ref_xy, ref_eps)
    mov_dirs = _dirs_for(mov_xy_c, mov_c0)  # already posed by rel

    # The tangent-continuity term (gentle, guarded) nudges matched shallow-MT stubs toward
    # continuity across the seam; near-vertical stubs (unreliable in-plane tangent) are
    # skipped inside fit_guarded_warp, and the vorticity/detJ guard stays authoritative.
    warp = cut.warp.fit(mov_xy_c, ref_xy, rho, src_tan=mov_dirs, dst_tan=ref_dirs)

    qc = assess_interface(
        warp.certificate,
        conf,
        ref_dirs,
        mov_dirs,
        min_match_fraction=cut.qc_min_match_fraction,
        max_shift_incoherence_rho=cut.qc_max_shift_incoherence_rho,
    )
    # Cut split-blind wrong matches: near-vertical pairs with a large residual lateral jog
    # (split_chains can't judge them by direction). Conservative — only the genuine outliers.
    id_pairs = _cut_vertical_jog(
        id_pairs, mov_xy_c, ref_xy, mov_dirs, ref_dirs, rho, cut.cut_vertical_jog_rho
    )
    return InterfaceResult(rel, rel, warp, qc, conf, id_pairs)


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


def _rescue_relative(
    ref_eps: FaceEnds, mov_eps: FaceEnds, search_kwargs, cut: CutSettings
) -> RescueFit | None:
    """Re-estimate one interface's relative pose from the MTs (rotation search +
    rigid fit, then optional anisotropy recovery), to rescue an interface where the
    image coarse rotation failed.

    Adoption is decided by the DIRECT criterion — does the re-estimated rotation make
    the MTs actually match (its post-fit match fraction, the caller's gate) — not by
    the rotation search's own ``confident`` flag, which is an unreliable proxy here: on
    the real Monopoles sec01→sec02 the CPD angle was flagged *not* confident
    (flip_ratio 1.00) yet it produced the best production match and was the correct
    rescue. A wrong rotation cannot produce a good MT match, so the gate is the safety.

    Returns a :class:`RescueFit` or ``None`` when too few endpoints or
    the search yields no usable fit. (The decoy-robust multi-seed CPD is the default
    search; the full gated sweep is left out — it is prohibitively slow on a
    thousand-endpoint bundle and the match gate already rejects a bad estimate.)
    """
    if len(ref_eps) < 3 or len(mov_eps) < 3:
        return None
    rho = geo.endpoint_rho(ref_eps)
    est = global_rotation_search(ref_eps, mov_eps, rho, **(search_kwargs or {"use_cpd": True}))
    seed = _centroid_rotation_seed(est.angle, mov_eps)
    best = _evaluate_seed(seed, ref_eps, mov_eps, rho, False, cut.match, fit=True)
    if best is None:
        return None
    rel, mf, aniso = best.rel, float(best.match_fraction), None
    # Recover this interface's anisotropy from the MTs (the image coarse failed, so it never
    # could). The stretch lives in the PERIPHERAL MTs, which only match once the warp bootstrap
    # pulls them in — the single-pass rescue match is the central, near-aligned subset and
    # under-reads the aniso (sec01->sec02: 1.02 single-pass vs 1.10 dense). So fit the affine on
    # the DENSE register_warps_to_coarse correspondences, and adopt it only when the stretch is
    # genuine (> gate) AND it does not hurt the (bootstrapped) match — a spurious affine
    # overfitting the spatially-varying field would not hold its match when re-applied.
    dense = _warp_cut(ref_eps, mov_eps, rel, cut)
    pairs = dense.id_pairs
    if len(pairs) >= _RESCUE_ANISO_MIN_PAIRS:
        ref_row = {int(i): k for k, i in enumerate(ref_eps.ids)}
        mov_row = {int(i): k for k, i in enumerate(mov_eps.ids)}
        both = [
            (ref_row[int(ri)], mov_row[int(mi)])
            for ri, mi, _ in pairs
            if int(ri) in ref_row and int(mi) in mov_row
        ]
        pr = ref_eps.xy[[a for a, _ in both]].reshape(-1, 2)
        pm = mov_eps.xy[[b for _, b in both]].reshape(-1, 2)
        if len(pr) >= _RESCUE_ANISO_MIN_PAIRS:
            lin, t = fit_affine_2d(pr, pm)  # mov-local -> ref-local
            sv = np.linalg.svd(lin, compute_uv=False)
            m_cur = float(dense.confidence.get("match_fraction_search", mf))
            if sv[1] > 1e-9 and sv[0] / sv[1] - 1.0 > _RESCUE_ANISO_GATE:
                rel_aff = pose_from_matrix(lin, t)
                m_aff = _seed_match_fraction(ref_eps, mov_eps, rel_aff, cut)
                if m_aff >= m_cur:
                    rel, mf, aniso = rel_aff, m_aff, (float(sv[0]), float(sv[1]))
    return RescueFit(rel, mf, float(est.angle), aniso)


def rescue_coarse_poses(
    coords_list,
    coarse_poses,
    match_fractions,
    *,
    face_zone_A: float = FACE_ZONE_A,
    match_gate: float = 0.3,
    search_kwargs=None,
    warp_eps: float = 0.05,
    warp_omega_max: float = 1.0,
    warp_tangent_weight: float = 0.0,
    cut_vertical_jog_rho: float = 2.0,
    warp_grid_n: int = 48,
    warp_pad: float = 0.1,
    pool: CutPool = SERIAL,
    section_names: Sequence[str] | None = None,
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
    :param warp_eps / warp_omega_max / warp_tangent_weight / cut_vertical_jog_rho / warp_grid_n /
        warp_pad: the warp of the main pass (see :func:`register_warps_to_coarse`): a pose is
        judged by warping with it as the main pass does.
    :param section_names: the names of the sections, so that a cut that fails is named as
        the log names it (``"a->b"``); by default it is named by its index.
    :param pool: the processes that re-estimate the interfaces (see
        :func:`.parallel.cut_pool`); by default all run in this process.
    :return: ``(poses, rescues)`` — the corrected absolute pose chain (unchanged
        where nothing was rescued) and a list of
        ``(k, image_angle, mt_angle, image_match, mt_match, aniso)`` for logging,
        where ``aniso`` is the recovered ``(sx, sy)`` or ``None``.
    """
    n = len(coords_list)
    check_section_names(section_names, n)
    if n < 2:
        return list(coarse_poses), []
    rels = [compose_poses(invert_pose(coarse_poses[k]), coarse_poses[k + 1]) for k in range(n - 1)]
    cut = CutSettings(
        face_zone_A=face_zone_A,
        match=MatchSettings(**match_kwargs),
        warp=WarpSettings(warp_eps, warp_omega_max, warp_grid_n, warp_pad, warp_tangent_weight),
        cut_vertical_jog_rho=cut_vertical_jog_rho,
    )
    low = [
        k for k in range(min(n - 1, len(match_fractions))) if not match_fractions[k] >= match_gate
    ]
    # The ends carry their traces: the stretch recovery fits on the guarded joins.
    tasks = [
        (
            face_endpoints(coords_list[k], "top", face_zone_A, with_trace=True),
            face_endpoints(coords_list[k + 1], "bottom", face_zone_A, with_trace=True),
            search_kwargs,
            cut,
        )
        for k in low
    ]
    fits = pool.map(_rescue_relative, tasks, labels=[_cut_label(k, section_names) for k in low])
    rescues = []
    for k, fit in zip(low, fits, strict=True):
        if fit is None:
            continue
        if fit.match_fraction >= match_gate and fit.match_fraction > match_fractions[k]:
            img_ang = float(rels[k].angle)
            rels[k] = fit.rel
            rescues.append(
                (k, img_ang, fit.mt_angle, float(match_fractions[k]), fit.match_fraction, fit.aniso)
            )
    if not rescues:
        return list(coarse_poses), []
    new_poses = [coarse_poses[0]]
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


def _seed_match_fraction(ref_eps: FaceEnds, mov_eps: FaceEnds, seed, cut: CutSettings) -> float:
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
    it = _warp_cut(ref_eps, mov_eps, seed, cut)
    return float(it.confidence.get("match_fraction_search", 0.0))


def _scale_scores(
    ref_eps: FaceEnds, mov_eps: FaceEnds, rel: Pose, m_full: float | None, cut: CutSettings
) -> tuple[float, float, Pose]:
    """The scale check of one cut: the match fraction under the full pose (``m_full`` when it
    is already known) and under rotation only, and the rotation-only pose.

    Rotation-only seed = rotate the moving cloud IN PLACE about its centroid (the rescue's
    seed). Keeping the scale-fit translation instead misplaces the section (that translation
    was fit FOR the bad scale); rotating in place lets the register recover the true
    translation, the same way the export will.
    """
    rot_rel = _centroid_rotation_seed(float(rel.angle), mov_eps)
    if m_full is None:
        m_full = _seed_match_fraction(ref_eps, mov_eps, rel, cut)
    return m_full, _seed_match_fraction(ref_eps, mov_eps, rot_rel, cut), rot_rel


def gate_coarse_scale(
    coords_list,
    coarse_poses,
    *,
    face_zone_A: float = FACE_ZONE_A,
    match_gate: float = 0.3,
    scale_margin: float = _SCALE_GATE_MARGIN,
    min_sv_dev: float = _SCALE_GATE_MIN_SV_DEV,
    full_match_fractions=None,
    warp_eps: float = 0.05,
    warp_omega_max: float = 1.0,
    warp_tangent_weight: float = 0.0,
    cut_vertical_jog_rho: float = 2.0,
    warp_grid_n: int = 48,
    warp_pad: float = 0.1,
    pool: CutPool = SERIAL,
    section_names: Sequence[str] | None = None,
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
        changed). Saves one bootstrap registration per scored interface, exactly: the main
        pass warped with the same settings.
    :param warp_eps / warp_omega_max / warp_tangent_weight / cut_vertical_jog_rho / warp_grid_n /
        warp_pad: the warp of the main pass (see :func:`register_warps_to_coarse`): a pose is
        judged by warping with it as the main pass does.
    :param section_names: the names of the sections, so that a cut that fails is named as
        the log names it (``"a->b"``); by default it is named by its index.
    :param pool: the processes that score the interfaces (see :func:`.parallel.cut_pool`); by
        default all are scored in this process.
    :return: ``(poses, gated)`` — the corrected absolute pose chain (unchanged where
        nothing was gated) and a list of ``(k, det_before, full_match, rot_match)`` for
        logging.
    """
    n = len(coords_list)
    check_section_names(section_names, n)
    if n < 2:
        return list(coarse_poses), []
    rels = [compose_poses(invert_pose(coarse_poses[k]), coarse_poses[k + 1]) for k in range(n - 1)]
    cut = CutSettings(
        face_zone_A=face_zone_A,
        match=MatchSettings(**match_kwargs),
        warp=WarpSettings(warp_eps, warp_omega_max, warp_grid_n, warp_pad, warp_tangent_weight),
        cut_vertical_jog_rho=cut_vertical_jog_rho,
    )
    scored, tasks = [], []
    for k in range(n - 1):
        rel = rels[k]
        sv = np.linalg.svd(linear_part(rel), compute_uv=False)
        if max(abs(sv[0] - 1.0), abs(sv[1] - 1.0)) <= min_sv_dev:
            continue  # ~unit scale: nothing to gate
        mov_eps = face_endpoints(coords_list[k + 1], "bottom", face_zone_A)
        if len(mov_eps) < 3:
            continue
        # The "full pose" match under this interface's (unchanged) rel was already computed by
        # the first register_warps_to_coarse pass — reuse it instead of re-registering. The
        # caller passes None for any interface whose rel changed upstream (a rescue), forcing a
        # fresh score there. Same number, ~half the gate's registrations.
        known = None if full_match_fractions is None else full_match_fractions[k]
        scored.append(k)
        tasks.append((face_endpoints(coords_list[k], "top", face_zone_A), mov_eps, rel, known, cut))
    scores = pool.map(_scale_scores, tasks, labels=[_cut_label(k, section_names) for k in scored])
    gated = []
    for k, (m_full, m_rot, rot_rel) in zip(scored, scores, strict=True):
        if m_rot >= match_gate and m_rot > m_full + scale_margin:
            gated.append((k, float(np.linalg.det(linear_part(rels[k]))), m_full, m_rot))
            rels[k] = rot_rel
    if not gated:
        return list(coarse_poses), []
    new_poses = [coarse_poses[0]]
    for k in range(n - 1):
        new_poses.append(compose_poses(new_poses[-1], rels[k]))
    return new_poses, gated
