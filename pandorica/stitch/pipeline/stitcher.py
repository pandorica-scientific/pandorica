# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Serial-section stitch orchestrator (pragmatic global).

Two modes share the registration core's matching / warp machinery:

* **image coarse → MT fine** (``coarse_poses`` given, the default with volumes): the image
  fixes each section's pose and the microtubules fit only the residual warp
  (``register_warps_to_coarse``), with the pose rescue and scale gate on top;
* **MT poses** (no volumes): ``hybrid_coarse`` (MT global rotation search + stack
  continuity + ABSTAIN) → ``register_section_stack`` (match → relative rigid → guarded
  warp → the poses chained from section 0).

The **CPD coarse rotation** (``cpd_coarse=True``) is decoy-robust and recovers ±90°
rotations from a cold start, routing the coarse stage through the multi-seed CPD search.
"""

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace

from pandorica.stitch.coarse.coarse_hybrid import (
    hybrid_coarse,
    HybridCoarseResult,
)
from pandorica.stitch.matching.mt_endpoints import FACE_ZONE_A
from pandorica.stitch.matching.matcher import MatchSettings
from pandorica.stitch.pipeline.core import (
    CutSettings,
    InterfaceResult,
    StitchResult,
    check_section_names,
    gate_coarse_scale,
    refit_placements,
    register_section_stack,
    register_warps_to_coarse,
    rescue_coarse_poses,
    warp_cuts,
)
from pandorica.stitch.pipeline.parallel import CutPool, cut_pool
from pandorica.stitch.pipeline.qc import strong_joins
from pandorica.stitch.transform.warp import WarpSettings
from pandorica.stitch.transform.solver import (
    Pose,
    compose_poses,
    invert_pose,
)


@dataclass
class SerialStitchResult:
    """Stitch result: the base stitch + the hybrid-coarse records."""

    poses: list[Pose]
    base: StitchResult
    hybrid: HybridCoarseResult
    accepted: bool = field(default=False)
    # Pose rescues (image-coarse path only): one :class:`.core.Rescue` per rescued interface.
    rescues: list = field(default_factory=list)
    # MT scale-gates (image-coarse path only): interfaces where the image scale was
    # dropped because the MTs matched better without it. Per entry
    # ``(k, image_det, full_match, match_without)``.
    scale_gates: list = field(default_factory=list)
    # Placement refits (image-coarse path only): one :class:`.core.Refit` per cut whose placement
    # was fitted again on its own joins.
    refits: list = field(default_factory=list)


def stitch_sections(
    coords_list,
    coarse_poses: list[Pose] | None = None,
    face_zone_A: float = FACE_ZONE_A,
    cpd_coarse: bool = True,
    cpd_w: float = 0.4,
    cpd_seeds: int = 12,
    cpd_quantile: float = 0.5,
    continuity_tol: float = 30.0,
    warp_eps: float = 0.05,
    warp_omega_max: float = 1.0,
    warp_tangent_weight: float = 0.0,
    cut_vertical_jog_rho: float | None = None,
    warp_grid_n: int = 48,
    warp_pad: float = 0.1,
    qc_min_match_fraction: float = 0.3,
    qc_max_shift_incoherence_rho: float = 2.5,
    progress: Callable[[str, int, int], None] | None = None,
    workers: int = 1,
    pool: CutPool | None = None,
    section_names: Sequence[str] | None = None,
    rescue_cuts: Sequence[int] = (),
    plain_rels: Sequence[Pose | None] | None = None,
    **match_kwargs,
) -> SerialStitchResult:
    """
    Run the stitch over a serial-section stack.

    :param coords_list: per-section spatial graphs ``[N, 4]`` in stack order.
    :param coarse_poses: optional absolute per-section image-coarse poses (length
        ``n``). When given, this is the **coarse→fine default**: the global pose
        (translation + rotation + anisotropic scale) is taken from the image and the
        MTs only fit the fine residual warp relative to it (no MT pose-solve, no
        ``hybrid_coarse``). ``None`` (default) finds the poses from the microtubules.
    :param cpd_coarse: use the multi-seed CPD search for the coarse rotation
        (decoy-robust, ±90° cold-start). **Default True** — it dominates the gated
        inlier sweep on realistic data and flags ambiguous interfaces rather than
        mis-stitching. ``False`` uses the gated inlier sweep.
    :param cpd_w / cpd_seeds / cpd_quantile: CPD outlier weight / # seed angles /
        residual quantile used to rank seeds (only used when ``cpd_coarse``).
    :param continuity_tol: how far (deg) a flagged rotation may lie from the stack's trend
        to be confirmed by it.
    :param warp_* / qc_*: TPS-warp and per-interface QC thresholds, forwarded to the
        base pipeline.
    :param progress: optional ``(phase, k, n)`` callback, fired as interface ``k`` is
        finished; ``n`` is the number of interfaces in the phase. ``phase`` is ``"coarse"``
        (rotation search) then ``"register"`` (match + warp) without coarse poses, and
        ``"warp"`` then ``"rescue-warp"`` (the re-warped interfaces) with them. With several
        workers the interfaces finish in any order. Lets a caller stream live progress for a
        long stack instead of going silent until the whole solve returns.
    :param workers: processes that register the interfaces side by side (see
        :func:`.parallel.cut_pool`); ``1`` registers them one after another, in this process.
        The results are the same.
    :param section_names: the names of the sections, so that a cut that fails is named as
        the log names it (``"a->b"``); by default it is named by its index.
    :param pool: a pool already open (it overrides ``workers``), so the image fill can share
        it.
    :param rescue_cuts: with ``coarse_poses``, cuts the pose rescue tries whatever their match:
        those where the image step found too few agreeing patches to trust its pose (see
        :func:`.core.rescue_coarse_poses`).
    :param plain_rels: with ``coarse_poses``, each cut's relative pose before the image step's
        stretch (``None`` where it committed none): what the scale check compares a stretch with
        (see :func:`.core.gate_coarse_scale`). Without the list the check runs after the rescue,
        with the pose turned in place.
    :param face_zone_A / match_kwargs: forwarded to the
        coarse + base pipeline.
    :return: a ``SerialStitchResult``. ``accepted`` requires the base pipeline to accept
        and no flagged coarse interface.
    """
    check_section_names(section_names, len(coords_list))
    with nullcontext(pool) if pool is not None else cut_pool(workers) as pool:
        rescues: list = []
        scale_gates: list = []
        refits: list = []
        if coarse_poses is not None:
            # Image-coarse mode (the coarse→fine default): the global pose — translation,
            # rotation, anisotropic scale — is already fixed by the image and applied to
            # the MTs upstream. Skip the MT point-cloud coarse and the MT pose-solve; the
            # MTs only drive the fine residual warp here (register_warps_to_coarse). The
            # "coarse rotation" we report per interface is just the relative image-pose
            # angle, so interface_rows / continuity logging keep working.
            # How a cut is matched and warped: the main pass, the pose rescue and the
            # scale check all warp with these, so the checks judge a pose as it will be used.
            warp_kw = {
                "face_zone_A": face_zone_A,
                "warp_eps": warp_eps,
                "warp_omega_max": warp_omega_max,
                "warp_grid_n": warp_grid_n,
                "warp_pad": warp_pad,
                "warp_tangent_weight": warp_tangent_weight,
                "cut_vertical_jog_rho": cut_vertical_jog_rho,
            }
            base = register_warps_to_coarse(
                coords_list,
                coarse_poses,
                progress=(lambda k, ntot: progress("warp", k, ntot)) if progress else None,
                pool=pool,
                section_names=section_names,
                qc_min_match_fraction=qc_min_match_fraction,
                qc_max_shift_incoherence_rho=qc_max_shift_incoherence_rho,
                **warp_kw,
                **match_kwargs,
            )
            interfaces = list(base.interfaces)

            def rewarp(changed: Sequence[int]) -> None:
                """Warp the cuts whose relative pose a check below changed. Every other cut's
                relative pose, and hence its warp, does not depend on the correction upstream,
                so its first result stands: a stitch without a correction pays nothing."""
                redone = warp_cuts(
                    coords_list,
                    coarse_poses,
                    changed,
                    CutSettings(
                        face_zone_A=face_zone_A,
                        match=MatchSettings(**match_kwargs),
                        warp=WarpSettings(
                            warp_eps, warp_omega_max, warp_grid_n, warp_pad, warp_tangent_weight
                        ),
                        qc_min_match_fraction=qc_min_match_fraction,
                        qc_max_shift_incoherence_rho=qc_max_shift_incoherence_rho,
                        cut_vertical_jog_rho=cut_vertical_jog_rho,
                        soften=True,
                        face_fit=True,
                    ),
                    pool,
                    (lambda k, ntot: progress("rescue-warp", k, ntot)) if progress else None,
                    section_names,
                )
                for k, interface in zip(changed, redone, strict=True):
                    interfaces[k] = interface

            def check_stretch(rescues: Sequence) -> tuple[list[Pose], list]:
                """Scale-gate: drop an image-coarse scale the MTs reject (the pose without it
                matches clearly better). The affine refine can overfit a stretch that also turns
                and moves the pose; such a cut can still match above the gate, it just warps the
                volume corner. The full pose's search score is known from the last warp, except
                on a rescued cut, whose pose is new."""
                rescued = {r.k for r in rescues}
                return gate_coarse_scale(
                    coords_list,
                    list(coarse_poses),
                    match_gate=qc_min_match_fraction,
                    full_match_fractions=[
                        None if k in rescued else it.confidence.get("match_fraction_search")
                        for k, it in enumerate(interfaces)
                    ],
                    plain_rels=plain_rels,
                    skip=sorted(r.k for r in rescues if r.shift is not None),
                    pool=pool,
                    section_names=section_names,
                    **warp_kw,
                    **match_kwargs,
                )

            # With the image step's own pose at hand the check runs before the rescue, which
            # would search a new rotation for a cut whose image rotation is right.
            if plain_rels is not None:
                coarse_poses, scale_gates = check_stretch(())
                if scale_gates:
                    rewarp([g[0] for g in scale_gates])
            # Pose rescue: on any interface where the image coarse pose failed (the MT match
            # or the decided joins collapsed below the gate), re-estimate the rotation from the
            # dense MTs, find the shift by the end-offset vote, and adopt a candidate only when
            # its decided joins clearly beat the image pose's; then re-warp.
            rescue_sk = (
                {
                    "use_cpd": True,
                    "cpd_w": cpd_w,
                    "cpd_seeds": cpd_seeds,
                    "cpd_quantile": cpd_quantile,
                }
                if cpd_coarse
                else None
            )
            # Trigger the rescue on the UN-bootstrapped single-pass match as well as on the
            # decided joins: the warp bootstrap can lift a collapsed interface above the gate,
            # which would hide a grossly wrong rotation from the rescue.
            coarse_poses, rescues = rescue_coarse_poses(
                coords_list,
                list(coarse_poses),
                [
                    it.confidence.get("match_fraction_single", it.qc.match_fraction)
                    for it in interfaces
                ],
                joined_fractions=[it.qc.match_fraction for it in interfaces],
                match_gate=qc_min_match_fraction,
                search_kwargs=rescue_sk,
                pool=pool,
                section_names=section_names,
                also_try=rescue_cuts,
                **warp_kw,
                **match_kwargs,
            )
            changed = {r.k for r in rescues}
            # Without it the check only has the pose turned in place, which keeps a wrong angle:
            # the rescue goes first.
            if plain_rels is None:
                coarse_poses, scale_gates = check_stretch(rescues)
                changed |= {g[0] for g in scale_gates}
            if changed:
                rewarp(sorted(changed))
            # Placement refit: a pose the two checks set is a first guess, and a cut that still
            # joins few of its ends may be a little off: fit its pose again on its own joins,
            # while more ends join.
            coarse_poses, refits = refit_placements(
                coords_list,
                list(coarse_poses),
                interfaces,
                sorted({g[0] for g in scale_gates} | {r.k for r in rescues}),
                match_gate=qc_min_match_fraction,
                pool=pool,
                section_names=section_names,
                **warp_kw,
                **match_kwargs,
            )
            if refits:
                rewarp([r.k for r in refits])
                after = {r.k: r.after for r in refits}
                rescues = [  # a rescued cut's final rotation and share
                    (
                        r._replace(
                            new_angle=_relative_angle(coarse_poses, r.k), new_match=after[r.k]
                        )
                        if r.k in after
                        else r
                    )
                    for r in rescues
                ]
            if scale_gates or rescues or refits:
                base = StitchResult(
                    poses=list(coarse_poses),
                    interfaces=interfaces,
                    accepted=all(r.qc.accepted for r in interfaces),
                )
            rels = [
                compose_poses(invert_pose(coarse_poses[k]), coarse_poses[k + 1])
                for k in range(len(coarse_poses) - 1)
            ]
            hybrid = HybridCoarseResult(angles=[float(r.angle) for r in rels], records=[])
        else:
            search_kwargs = None
            if cpd_coarse:
                search_kwargs = {
                    "use_cpd": True,
                    "cpd_w": cpd_w,
                    "cpd_seeds": cpd_seeds,
                    "cpd_quantile": cpd_quantile,
                }
            hybrid = hybrid_coarse(
                coords_list,
                face_zone_A=face_zone_A,
                continuity_tol=continuity_tol,
                search_kwargs=search_kwargs,
                progress=((lambda k, ntot, ang: progress("coarse", k, ntot)) if progress else None),
            )
            base = register_section_stack(
                coords_list,
                coarse_angles=hybrid.angles,
                face_zone_A=face_zone_A,
                warp_eps=warp_eps,
                warp_omega_max=warp_omega_max,
                warp_tangent_weight=warp_tangent_weight,
                cut_vertical_jog_rho=cut_vertical_jog_rho,
                warp_grid_n=warp_grid_n,
                warp_pad=warp_pad,
                qc_min_match_fraction=qc_min_match_fraction,
                qc_max_shift_incoherence_rho=qc_max_shift_incoherence_rho,
                progress=((lambda k, ntot: progress("register", k, ntot)) if progress else None),
                pool=pool,
                section_names=section_names,
                **match_kwargs,
            )

        # Last, so that the checks above saw every join: a weak cut keeps its strong ones.
        base = replace(base, interfaces=[_keep_strong(it) for it in base.interfaces])
        # A flagged coarse interface = the rotation is not trustworthy (ambiguous /
        # unresolved by continuity). Do not silently accept it.
        coarse_ok = not any(rec.flagged for rec in hybrid.records)
        accepted = base.accepted and coarse_ok
        return SerialStitchResult(
            poses=base.poses,
            base=base,
            hybrid=hybrid,
            accepted=accepted,
            rescues=rescues,
            scale_gates=scale_gates,
            refits=refits,
        )


def _relative_angle(poses: Sequence[Pose], k: int) -> float:
    """The rotation (deg) of section ``k + 1`` on section ``k``."""
    return float(compose_poses(invert_pose(poses[k]), poses[k + 1]).angle)


def _keep_strong(iface: InterfaceResult) -> InterfaceResult:
    """The interface with only its strong joins when it is weak (see :mod:`.qc`), and how many it
    had in ``confidence["joins_before"]``. Its warp was fitted on all of them and stays."""
    if not iface.qc.weak:
        return iface
    conf = {**iface.confidence, "joins_before": len(iface.id_pairs)}
    return replace(iface, id_pairs=strong_joins(iface.id_pairs), confidence=conf)


def refuse_warps(result: SerialStitchResult, checks: Sequence) -> SerialStitchResult:
    """The result with the image check of each cut's microtubule warp applied (one entry per
    cut, ``None`` where no check ran; see :func:`.image_warp.check_mt_warps`).

    Every checked cut keeps its check in ``confidence["warp_image_check"]``. At a cut whose
    warp the check refused, the warp is left out as one the guard refuses is: not accepted (and
    no joins followed less closely), the interface check flagged with the reason, and the
    run's accept flag lowered with it. The poses, the joins and whether the cut is chained do
    not change.
    """
    ifaces = []
    for iface, check in zip(result.base.interfaces, checks, strict=True):
        if check is None:
            ifaces.append(iface)
            continue
        conf = {**iface.confidence, "warp_image_check": check.as_dict()}
        if check.kept:
            ifaces.append(replace(iface, confidence=conf))
            continue
        qc = replace(
            iface.qc,
            accepted=False,
            reasons=[*iface.qc.reasons, f"warp refused by the image check ({check.describe()})"],
        )
        warp = replace(iface.warp, accepted=False, softened=0)
        conf.pop("warp_softened", None)
        ifaces.append(replace(iface, warp=warp, qc=qc, confidence=conf))
    base = replace(result.base, interfaces=ifaces, accepted=all(i.qc.accepted for i in ifaces))
    return replace(result, base=base, accepted=result.accepted and base.accepted)
