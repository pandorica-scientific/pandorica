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
  (``register_warps_to_coarse``), with the MT rotation rescue and scale gate on top;
* **MT pose solve** (no volumes): ``hybrid_coarse`` (MT global rotation search + stack
  continuity + ABSTAIN) → ``register_section_stack`` (match → relative rigid → guarded
  warp → global pose solve).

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
    StitchResult,
    check_section_names,
    gate_coarse_scale,
    register_section_stack,
    register_warps_to_coarse,
    rescue_coarse_poses,
    warp_cuts,
)
from pandorica.stitch.pipeline.parallel import CutPool, cut_pool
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
    # dropped because rotation-only matched the MTs better. Per entry
    # ``(k, image_det, full_match, rot_match)``.
    scale_gates: list = field(default_factory=list)


def stitch_sections(
    coords_list,
    coarse_poses: list[Pose] | None = None,
    face_zone_A: float = FACE_ZONE_A,
    allow_scale: bool = False,
    lambda_scale: float = 1.0,
    cpd_coarse: bool = True,
    cpd_w: float = 0.4,
    cpd_seeds: int = 12,
    cpd_quantile: float = 0.5,
    continuity_tol: float = 30.0,
    warp_eps: float = 0.05,
    warp_omega_max: float = 1.0,
    warp_tangent_weight: float = 0.0,
    cut_vertical_jog_rho: float = 2.0,
    warp_grid_n: int = 48,
    warp_pad: float = 0.1,
    qc_min_match_fraction: float = 0.3,
    qc_max_shift_incoherence_rho: float = 2.5,
    progress: Callable[[str, int, int], None] | None = None,
    workers: int = 1,
    pool: CutPool | None = None,
    section_names: Sequence[str] | None = None,
    warp_soften: bool = True,
    warp_face_fit: bool = True,
    rescue_vote: bool = True,
    **match_kwargs,
) -> SerialStitchResult:
    """
    Run the stitch over a serial-section stack.

    :param coords_list: per-section spatial graphs ``[N, 4]`` in stack order.
    :param coarse_poses: optional absolute per-section image-coarse poses (length
        ``n``). When given, this is the **coarse→fine default**: the global pose
        (translation + rotation + anisotropic scale) is taken from the image and the
        MTs only fit the fine residual warp relative to it (no MT pose-solve, no
        ``hybrid_coarse``). ``None`` (default) runs the MT pose solve.
    :param cpd_coarse: use the multi-seed CPD search for the coarse rotation
        (decoy-robust, ±90° cold-start). **Default True** — it dominates the gated
        inlier sweep on realistic data and flags ambiguous interfaces rather than
        mis-stitching. ``False`` uses the gated inlier sweep.
    :param cpd_w / cpd_seeds / cpd_quantile: CPD outlier weight / # seed angles /
        residual quantile used to rank seeds (only used when ``cpd_coarse``).
    :param continuity_tol: stack-continuity trend tolerance (deg) for resolving
        flagged coarse interfaces.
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
    :param warp_soften: let an exported warp that the smoothing ladder refuses pass by
        following the few joins that break it less closely (see :class:`.core.CutSettings`).
    :param warp_face_fit: fit an exported warp where the joined microtubules cross the faces,
        with a smoothing chosen by cross-validation (see :class:`.core.CutSettings`).
    :param rescue_vote: the pose rescue also tries cuts whose decided joins are below the gate,
        and the image and microtubule poses with the shift the end-offset vote finds (see
        :func:`.core.rescue_coarse_poses`); ``False`` runs the rotation-only rescue.
    :param face_zone_A / allow_scale / lambda_scale / match_kwargs: forwarded to the
        coarse + base pipeline.
    :return: a ``SerialStitchResult``. ``accepted`` requires the base pipeline to accept
        and no flagged coarse interface.
    """
    check_section_names(section_names, len(coords_list))
    with nullcontext(pool) if pool is not None else cut_pool(workers) as pool:
        rescues: list = []
        scale_gates: list = []
        if coarse_poses is not None:
            # Image-coarse mode (the coarse→fine default): the global pose — translation,
            # rotation, anisotropic scale — is already fixed by the image and applied to
            # the MTs upstream. Skip the MT point-cloud coarse and the MT pose-solve; the
            # MTs only drive the fine residual warp here (register_warps_to_coarse). The
            # "coarse rotation" we report per interface is just the relative image-pose
            # angle, so interface_rows / continuity logging keep working.
            # How a cut is matched and warped: the main pass, the rotation rescue and the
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
                warp_soften=warp_soften,
                warp_face_fit=warp_face_fit,
                **warp_kw,
                **match_kwargs,
            )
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
            # Trigger the rescue on the UN-bootstrapped single-pass match: the warp
            # bootstrap can lift a collapsed interface above the gate, which would hide a
            # grossly wrong rotation from the rescue (and the rescue compares single-pass
            # MT vs single-pass image, so the signals must match).
            coarse_poses, rescues = rescue_coarse_poses(
                coords_list,
                list(coarse_poses),
                [
                    it.confidence.get("match_fraction_single", it.qc.match_fraction)
                    for it in base.interfaces
                ],
                joined_fractions=[it.qc.match_fraction for it in base.interfaces],
                vote=rescue_vote,
                match_gate=qc_min_match_fraction,
                search_kwargs=rescue_sk,
                pool=pool,
                section_names=section_names,
                **warp_kw,
                **match_kwargs,
            )
            # Scale-gate: drop an image-coarse scale the MTs reject (rotation-only matches
            # clearly better). The affine refine can overfit a both-axes stretch that the
            # rotation rescue above never catches — such an interface still matches above the
            # gate, it just warps the volume corner. Runs on the (possibly rescued) chain;
            # the two passes target disjoint interfaces.
            # Reuse the first pass's full-pose match for the scale-gate (the score it would
            # otherwise re-register); force a fresh score on any rescued interface, whose rel
            # changed so the first-pass match no longer describes it.
            rescued_ks = {r[0] for r in rescues}
            reused_full_mf = [
                (
                    None
                    if k in rescued_ks
                    else base.interfaces[k].confidence.get("match_fraction_search")
                )
                for k in range(len(base.interfaces))
            ]
            coarse_poses, scale_gates = gate_coarse_scale(
                coords_list,
                list(coarse_poses),
                match_gate=qc_min_match_fraction,
                full_match_fractions=reused_full_mf,
                skip={r.k for r in rescues if r.shift is not None},
                pool=pool,
                section_names=section_names,
                **warp_kw,
                **match_kwargs,
            )
            if rescues or scale_gates:
                # Only the rescued/gated interfaces changed their relative pose; every other
                # interface's relative pose — and hence its warp residual — is invariant to the
                # upstream correction, so re-warp ONLY the changed interfaces and reuse the rest
                # from the first pass. (The blanket re-pass over all interfaces was the bulk of
                # the Monopoles 2x: 2 interfaces rescued, all 10 re-warped.)
                changed = sorted({r[0] for r in rescues} | {g[0] for g in scale_gates})
                cut = CutSettings(
                    face_zone_A=face_zone_A,
                    match=MatchSettings(**match_kwargs),
                    warp=WarpSettings(
                        warp_eps, warp_omega_max, warp_grid_n, warp_pad, warp_tangent_weight
                    ),
                    qc_min_match_fraction=qc_min_match_fraction,
                    qc_max_shift_incoherence_rho=qc_max_shift_incoherence_rho,
                    cut_vertical_jog_rho=cut_vertical_jog_rho,
                    soften=warp_soften,
                    face_fit=warp_face_fit,
                )
                redone = warp_cuts(
                    coords_list,
                    coarse_poses,
                    changed,
                    cut,
                    pool,
                    (lambda k, ntot: progress("rescue-warp", k, ntot)) if progress else None,
                    section_names,
                )
                new_ifaces = list(base.interfaces)
                for k, interface in zip(changed, redone, strict=True):
                    new_ifaces[k] = interface
                base = StitchResult(
                    poses=list(coarse_poses),
                    interfaces=new_ifaces,
                    accepted=all(r.qc.accepted for r in new_ifaces),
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
                allow_scale=allow_scale,
                lambda_scale=lambda_scale,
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
                warp_soften=warp_soften,
                warp_face_fit=warp_face_fit,
                **match_kwargs,
            )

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
        )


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
    base = replace(
        result.base, interfaces=ifaces, accepted=all(i.qc.accepted for i in ifaces)
    )
    return replace(result, base=base, accepted=result.accepted and base.accepted)
