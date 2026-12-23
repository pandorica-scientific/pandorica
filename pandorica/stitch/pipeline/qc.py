# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Per-interface QC certificate and accept/flag gate.

Each serial-section interface gets a certificate that fuses two independent
signals — neither sufficient alone, both cheap:

    * **warp field** — the diffeomorphism certificate (det J ≥ ε AND
      |curl| ≤ Ω_max). The hard whirlpool guard.
    * **matcher confidence** — match fraction and shift coherence from the matcher.
      Too few or incoherent matches means the alignment is untrustworthy even if
      the warp is technically smooth.

Microtubule tangent continuity is not part of it: on real data it reads high even at the
correct rotation (boundary microtubules cross the gap near-perpendicular, so their in-plane
tangent does not reliably continue).

The gate is conservative: an interface is **accepted only if every (gating) check
passes**; otherwise it is **flagged** with reasons, never silently stitched.
"""

from dataclasses import dataclass, field

import numpy as np

from pandorica.stitch.transform.diagnostics import FieldCertificate


@dataclass
class InterfaceQC:
    """QC record for one serial-section interface."""

    accepted: bool
    chainable: bool
    match_fraction: float
    shift_incoherence_rho: float
    # by name only: an older call that passed the removed tangent value fifth fails loudly
    reasons: list[str] = field(default_factory=list, kw_only=True)


def assess_interface(
    field_certificate: FieldCertificate,
    confidence: dict,
    *,
    min_match_fraction: float = 0.3,
    max_shift_incoherence_rho: float = 2.5,
) -> InterfaceQC:
    """
    Fuse warp and matcher signals into an accept-or-flag certificate.

    :param field_certificate: the warp's diffeomorphism certificate.
    :param confidence: matcher confidence dict (``match_fraction``,
        ``shift_incoherence_rho``).
    :param min_match_fraction: minimum acceptable matched fraction.
    :param max_shift_incoherence_rho: maximum acceptable shift incoherence (ρ).
    :return: an ``InterfaceQC``; ``accepted`` iff every check passes.
    """
    reasons: list[str] = []

    if not field_certificate.passed:
        reasons.append(
            f"warp not a diffeomorphism (min detJ={field_certificate.min_det_j:.3g}, "
            f"max|curl|={field_certificate.max_abs_vorticity:.3g})"
        )

    match_fraction = float(confidence.get("match_fraction", 0.0))
    if match_fraction < min_match_fraction:
        reasons.append(f"low match fraction ({match_fraction:.2f} < {min_match_fraction})")

    # shift_incoherence is the spread of matched-pair shifts around a single
    # rigid transform — i.e. the non-rigid residual the guarded warp absorbs.
    # The bound is therefore generous; det J and vorticity are the gates that
    # catch genuinely bad alignments.
    incoherence = float(confidence.get("shift_incoherence_rho", np.inf))
    if incoherence > max_shift_incoherence_rho:
        reasons.append(f"incoherent shifts ({incoherence:.2g}ρ > {max_shift_incoherence_rho}ρ)")

    # Chaining trustworthiness is independent of the warp certificate: the warp
    # certificate governs whether the fine *pixel* warp is safe to apply, but MT
    # chaining only needs trustworthy correspondences. An interface whose matches
    # are coherent (fraction + shift) is safe to CHAIN even when its warp is too
    # twisty to apply — the volume already falls back to coarse there. Each
    # individual joint was already judged by the join decision.
    chainable = match_fraction >= min_match_fraction and incoherence <= max_shift_incoherence_rho

    return InterfaceQC(
        accepted=len(reasons) == 0,
        chainable=chainable,
        match_fraction=match_fraction,
        shift_incoherence_rho=incoherence,
        reasons=reasons,
    )
