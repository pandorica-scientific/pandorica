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

Below the match gate an interface can still be placed right: where few microtubules continue,
few ends join. No wrong placement of 760 (faces mirrored or turned, 95 real cuts) joined a tenth
of its ends with twelve joins or more, so from there on the interface is connected, but **weak**:
of its joins fewer are right (on a curated stack thinned out, 85% at 20 to 30% of the ends
joined, 74% at 10 to 20%, against 97% above), so only the strong ones are kept
(:func:`strong_joins`: 93% and 84% right) and it stays flagged. Where fewer than a third of the
joins are strong, the placement itself is in doubt and the interface is not connected: on the
thinned stack and on virtual cuts at least half were (35 of 35 right placements).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from pandorica.stitch.transform.diagnostics import FieldCertificate

# A weak interface (see the module's text): from this share of the ends joined up to the match
# gate, with at least this many joins, at least this share of them strong: odds of at least 9 to 1.
WEAK_MIN_FRACTION = 0.10
WEAK_MIN_JOINS = 12
WEAK_MIN_STRONG = 1.0 / 3.0
WEAK_MIN_LOG_RATIO = math.log(9.0)


def strong_joins(id_pairs: Sequence[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
    """The joins ``(ref_id, mov_id, cost)`` a weak interface keeps: the decision found one
    microtubule at least 9 times as likely as two (a join's cost is minus the log of that)."""
    return [pair for pair in id_pairs if pair[2] <= -WEAK_MIN_LOG_RATIO]


@dataclass
class InterfaceQC:
    """QC record for one serial-section interface."""

    accepted: bool
    chainable: bool
    match_fraction: float
    shift_incoherence_rho: float
    # by name only: an older call that passed the removed tangent value fifth fails loudly
    reasons: list[str] = field(default_factory=list, kw_only=True)
    # connected although few of its ends join: only its strong joins are to be used
    weak: bool = field(default=False, kw_only=True)


def assess_interface(
    field_certificate: FieldCertificate,
    confidence: dict,
    *,
    min_match_fraction: float = 0.3,
    max_shift_incoherence_rho: float = 2.5,
    joins: Sequence[tuple[int, int, float]] = (),
) -> InterfaceQC:
    """
    Fuse warp and matcher signals into an accept-or-flag certificate.

    :param field_certificate: the warp's diffeomorphism certificate.
    :param confidence: matcher confidence dict (``match_fraction``,
        ``shift_incoherence_rho``).
    :param min_match_fraction: minimum acceptable matched fraction.
    :param max_shift_incoherence_rho: maximum acceptable shift incoherence (ρ).
    :param joins: the decision's joins ``(ref_id, mov_id, cost)``: below the match gate their
        number and how many are strong decide whether the interface is connected. Without them
        it is not.
    :return: an ``InterfaceQC``; ``accepted`` iff every check passes.
    """
    reasons: list[str] = []

    if not field_certificate.passed:
        reasons.append(
            f"warp not a diffeomorphism (min detJ={field_certificate.min_det_j:.3g}, "
            f"max|curl|={field_certificate.max_abs_vorticity:.3g})"
        )

    # shift_incoherence is the spread of matched-pair shifts around a single
    # rigid transform — i.e. the non-rigid residual the guarded warp absorbs.
    # The bound is therefore generous; det J and vorticity are the gates that
    # catch genuinely bad alignments.
    incoherence = float(confidence.get("shift_incoherence_rho", np.inf))
    coherent = incoherence <= max_shift_incoherence_rho
    match_fraction = float(confidence.get("match_fraction", 0.0))
    few = match_fraction < min_match_fraction
    weak = False
    if few:
        what, why = "low match fraction", ""
        if coherent and match_fraction >= WEAK_MIN_FRACTION and joins:
            strong = len(strong_joins(joins))
            if len(joins) < WEAK_MIN_JOINS:
                why = f"; {len(joins)} joins, {WEAK_MIN_JOINS} needed"
            elif strong < WEAK_MIN_STRONG * len(joins):
                why = f"; only {strong} of {len(joins)} joins are sure"
            else:
                weak, what = True, "few ends joined"
        reasons.append(f"{what} ({match_fraction:.2f} < {min_match_fraction}{why})")
    if not coherent:
        reasons.append(f"incoherent shifts ({incoherence:.2g}ρ > {max_shift_incoherence_rho}ρ)")

    # Chaining trustworthiness is independent of the warp certificate: the warp
    # certificate governs whether the fine *pixel* warp is safe to apply, but MT
    # chaining only needs trustworthy correspondences. An interface whose matches
    # are coherent (fraction + shift) is safe to CHAIN even when its warp is too
    # twisty to apply — the volume already falls back to coarse there. Each
    # individual joint was already judged by the join decision.
    chainable = coherent and (weak or not few)

    return InterfaceQC(
        accepted=len(reasons) == 0,
        chainable=chainable,
        match_fraction=match_fraction,
        shift_incoherence_rho=incoherence,
        reasons=reasons,
        weak=weak,
    )
