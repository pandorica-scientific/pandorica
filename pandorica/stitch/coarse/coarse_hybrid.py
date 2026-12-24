# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Hybrid coarse rotation for the poses from the microtubules (no volumes): one rotation per
interface.

For each serial-section interface it runs the MT global rotation search
(``rotation_search``). A confident estimate is accepted as-is. An ambiguous one (the two
180° branches fit about equally, as on bundled or symmetric constellations) **abstains**
(is flagged) rather than being silently mis-signed. A **stack-wide continuity** pass then
clears the flag of an interface whose found rotation fits the trend of the confident
interfaces when its opposite branch does not. It only confirms: a rotation whose opposite
branch fits better is kept as found and stays flagged, as the search finds the right branch
of a section that was stored half a turn off, and turning it would undo that. A large
rotation (both branches far from the trend) stays flagged too.

Output is a per-interface angle list ready for
``core.register_section_stack(coords_list, coarse_angles=...)`` plus the per-interface
records (source, flagged, estimate) for QC.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from pandorica.stitch.coarse.rotation_search import (
    RotationEstimate,
    global_rotation_search,
)
from pandorica.stitch.matching.mt_endpoints import FACE_ZONE_A, face_endpoints
from pandorica.stitch.geometry import endpoint_rho


def _wrap(a: float) -> float:
    """Wrap an angle to (−180°, 180°]."""
    return ((float(a) + 180.0) % 360.0) - 180.0


@dataclass
class ResolvedRotation:
    """The coarse rotation chosen for one interface."""

    angle: float
    source: str  # "confident" | "continuity" | "abstain"
    flagged: bool
    estimate: RotationEstimate


@dataclass
class HybridCoarseResult:
    """Coarse-rotation solution for a stack."""

    angles: list[float]  # per interface (mov→ref), feed to register_section_stack
    records: list[ResolvedRotation]


def _resolve(est: RotationEstimate) -> ResolvedRotation:
    """Accept a confident estimate; flag an ambiguous one rather than guess its sign."""
    if est.confident:
        return ResolvedRotation(est.angle, "confident", False, est)
    return ResolvedRotation(est.angle, "abstain", True, est)


def _continuity_resolve(records: list[ResolvedRotation], tol: float) -> None:
    """Clear the flag of the interfaces whose found rotation the stack's trend confirms, in place.

    The trend is the median of the confident rotations, 0° without any. A flagged rotation is
    confirmed when it lies within ``tol`` of the trend and its opposite branch does not. The
    angle itself never changes."""
    anchored = [r.angle for r in records if r.source == "confident"]
    trend = float(np.median(anchored)) if anchored else 0.0
    for r in records:
        if not r.flagged:
            continue
        off = abs(_wrap(r.angle - trend))
        if off <= tol < abs(_wrap(r.angle + 180.0 - trend)):
            r.source, r.flagged = "continuity", False


def hybrid_coarse(
    coords_list,
    face_zone_A: float = FACE_ZONE_A,
    continuity_tol: float = 30.0,
    search_kwargs: dict | None = None,
    progress: Callable[[int, int, float], None] | None = None,
) -> HybridCoarseResult:
    """
    Compute stack coarse rotations: MT search per interface, then stack continuity.

    :param coords_list: per-section spatial graphs ``[N, 4]``, in stack order.
    :param continuity_tol: how far (deg) a flagged rotation may lie from the trend to be
        confirmed.
    :param search_kwargs: forwarded to ``global_rotation_search``.
    :param progress: optional ``(k_done, n_total, angle_for_k)`` callback fired
        once per interface after its rotation estimate completes. ``k_done`` runs
        ``0..n_total-1``; ``angle_for_k`` is the just-computed estimate (deg).
    :return: a ``HybridCoarseResult``.
    """
    sk = dict(search_kwargs or {})
    records: list[ResolvedRotation] = []
    n = len(coords_list)
    for k in range(n - 1):
        ref = face_endpoints(coords_list[k], "top", face_zone_A)
        mov = face_endpoints(coords_list[k + 1], "bottom", face_zone_A)
        rho = endpoint_rho(ref)
        est = global_rotation_search(ref, mov, rho, **sk)
        records.append(_resolve(est))
        if progress is not None:
            progress(k, n - 1, float(est.angle))

    _continuity_resolve(records, continuity_tol)
    return HybridCoarseResult(angles=[r.angle for r in records], records=records)
