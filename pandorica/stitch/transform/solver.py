# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Global rigid-pose refinement for serial-section stitching, plus the pose algebra.

Greedy center-out chaining compounds per-interface error along the stack; the
headline case is **scale**, which it multiplies section-to-section and so drifts
exponentially.

Formulation: each section k has an absolute pose ``P_k`` (rotation + translation,
optional isotropic scale); section 0 is the gauge anchor ``P_0 = I``. For each
interface k the matched endpoints ``A_k`` (on section k) and ``B_k`` (on section
k+1) should coincide in the global frame, so we minimise

    Σ_k ‖ P_k(A_k) − P_{k+1}(B_k) ‖²

over ``P_1 … P_{n-1}`` with ``scipy.optimize.least_squares``, initialised from the
greedy chain (a good, cheap starting point).

**Important (no loop closure, no multi-gap MTs):** the unregularised objective
*decouples* per interface — section k contributes its bottom endpoints to one
gap and its top endpoints to the other (different physical points, no shared
landmark), so ``{P_k} ↔ {relative transforms}`` is a free bijection and the
greedy Procrustes chain already attains the global optimum. Pose-only refinement
therefore equals greedy unless a coupling is added. With ``allow_scale`` we add it
as a **scale→1 prior** that pulls each section's scale to 1 — directly countering
the multiplicative scale drift greedy accumulates. A unit-scale chain satisfies it
exactly, so clean data is still recovered without bias.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from pandorica.stitch.matching.mt_transform import (
    fit_rigid_transform_2d,
)

Pose = Dict[str, float]  # {Angle (deg), Tx, Ty, Scale} + optional linear part L00..L11
Interface = Tuple[np.ndarray, np.ndarray]  # (A_k on section k, B_k on section k+1)

# The 2x2 linear part L = [[L00, L01], [L10, L11]] (so x' = L @ x + t) is the SOURCE OF
# TRUTH for apply/compose/invert: it composes EXACTLY (matrix multiply) and carries
# anisotropy + shear, neither of which a single scalar Scale can. Angle and Scale are the
# derived polar-decomposition VIEW (Angle = polar rotation, Scale = sqrt|det|) for logging
# and rotation comparisons. Build poses with make_pose / pose_from_matrix, which keep both
# in step.
IDENTITY: Pose = {
    "Angle": 0.0,
    "Tx": 0.0,
    "Ty": 0.0,
    "Scale": 1.0,
    "L00": 1.0,
    "L01": 0.0,
    "L10": 0.0,
    "L11": 1.0,
}


def rotation_matrix(angle_deg: float) -> np.ndarray:
    """The 2x2 rotation by ``angle_deg`` (counter-clockwise): ``[[c, -s], [s, c]]``."""
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def linear_part(pose: Pose) -> np.ndarray:
    """The 2x2 linear map ``L`` (``x' = L @ x + t``)."""
    return np.array([[pose["L00"], pose["L01"]], [pose["L10"], pose["L11"]]], float)


def _polar_angle_scale(L: np.ndarray) -> Tuple[float, float]:
    """Derived similarity VIEW of a 2x2: ``(polar-rotation angle deg, sqrt|det| scale)``.

    Lossy by design — anisotropy/shear cannot be captured by one angle + one scale; the
    full geometry lives in the ``L*`` keys. This view gives logging and rotation
    comparisons a representative rotation and magnitude.
    """
    U, _s, Vt = np.linalg.svd(L)
    Rp = U @ Vt
    angle = float(np.degrees(np.arctan2(Rp[1, 0], Rp[0, 0])))
    scale = float(np.sqrt(abs(np.linalg.det(L))))
    return angle, scale


def pose_from_matrix(L: np.ndarray, t: np.ndarray) -> Pose:
    """Build a Pose from a 2x2 linear map ``L`` and translation ``t`` (the affine truth).

    ``Angle``/``Scale`` are filled as the derived similarity view.
    """
    L = np.asarray(L, float)
    t = np.asarray(t, float)
    angle, scale = _polar_angle_scale(L)
    return {
        "Angle": angle,
        "Tx": float(t[0]),
        "Ty": float(t[1]),
        "Scale": scale,
        "L00": float(L[0, 0]),
        "L01": float(L[0, 1]),
        "L10": float(L[1, 0]),
        "L11": float(L[1, 1]),
    }


def make_pose(angle: float = 0.0, tx: float = 0.0, ty: float = 0.0, scale: float = 1.0) -> Pose:
    """Construct a similarity Pose (rotation + isotropic scale + translation)."""
    return pose_from_matrix(scale * rotation_matrix(angle), np.array([tx, ty], float))


def apply_pose(pose: Pose, xy: np.ndarray) -> np.ndarray:
    """Map ``[m, 2]`` points through a pose: ``L @ x + t``."""
    L = linear_part(pose)
    return np.asarray(xy, float) @ L.T + np.array([pose["Tx"], pose["Ty"]])


def compose_poses(outer: Pose, inner: Pose) -> Pose:
    """Pose equivalent to applying ``inner`` then ``outer`` (exact: ``L_o @ L_i``)."""
    L_o, L_i = linear_part(outer), linear_part(inner)
    t_i = np.array([inner["Tx"], inner["Ty"]])
    t = L_o @ t_i + np.array([outer["Tx"], outer["Ty"]])
    return pose_from_matrix(L_o @ L_i, t)


def invert_pose(pose: Pose) -> Pose:
    """Analytic inverse of an affine pose (``x = P⁻¹(P(x))``)."""
    L = linear_part(pose)
    Li = np.linalg.inv(L)
    t = -Li @ np.array([pose["Tx"], pose["Ty"]])
    return pose_from_matrix(Li, t)


def greedy_chain(interfaces: Sequence[Interface], allow_scale: bool = False) -> List[Pose]:
    """
    Greedy baseline: chain per-interface rigid fits. Each interface fits
    ``B_k -> A_k`` and composes onto the running pose. This is the drift-prone
    starting point the global solve refines.
    """
    poses = [dict(IDENTITY)]
    for A, B in interfaces:
        if len(A) >= 2:
            ang, tx, ty, sc = fit_rigid_transform_2d(A, B, allow_scale=allow_scale)
            rel = make_pose(ang, tx, ty, sc)
        else:
            rel = dict(IDENTITY)
        poses.append(compose_poses(poses[-1], rel))
    return poses


def _param_width(allow_scale: bool) -> int:
    """Optimiser params per section: 4 similarity, 3 rigid."""
    return 4 if allow_scale else 3


def _pack(poses: Sequence[Pose], allow_scale: bool) -> np.ndarray:
    """Flatten poses 1..n-1 into an optimiser vector (section 0 is the gauge)."""
    rows = []
    for p in poses[1:]:
        row = [np.deg2rad(p["Angle"]), p["Tx"], p["Ty"]]
        if allow_scale:
            row.append(np.log(p["Scale"]))
        rows.append(row)
    return np.array(rows, dtype=float).ravel()


def _unpack(vec: np.ndarray, n_sections: int, allow_scale: bool) -> List[Pose]:
    """Inverse of ``_pack`` — rebuild the pose list with section 0 = identity."""
    width = _param_width(allow_scale)
    poses = [dict(IDENTITY)]
    for k in range(n_sections - 1):
        seg = vec[k * width : (k + 1) * width]
        scale = float(np.exp(seg[3])) if allow_scale else 1.0
        poses.append(make_pose(float(np.degrees(seg[0])), float(seg[1]), float(seg[2]), scale))
    return poses


def global_pose_refine(
    interfaces: Sequence[Interface],
    allow_scale: bool = False,
    lambda_scale: float = 1.0,
    weights: Sequence[float] = None,
) -> List[Pose]:
    """
    Jointly refine absolute section poses from matched cross-interface endpoints,
    starting from the greedy chain (see module docstring).

    :param interfaces: list of ``(A_k, B_k)`` for k = 0 … n-2, where ``A_k`` are
        matched endpoints on section k and ``B_k`` the partners on section k+1,
        each ``[m, 2]`` in that section's own coordinates.
    :param allow_scale: also refine a per-section isotropic scale.
    :param lambda_scale: weight of the scale→1 prior (active with ``allow_scale``).
    :param weights: optional per-interface confidence weights. A low-confidence
        interface (sparse / ambiguous matches) then imposes its transform less
        strongly. Each interface residual is scaled by √w.
    :return: list of ``n = len(interfaces) + 1`` absolute poses (section 0 = I).
    """
    n_sections = len(interfaces) + 1
    if n_sections < 2:
        return [dict(IDENTITY)] * n_sections

    p0 = _pack(greedy_chain(interfaces, allow_scale=allow_scale), allow_scale)
    width = _param_width(allow_scale)
    if weights is None:
        weights = [1.0] * len(interfaces)
    sqrt_w = [float(np.sqrt(max(w, 0.0))) for w in weights]

    def residuals(vec):
        poses = _unpack(vec, n_sections, allow_scale)
        parts = []
        for k, (A, B) in enumerate(interfaces):
            if len(A) == 0:
                continue
            r = (apply_pose(poses[k], A) - apply_pose(poses[k + 1], B)).ravel()
            parts.append(sqrt_w[k] * r)
        if allow_scale and lambda_scale > 0:
            log_scale = vec.reshape(n_sections - 1, width)[:, 3]
            parts.append(np.sqrt(lambda_scale) * log_scale)  # log-scale -> 0
        return np.concatenate(parts) if parts else np.zeros(1)

    sol = least_squares(residuals, p0, method="trf")
    return _unpack(sol.x, n_sections, allow_scale)
