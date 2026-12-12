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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from pandorica.stitch.matching.mt_transform import (
    fit_rigid_transform_2d,
)

Interface = tuple[np.ndarray, np.ndarray]  # (A_k on section k, B_k on section k+1)


def rotation_matrix(angle_deg: float) -> np.ndarray:
    """The 2x2 rotation by ``angle_deg`` (counter-clockwise): ``[[c, -s], [s, c]]``."""
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _polar_angle_scale(L: np.ndarray) -> tuple[float, float]:
    """Derived similarity VIEW of a 2x2: ``(polar-rotation angle deg, sqrt|det| scale)``.

    Lossy by design — anisotropy/shear cannot be captured by one angle + one scale; the
    full geometry lives in the linear part. This view gives logging and rotation
    comparisons a representative rotation and magnitude.
    """
    U, _s, Vt = np.linalg.svd(L)
    Rp = U @ Vt
    angle = float(np.degrees(np.arctan2(Rp[1, 0], Rp[0, 0])))
    scale = float(np.sqrt(abs(np.linalg.det(L))))
    return angle, scale


@dataclass(frozen=True)
class Pose:
    """A 2-D affine pose ``x' = L @ x + t``, in Å unless said otherwise.

    The 2x2 linear part ``L = [[l00, l01], [l10, l11]]`` is the SOURCE OF TRUTH for apply,
    compose and inverse: it composes EXACTLY (matrix multiply) and carries anisotropy and
    shear, neither of which a single scalar scale can. ``angle`` (degrees) and ``scale`` are
    the derived polar-decomposition VIEW (polar rotation, ``sqrt|det L|``) for logging and
    rotation comparisons, filled when the pose is made. Make poses with :meth:`from_matrix`
    or :func:`make_pose`, which keep the two in step.

    A pose is written to the stitch record as the dictionary of :meth:`to_dict`, with the
    keys ``Angle, Tx, Ty, Scale, L00, L01, L10, L11``.
    """

    angle: float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    scale: float = 1.0
    l00: float = 1.0
    l01: float = 0.0
    l10: float = 0.0
    l11: float = 1.0

    @classmethod
    def from_matrix(cls, L: np.ndarray, t: np.ndarray) -> "Pose":
        """The pose of a 2x2 linear map ``L`` and a shift ``t``; the angle and scale are
        derived from ``L``."""
        L = np.asarray(L, float)
        t = np.asarray(t, float)
        angle, scale = _polar_angle_scale(L)
        return cls(
            angle,
            float(t[0]),
            float(t[1]),
            scale,
            float(L[0, 0]),
            float(L[0, 1]),
            float(L[1, 0]),
            float(L[1, 1]),
        )

    @classmethod
    def from_dict(cls, d: Mapping[str, float]) -> "Pose":
        """The pose of a record's dictionary. A dictionary without the linear part (a
        similarity: ``Angle, Tx, Ty, Scale``) is rebuilt with :func:`make_pose`."""
        if "L00" not in d:
            return make_pose(d.get("Angle", 0.0), d["Tx"], d["Ty"], d.get("Scale", 1.0))
        return cls(
            *(float(d[k]) for k in ("Angle", "Tx", "Ty", "Scale", "L00", "L01", "L10", "L11"))
        )

    def to_dict(self) -> dict[str, float]:
        """The record's dictionary: ``Angle, Tx, Ty, Scale, L00, L01, L10, L11``."""
        return {
            "Angle": self.angle,
            "Tx": self.tx,
            "Ty": self.ty,
            "Scale": self.scale,
            "L00": self.l00,
            "L01": self.l01,
            "L10": self.l10,
            "L11": self.l11,
        }

    @property
    def matrix(self) -> np.ndarray:
        """The 2x2 linear part ``L``."""
        return np.array([[self.l00, self.l01], [self.l10, self.l11]], float)

    @property
    def shift(self) -> np.ndarray:
        """The translation ``t``."""
        return np.array([self.tx, self.ty])

    def apply(self, xy: np.ndarray) -> np.ndarray:
        """Map ``[m, 2]`` points through the pose: ``L @ x + t``."""
        return np.asarray(xy, float) @ self.matrix.T + self.shift

    def compose(self, inner: "Pose") -> "Pose":
        """The pose of applying ``inner`` first, then this one (exact: ``L @ L_inner``)."""
        L = self.matrix
        return Pose.from_matrix(L @ inner.matrix, L @ inner.shift + self.shift)

    def inverse(self) -> "Pose":
        """The analytic inverse (``x = P⁻¹(P(x))``)."""
        Li = np.linalg.inv(self.matrix)
        return Pose.from_matrix(Li, -Li @ self.shift)

    def shifted(self, dx: float, dy: float) -> "Pose":
        """The same pose with ``(dx, dy)`` added to its translation."""
        return replace(self, tx=self.tx + dx, ty=self.ty + dy)

    def to_pixel(self, pixel_size: float) -> "Pose":
        """The pose in pixels of ``pixel_size`` Å. Only the translation has length units, so
        only it is divided; the linear part (rotation, isotropic or anisotropic scale,
        shear) is invariant under uniform pixel scaling and carried through untouched."""
        return replace(self, tx=self.tx / pixel_size, ty=self.ty / pixel_size)


IDENTITY = Pose()


def pose_from_matrix(L: np.ndarray, t: np.ndarray) -> Pose:
    """:meth:`Pose.from_matrix`."""
    return Pose.from_matrix(L, t)


def make_pose(angle: float = 0.0, tx: float = 0.0, ty: float = 0.0, scale: float = 1.0) -> Pose:
    """Construct a similarity Pose (rotation + isotropic scale + translation)."""
    return Pose.from_matrix(scale * rotation_matrix(angle), np.array([tx, ty], float))


def linear_part(pose: Pose) -> np.ndarray:
    """The 2x2 linear map ``L`` (``x' = L @ x + t``): :attr:`Pose.matrix`."""
    return pose.matrix


def apply_pose(pose: Pose, xy: np.ndarray) -> np.ndarray:
    """Map ``[m, 2]`` points through a pose: :meth:`Pose.apply`."""
    return pose.apply(xy)


def compose_poses(outer: Pose, inner: Pose) -> Pose:
    """Pose equivalent to applying ``inner`` then ``outer``: :meth:`Pose.compose`."""
    return outer.compose(inner)


def invert_pose(pose: Pose) -> Pose:
    """Analytic inverse of an affine pose: :meth:`Pose.inverse`."""
    return pose.inverse()


def greedy_chain(interfaces: Sequence[Interface], allow_scale: bool = False) -> list[Pose]:
    """
    Greedy baseline: chain per-interface rigid fits. Each interface fits
    ``B_k -> A_k`` and composes onto the running pose. This is the drift-prone
    starting point the global solve refines.
    """
    poses = [IDENTITY]
    for A, B in interfaces:
        if len(A) >= 2:
            ang, tx, ty, sc = fit_rigid_transform_2d(A, B, allow_scale=allow_scale)
            rel = make_pose(ang, tx, ty, sc)
        else:
            rel = IDENTITY
        poses.append(compose_poses(poses[-1], rel))
    return poses


def _param_width(allow_scale: bool) -> int:
    """Optimiser params per section: 4 similarity, 3 rigid."""
    return 4 if allow_scale else 3


def _pack(poses: Sequence[Pose], allow_scale: bool) -> np.ndarray:
    """Flatten poses 1..n-1 into an optimiser vector (section 0 is the gauge)."""
    rows = []
    for p in poses[1:]:
        row = [np.deg2rad(p.angle), p.tx, p.ty]
        if allow_scale:
            row.append(np.log(p.scale))
        rows.append(row)
    return np.array(rows, dtype=float).ravel()


def _unpack(vec: np.ndarray, n_sections: int, allow_scale: bool) -> list[Pose]:
    """Inverse of ``_pack`` — rebuild the pose list with section 0 = identity."""
    width = _param_width(allow_scale)
    poses = [IDENTITY]
    for k in range(n_sections - 1):
        seg = vec[k * width : (k + 1) * width]
        scale = float(np.exp(seg[3])) if allow_scale else 1.0
        poses.append(make_pose(float(np.degrees(seg[0])), float(seg[1]), float(seg[2]), scale))
    return poses


def global_pose_refine(
    interfaces: Sequence[Interface],
    allow_scale: bool = False,
    lambda_scale: float = 1.0,
    weights: Sequence[float] | None = None,
) -> list[Pose]:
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
        return [IDENTITY] * n_sections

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
