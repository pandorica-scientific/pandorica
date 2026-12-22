# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The pose algebra of serial-section stitching, and the chain of rigid poses of a stack
without volumes.

Each section k has an absolute pose ``P_k`` (rotation + translation); section 0 is the
gauge anchor ``P_0 = I``. For each interface k the matched endpoints ``A_k`` (on section k)
and ``B_k`` (on section k+1) should coincide in the global frame, which minimises

    Σ_k ‖ P_k(A_k) − P_{k+1}(B_k) ‖²

over ``P_1 … P_{n-1}``. With no loop closure and no microtubule spanning two gaps the
objective *decouples* per interface — section k contributes its bottom endpoints to one gap
and its top endpoints to the other (different physical points, no shared landmark) — so
:func:`greedy_chain`, one Procrustes fit per interface composed down the stack, already
attains the global optimum.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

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


def greedy_chain(interfaces: Sequence[Interface]) -> list[Pose]:
    """
    Chain per-interface rigid fits: each interface fits ``B_k -> A_k`` and composes onto
    the running pose (the optimum of the decoupled objective; see the module docstring).
    """
    poses = [IDENTITY]
    for A, B in interfaces:
        if len(A) >= 2:
            ang, tx, ty, sc = fit_rigid_transform_2d(A, B, allow_scale=False)
            rel = make_pose(ang, tx, ty, sc)
        else:
            rel = IDENTITY
        poses.append(compose_poses(poses[-1], rel))
    return poses
