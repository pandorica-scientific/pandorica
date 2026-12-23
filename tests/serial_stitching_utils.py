# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Synthetic deformations for the warp and field-diagnostics tests.

Test-only utilities: analytic in-plane maps with a known answer, so a test can sample the
displacement (or its Jacobian and curl) and compare with the closed form.

Three deformation families:
    * **rigid**  — rotation about Z + in-plane translation.
    * **smooth** — a diffeomorphic RBF (sum-of-Gaussians) displacement field.
    * **vortex** — the whirlpool stressor. Modelled as a tangential displacement
      ``u(x) = strength · decay(r) · J90 · (x - c)`` added to identity. Unlike a
      pure twist (which is area-preserving, det J = 1), this folds the plane
      (det J < 0) for large ``strength`` — the case the QC gate MUST reject.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from pandorica.stitch.transform.solver import rotation_matrix

# In-plane 90° rotation, used to build the tangential (swirl) displacement.
_J90 = np.array([[0.0, -1.0], [1.0, 0.0]])


@dataclass
class Deformation:
    """
    An analytic in-plane deformation ``f: R^2 -> R^2``.

    :param kind: One of ``'rigid'``, ``'smooth'``, ``'vortex'``.
    :param params: The defining parameters.
    :param fn: The map itself, applied to an ``[M, 2]`` array of ``(x, y)``.
    """

    kind: str
    params: dict
    fn: Callable[[np.ndarray], np.ndarray] = field(repr=False)

    def apply_xy(self, xy: np.ndarray) -> np.ndarray:
        """Apply the map to an ``[M, 2]`` array of in-plane points."""
        return self.fn(np.asarray(xy, dtype=float))

    def displacement(self, xy: np.ndarray) -> np.ndarray:
        """Displacement field ``u(x) = f(x) - x`` at ``[M, 2]`` points."""
        xy = np.asarray(xy, dtype=float)
        return self.apply_xy(xy) - xy


# --------------------------------------------------------------------------- #
# Deformation constructors
# --------------------------------------------------------------------------- #
def rigid(angle_deg: float, t: "tuple[float, float]") -> Deformation:
    """Rotation about Z by ``angle_deg`` then in-plane translation ``t``."""
    R = rotation_matrix(angle_deg)
    t = np.asarray(t, dtype=float)

    def fn(xy):
        return xy @ R.T + t

    return Deformation("rigid", {"angle": float(angle_deg), "t": t.copy()}, fn)


def smooth_rbf(centers: np.ndarray, amps: np.ndarray, sigma: float) -> Deformation:
    """
    Smooth sum-of-Gaussians displacement field (a diffeomorphism for modest amps).

    :param centers: ``[K, 2]`` Gaussian-bump centres.
    :param amps: ``[K, 2]`` per-bump displacement amplitudes.
    :param sigma: Gaussian width (same units as coordinates).
    """
    centers = np.asarray(centers, dtype=float)
    amps = np.asarray(amps, dtype=float)
    inv2s2 = 1.0 / (2.0 * sigma * sigma)

    def fn(xy):
        # [M, K] weights, then [M, 2] displacement.
        d2 = ((xy[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        w = np.exp(-d2 * inv2s2)
        return xy + w @ amps

    return Deformation(
        "smooth",
        {"centers": centers.copy(), "amps": amps.copy(), "sigma": float(sigma)},
        fn,
    )


def vortex(center: "tuple[float, float]", strength: float, radius: float) -> Deformation:
    """
    Whirlpool stressor: tangential displacement decaying with radius.

    ``u(x) = strength · exp(-(r/radius)^2) · J90 · (x - c)``, added to identity.
    Folds the plane (det J < 0) once ``strength`` is large enough — the case the
    diffeomorphism/QC gate must detect and reject.

    :param center: Swirl centre ``(cx, cy)``.
    :param strength: Peak tangential gain (dimensionless).
    :param radius: Decay radius (coordinate units).
    """
    c = np.asarray(center, dtype=float)

    def fn(xy):
        y = xy - c
        r2 = (y**2).sum(-1)
        decay = np.exp(-r2 / (radius * radius))
        tangential = y @ _J90.T  # rotate (x - c) by +90°
        return xy + strength * decay[:, None] * tangential

    return Deformation(
        "vortex",
        {"center": c.copy(), "strength": float(strength), "radius": float(radius)},
        fn,
    )
