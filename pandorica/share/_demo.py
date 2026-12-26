# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
A small synthetic stack for tests and demonstrations of ``pandorica stitch --share``.

One continuous specimen is made first: a smooth 3D texture (two scales of filtered noise)
with blobs of varied size and dark tubes 250 Å across along straight microtubules, over the
depth of the whole stack. It is cut into three sections of 48 slices (``uint8``, 25 Å, so each
1200 Å thick), and each section is moved by a known small rotation and shift
(:data:`POSES`), so the image at the bottom face of one section continues the top face of
the section below, as in a real serial section stack. Each section has its own detector
noise and one Amira spatial graph tracing its tubes in its own frame. One microtubule (the
last) is left untraced in the middle section, so the track clean-up can join it across that
section and measure it in the image. The same seed gives the same files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

PX_A = 25.0  # pixel size, Å
N_SLICES = 48  # slices of each section
SIZE = 256  # rows and columns of each section, by default
SHAPE = (N_SLICES, SIZE, SIZE)
N_SECTIONS = 3
N_MTS = 24  # microtubules at the default size; a larger field keeps their density
SEED = 20261214
# Section k's pose onto the specimen's frame: (rotation in degrees about the field's centre,
# then a shift x, y in Å). Section 0 is the specimen's frame.
POSES = ((0.0, 0.0, 0.0), (3.0, 75.0, -50.0), (-2.0, -50.0, 100.0))
MIN_SPACING_A = 600.0  # the axes never come closer than this, at any depth
MARGIN_A = 600.0  # the axes stay this far inside every section's field
BACKGROUND, LUMEN, WALL = 200.0, 150.0, 60.0  # grey levels, as the density tests use
LUMEN_RADIUS_A, TUBE_RADIUS_A = 100.0, 125.0
# The specimen's texture: (grid step Å, smoothing sigma z / xy in grid steps, grey levels).
TEXTURE = ((200.0, 1.5, 1.0, 12.0), (75.0, 2.0, 1.0, 10.0))
BLOBS = 40  # blobs in the whole stack at the default size
BLOB_RADIUS_A = (120.0, 450.0)
BLOB_GREY = (-35.0, 25.0)  # dark or bright
NOISE = 20.0  # each section's own detector noise
_POINT_STEP_A = 1175.0 / 24  # 25 traced points over a section's 1175 Å
DEMO_AGREED_AT = "2026-12-14T09:12:00+01:00"  # when the demo consent was given

_FORMATS = {"mrc": ".mrc", "amira": ".am", "tiff": ".tif"}


def demo_consent():
    """A consent to the current terms, at a fixed time: what code that asked for the agreement
    itself passes to ``run_stitch(share=True, share_consent=...)``."""
    from pandorica.share.terms import TERMS_VERSION, Consent

    return Consent(terms_version=TERMS_VERSION, answer="yes", agreed_at=DEMO_AGREED_AT)


def _thickness_A() -> float:
    return N_SLICES * PX_A


def _n_mts(size: int) -> int:
    return max(2, round(N_MTS * (size / SIZE) ** 2))


def gap_mt(size: int = SIZE) -> int:
    """The microtubule left untraced in the middle section: the last id, so ids stay
    dense."""
    return _n_mts(size) - 1


def demo_poses(size: int = SIZE) -> list:
    """Each section's true pose onto the specimen's frame (Å), as the stitch solves it."""
    from pandorica.stitch.transform.solver import make_pose, rotation_matrix

    c = np.full(2, size * PX_A / 2.0)
    poses = []
    for angle, sx, sy in POSES:
        t = c - rotation_matrix(angle) @ c + (sx, sy)
        poses.append(make_pose(angle, float(t[0]), float(t[1])))
    return poses


def demo_joins(size: int = SIZE) -> list[list]:
    """The true joins of each cut (:class:`~pandorica.stitch.cuts.Join`): every microtubule with
    itself, but the gap one, which the middle section lacks. The traces run from the bottom face
    to the top one, so the lower piece's last point meets the upper piece's first."""
    from pandorica.stitch.cuts import Join

    ids = [m for m in range(_n_mts(size)) if m != gap_mt(size)]
    return [[Join(m, 1, m, 0) for m in ids] for _ in range(N_SECTIONS - 1)]


def _in_sections(xy_stack: np.ndarray, inverses, size: int) -> bool:
    field = size * PX_A
    for inv in inverses:
        p = inv.apply(xy_stack)
        if p.min() < MARGIN_A or p.max() > field - MARGIN_A:
            return False
    return True


def _tube_axes(rng: np.random.Generator, size: int, inverses):
    """Each microtubule's ``(x, y)`` at the specimen's z = 0 and its lateral slope (Å per Å),
    inside every section's field and :data:`MIN_SPACING_A` apart at every depth."""
    field = size * PX_A
    probe = np.linspace(0.0, N_SECTIONS * _thickness_A(), 13)
    xy0: list[np.ndarray] = []
    slopes: list[np.ndarray] = []
    while len(xy0) < _n_mts(size):
        p = rng.uniform(MARGIN_A, field - MARGIN_A, size=2)
        s = rng.uniform(-0.08, 0.08, size=2)
        path = p + probe[:, None] * s
        if not _in_sections(path, inverses, size):
            continue
        if all(
            np.min(np.linalg.norm(path - (q + probe[:, None] * t), axis=1)) >= MIN_SPACING_A
            for q, t in zip(xy0, slopes, strict=True)
        ):
            xy0.append(p)
            slopes.append(s)
    return np.array(xy0), np.array(slopes)


def _blobs(rng: np.random.Generator, size: int, xy0, slopes) -> np.ndarray:
    """``[n, 5]`` blobs ``x, y, z, radius, grey`` (Å, specimen frame), clear of the tubes."""
    field, depth = size * PX_A, N_SECTIONS * _thickness_A()
    n = max(1, round(BLOBS * (size / SIZE) ** 2))
    out = []
    while len(out) < n:
        r = rng.uniform(*BLOB_RADIUS_A)
        x, y = rng.uniform(0.0, field, size=2)
        z = rng.uniform(0.0, depth)
        axes = xy0 + z * slopes
        if np.min(np.hypot(axes[:, 0] - x, axes[:, 1] - y)) < r + TUBE_RADIUS_A + 200.0:
            continue
        out.append((x, y, z, r, rng.choice(BLOB_GREY)))
    return np.array(out)


class _Texture:
    """The specimen's smooth texture: filtered noise on coarse grids in its frame, read at
    any point (Å) by linear interpolation."""

    def __init__(self, rng: np.random.Generator, size: int, poses):
        from scipy.ndimage import gaussian_filter

        corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]) * size * PX_A
        reach = np.vstack([p.apply(corners) for p in poses])
        self.lo_xy = reach.min(axis=0)
        span_xy = reach.max(axis=0) - self.lo_xy
        depth = N_SECTIONS * _thickness_A()
        self.grids = []
        for step, sz, sxy, grey in TEXTURE:
            pad = 4
            shape = (
                int(np.ceil(depth / step)) + 2 * pad,
                int(np.ceil(span_xy[1] / step)) + 2 * pad,
                int(np.ceil(span_xy[0] / step)) + 2 * pad,
            )
            g = gaussian_filter(rng.standard_normal(shape), (sz, sxy, sxy), mode="wrap")
            self.grids.append((step, pad, g * (grey / g.std())))

    def volume(self, z_A: np.ndarray, xy_A: np.ndarray) -> np.ndarray:
        """The texture at the depths ``z_A`` (``[n]``) and the points ``xy_A`` (``[h, w, 2]``,
        Å): ``[n, h, w]``. Each grid plane the depths reach is read at the points once
        (bilinear); the slices between two planes mix them (so trilinear in all)."""
        from scipy.ndimage import map_coordinates

        z_A = np.asarray(z_A, dtype=float)
        out = np.zeros((len(z_A), *xy_A.shape[:-1]))
        for step, pad, g in self.grids:
            yx = [
                (xy_A[..., 1] - self.lo_xy[1]) / step + pad,
                (xy_A[..., 0] - self.lo_xy[0]) / step + pad,
            ]
            gz = z_A / step + pad
            below = np.floor(gz).astype(int)
            planes = {
                i: map_coordinates(g[i], yx, order=1, mode="nearest")
                for i in range(int(below.min()), int(below.max()) + 2)
            }
            for j, (i, f) in enumerate(zip(below, gz - below, strict=True)):
                out[j] += (1.0 - f) * planes[i] + f * planes[i + 1]
        return out


def _window(cx: float, cy: float, reach_px: float, size: int):
    x0, x1 = max(int(cx - reach_px), 0), min(int(cx + reach_px) + 2, size)
    y0, y1 = max(int(cy - reach_px), 0), min(int(cy + reach_px) + 2, size)
    if x0 >= x1 or y0 >= y1:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return (slice(y0, y1), slice(x0, x1)), np.hypot(xx - cx, yy - cy) * PX_A


def _section_volume(k, size, pose, texture, blobs, xy0, slopes, rng) -> np.ndarray:
    """Section ``k`` of the specimen, in its own frame: what its pose puts at each pixel."""
    from scipy.ndimage import gaussian_filter

    inv = pose.inverse()
    shape = (N_SLICES, size, size)
    yy, xx = np.mgrid[0:size, 0:size].astype(float) * PX_A
    xy_stack = pose.apply(np.stack([xx, yy], axis=-1).reshape(-1, 2)).reshape(size, size, 2)
    z0 = k * _thickness_A()
    vol = BACKGROUND + texture.volume(z0 + np.arange(N_SLICES) * PX_A, xy_stack)
    for x, y, z, r, grey in blobs:  # a rigid pose keeps a ball a ball
        cx, cy = inv.apply(np.array([[x, y]]))[0] / PX_A
        for j in range(N_SLICES):
            dz = z0 + j * PX_A - z
            if abs(dz) >= r:
                continue
            rr = np.sqrt(r * r - dz * dz)
            win = _window(cx, cy, rr / PX_A + 1, size)
            if win is not None:
                sl, d = win
                vol[j][sl] += grey * np.clip((rr - d) / PX_A + 0.5, 0.0, 1.0)
    reach = TUBE_RADIUS_A / PX_A + 1
    for m in range(len(xy0)):
        for j in range(N_SLICES):
            axis = xy0[m] + (z0 + j * PX_A) * slopes[m]
            cx, cy = inv.apply(axis[None])[0] / PX_A
            win = _window(cx, cy, reach, size)
            if win is None:
                continue
            sl, d = win
            plane = vol[j][sl]
            plane[d < LUMEN_RADIUS_A] = LUMEN
            plane[(d >= LUMEN_RADIUS_A) & (d <= TUBE_RADIUS_A)] = WALL
    vol = gaussian_filter(vol.astype(np.float32), 1.0)
    vol += NOISE * rng.standard_normal(shape, dtype=np.float32)
    return np.clip(np.rint(vol), 0, 255).astype(np.uint8)


def _section_graph(k, size, pose, xy0, slopes) -> np.ndarray:
    """``[id, x, y, z]`` rows (Å) of section ``k`` in its own frame: every microtubule, the
    gap one left out of the middle section, ``z`` from the bottom face to the top face."""
    inv = pose.inverse()
    z = np.arange(25) * _POINT_STEP_A
    rows = []
    for m in range(len(xy0)):
        if k == N_SECTIONS // 2 and m == gap_mt(size):
            continue
        xy = inv.apply(xy0[m] + (k * _thickness_A() + z)[:, None] * slopes[m])
        rows.append(np.column_stack([np.full(len(z), m, dtype=float), xy, z]))
    return np.vstack(rows)


def _write_volume(path: Path, vol: np.ndarray, fmt: str) -> None:
    if fmt == "tiff":
        import cv2

        # A TIFF stores the top row first; the reader reverses the rows (IMOD's frame).
        if not cv2.imwritemulti(str(path), [np.ascontiguousarray(p[::-1]) for p in vol]):
            raise OSError(f"{path}: OpenCV could not write the TIFF stack")
        return
    if fmt == "mrc":
        from pandorica.io.mrc import MrcVolumeWriter

        sink = MrcVolumeWriter(str(path), vol.shape, PX_A, dtype=np.uint8, label="demo stack")
    else:
        from pandorica.io.amira import AmiraVolumeWriter

        sink = AmiraVolumeWriter(str(path), vol.shape, PX_A, dtype=np.uint8)
    with sink:
        sink.write(np.ascontiguousarray(vol))
        sink.end_slab()


def make_demo_stack(folder, fmt: str = "mrc", *, size: int = SIZE) -> Path:
    """
    Write the demo stack into ``folder`` (made when missing) and return it.

    Files: ``sec01`` to ``sec03``, each a volume (``.mrc``, ``.am`` or ``.tif`` after ``fmt``)
    and a graph ``secNN_spatialGraph.am``, laid out as :func:`pandorica.stitch.dataset.
    load_dataset` pairs them. A TIFF has no pixel size: stitch it with ``pixel_size=25.0``.

    :param fmt: ``"mrc"``, ``"amira"`` or ``"tiff"``: the volumes' format.
    :param size: rows and columns of each section (the microtubules and blobs keep their
        density); :func:`demo_poses` and :func:`demo_joins` take the same.
    """
    from pandorica.io.amira import write_spatial_graph

    if fmt not in _FORMATS:
        raise ValueError(f"fmt must be one of {', '.join(_FORMATS)}, not {fmt!r}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    poses = demo_poses(size)
    xy0, slopes = _tube_axes(rng, size, [p.inverse() for p in poses])
    blobs = _blobs(rng, size, xy0, slopes)
    texture = _Texture(rng, size, poses)
    for k, pose in enumerate(poses):
        name = f"sec{k + 1:02d}"
        vol = _section_volume(k, size, pose, texture, blobs, xy0, slopes, rng)
        _write_volume(folder / f"{name}{_FORMATS[fmt]}", vol, fmt)
        graph = _section_graph(k, size, pose, xy0, slopes)
        write_spatial_graph(str(folder / f"{name}_spatialGraph.am"), graph)
    return folder
