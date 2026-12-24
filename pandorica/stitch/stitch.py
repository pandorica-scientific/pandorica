# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Result accessors + stitched-output writer.

A per-interface QC summariser for the results table, and
:func:`export_stitched` — which applies the solved per-section poses and warps to the
volumes (slab by slab) and to the microtubule graphs, writing one stitched volume and one
merged graph in the same coordinate frame.
"""

import json
import time
from collections.abc import Callable, Sequence
from os import makedirs
from os.path import basename, join
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import map_coordinates

from pandorica._version import version
from pandorica.stitch.transform.solver import (
    Pose,
    apply_pose,
    invert_pose,
    linear_part,
    pose_from_matrix,
)
from pandorica.stitch.geometry import id_groups, pose_to_pixel
from pandorica.stitch.dataset import Dataset

if TYPE_CHECKING:
    from pandorica.share.capture import ShareHooks
    from pandorica.share.replay import ReplaySource
    from pandorica.stitch.refine.settings import RefineSettings
    from pandorica.stitch.refine.start import StartReport
    from pandorica.stitch.report.seams import SeamKeeper

ProgressCb = Callable[[str, float], None] | None


# --------------------------------------------------------------------------- #
# Result accessors
# --------------------------------------------------------------------------- #
def result_poses(result) -> list[Pose]:
    """Absolute per-section poses from a stitch result."""
    return list(result.poses)


def result_warps(result) -> list:
    """Per-interface guarded TPS warps from a stitch result (length n-1)."""
    return [it.warp for it in result.base.interfaces]


class FramedWarp:
    """
    Adapt an interface-local guarded warp to a section's absolute output frame.

    Each interface warp is fit in the **previous** section's local Å frame
    (mapping the rigidly-aligned moving face onto the fixed reference face). To
    apply it in the export's output frame we map a query point back through that
    section's absolute ``frame_pose``, evaluate the base displacement, then carry the
    displacement into the output frame by the frame's linear part ``L``
    (``P(x + d) = P(x) + L·d``, stretch included).

    ``make_inverse_map`` only needs ``.accepted`` and ``.displacement(xy)``, with
    ``xy`` in the same units as the paired pose. ``coord_to_A`` converts those
    working-unit coordinates to/from the Å the base warp expects (= pixel size for
    the volume path, 1.0 for the Å graph path).
    """

    def __init__(self, base, frame_pose: Pose, coord_to_A: float = 1.0):
        self.accepted = bool(base.accepted)
        self._base = base
        self._inv = invert_pose(frame_pose)
        self._lin = pose_from_matrix(linear_part(frame_pose), np.zeros(2))
        self._k = coord_to_A

    def displacement(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        local = apply_pose(self._inv, xy) * self._k  # prev-section local, Å
        d = self._base.displacement(local)  # Å displacement
        return apply_pose(self._lin, d) / self._k  # back to working unit


class _SumWarp:
    """Sum the displacements of several warps that share one (interface-local) frame.

    Used to combine an interface's MT warp with its image-fill warp: both are fit
    in the same section-k Å frame, so their residual displacements add. ``accepted``
    is True if any constituent is.
    """

    def __init__(self, warps):
        self._warps = [w for w in warps if w is not None and w.accepted]
        self.accepted = len(self._warps) > 0

    def displacement(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        d = np.zeros_like(xy)
        for w in self._warps:
            d = d + w.displacement(xy)
        return d


def interface_rows(result, dataset: Dataset) -> list[dict]:
    """
    Flatten a stitch result into per-interface rows for the QC table.

    Core columns come from the registration ``base``; the hybrid coarse angle and flag
    are added when available. ``along_ratio`` and ``depth_slope`` are the join decision's
    fitted values (``nan`` for an interface without a decision). ``join_rounds`` is the
    number of decisions made on the interface and ``join_stop`` what ended them: ``repeat``
    (the joins of an earlier decision came back), ``few joins``, ``warp refused`` or
    ``limit``. An interface that carries no decided joins has ``0`` and ``""``. ``warp_check``
    is the image check of the cut's microtubule warp (``{"pose", "warp", "noise", "kept"}``,
    see :func:`.pipeline.stitcher.refuse_warps`), ``None`` where none ran. ``weak`` is a cut
    connected although few of its ends join (see :mod:`.pipeline.qc`): it kept ``joins`` of the
    ``joins_before`` it made.
    """
    base = result.base
    rows: list[dict] = []
    for k, iface in enumerate(base.interfaces):
        row = {
            "interface": dataset.interface_label(k),
            "coarse_deg": iface.coarse.angle,
            "relative_deg": iface.relative.angle,
            "match_frac": iface.qc.match_fraction,
            "along_ratio": float(iface.confidence.get("along_ratio", np.nan)),
            "depth_slope": float(iface.confidence.get("depth_slope", np.nan)),
            "join_rounds": int(iface.confidence.get("join_rounds", 0)),
            "join_stop": str(iface.confidence.get("join_stop", "")),
            "incoherence_rho": iface.qc.shift_incoherence_rho,
            "warp_ok": bool(iface.warp.accepted),
            "warp_softened": int(iface.warp.softened),
            "qc_ok": bool(iface.qc.accepted),
            "chained": bool(iface.qc.chainable),
            "reasons": "; ".join(iface.qc.reasons),
            "warp_check": iface.confidence.get("warp_image_check"),
            "weak": bool(iface.qc.weak),
            "joins": len(iface.id_pairs),
            "joins_before": int(iface.confidence.get("joins_before", len(iface.id_pairs))),
        }
        rec = result.hybrid.records[k] if k < len(result.hybrid.records) else None
        ang = result.hybrid.angles
        row["hybrid_deg"] = ang[k] if k < len(ang) else float("nan")
        row["hybrid_flag"] = bool(rec.flagged) if rec is not None else False
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# Stitched volume + microtubule export
# --------------------------------------------------------------------------- #
def _axis_weights(n_px: int, n_nodes: int, step: float):
    """Lower node, upper node and upper weight of every pixel along one canvas axis."""
    pos = np.arange(n_px, dtype=np.float64) / step
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, max(n_nodes - 2, 0))
    i1 = np.minimum(i0 + 1, n_nodes - 1)
    w = np.clip(pos - i0, 0.0, 1.0).astype(np.float32)
    return i0, i1, w


class _CanvasGrid:
    """
    Regular grid of nodes over the output canvas, spaced at most ``coarse_px`` pixels.

    The export's warp fields are smooth (guarded thin-plate splines), so they are
    evaluated and inverted on these nodes and interpolated bilinearly in between
    (error ~ spacing² × field curvature, sub-pixel at the default 8 px) instead of
    evaluating the spline at every canvas pixel. Node ``(j, i)`` sits at canvas pixel
    ``(x, y) = (i·x_step, j·y_step)``; the first and last node of each axis sit on the
    canvas edges, so no canvas pixel is extrapolated. ``coarse_px <= 0``, or a spacing
    at least the canvas' short side, puts a node on every pixel.
    """

    def __init__(self, out_hw: tuple[int, int], coarse_px: int = 8):
        hc, wc = int(out_hw[0]), int(out_hw[1])
        if coarse_px <= 0 or coarse_px >= min(hc, wc):
            n_y, n_x = hc, wc
        else:
            n_y = max(2, int(np.ceil((hc - 1) / coarse_px)) + 1)
            n_x = max(2, int(np.ceil((wc - 1) / coarse_px)) + 1)
        self.out_hw = (hc, wc)
        self.shape = (n_y, n_x)
        self.y_step = (hc - 1) / (n_y - 1) if n_y > 1 else 1.0
        self.x_step = (wc - 1) / (n_x - 1) if n_x > 1 else 1.0
        xx, yy = np.meshgrid(np.arange(n_x) * self.x_step, np.arange(n_y) * self.y_step)
        self.nodes = np.column_stack([xx.ravel(), yy.ravel()])  # (x, y), canvas px

    def field(self, warp) -> np.ndarray:
        """``warp.displacement`` at every node, ``[n_y, n_x, 2]`` ``(dx, dy)``."""
        d = np.asarray(warp.displacement(self.nodes), dtype=float)
        return d.reshape(self.shape[0], self.shape[1], 2)

    def lookup(self, field: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """Bilinear value of a node field at ``[M, 2]`` canvas points ``(x, y)``, edge-clamped."""
        rc = np.stack([xy[:, 1] / self.y_step, xy[:, 0] / self.x_step])
        return np.column_stack(
            [map_coordinates(field[..., c], rc, order=1, mode="nearest") for c in (0, 1)]
        )

    def upsample(self, field: np.ndarray, window=None) -> np.ndarray:
        """
        A node field at every canvas pixel: ``[Hc·Wc, 2]`` float32 in the order of the
        export's ``out_pts`` (row-major, x fastest). Separable bilinear interpolation,
        equal to :meth:`lookup` at the pixel positions.

        :param window: ``(y0, y1, x0, x1)``: only the canvas rows ``y0..y1-1`` and columns
            ``x0..x1-1`` (``[(y1-y0)·(x1-x0), 2]``, same order). Every value is computed by
            the same elementwise steps as on the whole canvas, so to the same bits.
        """
        hc, wc = self.out_hw
        f = np.asarray(field, dtype=np.float32)
        iy0, iy1, wy = _axis_weights(hc, self.shape[0], self.y_step)
        ix0, ix1, wx = _axis_weights(wc, self.shape[1], self.x_step)
        if window is not None:
            y0, y1, x0, x1 = window
            iy0, iy1, wy = iy0[y0:y1], iy1[y0:y1], wy[y0:y1]
            ix0, ix1, wx = ix0[x0:x1], ix1[x0:x1], wx[x0:x1]
        rows = f[iy0] * (1.0 - wy)[:, None, None] + f[iy1] * wy[:, None, None]  # (hc, n_x, 2)
        out = rows[:, ix0] * (1.0 - wx)[None, :, None] + rows[:, ix1] * wx[None, :, None]
        return out.reshape(len(wy) * len(wx), 2)


def _invert_field(
    grid: _CanvasGrid,
    field: np.ndarray,
    start: np.ndarray | None = None,
    max_iter: int = 50,
    tol: float = 0.01,
):
    """
    Exact inverse of a node displacement field.

    The warp maps a point ``x`` to ``x + D(x)``, which is what the graph applies to its
    microtubules. To fill canvas pixel ``y`` the volume needs the point that lands
    there: ``x = y − E(y)`` with ``E(y) = D(y − E(y))``. Solved at every node by
    fixed-point iteration ``E ← D(y − E)``, starting from ``start`` or from the
    first-order guess ``E = D(y)``. The iteration contracts where the field's gradient
    norm is below 1, as it is for the guarded warps the export applies. ``tol`` is in
    canvas pixels.

    :return: ``(E, converged)``: ``E`` is ``[n_y, n_x, 2]``; ``converged`` is False if
        the largest update still exceeded ``tol`` after ``max_iter`` iterations.
    """
    d = np.asarray(field, dtype=float)
    if not d.any():
        return np.zeros_like(d), True
    e = (d if start is None else np.asarray(start, dtype=float)).reshape(-1, 2)
    for _ in range(max_iter):
        e_new = grid.lookup(d, grid.nodes - e)
        step = float(np.max(np.abs(e_new - e)))
        e = e_new
        if step < tol:
            return e.reshape(d.shape), True
    return e.reshape(d.shape), False


class _SliceInverse:
    """
    Exact inverse displacement of every slice of one section, as node fields.

    Slice ``k`` of ``n`` is moved by ``D_k = a_k·bottom + (1 − a_k)·top`` with
    ``a_k = 1 − k/(n − 1)`` (1 at the low-Z face, slice 0), the weight the graph uses
    for a microtubule point on that slice. Passing the same array (or ``None``) as
    ``bottom`` and ``top`` gives one warp for the whole section (the uniform export),
    inverted once. Slices must be asked for in order: each starts its iteration from
    the previous slice's answer, which is close, so a slice costs a few lookups.

    :param bottom / top: ``[n_y, n_x, 2]`` node fields carried by the low-Z / high-Z
        face (canvas px), or ``None``.
    :param n_slices: number of slices of the section's volume.
    """

    def __init__(self, grid: _CanvasGrid, bottom, top, n_slices: int):
        self.grid = grid
        self.bottom, self.top = bottom, top
        self.n = int(n_slices)
        self.uniform = bottom is top
        self.converged = True
        self._k: int | None = None
        self._e: np.ndarray | None = None

    def weight(self, k: int) -> float:
        """Share of the bottom field at slice ``k``."""
        return 1.0 - k / (self.n - 1) if self.n > 1 else 1.0

    def resume(self, k: int, e: np.ndarray) -> None:
        """Go on from slice ``k``, whose field this sequence gave as ``e``: slice ``k + 1``
        is then warm-started from ``e``, as if every slice up to ``k`` had just been asked.
        Each slice's field depends only on the slice before it, so the fields that follow
        are the same, to the bit, as those of a sequence run from slice 0."""
        self._k, self._e = int(k), e

    def __call__(self, k: int) -> np.ndarray | None:
        """Node field ``E_k`` (``[n_y, n_x, 2]``), or ``None`` when no warp applies."""
        if self.bottom is None and self.top is None:
            return None
        if self.uniform:
            if self._e is None:
                self._e, ok = _invert_field(self.grid, self.bottom)
                self.converged &= ok
            return self._e
        if self._k == k:
            return self._e
        a = self.weight(k)
        d = np.zeros((*self.grid.shape, 2))
        if self.bottom is not None:
            d += a * self.bottom
        if self.top is not None:
            d += (1.0 - a) * self.top
        self._e, ok = _invert_field(self.grid, d, start=self._e)
        self.converged &= ok
        self._k = k
        return self._e


def _warp_volume_zblend(
    volume,
    inv_pose: Pose,
    out_pts: np.ndarray,
    grid: _CanvasGrid,
    slice_inverse,
    dtype=np.uint8,
    out=None,
):
    """
    Warp a ``[Z, Y, X]`` volume slice by slice with the exact inverse of the export warp.

    Output pixel ``y`` of slice ``k`` is sampled from the input at
    ``inv_pose(y − E_k(y))``, where ``E_k = slice_inverse(k)`` is the node field of the
    exact inverse displacement (see :class:`_SliceInverse`), upsampled bilinearly to
    every pixel. A microtubule point the graph moves to ``y`` therefore shows in the
    volume at ``y``. When consecutive slices share one field (a section without a warp)
    the sampling grid is built once.

    :param inv_pose: inverse of the section's absolute (pixel, canvas-offset) pose.
    :param out_pts: ``[M, 2]`` output-grid ``(x, y)`` points (M = Hc*Wc).
    :param grid: the canvas node grid the fields live on.
    :param slice_inverse: callable ``k -> [n_y, n_x, 2]`` node field or ``None``.
    :param dtype: output data type. Linear interpolation stays within the input's range,
        and scipy rounds integer outputs to the nearest value, so no clipping is needed.
    :param out: optional writable binary file (anything with ``.write``): each warped
        slice is handed to ``out.write`` in order as a fresh C-contiguous array that is not
        used again (so a writer may keep it until written), and only one slice is held in
        memory here; ``out`` is returned. ``None`` returns the warped ``[Z, Hc, Wc]`` array.
        Unlike :func:`pandorica.stitch.accel.warp_volume_torch`, an array is not accepted.
    """
    z = volume.shape[0]
    hc, wc = grid.out_hw
    stream = out is not None
    if not stream:
        out = np.empty((z, hc, wc), dtype=dtype)
    coords = last = None  # the sampling grid, kept while the slices share one field
    for k in range(z):
        e = slice_inverse(k)
        if e is not last:
            coords = None
        sl, coords = _warp_window(volume[k], inv_pose, out_pts, grid, e, None, dtype, coords=coords)
        last = e
        if stream:
            out.write(np.ascontiguousarray(sl))
        else:
            out[k] = sl
    return out


def _window_points(window) -> np.ndarray:
    """The output pixels ``(x, y)`` of the canvas window ``(y0, y1, x0, x1)`` as the export's
    ``out_pts`` holds them (float32, row-major, x fastest)."""
    y0, y1, x0, x1 = (int(v) for v in window)
    pts = np.empty(((y1 - y0) * (x1 - x0), 2), dtype=np.float32)
    pts[:, 0] = np.tile(np.arange(x0, x1, dtype=np.float32), y1 - y0)
    pts[:, 1] = np.repeat(np.arange(y0, y1, dtype=np.float32), x1 - x0)
    return pts


# A canvas of at most this many pixels: a window's sampling coordinates are taken from the
# whole canvas's (cheap there), computed exactly as the export computes them.
_WHOLE_CANVAS_POINTS = 1 << 16


def _window_coords(inv_pose: Pose, out_pts: np.ndarray, grid: _CanvasGrid, e, window=None):
    """
    Where the export samples the input for the output points ``out_pts`` of one slice: the
    point ``inv_pose(y − E(y))`` of each, as ``[2, M]`` float64 ``(row, col)`` (what
    ``map_coordinates`` takes).

    :param e: the slice's inverse node field (``E``), or ``None`` without a warp.
    :param window: ``None``: ``out_pts`` are the whole canvas (the export's call);
        ``(y0, y1, x0, x1)``: they are that window's (:func:`_window_points`), and the
        coordinates are those the whole canvas gets there, to the bit. The upsampling of ``E``
        is elementwise. The pose is a matrix product, and the product rounds the last row of
        an array of odd length (up to 1599 rows) without a fused multiply-add, every other row
        with one (measured with numpy 2.5 and Accelerate on Apple silicon: every row of whole
        canvases of 74 256 to 20 million pixels, odd or even, and of every even length up to
        5000 rows is fused). So a window's points are multiplied as an array of even length,
        and the windows of a canvas of at most :data:`_WHOLE_CANVAS_POINTS` pixels come from
        the whole canvas, computed as the export computes it. Another linear-algebra library
        may round otherwise; ``tests/test_share_stitched.py`` checks windows against the whole
        canvas.
    """
    if window is not None:
        y0, y1, x0, x1 = (int(v) for v in window)
        hc, wc = grid.out_hw
        if (y0, y1, x0, x1) == (0, hc, 0, wc):
            window = None  # the whole canvas: the export's own call
        elif hc * wc <= _WHOLE_CANVAS_POINTS:
            whole = _window_coords(inv_pose, _window_points((0, hc, 0, wc)), grid, e)
            at = (np.arange(y0, y1)[:, None] * wc + np.arange(x0, x1)[None, :]).ravel()
            return whole[:, at]
    pts = out_pts if e is None else out_pts - grid.upsample(e, window)
    if window is not None and len(pts) % 2:
        src = apply_pose(inv_pose, np.vstack([pts, pts[-1:]]))[:-1]  # an even length
    else:
        src = apply_pose(inv_pose, pts)  # input (x, y)
    return np.vstack([src[:, 1], src[:, 0]])  # map_coordinates wants (row, col)


def _warp_window(
    src_k,
    inv_pose: Pose,
    out_pts,
    grid: _CanvasGrid,
    e,
    window,
    dtype,
    src_lo=(0, 0),
    coords=None,
):
    """
    One output slice (or a window of it) warped from one input slice: the export's per-slice
    step, shared by :func:`_warp_volume_zblend` and the stitched-box builder
    (:mod:`pandorica.share.stitched`).

    Linear interpolation with ``mode="constant"`` and 0 beyond the input (scipy reads no voxel
    for a sample outside ``[0, n - 1]`` on any axis); integer outputs are rounded to the
    nearest value by scipy, then cast to ``dtype``.

    :param src_k: the input slice ``[Y, X]``, or the box of it that starts at ``src_lo``.
    :param out_pts: the output points, ``(x, y)`` per pixel in row order: the whole canvas'
        (the export's) or the window's (:func:`_window_points`); unused when ``coords`` is
        given. The sampling coordinates are made from them by :func:`_window_coords`.
    :param e: the slice's inverse node field, or ``None``; unused when ``coords`` is given.
    :param window: ``None`` (the whole canvas) or ``(y0, y1, x0, x1)``.
    :param src_lo: ``(row, col)`` of ``src_k``'s first voxel in the input slice. The sampling
        coordinates are moved by it (exactly: whole numbers). A box gives the same values as
        the whole slice where each sample's voxels (``floor`` and ``floor + 1`` of each axis,
        within the slice) lie in the box, and the box reaches the slice's edge wherever a
        sample reads the edge voxel.
    :param coords: the sampling coordinates from an earlier slice with the same field (the
        export builds them once for a section without a warp); ``None`` builds them.
    :return: ``(slice, coords)``: the warped ``[h, w]`` slice in ``dtype``, and the sampling
        coordinates (input frame, before ``src_lo``) to pass back while the field is the same.
    """
    if coords is None:
        coords = _window_coords(inv_pose, out_pts, grid, e, window)
    if window is None:
        hw = grid.out_hw
    else:
        hw = (int(window[1]) - int(window[0]), int(window[3]) - int(window[2]))
    at = coords
    if src_lo[0] or src_lo[1]:
        at = coords - np.array([[float(src_lo[0])], [float(src_lo[1])]])
    if src_k.dtype == np.float16:  # scipy has no float16 interpolation
        src_k = src_k.astype(np.float32)
    sl = map_coordinates(src_k, at, order=1, mode="constant", cval=0.0).reshape(hw).astype(dtype)
    return sl, coords


def _corner_bbox(
    poses_px: Sequence[Pose], hw: Sequence[tuple[int, int]]
) -> tuple[int, int, np.ndarray]:
    """Common output canvas (Hc, Wc) and pixel offset for pixel-poses, each over its own
    ``(h, w)`` frame (``hw[i]`` for ``poses_px[i]``): sections need not be the same size."""
    pts = np.vstack(
        [
            apply_pose(p, np.array([[0, 0], [w, 0], [0, h], [w, h]], dtype=float))  # (x, y)
            for p, (h, w) in zip(poses_px, hw, strict=True)
        ]
    )
    mn, mx = pts.min(0), pts.max(0)
    wc = int(np.ceil(mx[0] - mn[0]))
    hc = int(np.ceil(mx[1] - mn[1]))
    return hc, wc, -mn  # offset (ox, oy) maps bbox-min -> (0, 0)


def _imod_frame(dataset, merged, px, h, full_z, hc, wc, wrote_volume):
    """Pixel size and ``(nx, ny, nz)`` for the stitched IMOD model.

    With a stitched volume, its pixel size and size, so IMOD places the model on it.
    Without one (graph-only), the sections' pixel size and the points' extent.
    """
    if h is not None and wrote_volume:
        return px, (wc, hc, full_z)
    if h is None:
        px = next((s.pixel_size_full for s in dataset.sections if s.pixel_size_full), px)
    hi = np.ceil(merged[:, 1:4].max(axis=0) / px).astype(int) + 1 if len(merged) else [1, 1, 1]
    return px, tuple(int(v) for v in hi)


def export_stitched(
    dataset: Dataset,
    poses: Sequence[Pose],
    output_dir: str,
    downscale: int = 1,
    progress: ProgressCb = None,
    write_volume: bool = True,
    warps: Sequence | None = None,
    image_warps: Sequence | None = None,
    use_gpu: bool = False,
    gpu_chunk: int | None = None,
    warp_coarse_px: int = 8,
    interface_id_pairs: Sequence | None = None,
    interface_accepted: Sequence[bool] | None = None,
    interface_join_fit: Sequence[dict[str, float] | None] | None = None,
    refine: "RefineSettings | None" = None,
    refine_start: "StartReport | None" = None,
    interface_guard: Sequence[dict | None] | None = None,
    log: Callable[[str], None] | None = None,
    warn: Callable[[str], None] | None = None,
    seams: "SeamKeeper | None" = None,
    interface_fill: Sequence[str | None] | None = None,
    interface_softened: Sequence[int] | None = None,
    interface_warp: Sequence[dict | None] | None = None,
    interface_fill_check: Sequence[dict | None] | None = None,
    interface_weak: Sequence[int | None] | None = None,
    share: "ShareHooks | None" = None,
    replay: "ReplaySource | None" = None,
) -> dict[str, str]:
    """
    Write a stitched volume + merged microtubule graph under the solved poses.

    The solved poses are physical-unit, in-plane, with section 0 the gauge anchor.
    Volumes are warped one section at a time into a shared canvas (sized from the
    section-0 frame transformed by every pose) and stacked along Z; microtubule
    graphs get the same in-plane pose plus the matching canvas offset and a
    cumulative Z shift, so volume and graph land in one coordinate frame.

    :param dataset: the loaded sections (volumes are read on demand here).
    :param poses: absolute per-section poses (length == number of sections).
    :param output_dir: directory to create and write outputs into.
    :param downscale: integer decimation of the volumes (and pixel size) — use >1
        to validate the stitch on a multi-GB stack quickly.
    :param progress: optional ``(message, fraction)`` callback for a progress bar.
    :param write_volume: if False, only merge/export the spatial graph (fast).
    :param warps: optional per-interface guarded warps (length ``n-1``, from
        :func:`result_warps`), applied as a **Z-varying symmetric warp** to both the
        volume slices and the microtubules, so the export reflects the fine alignment,
        not just the poses. Each interface residual is split half/half between its two
        adjacent faces, which meet at the mid-plane: section ``i``'s low-Z (bottom)
        face gets ``+½ W[i-1]`` and its high-Z (top) face ``-½ W[i]``, linearly
        blended through Z: slice ``k`` of ``nz`` gets ``1 − k/(nz−1)`` of the bottom
        share, and a microtubule point the same weight for the slice it lies on (its
        Z measured from the volume's BoundingBox origin). This decouples the
        interfaces (warping one join does not perturb the next). The volume samples
        through the exact inverse of the microtubules' displacement, so the two stay
        on the same pixel.
    :param image_warps: optional per-interface **image-fill** warps (length
        ``n-1``: the ``warps`` of :func:`.image_warp.image_residual_warps`) aligning
        the MT-free regions from image content. Summed with the MT warp per interface
        (same section-k frame) and carried through identically. May be given with
        or without ``warps`` (latter = image-only).
    :param interface_id_pairs: optional per-interface MT correspondences
        (length ``n-1``). When provided together with ``interface_accepted``,
        the merged spatial graph chains MTs across accepted joints into single
        global filaments — so a microtubule crossing four sections appears as
        one connected spline, not four. Chains break at flagged interfaces.
        When omitted (image-only stitching) each section's MTs stay independent
        in the output.
    :param interface_accepted: parallel ``[n-1]`` booleans (one per interface)
        telling the chain builder which joints to extend across. Required
        whenever ``interface_id_pairs`` is given.
    :param interface_join_fit: optional ``[n-1]`` dicts (or ``None``), one per interface:
        the values the join decision fitted there (``along_ratio``, ``depth_slope``). A
        non-empty dict is written to the record, as floats, whether or not the graph is
        chained.
    :param refine: the track clean-up's settings (``--refine-tracks``), or ``None`` to export
        the graph as it is (the default; nothing below then changes). Given with a chained
        graph, the end steps (:func:`~pandorica.stitch.refine.end.prepare_merged`, then
        :meth:`~pandorica.stitch.refine.end.MergedRefine.finish`) run on the merged chains:
        joins of tracing breaks inside a section (on the chain ends still free), joins across
        one missing section, short chains removed, a chain lying on another removed, seam
        smoothing, the image at the joins across a missing section. The graph gets the
        fields ``PieceId``, ``Smoothed``, ``RefineJoin`` (per point) and ``BreakJoins``,
        ``GapJoins`` (per chain); the removed tracks (the pieces removed at the start, placed
        like the kept rows of their section, and the chains removed here) go to
        ``stitched_spatialGraph_removed.am`` (Amira output only) with ``RemovedReason`` per
        track and ``SectionIdx``, ``PieceId`` per point; the record gets ``"refine"`` (see
        :func:`write_stitch_record`). With a graph that is not chained only the record and
        the log mention it.
    :param refine_start: what the start steps changed (:func:`.refine.start.refine_sections`),
        for the record and the log. Its jerk threshold is used at the seams; without one (no
        smoothing at the start) the threshold is measured on the chains.
    :param interface_guard: optional ``[n-1]`` actions of the crossing guard, one dict (or
        ``None``) per interface, written to the record where the guard acted.
    :param log: receives the export's log lines as they happen (one line a call); the export
        then writes no ``stitch_log.txt`` of its own (the caller keeps the log). Without it the
        export writes its own.
    :param warn: receives the export's warnings (the warp inverse that did not converge, a seam
        keeper that failed); without it they go to the log.
    :param seams: the run report's :class:`~pandorica.stitch.report.seams.SeamKeeper`, fed the
        faces, warp fields, joins and final graph as the export makes them. Every call into it
        is guarded: an error switches it off with one warning and changes nothing else.
    :param interface_fill: optional ``[n-1]`` outcomes of the image fill, one per interface
        (``FillOutcome`` text, or ``None``), written to the record as ``"image_fill"``.
    :param interface_softened: optional ``[n-1]`` numbers of joins the microtubule warp
        follows less closely (``GuardedWarp.softened``), written to the record as
        ``"warp_softened"`` where above 0.
    :param interface_warp: optional ``[n-1]`` facts of the microtubule warps (a dict or
        ``None``), written to the record as ``"warp"`` (see :func:`write_stitch_record`).
    :param interface_fill_check: optional ``[n-1]`` scores of the image fill's keep rule (a
        dict or ``None``), written to the record as ``"image_fill_check"``.
    :param interface_weak: optional ``[n-1]`` numbers of joins a weak cut had before only its
        strong ones were kept, ``None`` for the other cuts, written to the record as ``"weak"``.
    :param share: the case bundle's :class:`~pandorica.share.capture.ShareHooks`
        (``pandorica stitch --share``), with its recorder installed around the call. Before the
        volume is written it gets the export's geometry and the stitched graph (``plan``), the
        sections' slices while they are warped (``reading_export``), each block the density
        step reads (``keep_density``) and, for an IMOD stack, the graph for an Amira copy
        (``keep_amira_graph``). Every call is guarded: an error turns sharing off with one
        warning and changes nothing else. A run that writes no volume never plans.
    :param replay: a case bundle's :class:`~pandorica.share.replay.ReplaySource`
        (``pandorica replay``), with the sections' volumes served from the bundle. The export
        then does everything it does when it writes a volume (the headers read, the same
        canvas, z mapping and graph) but write it: ``written`` has no ``volume``, and the
        clean-up's density step reads its blocks from the bundle (``replay.crops``) instead of
        the slices written. ``share`` is not used with it.
    :return: dict of written paths (``volume``, ``graph``, ``removed``, ``record``, ``log``
        as available; ``log`` only when the export wrote its own). ``record`` is
        ``stitch_record.json`` (see :func:`write_stitch_record`). An Amira graph is written in
        binary (little-endian; float fields as 32-bit floats), as the Amira volume is.
    """
    from pandorica.io._raw import BackgroundWriter, CopyingWriter
    from pandorica.io.amira import AmiraVolumeWriter, write_spatial_graph
    from pandorica.io.imod import write_imod_model
    from pandorica.io.mrc import MrcVolumeWriter
    from pandorica.stitch.dataset import graph_output_format, stack_volume_type

    def _tick(msg: str, frac: float) -> None:
        if progress is not None:
            progress(msg, frac)

    makedirs(output_dir, exist_ok=True)
    n = len(dataset.sections)
    assert n == len(poses), f"poses ({len(poses)}) must match sections ({n})"
    assert (
        interface_join_fit is None or len(interface_join_fit) == n - 1
    ), f"interface_join_fit ({len(interface_join_fit)}) must match interfaces ({n - 1})"
    assert (
        interface_guard is None or len(interface_guard) == n - 1
    ), f"interface_guard ({len(interface_guard)}) must match interfaces ({n - 1})"
    # The export's own lines: to ``log`` as they happen, or kept for its own stitch_log.txt.
    own_lines: list[str] = []

    def _log(msg) -> None:
        for line in str(msg).split("\n"):
            if log is None:
                own_lines.append(line)
            else:
                log(line)

    def _warn(msg: str) -> None:
        (warn or _log)(msg)

    def _seam(hook, *args) -> None:
        """Call the seam keeper's ``hook`` (a method name, or a function that computes the
        arguments too). An error switches the keeper off with one warning; the volume, the
        graph and the record are written as without it."""
        if seams is None or not seams.enabled:
            return
        t = time.perf_counter()
        try:
            hook() if callable(hook) else getattr(seams, hook)(*args)
        except Exception as e:  # noqa: BLE001 - the report never stops the export
            seams.enabled = False
            _warn(
                "the report's seam pictures, section bars and graph numbers were left out: "
                f"{type(e).__name__}: {e}"
            )
        finally:
            seams.seconds += time.perf_counter() - t

    def _share(hook, *args) -> None:
        """Call the case bundle's ``hook`` (a method name, or a function that computes the
        arguments too). An error turns sharing off with one warning (the bundle is dropped);
        the volume, the graph and the record are written as without it."""
        if share is None or not share.enabled:
            return
        t = time.perf_counter()
        try:
            hook() if callable(hook) else getattr(share, hook)(*args)
        except Exception as e:  # noqa: BLE001 - sharing never stops the export
            share.fail(e)
        finally:
            share.seconds += time.perf_counter() - t

    class _SeamTap:
        """The seam keeper as one more reader of the volume's slices (guarded)."""

        @staticmethod
        def write(buf) -> None:
            _seam("write", buf)

    for line in (
        f"PANDORICA serial-section stitch export  (pandorica v{version})",
        f"folder:     {dataset.folder}",
        f"sections:   {n}",
        f"downscale:  {downscale}",
        "",
    ):
        _log(line)
    written: dict[str, str] = {}

    # -- pixel size + nominal frame from the first section that has a volume ---
    # Opening a section reads only its header. When a volume is written, every section
    # is opened here, so a bad file fails before any section is warped, and the slice
    # counts give the stitched volume's size before its first byte is written.
    px = 1.0
    h = w = None
    n_slices = [0] * len(dataset.sections)
    section_hw = [(0, 0)] * len(dataset.sections)  # each volume's rows and columns, as read
    for i, s in enumerate(dataset.sections):
        if not s.has_volume():
            continue
        v0 = s.open_volume(downscale=downscale)
        n_slices[i] = v0.shape[0]
        section_hw[i] = (int(v0.shape[1]), int(v0.shape[2]))
        if h is None:
            px = s.pixel_size
            h, w = v0.shape[1], v0.shape[2]
            if not write_volume:
                break
    poses_px = [pose_to_pixel(p, px) for p in poses]

    # -- output formats: follow the input (Amira -> Amira; MRC/TIFF -> MRC; IMOD -> IMOD) --
    graph_fmt = graph_output_format(dataset)
    vol_fmt, vol_dtype = (
        stack_volume_type(dataset) if (write_volume and h is not None) else (None, None)
    )
    if vol_fmt is not None:
        # Readers give native byte order; files are written little-endian.
        out_dtype = np.dtype(vol_dtype).newbyteorder("<")
        _log(f"volume out: {vol_fmt}, {np.dtype(vol_dtype).name}")
    _log(f"graph out:  {graph_fmt}")
    full_z = hc = wc = 0  # stitched volume size; set when a volume is written

    n_iface = (len(warps) if warps is not None else 0) or (
        len(image_warps) if image_warps is not None else 0
    )

    def _iface_warp(k: int):
        """Combined MT + image-fill warp for interface k, in section k's frame."""
        if k < 0 or k >= n_iface:
            return None
        cands = []
        if warps is not None and k < len(warps):
            cands.append(warps[k])
        if image_warps is not None and k < len(image_warps):
            cands.append(image_warps[k])
        sw = _SumWarp(cands)
        return sw if sw.accepted else None

    def _section_warp(i: int):
        """Interface (i-1) warp for moving section i (its low-Z/bottom face)."""
        return _iface_warp(i - 1)

    def _upper_warp(i: int):
        """Interface i warp for section i's high-Z/top face (top boundary)."""
        return _iface_warp(i)

    # ----------------------------- volume -------------------------------------
    z_thickness = [0] * n  # slice counts (for the graph's Z stacking)
    # Z-origin (Å) of each exported section volume: the graph's Z is shifted by it so a
    # microtubule point lands on the slice that images it. 0 for sections without one.
    z_origin = [0.0] * n
    on_slices = [False] * n  # section i's volume is written: the graph follows its slices
    vol_path = None  # the stitched volume's file, when one is written
    if write_volume and h is not None:
        # each section's own rows and columns; one without a volume spans the first volume's
        own_hw = [section_hw[i] if section_hw[i][0] else (h, w) for i in range(n)]
        hc, wc, offset = _corner_bbox(poses_px, own_hw)
        for line in (
            f"pixel size: {px:g}",
            f"canvas HxW: {hc} x {wc}",
            f"offset px:  ({offset[0]:.1f}, {offset[1]:.1f})",
            "",
        ):
            _log(line)

        def _frame_off(j: int) -> Pose:
            """Section j's absolute pixel pose, shifted by the canvas offset."""
            return poses_px[j].shifted(float(offset[0]), float(offset[1]))

        grid = _CanvasGrid((hc, wc), warp_coarse_px)

        gpu_device = None
        effective_chunk = int(gpu_chunk) if gpu_chunk is not None else 4
        if use_gpu:
            from pandorica.stitch import accel as _accel

            gpu_device = _accel.pick_device(True)
            _log(f"GPU warp device: {gpu_device}")
            if gpu_chunk is None and gpu_device not in (None, "cpu"):
                effective_chunk = _accel.auto_gpu_chunk(
                    gpu_device,
                    out_hw=(hc, wc),
                    in_hw=(max(f[0] for f in own_hw), max(f[1] for f in own_hw)),
                )
                free_bytes = _accel.device_free_bytes(gpu_device)
                free_str = (
                    f"{free_bytes / 1e9:.1f} GB free"
                    if free_bytes is not None
                    else "no memory query"
                )
                _log(f"GPU chunk    : auto -> {effective_chunk} slices  ({free_str})")
            else:
                _log(f"GPU chunk    : {effective_chunk} slices  (manual)")

        full_z = sum(n_slices)
        vol_path = join(
            output_dir, "stitched_volume.mrc" if vol_fmt == "mrc" else "stitched_volume.am"
        )
        # The graph follows the slices of each section with a volume: their counts and Z
        # origins are the headers' (every section with a volume was opened above).
        for i, s in enumerate(dataset.sections):
            if s.has_volume():
                z_thickness[i] = n_slices[i]
                z_origin[i] = float(s.origin[2])
                on_slices[i] = True
    else:
        # No volume export: still need an XY offset/px for graph placement.
        offset = np.zeros(2)
        # Without volumes there are no slice counts to stack the graph in Z, so
        # every section would land at Z-offset 0 and collapse onto one plane.
        # Use each section's own microtubule Z-extent as its thickness. Coords
        # are physical (Å); divide by px so it stays in the slice-equivalent
        # units the `z_off_slices * px` stack below expects (px == 1.0 here when
        # no section carries a volume, so this is exactly the Å span).
        for i, s in enumerate(dataset.sections):
            if len(s.coords):
                zc = s.coords[:, 3]
                z_thickness[i] = float(zc.max() - zc.min()) / px

    def _node_field(k: int) -> np.ndarray | None:
        """The warp field of interface ``k`` on the node grid, in section ``k``'s frame."""
        wk = _iface_warp(k)
        return None if wk is None else grid.field(FramedWarp(wk, _frame_off(k), px))

    early_fields: dict[int, np.ndarray | None] = {}  # evaluated for the case bundle's plan

    def _write_volume(kept) -> None:
        """
        Warp every section into the stitched volume's file, handing each slice on its way to
        ``kept`` (:class:`~pandorica.io._raw.KeptCrops`, the density step's boxes) when given.
        The sink is made here, so an error before it leaves no partial file.
        """
        # Every section is warped straight into the stitched volume's file, in Z order: the
        # writer streams the bytes to "<name>.partial" and gives the file its name only once
        # complete (an error removes it). It writes on a background thread, so the next
        # chunk is warped while the drive writes; it holds at most 512 MiB of warped slices
        # (or one chunk) not yet written.
        if vol_fmt == "mrc":
            sink = MrcVolumeWriter(
                vol_path, (full_z, hc, wc), px, dtype=out_dtype, label="stitched volume"
            )
        else:
            sink = AmiraVolumeWriter(vol_path, (full_z, hc, wc), px, dtype=out_dtype)
        writer = BackgroundWriter(sink)
        taps = [t for t in (kept, _SeamTap if seams is not None else None) if t is not None]
        out = CopyingWriter(writer, *taps) if taps else writer
        _seam("begin", (full_z, hc, wc), list(z_thickness), out_dtype, px)
        # Every output pixel (x, y), row by row, used by both warp paths (CPU and GPU).
        # float32: ~(Hc·Wc·8) bytes — the dominant non-volume buffer — and canvas pixel
        # coords are exact in float32. The warp fields themselves live on the coarse node
        # grid and are upsampled one slice at a time.
        out_pts = np.empty((hc * wc, 2), dtype=np.float32)
        out_pts[:, 0] = np.tile(np.arange(wc, dtype=np.float32), hc)
        out_pts[:, 1] = np.repeat(np.arange(hc, dtype=np.float32), wc)

        # The warp field of interface k on the node grid, in section k's frame (canvas px).
        # It serves two faces, the top of section k and the bottom of section k+1, so it is
        # evaluated once and dropped when both are done.
        # With sharing, the fields were evaluated for its plan before (the same bytes).
        fields: dict[int, np.ndarray | None] = {}

        def _face_field(k: int) -> np.ndarray | None:
            if k not in fields:
                if k in early_fields:
                    fields[k] = early_fields[k]
                else:
                    fields[k] = _node_field(k)
                if fields[k] is not None:
                    _seam("keep_field", k, fields[k], grid.x_step, grid.y_step)
            return fields[k]

        with writer:
            for i, s in enumerate(dataset.sections):
                _tick(f"warping {s.name}", i / max(n, 1))
                if not s.has_volume():
                    _log(f"  [{i}] {s.name}: no volume — skipped")
                    continue
                # Read slab by slab: the warp asks for one slice (CPU) or one chunk (GPU) at
                # a time, so the whole input volume is never in memory.
                vol = s.open_volume(downscale=downscale)
                wb, wt = _section_warp(i), _upper_warp(i)
                # The warp fields of this section: the low-Z face carries +½·W[i-1] (its own
                # interface), the high-Z face -½·W[i] (the next interface), blended linearly
                # through Z with the weight the graph uses. The volume samples through the
                # EXACT inverse of the displacement the graph applies (_SliceInverse), so a
                # microtubule and the image of it land on the same output pixel.
                f_low, f_high = _face_field(i - 1), _face_field(i)
                for k in [k for k in fields if k < i]:
                    del fields[k]
                bottom = 0.5 * f_low if f_low is not None else None
                top = -0.5 * f_high if f_high is not None else None
                inverse = _SliceInverse(grid, bottom, top, vol.shape[0])

                inv_i = invert_pose(_frame_off(i))
                if use_gpu and gpu_device not in (None, "cpu"):
                    from pandorica.stitch import accel as _accel

                    _accel.warp_volume_torch(
                        vol,
                        inv_i,
                        out_pts,
                        grid,
                        inverse,
                        device=gpu_device,
                        chunk=effective_chunk,
                        dtype=out_dtype,
                        out=out,
                    )
                else:
                    _warp_volume_zblend(
                        vol, inv_i, out_pts, grid, inverse, dtype=out_dtype, out=out
                    )
                out.end_slab()
                if not inverse.converged and warn is None:
                    _log(
                        f"  [{i}] {s.name}: WARNING the warp inverse did not converge "
                        "everywhere (warp too steep); the volume may sit off the "
                        "microtubules there"
                    )
                elif not inverse.converged:
                    warn(
                        f"{s.name}: the warp inverse did not converge everywhere (the warp is "
                        "too steep there); the volume may sit off the microtubules there"
                    )

                on_gpu = use_gpu and gpu_device not in (None, "cpu")
                if wb is None and wt is None:
                    tag = "  (+GPU)" if on_gpu else ""
                else:
                    tag = "  (+Zblend/GPU)" if on_gpu else "  (+Zblend)"
                z = vol.shape[0]
                s.drop_volume()
                _log(f"  [{i}] {s.name}: warped -> {(z, hc, wc)}{tag}")
            _tick("writing volume", 0.9)
        written["volume"] = vol_path
        _log(f"\nstitched volume: {(full_z, hc, wc)} -> {vol_path}")

    def _share_density(lo, block) -> None:
        """Each block the density step reads, for the case bundle (guarded)."""
        _share("keep_density", lo, block)

    def _replay_crops():
        """A replay's density blocks, served from the bundle. They are blocks of the volume
        the bundle's run wrote: they apply only when this export's geometry is exactly the
        bundle's (``crops.match`` serves none otherwise, and raises without a builder)."""
        crops = replay.crops
        crops.match(_export_geometry())
        return crops

    def _export_geometry():
        """The export's geometry as it places each section (the case bundle's, and what a
        replay checks against the bundle's): the warp fields evaluated now (and reused by
        ``_write_volume``)."""
        from pandorica.share.capture import ExportGeometry

        early_fields.update((k, _node_field(k)) for k in range(n - 1))
        on_gpu = use_gpu and gpu_device not in (None, "cpu")
        frames = [_frame_off(i) for i in range(n)]
        return ExportGeometry(
            px=px,
            downscale=downscale,
            hc=hc,
            wc=wc,
            offset=offset,
            n_slices=n_slices,
            section_hw=section_hw,
            frames=frames,
            coarse_px=warp_coarse_px,
            fields=[early_fields[k] for k in range(n - 1)],
            dtype=out_dtype.str,
            device=str(gpu_device) if on_gpu else "cpu",
            inverses=[invert_pose(f) for f in frames],
            z_origin=z_origin,
            names=[s.name for s in dataset.sections],
        )

    def _share_plan(rows) -> None:
        """The case bundle's plan, before the volume is written: the export's geometry, the
        chains before the end steps, the boxes the density step will read and each section's
        own rows."""
        geometry = _export_geometry()
        if rows is None:
            rows, secs = np.zeros((0, 4)), np.zeros(0, dtype=np.int64)
        else:
            secs = sec_arr if use_chain else np.concatenate(section_idx_per_row)
        boxes = end_run.density_boxes if kept is not None else []
        share.plan(rows[:, :4], secs, geometry, boxes, [s.coords for s in dataset.sections])

    # --------------------------- microtubules ---------------------------------
    # When per-interface id_pairs + accept flags are supplied, build a global
    # filament-ID map so MTs that physically continue across *accepted*
    # interfaces become a single connected spline in the output (not one
    # disjoint spline per section they cross). Chains break at any interface
    # whose QC did not accept — losing connectivity is the correct response to
    # an untrustworthy joint. Without those inputs (image-only stitching) each
    # section's MTs keep their own ids, offset so they stay independent.
    _tick("merging microtubules", 0.0)
    use_chain = interface_id_pairs is not None and interface_accepted is not None
    id_map = None
    n_filaments = None
    if use_chain:
        from pandorica.stitch.chain import chain_filaments

        sections_mt_ids = [
            ([] if not len(s.coords) else sorted({int(x) for x in s.coords[:, 0]}))
            for s in dataset.sections
        ]
        id_map, n_filaments = chain_filaments(
            sections_mt_ids,
            list(interface_id_pairs),
            [bool(x) for x in interface_accepted],
        )

    def _to_stitched(i: int, c: np.ndarray, z_off, z_range=None) -> np.ndarray:
        """
        Place rows ``[n, ≥4]`` of section ``i`` in the stitched frame (columns 1-3, in place).

        :param z_off: the section's cumulative Z offset, in slices.
        :param z_range: ``(z0, z1)`` over which the warp is blended through Z when the
            section's volume was not written (Z within the section's volume, Å); ``None``
            takes the rows' own range. A track removed at the start is blended over the kept
            rows' range, so it is placed as the kept rows around it.
        """
        # Z within the section's volume: the volume's slice 0 sits at its
        # BoundingBox Z-origin, in the same frame as the microtubule Z.
        zc = c[:, 3] - z_origin[i]
        xy = apply_pose(poses[i], c[:, 1:3])  # in-plane pose (physical, Å)
        if n_iface:
            wb, wt = _section_warp(i), _upper_warp(i)
            # Z-varying: +½ bottom warp at low-Z, -½ top warp at high-Z, with the
            # volume's own weight (slice k of nz -> 1 - k/(nz-1), clipped at the
            # faces) when the volume was written; else across the MTs' Z-range (clipped
            # too, which changes nothing for the rows that set the range).
            nz = z_thickness[i]
            if on_slices[i]:
                alpha = 1.0 - np.clip(zc / px / (nz - 1), 0.0, 1.0) if nz > 1 else np.ones_like(zc)
            else:
                z0, z1 = (float(zc.min()), float(zc.max())) if z_range is None else z_range
                alpha = (
                    np.clip(1.0 - (zc - z0) / (z1 - z0), 0.0, 1.0) if z1 > z0 else np.ones_like(zc)
                )
            b = (
                0.5 * FramedWarp(wb, poses[i - 1], 1.0).displacement(xy)
                if wb is not None
                else np.zeros_like(xy)
            )
            t = (
                -0.5 * FramedWarp(wt, poses[i], 1.0).displacement(xy)
                if wt is not None
                else np.zeros_like(xy)
            )
            xy = xy + alpha[:, None] * b + (1.0 - alpha)[:, None] * t
        c[:, 1:3] = xy
        c[:, 1] += float(offset[0]) * px  # canvas offset (px -> Å)
        c[:, 2] += float(offset[1]) * px
        c[:, 3] = zc + z_off * px  # cumulative Z stack (Å)
        return c

    def _removed_in_frame(i: int, s, z_off) -> list:
        """The pieces of section ``i`` removed at the start, placed like its kept rows."""
        # The kept rows' Z range; in a section the start steps emptied, the removed pieces'.
        if len(s.coords):
            zk = s.coords[:, 3] - z_origin[i]
        else:
            zk = np.concatenate([p[:, 2] for _, p, _ in s.refine_removed]) - z_origin[i]
        z_range = (float(zk.min()), float(zk.max()))
        out = []
        for pid, pts, reason in s.refine_removed:
            c = np.zeros((len(pts), 4), dtype=s.coords.dtype if len(s.coords) else float)
            c[:, 0] = pid
            c[:, 1:4] = pts
            c = _to_stitched(i, c, z_off, z_range)
            out.append((c[:, 1:4], np.full(len(c), i), np.full(len(c), int(pid)), int(reason)))
        return out

    # The track clean-up's end steps need a chained graph (see the refine parameter).
    refining = refine is not None and use_chain
    refine_log: list[str] = []
    if refine is not None and not use_chain:
        refine_log.append(
            "refine end:   skipped, the graph is not chained (no joins between sections)"
        )
    faces: dict[int, tuple[float, float]] = {}  # section -> stitched (z_low, z_high)
    row_facts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # piece, row, flags
    # Removed tracks: (points [n, 3] stitched, section [n], original piece [n], reason).
    removed_tracks: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    end_report = None  # the end steps' EndReport, once they ran
    # The end steps after steps 1–5 (with refining), and the boxes of the volume their density
    # step keeps as the volume is written (None when it does not run).
    end_run = kept = None
    end_removed: list = []  # the chains they removed: (points, RowInfo, reason)

    merged = []
    section_idx_per_row: list[np.ndarray] = []
    z_span: dict[int, tuple[float, float]] = {}  # section -> stitched Z range of its rows (Å)
    id_off = 0
    z_off_slices = 0
    for i, s in enumerate(dataset.sections):
        if len(s.coords):
            c = _to_stitched(i, s.coords.copy(), z_off_slices)
            z_span[i] = (float(c[:, 3].min()), float(c[:, 3].max()))
            section_idx_per_row.append(np.full(c.shape[0], i, dtype=np.int64))
            if refining:
                n_rows = len(c)
                piece = s.coords[:, 0] if s.refine_piece is None else s.refine_piece
                flags = np.zeros(n_rows) if s.refine_flags is None else s.refine_flags
                row_facts.append(
                    (
                        np.asarray(piece).astype(np.int64),
                        np.arange(n_rows, dtype=np.int64),
                        np.asarray(flags).astype(np.int64),
                    )
                )
                faces[i] = (float(c[:, 3].min()), float(c[:, 3].max()))
            if use_chain:
                local_ids = c[:, 0].astype(int)
                gids = np.fromiter(
                    (id_map[(i, int(lid))] for lid in local_ids),
                    dtype=np.int64,
                    count=local_ids.size,
                )
                c[:, 0] = gids.astype(c.dtype)
            else:
                c[:, 0] += id_off
                id_off = int(c[:, 0].max()) + 1
            merged.append(c)
        if refining and s.refine_removed:
            removed_tracks += _removed_in_frame(i, s, z_off_slices)
        z_off_slices += z_thickness[i]

    # Each cut's plane in the stitched frame (Å), for the seam keeper.
    _seam("set_cut_planes", list(z_thickness), z_span, px, vol_path is not None)

    if merged:
        merged_arr = np.concatenate(merged, axis=0)
        write_fields: dict[str, dict[str, np.ndarray]] = {}
        # Defined here so the non-chain branch also has access to densify ids
        # without changing point counts.
        if use_chain:
            # Stable-sort by gid (only): preserves the natural section order
            # for same-gid rows (sections are appended in stack order) AND
            # the original trace order within each section block. We then
            # reverse per-section sub-blocks as needed so each runs from its
            # bottom-face tip to its top-face tip, the tips the join decision
            # paired. **Do NOT sort the points by Z** — a real MT
            # bends through 3D space and its Z is not monotonic; Z-sorting
            # produces zigzags in any non-Z-monotonic spline.
            # Every join is exported as decided: the join decision already
            # judged each pair (including the 3D angle between the tips), so
            # no joint is cut here.
            from pandorica.stitch.chain import (
                orient_chain_blocks,
                compute_chain_labels,
            )

            sec_arr = np.concatenate(section_idx_per_row, axis=0)
            order = np.argsort(merged_arr[:, 0].astype(np.int64), kind="stable")
            merged_arr = merged_arr[order]
            sec_arr = sec_arr[order]
            if refining:
                from pandorica.stitch.refine.end import RowInfo

                facts = RowInfo(
                    sec_arr, *(np.concatenate(col)[order] for col in zip(*row_facts, strict=True))
                )
                # orient_chain_blocks turns whole rows, so an index column beside the rows
                # shows where each row went; the row facts follow it.
                tagged = np.column_stack(
                    [merged_arr[:, :4].astype(float), np.arange(len(merged_arr))]
                )
                turned = orient_chain_blocks(tagged, sec_arr)[:, -1].astype(np.int64)
                merged_arr = merged_arr[turned]
                facts = facts.take(turned)
                sec_arr = facts.section
            else:
                merged_arr = orient_chain_blocks(merged_arr, sec_arr)
            # Drop single-point filaments here (with our tracking arrays in
            # lockstep) so the writer doesn't drop them again and silently
            # misalign our per-point / per-edge labels.
            _ids = merged_arr[:, 0].astype(np.int64)
            _uniq, _counts = np.unique(_ids, return_counts=True)
            _keep_ids = set(_uniq[_counts > 1].tolist())
            _keep_mask = np.fromiter(
                (int(i) in _keep_ids for i in _ids),
                dtype=bool,
                count=_ids.size,
            )
            merged_arr = merged_arr[_keep_mask]
            sec_arr = sec_arr[_keep_mask]
            # The joins as the warp left them, before the end steps smooth the seams.
            _seam("keep_joins", merged_arr[:, :4], sec_arr)
            if refining:
                from pandorica.stitch.refine.end import prepare_merged

                start_threshold = None if refine_start is None else refine_start.threshold_A
                end_run = prepare_merged(
                    merged_arr[:, :4],
                    facts.take(_keep_mask),
                    faces,
                    # Most ends at a weak cut are free, so a join across a section it bounds
                    # would often be of two unrelated microtubules.
                    [
                        bool(ok) and (interface_weak is None or interface_weak[k] is None)
                        for k, ok in enumerate(interface_accepted)
                    ],
                    refine,
                    threshold_A=start_threshold,
                    name_end=_end_namer(dataset),
                )
                # The boxes the density step will read are kept while the volume is written
                # below, so it reads none back from the file.
                kept = end_run.watch_volume(
                    vol_path,
                    (full_z, hc, wc),
                    vol_dtype,
                    px,
                    downscale,
                    on_slices,
                    crops=_replay_crops() if replay is not None and vol_path else None,
                    on_crop=None if share is None else _share_density,
                )

    if vol_path is not None and replay is not None:
        # A replay: everything as when the volume is written, but the volume itself.
        _log(
            f"\nstitched volume: {(full_z, hc, wc)}, not written (a replay of "
            f"{basename(str(replay))})"
        )
    elif vol_path is not None:
        if share is not None:
            _share(lambda: _share_plan(merged_arr if merged else None))
            _share("reading_export", True)
        try:
            _write_volume(kept)
        finally:
            _share("reading_export", False)

    _tick("writing the graph", 0.95)
    if end_run is not None:  # end step 6 and the end steps' output
        merged_arr, facts, end_report, end_removed = end_run.finish()
        end_run = kept = None
        sec_arr = facts.section
        removed_tracks += [(p, r.section, r.piece, why) for p, r, why in end_removed]
    if merged and seams is not None:
        # The arguments are worked out inside the guard too.
        _seam(
            lambda: seams.keep_graph(
                merged_arr[:, :4],
                sec_arr if use_chain else np.concatenate(section_idx_per_row),
                facts.piece >= 0 if refining else np.ones(len(merged_arr), dtype=bool),
                [track[1] for track in removed_tracks],
            )
        )
    if merged:
        if use_chain:
            n_filaments = int(np.unique(merged_arr[:, 0]).size)

            # Diagnostic labels — let the user colour chains by their score
            # in a viewer and tell us whether the metric correlates with what
            # they think is right or wrong.
            labels = compute_chain_labels(merged_arr, sec_arr)
            write_fields = {
                "point_int_fields": {
                    "SectionIdx": labels["point_section_idx"],
                    "AtJoint": labels["point_at_joint"],
                },
                "point_float_fields": {
                    "JointAngleDeg": labels["point_joint_angle_deg"],
                    "JointOverallDeg": labels["point_joint_overall_deg"],
                },
                "edge_int_fields": {
                    "ChainLength": labels["edge_chain_length"],
                    "NJoints": labels["edge_n_joints"],
                },
                "edge_float_fields": {
                    "MaxJointAngleDeg": labels["edge_max_joint_angle_deg"],
                    "MaxJointOverallDeg": labels["edge_max_joint_overall_deg"],
                },
            }
            if refining:
                from pandorica.stitch.refine.end import refine_fields

                point_int, edge_int = refine_fields(merged_arr, facts)
                write_fields["point_int_fields"].update(point_int)
                write_fields["edge_int_fields"].update(edge_int)
        if graph_fmt == "imod":
            graph_path = join(output_dir, "stitched_model.mod")
            g_px, g_size = _imod_frame(dataset, merged_arr, px, h, full_z, hc, wc, write_volume)
            write_imod_model(graph_path, merged_arr, g_px, g_size)
            _share("keep_amira_graph", merged_arr, write_fields)
        else:
            graph_path = join(output_dir, "stitched_spatialGraph.am")
            write_spatial_graph(graph_path, merged_arr, binary=True, **write_fields)
        written["graph"] = graph_path
        n_units = n_filaments if use_chain else int(merged_arr[:, 0].max()) + 1
        label = "filaments" if use_chain else "MTs"
        _log(f"merged graph: {merged_arr.shape[0]} pts / {n_units} {label} -> {graph_path}")

    record_pairs = interface_id_pairs if use_chain else None
    refine_record = None
    if refine is not None:
        from pandorica.stitch.refine.end import EndReport, removed_graph

        if refining and end_report is None:
            end_report = EndReport()  # no rows to refine
        if end_report is not None:
            # A join between sections whose chain was removed is no longer in the graph: it
            # leaves the interface's joins and is listed under refine.end.
            record_pairs, gone = _split_removed_joins(
                dataset, record_pairs, interface_accepted, end_removed
            )
            end_report.removed_joins = [
                [k, *j] for k, pairs in gone for j in _record_joins(dataset, k, pairs)
            ]
        refine_record = _refine_record(refine, refine_start, end_report)
        _log("")
        _log("--- Track clean-up after the joins (--refine-tracks) ---")
        for line in _refine_log(refine_start, end_report, refine) + refine_log:
            _log(line)
        if removed_tracks:
            n_end = len(end_removed)
            counts = f"{len(removed_tracks)} (start {len(removed_tracks) - n_end}, end {n_end})"
            graph = removed_graph(removed_tracks) if graph_fmt != "imod" else None
            if graph is None:
                _log(f"removed tracks: {counts}, listed in the record only")
            else:
                removed_path = join(output_dir, "stitched_spatialGraph_removed.am")
                coords, point_int, edge_int = graph
                write_spatial_graph(
                    removed_path,
                    coords,
                    binary=True,
                    point_int_fields=point_int,
                    edge_int_fields=edge_int,
                )
                written["removed"] = removed_path
                _log(f"removed tracks: {counts} -> {removed_path}")

    written["record"] = write_stitch_record(
        join(output_dir, "stitch_record.json"),
        dataset,
        poses,
        record_pairs,
        interface_accepted if use_chain else None,
        interface_join_fit,
        refine=refine_record,
        interface_guard=interface_guard,
        interface_fill=interface_fill,
        interface_softened=interface_softened,
        interface_warp=interface_warp,
        interface_fill_check=interface_fill_check,
        interface_weak=interface_weak,
    )
    if log is None:
        log_path = join(output_dir, "stitch_log.txt")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(own_lines) + "\n")
        written["log"] = log_path
    _tick("done", 1.0)
    return written


def _original_end(section, edge: int, end: int) -> tuple[int, int]:
    """
    The original Amira edge and end of a piece's end, through the track clean-up's merges.

    :param section: the section the piece belongs to.
    :param edge: the piece's id in the section's coords.
    :param end: ``0`` for the piece's first row, ``1`` for its last.
    :return: ``(edge, end)`` in the input graph; unchanged when the piece was not merged.
    """
    origin = section.refine_origin
    if not origin:
        return edge, end
    o_edge, o_end = origin.get((edge, end), (edge, end))
    return int(o_edge), int(o_end)


def _end_namer(dataset: Dataset) -> Callable[[int, int], tuple[int, int]]:
    """
    Names a chain end for the track clean-up's report: ``(section, row) -> (edge, end)``.

    ``row`` is the end's index in the section's coords; ``end`` is ``0`` when it is its
    piece's first row there, else ``1``; both are then mapped to the original Amira edge and
    end through the start steps' merges (:func:`_original_end`).
    """
    cache: dict[int, tuple[np.ndarray, dict[int, int]]] = {}

    def name(sec: int, row: int) -> tuple[int, int]:
        if sec not in cache:
            ids = dataset.sections[sec].coords[:, 0].astype(np.int64)
            cache[sec] = ids, {int(ids[g[0]]): int(g[0]) for g in id_groups(ids)}
        ids, first = cache[sec]
        edge = int(ids[row])
        return _original_end(dataset.sections[sec], edge, 0 if row == first[edge] else 1)

    return name


def _cut_tips(dataset: Dataset, k: int) -> tuple[dict[int, int], dict[int, int]]:
    """
    ``({edge: end}, {edge: end})``: the end of each piece at section ``k``'s top face and at
    section ``k + 1``'s bottom face (the tip nearer the face, at any distance from it).
    """
    from pandorica.stitch.matching.mt_endpoints import face_endpoints

    top_ends = face_endpoints(dataset.sections[k].coords, "top", np.inf)
    bot_ends = face_endpoints(dataset.sections[k + 1].coords, "bottom", np.inf)
    top = dict(zip(top_ends.ids.tolist(), top_ends.end.tolist(), strict=True))
    bot = dict(zip(bot_ends.ids.tolist(), bot_ends.end.tolist(), strict=True))
    return top, bot


def _record_joins(dataset: Dataset, k: int, pairs) -> list[list[int]]:
    """
    The joins of interface ``k`` as the record names them: ``[edge_a, end_a, edge_b, end_b]``.

    The ends are the pieces' tips at the cut's faces, named by their original Amira edge and
    end (:func:`_original_end`); a pair whose piece has no tip at its face is left out.
    """
    top, bot = _cut_tips(dataset, k)
    return [
        [
            *_original_end(dataset.sections[k], int(a), top[int(a)]),
            *_original_end(dataset.sections[k + 1], int(b), bot[int(b)]),
        ]
        for a, b, *_ in pairs
        if int(a) in top and int(b) in bot
    ]


def _record_guard(dataset: Dataset, k: int, guard: dict) -> dict:
    """
    The crossing guard's actions at interface ``k`` as the record names them.

    Each action lists piece ids, the reference pieces (section ``k``) at the even places and
    the moving pieces (section ``k + 1``) at the odd places (see
    :func:`~pandorica.stitch.matching.cross_guard.guard_crossings`). Each id becomes
    ``[original edge, original end]``, its tip at the cut's face named as the joins are
    (:func:`_original_end`); ``[id, None]`` for a piece with no tip there.
    """
    tips = _cut_tips(dataset, k)

    def named(place: int, pid) -> list:
        side = place % 2
        end = tips[side].get(int(pid))
        if end is None:
            return [int(pid), None]
        return list(_original_end(dataset.sections[k + side], int(pid), int(end)))

    return {
        str(key): [[named(p, pid) for p, pid in enumerate(action)] for action in actions]
        for key, actions in guard.items()
    }


def _split_removed_joins(dataset: Dataset, pairs, accepted, removed) -> tuple[list | None, list]:
    """
    Take the joins of the chains the end steps removed out of the interfaces' pairs.

    :param pairs: the per-interface ``(edge_a, edge_b, ...)`` pairs (section ids after the
        start steps), or ``None``.
    :param accepted: the per-interface chained flags; only chained interfaces lose joins.
    :param removed: the removed chains, ``(points, RowInfo, reason)``.
    :return: ``(kept, gone)``: the pairs left per interface (``pairs`` itself when nothing
        is taken out), and ``[(k, [pair, ...]), ...]`` for the joins taken out.
    """
    if pairs is None or not removed:
        return pairs, []
    # Removed chains hold traced rows only: the rows the density step adds (row -1) come after
    # every removal.
    assert all(np.all(rows.row >= 0) for _, rows, _ in removed)
    gone_pieces = {
        (sec, int(dataset.sections[sec].coords[row, 0]))
        for _, rows, _ in removed
        for sec, row in zip(rows.section.tolist(), rows.row.tolist(), strict=True)
    }
    kept, gone = [], []
    for k, ps in enumerate(pairs):
        lost = [
            bool(accepted[k])
            and ((k, int(p[0])) in gone_pieces or (k + 1, int(p[1])) in gone_pieces)
            for p in ps
        ]
        if any(lost):
            kept.append([p for p, x in zip(ps, lost, strict=True) if not x])
            gone.append((k, [p for p, x in zip(ps, lost, strict=True) if x]))
        else:
            kept.append(ps)
    return kept, gone


def _refine_record(s: "RefineSettings", start: "StartReport | None", end) -> dict:
    """
    The record's ``"refine"`` entry: the settings, the jerk threshold used (the start's, else
    the one the end steps measured), and the start and end reports (``None`` when a step did
    not run).
    """
    threshold = start.threshold_A if start is not None else None
    if threshold is None and end is not None:
        threshold = end.threshold_A
    return {
        "settings": s.to_dict(),
        "threshold_A": None if threshold is None else float(threshold),
        "start": None if start is None else start.to_dict(),
        "end": None if end is None else end.to_dict(),
    }


def _refine_log(start: "StartReport | None", end, s: "RefineSettings") -> list[str]:
    """The log lines with the counts of the track clean-up's start and end steps."""
    lines = []
    if start is not None:
        t = "" if start.threshold_A is None else f", jerk threshold {start.threshold_A:.1f} Å"
        lines.append(
            f"refine start: copies {len(start.copies)}, very short {len(start.short)}, "
            f"overlaps {len(start.overlaps)}, break joins {len(start.break_joins)}, "
            f"smoothed points {start.smoothed_points}{t}"
        )
    if end is not None:
        t = "" if end.threshold_A is None else f", jerk threshold {end.threshold_A:.1f} Å"
        lines.append(
            f"refine end:   break joins {len(end.break_joins)}, gap joins {len(end.gap_joins)}, "
            f"short chains {len(end.short)} ({len(end.short_kept)} kept, no track within "
            f"{s.end_short_near_A:.0f} Å), overlaps {len(end.overlaps)}, "
            f"smoothed points {end.smoothed_points} (seams{t})"
        )
        lines.append("refine density: " + _density_log(end))
        if end.removed_joins or end.removed_with_chain:
            lines.append(
                f"              joins in removed chains: {len(end.removed_joins)} between "
                f"sections, {len(end.removed_with_chain)} made at the end (listed under "
                "refine.end in the record)"
            )
    return lines


def _density_log(end) -> str:
    """The log line of the density step: what it did at the joins across a missing section."""
    d = end.density or {}
    if "skipped" in d:
        return f"skipped ({d['skipped']})"
    measured = [e for e in end.gap_density if e.get("measured", True)]
    moved = [e for e in measured if e["moved"]]
    weak = len(measured) - len(moved)
    shift = (
        f" (median shift {np.median([e['median_shift_A'] for e in moved]):.0f} Å)" if moved else ""
    )
    t = d.get("templates", {})
    back = end.density_read_back
    return (
        f"gap joins {len(moved)} drawn along the microtubule{shift}, {weak} with no "
        f"microtubule seen (RefineJoin 3), {len(end.gap_density) - len(measured)} not measured; "
        f"templates flat {t.get('flat', 0)}, steep {t.get('steep', 0)}, voxel "
        f"{d.get('voxel_A', 0.0):.1f} Å, in {end.density_s or 0.0:.1f} s"
        + (f", {back} crops read back from the file" if back else "")
    )


def _plain(value):
    """``value`` with numpy numbers and arrays, and tuples, turned into JSON values."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple | np.ndarray):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_stitch_record(
    path: str,
    dataset: Dataset,
    poses: Sequence[Pose],
    interface_id_pairs: Sequence | None = None,
    interface_accepted: Sequence[bool] | None = None,
    interface_join_fit: Sequence[dict[str, float] | None] | None = None,
    refine: dict | None = None,
    interface_guard: Sequence[dict | None] | None = None,
    interface_fill: Sequence[str | None] | None = None,
    interface_softened: Sequence[int] | None = None,
    interface_warp: Sequence[dict | None] | None = None,
    interface_fill_check: Sequence[dict | None] | None = None,
    interface_weak: Sequence[int | None] | None = None,
) -> str:
    """
    Write ``stitch_record.json``: what the export did, in input terms, for scoring.

    ``{"pandorica_version", "sections": [name, ...], "poses": [pose, ...] (Å),
    "load_options": {"pixel_size", "force_pixel_size", "imod_objects"},
    "interfaces": [{"label", "chained", "joins": [[edge_a, end_a, edge_b, end_b], ...]}]}``.
    ``load_options`` are the options the stack was loaded with (``null`` when not given), so
    ``pandorica score --data`` reloads it the same way.
    A join links section ``k``'s edge ``edge_a`` (top face) to section ``k + 1``'s
    ``edge_b`` (bottom face); the edge is the Amira edge index in that section's spatial
    graph, and ``end`` is ``0`` for the edge's first point, ``1`` for its last. Only
    chained interfaces carry joins: those are the joins in the merged graph. When the track
    clean-up merged pieces of a section (``Section.refine_origin``), a merged piece's end is
    named by the original edge and end it came from, so the record keeps naming the input.

    An interface whose entry in ``interface_join_fit`` is a non-empty dict also carries
    ``"join_fit"``: the values the join decision fitted there in its last round
    (``along_ratio``, the slack along a microtubule against across it, and ``depth_slope``,
    the fraction of ``tan(tilt) × tip depth`` by which partners were expected further
    along). It is present for an interface that is not chained too. ``depth_slope`` is the
    correction that was applied, after the warp between the decision rounds took up its
    share; it is not a property of the specimen and is not comparable between stacks.

    An interface where the crossing guard acted (its entry in ``interface_guard`` holds a
    non-empty list) carries ``"guard"``: the guard's ``swapped``, ``reassigned`` and
    ``refused`` joins, each tip named ``[edge, end]`` as the joins are (see
    :func:`_record_guard`).

    ``refine`` (the track clean-up's ``{"settings", "threshold_A", "start", "end"}``, see
    :func:`export_stitched`) is written as the top-level ``"refine"`` when given. The joins
    of chains the end steps removed are not in ``interface_id_pairs`` then; they are listed
    under ``refine.end.removed_joins``. ``pandorica score`` reads neither key.

    ``interface_fill`` (one outcome of the image fill per interface, or ``None``) gives an
    interface ``"image_fill"``, for example ``"filled"`` or ``"refused by the guard"``.

    ``interface_softened`` (per interface, the number of joins its microtubule warp follows less
    closely so that it passes the guard) gives an interface where it is above 0
    ``"warp_softened"``.

    ``interface_weak`` gives a cut connected although few of its ends join ``"weak"``:
    ``{"joins_before": n}``, the joins it made before only the strong ones were kept.

    ``interface_warp`` (per interface, a dict or ``None``) gives an interface ``"warp"`` with
    the keys it holds: ``face_share`` (the share of each joined tip's slant the final warp
    removed to place it at its face; ``face_share_fit`` and ``face_share_se``, the share fitted
    before it was clipped and its standard error), ``smoothing`` (the smoothing
    cross-validation chose) and
    ``image_check`` (the faces' agreement with the pose alone, ``pose``, and with the warp,
    ``warp``, the standard error of their difference, ``noise``, the difference in times that
    noise, ``z``, and whether the warp was ``kept``).

    ``interface_fill_check`` (per interface, a dict or ``None``) gives an interface
    ``"image_fill_check"``: the fill's held-out ``gain``, its ``noise``, the gain in times its
    noise ``z``, the scores of the fills fitted to scrambled matches ``null_z``, their mean
    ``centre``, the ``bar`` the fill had to pass, whether it was ``kept``, how many of its
    matches were held at zero where the kept fill did harm, ``pinned``, how many joined pairs
    were held exactly because the fill pulled them apart further than right joins are,
    ``held``, and the largest pull of a joined pair the kept fill leaves in Å, ``pull_left``
    (``None`` without joins or without a kept fill).

    Only when they apply: ``"outside_volume"`` (per section, the graph points cut on loading),
    ``"resampled"`` (per section read on cubes of the stack's pixel size: its file's voxel size
    ``voxel_A`` and the size read, ``to_A``) and ``"contrast_flipped"`` (per section read with
    its contrast mirrored, the pivot: a value ``v`` read as ``pivot - v``).

    :return: ``path``.
    """
    n = len(dataset.sections)
    interfaces = []
    for k in range(n - 1):
        chained = bool(interface_accepted[k]) if interface_accepted is not None else False
        joins = _record_joins(dataset, k, interface_id_pairs[k]) if chained else []
        entry = {"label": dataset.interface_label(k), "chained": chained, "joins": joins}
        fit = interface_join_fit[k] if interface_join_fit is not None else None
        if fit:
            entry["join_fit"] = {key: float(v) for key, v in fit.items()}
        guard = interface_guard[k] if interface_guard is not None else None
        if guard and any(len(v) for v in guard.values()):
            entry["guard"] = _record_guard(dataset, k, guard)
        if interface_fill is not None and interface_fill[k] is not None:
            entry["image_fill"] = str(interface_fill[k])
        if interface_softened is not None and interface_softened[k]:
            entry["warp_softened"] = int(interface_softened[k])
        warp = interface_warp[k] if interface_warp is not None else None
        if warp:
            entry["warp"] = _plain(warp)
        if interface_weak is not None and interface_weak[k] is not None:
            entry["weak"] = {"joins_before": int(interface_weak[k])}
        check = interface_fill_check[k] if interface_fill_check is not None else None
        if check:
            entry["image_fill_check"] = _plain(check)
        interfaces.append(entry)
    record = {
        "pandorica_version": version,
        "sections": [s.name for s in dataset.sections],
        "poses": [{key: float(v) for key, v in p.to_dict().items()} for p in poses],
        "load_options": dict(dataset.load_options),
        "interfaces": interfaces,
    }
    outside = {s.name: s.outside_volume.as_dict() for s in dataset.sections if s.outside_volume}
    if outside:  # graph points outside their volume, cut on loading
        record["outside_volume"] = outside
    resampled = {
        s.name: {"voxel_A": [float(v) for v in s.resample[0]], "to_A": float(s.pixel_size_full)}
        for s in dataset.sections
        if s.resample is not None
    }
    if resampled:  # volumes read on cubes of the stack's pixel size
        record["resampled"] = resampled
    flipped = {s.name: s.contrast_pivot for s in dataset.sections if s.contrast_pivot is not None}
    if flipped:  # volumes read with their contrast mirrored, value v as pivot - v
        record["contrast_flipped"] = flipped
    if refine is not None:
        record["refine"] = _plain(refine)
    with open(path, "w") as f:
        json.dump(record, f, indent=1)
    return path
