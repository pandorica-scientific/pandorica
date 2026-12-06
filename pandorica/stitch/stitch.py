# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Result accessors + stitched-output writer.

A per-interface QC summariser for the results table, and
:func:`export_stitched` — which applies the solved per-section poses to the
volumes (streaming, slice-wise, via the package's :mod:`applier`) and to the
microtubule graphs, writing a single stitched ``.am`` volume + merged
``*_spatialGraph.am`` in the same coordinate frame.
"""

from os import makedirs
from os.path import join
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import map_coordinates

from pandorica.stitch.transform.solver import (
    Pose,
    apply_pose,
    invert_pose,
)
from pandorica.stitch.geometry import pose_to_pixel
from pandorica.stitch.dataset import Dataset

ProgressCb = Optional[Callable[[str, float], None]]


# --------------------------------------------------------------------------- #
# Result accessors
# --------------------------------------------------------------------------- #
def result_poses(result) -> List[Pose]:
    """Absolute per-section poses from a stitch result."""
    return list(result.poses)


def result_warps(result) -> List:
    """Per-interface guarded TPS warps from a stitch result (length n-1)."""
    return [it.warp for it in result.base.interfaces]


class _FramedWarp:
    """
    Adapt an interface-local guarded warp to a section's absolute output frame.

    Each interface warp is fit in the **previous** section's local Å frame
    (mapping the rigidly-aligned moving face onto the fixed reference face). To
    apply it in the export's output frame we map a query point back through that
    section's absolute ``frame_pose``, evaluate the base displacement, then rotate
    the displacement (by the frame's rotation+scale) into the output frame.

    ``make_inverse_map`` only needs ``.accepted`` and ``.displacement(xy)``, with
    ``xy`` in the same units as the paired pose. ``coord_to_A`` converts those
    working-unit coordinates to/from the Å the base warp expects (= pixel size for
    the volume path, 1.0 for the Å graph path).
    """

    def __init__(self, base, frame_pose: Pose, coord_to_A: float = 1.0):
        self.accepted = bool(getattr(base, "accepted", False))
        self._base = base
        self._inv = invert_pose(frame_pose)
        self._rot = {
            "Angle": frame_pose["Angle"],
            "Tx": 0.0,
            "Ty": 0.0,
            "Scale": frame_pose["Scale"],
        }
        self._k = coord_to_A

    def displacement(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        local = apply_pose(self._inv, xy) * self._k  # prev-section local, Å
        d = self._base.displacement(local)  # Å displacement
        return apply_pose(self._rot, d) / self._k  # back to working unit


class _SumWarp:
    """Sum the displacements of several warps that share one (interface-local) frame.

    Used to combine an interface's MT warp with its image-fill warp: both are fit
    in the same section-k Å frame, so their residual displacements add. ``accepted``
    is True if any constituent is.
    """

    def __init__(self, warps):
        self._warps = [
            w for w in warps if w is not None and getattr(w, "accepted", False)
        ]
        self.accepted = len(self._warps) > 0

    def displacement(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        d = np.zeros_like(xy)
        for w in self._warps:
            d = d + w.displacement(xy)
        return d


def interface_rows(result, dataset: Dataset) -> List[Dict]:
    """
    Flatten a stitch result into per-interface rows for the QC table.

    Core columns come from the registration ``base``; the hybrid coarse angle/flag
    and the intensity-verification verdict are added when available.
    """
    base = result.base
    rows: List[Dict] = []
    for k, iface in enumerate(base.interfaces):
        row = {
            "interface": dataset.interface_label(k),
            "coarse_deg": iface.coarse.get("Angle", 0.0),
            "relative_deg": iface.relative.get("Angle", 0.0),
            "match_frac": iface.qc.match_fraction,
            "incoherence_rho": iface.qc.shift_incoherence_rho,
            "tangent_deg": iface.qc.tangent_discontinuity_deg,
            "warp_ok": bool(iface.warp.accepted),
            "qc_ok": bool(iface.qc.accepted),
            "chained": bool(iface.qc.chainable),
            "reasons": "; ".join(iface.qc.reasons),
        }
        rec = result.hybrid.records[k] if k < len(result.hybrid.records) else None
        ang = result.hybrid.angles
        row["hybrid_deg"] = ang[k] if k < len(ang) else float("nan")
        row["hybrid_flag"] = bool(rec.flagged) if rec is not None else False
        v = result.intensity[k] if k < len(result.intensity) else None
        row["intensity_ok"] = None if v is None else bool(v.verified)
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

    def __init__(self, out_hw: Tuple[int, int], coarse_px: int = 8):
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

    def upsample(self, field: np.ndarray) -> np.ndarray:
        """
        A node field at every canvas pixel: ``[Hc·Wc, 2]`` float32 in the order of the
        export's ``out_pts`` (row-major, x fastest). Separable bilinear interpolation,
        equal to :meth:`lookup` at the pixel positions.
        """
        hc, wc = self.out_hw
        f = np.asarray(field, dtype=np.float32)
        iy0, iy1, wy = _axis_weights(hc, self.shape[0], self.y_step)
        ix0, ix1, wx = _axis_weights(wc, self.shape[1], self.x_step)
        rows = f[iy0] * (1.0 - wy)[:, None, None] + f[iy1] * wy[:, None, None]  # (hc, n_x, 2)
        out = rows[:, ix0] * (1.0 - wx)[None, :, None] + rows[:, ix1] * wx[None, :, None]
        return out.reshape(hc * wc, 2)


def _invert_field(
    grid: _CanvasGrid,
    field: np.ndarray,
    start: Optional[np.ndarray] = None,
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
        self._k: Optional[int] = None
        self._e: Optional[np.ndarray] = None

    def weight(self, k: int) -> float:
        """Share of the bottom field at slice ``k``."""
        return 1.0 - k / (self.n - 1) if self.n > 1 else 1.0

    def __call__(self, k: int) -> Optional[np.ndarray]:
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
):
    """
    Warp a ``[Z, Y, X]`` volume slice by slice with the exact inverse of the export warp.

    Output pixel ``y`` of slice ``k`` is sampled from the input at
    ``inv_pose(y − E_k(y))``, where ``E_k = slice_inverse(k)`` is the node field of the
    exact inverse displacement (see :class:`_SliceInverse`), upsampled bilinearly to
    every pixel. A microtubule point the graph moves to ``y`` therefore shows in the
    volume at ``y``. When consecutive slices share one field (the uniform export) the
    sampling grid is built once.

    :param inv_pose: inverse of the section's absolute (pixel, canvas-offset) pose.
    :param out_pts: ``[M, 2]`` output-grid ``(x, y)`` points (M = Hc*Wc).
    :param grid: the canvas node grid the fields live on.
    :param slice_inverse: callable ``k -> [n_y, n_x, 2]`` node field or ``None``.
    """
    z = volume.shape[0]
    hc, wc = grid.out_hw
    out = np.empty((z, hc, wc), dtype=dtype)
    coords = last = None
    for k in range(z):
        e = slice_inverse(k)
        if coords is None or e is not last:
            pts = out_pts if e is None else out_pts - grid.upsample(e)
            src = apply_pose(inv_pose, pts)  # input (x, y)
            coords = np.vstack([src[:, 1], src[:, 0]])  # map_coordinates wants (row, col)
            last = e
        out[k] = (
            map_coordinates(volume[k], coords, order=1, mode="constant", cval=0.0)
            .reshape(hc, wc)
            .astype(dtype)
        )
    return out


def _corner_bbox(
    poses_px: Sequence[Pose], h: int, w: int
) -> Tuple[int, int, np.ndarray]:
    """Common output canvas (Hc, Wc) and pixel offset for pixel-poses over an (h, w) frame."""
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], dtype=float)  # (x, y)
    pts = np.vstack([apply_pose(p, corners) for p in poses_px])
    mn, mx = pts.min(0), pts.max(0)
    wc = int(np.ceil(mx[0] - mn[0]))
    hc = int(np.ceil(mx[1] - mn[1]))
    return hc, wc, -mn  # offset (ox, oy) maps bbox-min -> (0, 0)


def _mt_bbox(
    dataset: Dataset,
    poses_px: Sequence[Pose],
    px: float,
    pad_frac: float = 0.05,
    fallback_hw: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int, np.ndarray]:
    """
    Canvas ``(Hc, Wc)`` and offset sized to enclose every microtubule after pose
    transform, padded by ``pad_frac`` of the MT-bbox span on each side.

    The corner-bbox (:func:`_corner_bbox`) sizes the canvas to fit every input
    frame after pose transform, which is conservative: with N sections drifting
    apart, most of the canvas is empty corners. Trimming to the MT bbox cuts the
    output volume to just the spatial region that carries microtubules, and the
    warp / disk-write cost drops in proportion.

    MT coords on a section are stored in physical units (Å, columns 1 and 2 of
    the ``[id, x, y, z]`` graph); ``poses_px`` is in canvas pixels, so we divide
    by ``px`` first to get pixel-frame inputs.

    :param dataset: loaded sections (their ``.coords`` are read here).
    :param poses_px: pixel-frame absolute poses (length == n sections).
    :param px: pixel size in physical units (Å/pixel).
    :param pad_frac: padding as a fraction of the MT-bbox span (per axis). ``0.05``
        gives 5 % context on every side, scaling with the stack.
    :param fallback_hw: ``(h, w)`` to use for the corner-bbox fallback when no
        section has microtubules. ``None`` → return ``(0, 0, zeros(2))``.
    :return: ``(Hc, Wc, offset)`` in the same shape as :func:`_corner_bbox`.
    """
    all_xy = []
    for i, s in enumerate(dataset.sections):
        c = getattr(s, "coords", None)
        if c is None or len(c) == 0:
            continue
        xy_px = c[:, 1:3] / max(px, 1e-12)  # MT (x, y) in input pixel coords
        all_xy.append(apply_pose(poses_px[i], xy_px))

    if not all_xy:
        if fallback_hw is not None:
            return _corner_bbox(poses_px, fallback_hw[0], fallback_hw[1])
        return 0, 0, np.zeros(2)

    pts = np.vstack(all_xy)
    mn, mx = pts.min(0), pts.max(0)
    pad = (mx - mn) * float(max(pad_frac, 0.0))
    mn = mn - pad
    mx = mx + pad
    wc = int(np.ceil(mx[0] - mn[0]))
    hc = int(np.ceil(mx[1] - mn[1]))
    return hc, wc, -mn


def export_stitched(
    dataset: Dataset,
    poses: Sequence[Pose],
    output_dir: str,
    downscale: int = 1,
    progress: ProgressCb = None,
    write_volume: bool = True,
    warps: Optional[Sequence] = None,
    warp_zblend: bool = False,
    image_warps: Optional[Sequence] = None,
    use_gpu: bool = False,
    gpu_chunk: Optional[int] = None,
    warp_coarse_px: int = 8,
    trim_to_mts: bool = False,
    mt_pad_frac: float = 0.05,
    interface_id_pairs: Optional[Sequence] = None,
    interface_accepted: Optional[Sequence[bool]] = None,
) -> Dict[str, str]:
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
        :func:`result_warps`). When given, section ``i`` (the moving side of
        interface ``i-1``) additionally gets that interface's **local TPS
        deformation** applied — to both its volume slices and its microtubules —
        so the export reflects the fine alignment, not just the rigid poses. The
        reference (top) face of each section is intentionally not warped, matching
        how the warp was fit (moving→ref).
    :param warp_zblend: **Z-varying symmetric warp** (requires ``warps``).
        Instead of one warp applied uniformly across a section's Z, each interface
        residual is split half/half between its two adjacent faces, which meet at
        the mid-plane: section ``i``'s low-Z (bottom) face gets ``+½ W[i-1]`` and
        its high-Z (top) face ``-½ W[i]``, linearly blended through Z: slice ``k``
        of ``nz`` gets ``1 − k/(nz−1)`` of the bottom share, and a microtubule point
        the same weight for the slice it lies on (its Z measured from the volume's
        BoundingBox origin). This decouples the interfaces (warping one join no
        longer perturbs the next) at the cost of deforming every face including the
        gauge. Applied to both the volume slices and the microtubules; the volume
        samples through the exact inverse of the microtubules' displacement, so the
        two stay on the same pixel. When False, the uniform warp above is used.
    :param image_warps: optional per-interface **image-fill** warps (length
        ``n-1``, from :func:`.image_warp.image_residual_warps`) aligning the
        MT-free regions from image content. Summed with the MT warp per interface
        (same section-k frame) and carried through identically, including the
        Z-blend. May be given with or without ``warps`` (latter = image-only).
    :param trim_to_mts: if True, size the canvas to the bounding box of the
        microtubules (with ``mt_pad_frac`` padding) instead of every section's
        corners. Drops empty-corner pixels — speeds the warp + reduces output
        size by the same factor. Falls back to the corner-bbox when no section
        has microtubules. Default ``False`` (no behaviour change for callers
        that did not opt in).
    :param mt_pad_frac: padding fraction of the MT-bbox span on each axis when
        ``trim_to_mts=True``. ``0.05`` = 5 % context on each side.
    :param interface_id_pairs: optional per-interface MT correspondences
        (length ``n-1``). When provided together with ``interface_accepted``,
        the merged spatial graph chains MTs across accepted joints into single
        global filaments — so a microtubule crossing four sections appears as
        one connected spline, not four. Chains break at flagged interfaces.
        When omitted the legacy per-section id-bump is used (each section's
        MTs stay independent in the output).
    :param interface_accepted: parallel ``[n-1]`` booleans (one per interface)
        telling the chain builder which joints to extend across. Required
        whenever ``interface_id_pairs`` is given.
    :return: dict of written paths (``volume``, ``graph``, ``log`` as available).
    """
    from pandorica.io.amira import (
        write_amira_volume_streamed,
        write_spatial_graph,
    )

    def _tick(msg: str, frac: float) -> None:
        if progress is not None:
            progress(msg, frac)

    makedirs(output_dir, exist_ok=True)
    n = len(dataset.sections)
    assert n == len(poses), f"poses ({len(poses)}) must match sections ({n})"
    try:
        from pandorica._version import version as _PV
    except Exception:  # noqa: BLE001
        _PV = "?"
    log: List[str] = [
        f"PANDORICA serial-section stitch export  (pandorica v{_PV})",
        f"folder:     {dataset.folder}",
        f"sections:   {n}",
        f"downscale:  {downscale}",
        "",
    ]
    written: Dict[str, str] = {}

    # -- pixel size + nominal frame from the first section that has a volume ---
    px = 1.0
    h = w = None
    for s in dataset.sections:
        if s.has_volume():
            v0 = s.load_volume(downscale=downscale)
            px = s.pixel_size
            h, w = v0.shape[1], v0.shape[2]
            s.drop_volume()
            break
    poses_px = [pose_to_pixel(p, px) for p in poses]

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
    on_slices = [False] * n  # section i's volume was written: the graph follows its slices
    if write_volume and h is not None:
        if trim_to_mts:
            hc, wc, offset = _mt_bbox(
                dataset,
                poses_px,
                px=px,
                pad_frac=mt_pad_frac,
                fallback_hw=(h, w),
            )
            full_hc, full_wc, _ = _corner_bbox(poses_px, h, w)
            full_area = max(full_hc * full_wc, 1)
            ratio = (hc * wc) / full_area
            delta_pct = abs(100.0 * (1.0 - ratio))
            verb = "smaller" if ratio <= 1.0 else "larger"
            log += [
                f"pixel size: {px:g}",
                f"canvas HxW: {hc} x {wc}  (MT-trim, pad={mt_pad_frac:.0%})",
                f"  vs corner: {full_hc} x {full_wc}  -> {delta_pct:.1f}% {verb}",
                f"offset px:  ({offset[0]:.1f}, {offset[1]:.1f})",
                "",
            ]
        else:
            hc, wc, offset = _corner_bbox(poses_px, h, w)
            log += [
                f"pixel size: {px:g}",
                f"canvas HxW: {hc} x {wc}",
                f"offset px:  ({offset[0]:.1f}, {offset[1]:.1f})",
                "",
            ]

        def _frame_off(j: int) -> Pose:
            """Section j's absolute pixel pose, shifted by the canvas offset."""
            fp = dict(poses_px[j])
            fp["Tx"] += float(offset[0])
            fp["Ty"] += float(offset[1])
            return fp

        # Every output pixel (x, y), used by both warp paths (CPU and GPU). float32:
        # ~(Hc·Wc·8) bytes — the dominant non-volume buffer — and canvas pixel coords
        # are exact in float32. The warp fields themselves live on the coarse node
        # grid and are upsampled one slice at a time.
        yy, xx = np.meshgrid(np.arange(hc), np.arange(wc), indexing="ij")
        out_pts = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)
        grid = _CanvasGrid((hc, wc), warp_coarse_px)

        gpu_device = None
        effective_chunk = int(gpu_chunk) if gpu_chunk is not None else 4
        if use_gpu:
            from pandorica.stitch import accel as _accel

            gpu_device = _accel.pick_device(True)
            log.append(f"GPU warp device: {gpu_device}")
            if gpu_chunk is None and gpu_device not in (None, "cpu"):
                effective_chunk = _accel.auto_gpu_chunk(
                    gpu_device,
                    out_hw=(hc, wc),
                    in_hw=(h, w),
                )
                free_bytes = _accel.device_free_bytes(gpu_device)
                free_str = (
                    f"{free_bytes / 1e9:.1f} GB free"
                    if free_bytes is not None
                    else "no memory query"
                )
                log.append(
                    f"GPU chunk    : auto -> {effective_chunk} slices  ({free_str})"
                )
            else:
                log.append(f"GPU chunk    : {effective_chunk} slices  (manual)")

        full_z = 0
        temp = []
        for i, s in enumerate(dataset.sections):
            _tick(f"warping {s.name}", i / max(n, 1))
            if not s.has_volume():
                log.append(f"  [{i}] {s.name}: no volume — skipped")
                continue
            vol = s.load_volume(downscale=downscale)
            z_thickness[i] = vol.shape[0]
            z_origin[i] = float(np.asarray(getattr(s, "origin", np.zeros(3)))[2])
            on_slices[i] = True
            wb, wt = _section_warp(i), _upper_warp(i)
            # Stream the warped section straight to a raw temp via f.write — regular
            # file I/O goes through the OS page cache, NOT process RSS, so nothing
            # larger than one GPU chunk is held in memory (a memmap, by contrast,
            # keeps its pages resident). Assembled into the .am by to_am_streamed.
            tf = join(output_dir, f"_tmp_sec{i:02d}.dat")
            with open(tf, "wb") as fout:
                # The warp fields of this section on the node grid (canvas px). Two regimes:
                #   * warp_zblend: the low-Z face carries +½·W[i-1] (its own interface),
                #     the high-Z face -½·W[i] (the next interface), blended linearly
                #     through Z with the weight the graph uses.
                #   * uniform (warp_zblend=False): only the lower interface W[i-1]
                #     applies, identically at every Z (bottom is top).
                # Either way the volume samples through the EXACT inverse of the
                # displacement the graph applies (_SliceInverse), so a microtubule and
                # the image of it land on the same output pixel.
                if warp_zblend:
                    bottom = (
                        0.5 * grid.field(_FramedWarp(wb, _frame_off(i - 1), px))
                        if wb is not None
                        else None
                    )
                    top = (
                        -0.5 * grid.field(_FramedWarp(wt, _frame_off(i), px))
                        if wt is not None
                        else None
                    )
                else:
                    bottom = (
                        grid.field(_FramedWarp(wb, _frame_off(i - 1), px))
                        if wb is not None
                        else None
                    )
                    top = bottom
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
                        out=fout,
                    )
                else:
                    warped = _warp_volume_zblend(vol, inv_i, out_pts, grid, inverse)
                    fout.write(np.ascontiguousarray(warped).tobytes())
                if not inverse.converged:
                    log.append(
                        f"  [{i}] {s.name}: WARNING the warp inverse did not converge "
                        "everywhere (warp too steep); the volume may sit off the "
                        "microtubules there"
                    )

                has_warp = wb is not None or (warp_zblend and wt is not None)
                on_gpu = use_gpu and gpu_device not in (None, "cpu")
                if not has_warp:
                    tag = "  (+GPU)" if on_gpu else ""
                elif warp_zblend:
                    tag = "  (+Zblend/GPU)" if on_gpu else "  (+Zblend)"
                else:
                    tag = "  (+TPS/GPU)" if on_gpu else "  (+TPS)"
            z = vol.shape[0]
            s.drop_volume()
            temp.append((tf, z))
            full_z += z
            log.append(f"  [{i}] {s.name}: warped -> {(z, hc, wc)}{tag}")

        _tick("assembling volume", 0.9)
        vol_path = join(output_dir, "stitched_volume.am")
        # Concatenate the raw section slabs into the .am (file -> file via
        # copyfileobj): no full volume in RAM, no resident memmap pages.
        write_amira_volume_streamed(
            vol_path, [tf for tf, _ in temp], (full_z, hc, wc), px
        )
        written["volume"] = vol_path
        log.append(f"\nstitched volume: {(full_z, hc, wc)} -> {vol_path}")
        for tf, _ in temp:
            try:
                __import__("os").remove(tf)
            except OSError:
                pass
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

    # --------------------------- microtubules ---------------------------------
    # When per-interface id_pairs + accept flags are supplied, build a global
    # filament-ID map so MTs that physically continue across *accepted*
    # interfaces become a single connected spline in the output (not one
    # disjoint spline per section they cross). Chains break at any interface
    # whose QC did not accept — losing connectivity is the correct response to
    # an untrustworthy joint. Without those inputs we fall back to the legacy
    # per-section id-bump (each section's MTs stay independent).
    _tick("merging microtubules", 0.95)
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

    merged = []
    section_idx_per_row: List[np.ndarray] = []
    id_off = 0
    z_off_slices = 0
    for i, s in enumerate(dataset.sections):
        if len(s.coords):
            c = s.coords.copy()
            # Z within the section's volume: the volume's slice 0 sits at its
            # BoundingBox Z-origin, in the same frame as the microtubule Z.
            zc = c[:, 3] - z_origin[i]
            xy = apply_pose(poses[i], c[:, 1:3])  # in-plane pose (physical, Å)
            wb, wt = _section_warp(i), _upper_warp(i)
            if n_iface and warp_zblend:
                # Z-varying: +½ bottom warp at low-Z, -½ top warp at high-Z, with the
                # volume's own weight (slice k of nz -> 1 - k/(nz-1), clipped at the
                # faces) when the volume was written; else across the MTs' Z-range.
                nz = z_thickness[i]
                if on_slices[i]:
                    alpha = (
                        1.0 - np.clip(zc / px / (nz - 1), 0.0, 1.0)
                        if nz > 1
                        else np.ones_like(zc)
                    )
                else:
                    z0, z1 = float(zc.min()), float(zc.max())
                    alpha = (
                        (1.0 - (zc - z0) / (z1 - z0)) if z1 > z0 else np.ones_like(zc)
                    )
                b = (
                    0.5 * _FramedWarp(wb, poses[i - 1], 1.0).displacement(xy)
                    if wb is not None
                    else np.zeros_like(xy)
                )
                t = (
                    -0.5 * _FramedWarp(wt, poses[i], 1.0).displacement(xy)
                    if wt is not None
                    else np.zeros_like(xy)
                )
                xy = xy + alpha[:, None] * b + (1.0 - alpha)[:, None] * t
            elif wb is not None:
                # Uniform: same TPS deformation as the volume, non-offset Å frame.
                xy = xy + _FramedWarp(wb, poses[i - 1], 1.0).displacement(xy)
            c[:, 1:3] = xy
            c[:, 1] += float(offset[0]) * px  # canvas offset (px -> Å)
            c[:, 2] += float(offset[1]) * px
            c[:, 3] = zc + z_off_slices * px  # cumulative Z stack (Å)
            if use_chain:
                local_ids = c[:, 0].astype(int)
                gids = np.fromiter(
                    (id_map[(i, int(lid))] for lid in local_ids),
                    dtype=np.int64,
                    count=local_ids.size,
                )
                c[:, 0] = gids.astype(c.dtype)
                section_idx_per_row.append(np.full(c.shape[0], i, dtype=np.int64))
            else:
                c[:, 0] += id_off
                id_off = int(c[:, 0].max()) + 1
            merged.append(c)
        z_off_slices += z_thickness[i]

    if merged:
        merged_arr = np.concatenate(merged, axis=0)
        write_fields: Dict[str, Dict[str, np.ndarray]] = {}
        # Defined here so the non-chain branch also has access to densify ids
        # without changing point counts.
        if use_chain:
            # Stable-sort by gid (only): preserves the natural section order
            # for same-gid rows (sections are appended in stack order) AND
            # the original trace order within each section block. We then
            # reverse per-section sub-blocks as needed so the chain reads
            # continuously across joints. **Do NOT sort by Z** — a real MT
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
            merged_arr = orient_chain_blocks(merged_arr, sec_arr)
            # Drop single-point filaments here (with our tracking arrays in
            # lockstep) so the writer doesn't drop them again and silently
            # misalign our per-point / per-edge labels.
            _ids = merged_arr[:, 0].astype(np.int64)
            _uniq, _counts = np.unique(_ids, return_counts=True)
            _keep_ids = set(_uniq[_counts > 1].tolist())
            _keep_mask = np.fromiter(
                (int(i) in _keep_ids for i in _ids), dtype=bool, count=_ids.size,
            )
            merged_arr = merged_arr[_keep_mask]
            sec_arr = sec_arr[_keep_mask]
            n_filaments = int(np.unique(merged_arr[:, 0]).size)

            # Diagnostic labels — let the user colour chains by their score
            # in napari and tell us whether the metric correlates with what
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
        graph_path = join(output_dir, "stitched_spatialGraph.am")
        write_spatial_graph(graph_path, merged_arr, **write_fields)
        written["graph"] = graph_path
        n_units = (
            n_filaments if use_chain else int(merged_arr[:, 0].max()) + 1
        )
        label = "filaments" if use_chain else "MTs"
        log.append(
            f"merged graph: {merged_arr.shape[0]} pts / "
            f"{n_units} {label} -> {graph_path}"
        )

    log_path = join(output_dir, "stitch_log.txt")
    with open(log_path, "w") as f:
        f.write("\n".join(log) + "\n")
    written["log"] = log_path
    _tick("done", 1.0)
    return written
