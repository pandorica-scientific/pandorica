# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Image-derived **fill** warp for the MT-free regions of an interface.

The MT spline warp only constrains the deformation where microtubules are; in
regions without MTs the TPS just extrapolates and the image content there is
left poorly aligned. This module fits, **per interface**, a second guarded TPS
warp from **image** correspondences — masked, large-window, subpixel block
matching (:mod:`.match`) restricted to the MT-free area — that "taps" the empty
regions into register while leaving the MT-anchored regions to the spline warp.

The result is one ``GuardedWarp`` per interface, in the **same section-k local Å
frame** as the MT warp, so :func:`.stitch.export_stitched` sums the two and
carries them through the identical Z-blend. With an empty MT mask the same
machinery does pure image stitching (no MTs needed).

Matching is parallelised over grid cells (``workers``); memory stays bounded
because the workers operate only on the small **downsampled** face images, never
on volume-sized arrays.

**Settings follow the pixel size** (:func:`fill_settings`): the defaults were tuned on
the curated stack, whose fill faces have 92.8 Å pixels (23.2 Å volumes projected at
downscale 4). Another stack gets the whole downscale that brings its face pixels closest
to 92.8 Å, and the window, search radius, microtubule mask, projection depth and match
tolerance are scaled by what remains, so they cover the same physical size on every stack;
the number of cells stays 16 per side.

**Caveat:** the two faces are different physical cut surfaces, so image matches
are reliable only for large continuing features; featureless / ambiguous patches
are dropped by the confidence and variance filters rather than forced. A few false matches
that pass those filters can still pull a smooth fit far from the rest, so a fit is not
applied when one of its matches disagrees with its neighbours
(:func:`.match.disagreeing_matches`).
"""

from dataclasses import dataclass, replace
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_dilation

from pandorica.io._raw import PLACEHOLDER_PX_A, is_placeholder
from pandorica.stitch.transform.solver import (
    Pose,
    apply_pose,
    compose_poses,
    invert_pose,
    IDENTITY,
)
from pandorica.stitch.transform.warp import (
    fit_guarded_warp,
    GuardedWarp,
)
from pandorica.stitch.transform.applier import (
    make_inverse_map,
    warp_volume_slicewise,
)
from pandorica.stitch import geometry as geo
from pandorica.stitch.matching.mt_endpoints import face_endpoints
from pandorica.stitch.stitch import FramedWarp
from pandorica.stitch.dataset import Dataset
from pandorica.stitch.match import block_match, disagreeing_matches

__all__ = [
    "DISAGREE",
    "FACE_TOO_SMALL",
    "FILLED",
    "NO_FACES",
    "REFUSED",
    "TOO_FEW",
    "FillResult",
    "FillSettings",
    "fill_settings",
    "image_residual_warps",
    "stack_pixel_size",
]

# The settings the image fill was tuned with, on the curated stack: fill faces of 92.8 Å
# pixels (23.2 Å volumes at projection downscale 4), a projection of 10 slices of 23.2 Å.
_REF_FACE_PX_A = 4 * 23.2
_REF_SLAB_A = 232.0
_REF_HALF = 64
_REF_SEARCH = 64
_REF_MASK = 24
_REF_DOWNSCALE = 4
_REF_SLICES = 10
_REF_TOLERANCE = 2.0  # face pixels of displacement noise the test for disagreeing matches allows
# Lower bounds that keep the block matcher usable on very coarse pixels.
_MIN_HALF = 8
_MIN_SEARCH = 8
_MIN_MASK = 1


@dataclass(frozen=True)
class FillSettings:
    """The image fill's settings for one stack (see :func:`fill_settings`).

    ``pixel_size`` is the stack's full-resolution pixel size (Å; ``None`` without a volume);
    ``half``, ``search`` and ``mask_radius_px`` are in face pixels; ``note`` is a message for
    the log (for example sections whose pixel sizes differ); ``match_tolerance`` is the
    displacement noise (face pixels) the test for disagreeing matches allows
    (:func:`.match.disagreeing_matches`).
    """

    pixel_size: Optional[float]
    proj_downscale: int
    n_slices: int
    half: int
    search: int
    mask_radius_px: int
    grid: int
    note: Optional[str] = None
    match_tolerance: float = _REF_TOLERANCE

    def describe(self) -> str:
        """One line for the log."""
        if self.pixel_size is None:
            face = f"downscale {self.proj_downscale}, {self.n_slices} slices (no pixel size)"
        else:
            face = (
                f"face pixels of {self.proj_downscale * self.pixel_size:.1f} Å (downscale "
                f"{self.proj_downscale} of {self.pixel_size:g} Å, {self.n_slices} slices)"
            )
        return (
            f"{face}, window half-width {self.half}, search {self.search}, microtubule mask "
            f"{self.mask_radius_px} pixels, {self.grid} x {self.grid} cells, match tolerance "
            f"{self.match_tolerance:.1f} pixels"
        )


# What happened at an interface (FillResult.outcomes).
FILLED = "filled"
TOO_FEW = "too few matches"
REFUSED = "refused by the guard"
DISAGREE = "with disagreeing matches"
NO_FACES = "no faces"
FACE_TOO_SMALL = "too small for the window"


@dataclass
class FillResult:
    """What :func:`image_residual_warps` did: one warp per interface, the settings used, and
    one outcome per interface (:data:`FILLED`, :data:`TOO_FEW`, :data:`REFUSED`,
    :data:`DISAGREE`, :data:`NO_FACES` or :data:`FACE_TOO_SMALL`). Only a filled interface has
    an accepted warp. ``note`` is a message for the log (faces too small for the window)."""

    warps: List[GuardedWarp]
    settings: FillSettings
    outcomes: List[str]
    note: Optional[str] = None

    def summary(self) -> str:
        """``"2/10 interfaces filled (6 too few matches, 2 refused by the guard)"``."""
        n = len(self.outcomes)
        head = f"{self.outcomes.count(FILLED)}/{n} interfaces filled"
        rest = [
            f"{self.outcomes.count(o)} {o}"
            for o in (TOO_FEW, REFUSED, DISAGREE, NO_FACES, FACE_TOO_SMALL)
            if self.outcomes.count(o)
        ]
        return head + (f" ({', '.join(rest)})" if rest else "")

    def notes(self) -> List[str]:
        """Messages for the log: the settings' note, then the fill's."""
        return [n for n in (self.settings.note, self.note) if n]


def fill_settings(
    pixel_size: Optional[float],
    *,
    n_slices: Optional[int] = None,
    proj_downscale: Optional[int] = None,
    half: Optional[int] = None,
    search: Optional[int] = None,
    mask_radius_px: Optional[int] = None,
    grid: int = 16,
    note: Optional[str] = None,
) -> FillSettings:
    """
    The image fill's settings for a stack of ``pixel_size`` Å (full resolution).

    The projection downscale is the whole number that brings the face pixels closest to
    92.8 Å (``max(1, round(92.8 / pixel_size))``); the window half-width and search radius
    (64 face pixels at 92.8 Å), the microtubule mask radius (24) and the projection depth
    (232 Å) and the match tolerance (2 face pixels) are scaled to the face pixels that result,
    so they cover the same physical size on every stack. ``grid`` cells per side are kept. A
    value passed explicitly is used as given; the scaling uses the face pixels of the
    downscale actually used. Without a pixel size (no volume) the tuned values are returned.
    """
    if pixel_size is None:
        d = proj_downscale or _REF_DOWNSCALE
        return FillSettings(
            None,
            d,
            n_slices or _REF_SLICES,
            half or _REF_HALF,
            search or _REF_SEARCH,
            _REF_MASK if mask_radius_px is None else mask_radius_px,
            grid,
            note,
        )
    px = float(pixel_size)
    d = proj_downscale or max(1, round(_REF_FACE_PX_A / px))
    s = _REF_FACE_PX_A / (d * px)
    return FillSettings(
        pixel_size=px,
        proj_downscale=d,
        n_slices=n_slices or max(1, round(_REF_SLAB_A / px)),
        half=half or max(_MIN_HALF, round(_REF_HALF * s)),
        search=search or max(_MIN_SEARCH, round(_REF_SEARCH * s)),
        mask_radius_px=(
            mask_radius_px if mask_radius_px is not None else max(_MIN_MASK, round(_REF_MASK * s))
        ),
        grid=grid,
        note=note,
        match_tolerance=_REF_TOLERANCE * s,
    )


def _full_pixel_size(section) -> Optional[float]:
    """A section's full-resolution pixel size (Å): resolved on loading, else the in-memory
    volume's, else the volume header's (an Amira file)."""
    if section.pixel_size_full:
        return float(section.pixel_size_full)
    if section._volume is not None:
        return float(section.pixel_size)
    from pandorica.io.volume import open_volume_file

    px = open_volume_file(section.image_path).pixel_size
    return float(px) if px else None


def stack_pixel_size(dataset: Dataset) -> Tuple[Optional[float], Optional[str]]:
    """The full-resolution pixel size (Å) the image fill uses: the first calibrated volume's,
    and a note when another section's differs from it by more than 1%. A placeholder size
    (under 2.5 Å, as an uncalibrated volume reports; see :func:`.is_placeholder`) is skipped
    and noted; ``None`` when no volume has a calibrated size (the tuned settings are used)."""
    sizes = [(s.name, _full_pixel_size(s)) for s in dataset.sections if s.has_volume()]
    unset = [name for name, px in sizes if is_placeholder(px)]
    sizes = [(name, px) for name, px in sizes if not is_placeholder(px)]
    notes = []
    if unset:
        notes.append(
            f"no calibrated pixel size for {', '.join(unset)} (under {PLACEHOLDER_PX_A:g} Å)"
        )
    if not sizes:
        if unset:
            notes.append("the image fill uses its tuned settings (made for 23.2 Å)")
        return None, ("; ".join(notes) or None)
    first = sizes[0][1]
    if any(abs(px - first) > 0.01 * first for _, px in sizes):
        listing = ", ".join(f"{name} {px:g} Å" for name, px in sizes)
        notes.append(f"sections differ in pixel size ({listing})")
    if notes:
        notes.append(f"the image fill uses {first:g} Å for all")
    return first, ("; ".join(notes) or None)


def _mt_mask(pts_px: np.ndarray, shape_hw, radius_px: int) -> np.ndarray:
    """Boolean mask (True = MT present) from endpoint pixel positions, dilated."""
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=bool)
    if len(pts_px):
        ix = np.clip(np.round(pts_px[:, 0]).astype(int), 0, w - 1)
        iy = np.clip(np.round(pts_px[:, 1]).astype(int), 0, h - 1)
        mask[iy, ix] = True
        if radius_px > 0:
            mask = binary_dilation(mask, iterations=int(radius_px))
    return mask


def _dedupe(src: np.ndarray, dst: np.ndarray, tol: float = 1.0):
    """Drop near-coincident source points (within ``tol`` Å) — a TPS RBF system is
    singular if any control points duplicate (image matches landing on / repeated
    MT anchors). Keeps the first of each."""
    if len(src) == 0:
        return src, dst
    key = np.round(src / tol).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    idx = np.sort(idx)
    return src[idx], dst[idx]


def _faces(dataset: Dataset, n_slices: int, proj_downscale: int, invert_z: bool):
    """Per-section (top_proj, bottom_proj, px_face); reads only each volume's face slices."""
    out = []
    ns = max(1, n_slices // max(proj_downscale, 1))
    for s in dataset.sections:
        if not s.has_volume():
            out.append((None, None, 1.0))
            continue
        vol = s.open_volume(downscale=proj_downscale)
        top = np.asarray(geo.zmax_face(vol, "top", ns, invert_z), np.float32)
        bot = np.asarray(geo.zmax_face(vol, "bottom", ns, invert_z), np.float32)
        out.append((top, bot, s.pixel_size))
        s.drop_volume()
    return out


def _interface_prep(dataset, poses, mt_warps, faces, k, mask_radius_px):
    """Resample interface k's moving face into section-k frame + build MT mask/anchors.

    :return: ``(fixed, moving_aligned, mask, anchors_A, pxf)`` or ``None`` if a face
        is missing. ``mask`` True = MT present; ``anchors_A`` are MT endpoints (Å,
        section-k frame) used both for the mask and as zero-displacement warp anchors.
    """
    fixed, _, pxf = faces[k]
    _, moving, _ = faces[k + 1]
    if fixed is None or moving is None:
        return None
    rel = compose_poses(invert_pose(poses[k]), poses[k + 1])  # k+1 -> k (Å)
    mtw = None
    if mt_warps is not None and mt_warps[k] is not None and mt_warps[k].accepted:
        mtw = FramedWarp(mt_warps[k], dict(IDENTITY), coord_to_A=pxf)
    inv = make_inverse_map(geo.pose_to_pixel(rel, pxf), warp=mtw)
    moving_al = warp_volume_slicewise(moving[None], inv, out_hw=fixed.shape, dtype=np.float32)[0]
    anchors = []
    top_ep = geo.endpoints_xy(face_endpoints(dataset.sections[k].coords, "top"))
    if len(top_ep):
        anchors.append(top_ep)
    bot_ep = geo.endpoints_xy(face_endpoints(dataset.sections[k + 1].coords, "bottom"))
    if len(bot_ep):
        anchors.append(apply_pose(rel, bot_ep))
    anchors_A = np.vstack(anchors) if anchors else np.empty((0, 2))
    mask = _mt_mask(anchors_A / pxf, fixed.shape, mask_radius_px)
    return fixed, moving_al, mask, anchors_A, pxf


def image_residual_warps(
    dataset: Dataset,
    poses: Sequence[Pose],
    mt_warps: Optional[Sequence] = None,
    *,
    method: str = "ncc",
    n_slices: Optional[int] = None,
    proj_downscale: Optional[int] = None,
    invert_z: bool = False,
    grid: int = 16,
    half: Optional[int] = None,
    search: Optional[int] = None,
    min_peakiness: float = 4.0,
    mask_radius_px: Optional[int] = None,
    omega_max: float = 0.3,
    disagreement_threshold: Optional[float] = 3.0,
    workers: int = 1,
    progress=None,
) -> FillResult:
    """
    Per-interface image-fill warps (length ``n-1``), in each section-k Å frame.

    ``n_slices``, ``proj_downscale``, ``half``, ``search`` and ``mask_radius_px`` left as
    ``None`` follow the stack's pixel size (:func:`fill_settings`); a value given is used.

    The moving bottom face of section ``k+1`` is resampled into section ``k``'s
    frame under the rigid pose + MT warp, then masked block-matched (``method`` —
    see :func:`.match.block_match`) to section ``k``'s top face over the MT-free
    region. The residual shifts, plus the MT endpoints pinned to zero (so the fill
    vanishes at the MTs), are fit to a guarded TPS. Too few matches (fewer than 4), or a
    face smaller than one window plus its search on both sides (``2 * (half + search)``
    face pixels: a small field of view at fine pixels) → an identity warp that is not
    accepted. A warp the guard accepts is still not applied when one of its image matches is
    a peak on the edge of the search region or disagrees with the matches around it
    (:func:`.match.disagreeing_matches`): a few false matches can pull a smooth fit far from
    the rest.

    :param method: ``'ncc'`` (default, cv2 FFT, fast), ``'grad'`` (NCC on edge
        maps), ``'mi'`` (mutual information; ~2× slower, helps only for
        cross-modality / contrast-mismatched faces).
    :param mt_warps: MT warps to pre-align before matching (``None`` = image-only).
    :param search: block-match search radius (face px). The MT-free residual the fill
        must catch — where the MT spline only extrapolates — is large (30-120 px on real
        data: the corners/vesicles that visibly jump); a small window finds almost no
        matches there, so the fill is ~identity and the jumps persist. 64 face pixels of
        92.8 Å (scaled to other face pixels) covers the bulk of that residual; the
        diffeomorphism guard rejects a fit that folds or twists, and the test for
        disagreeing matches one pulled by a few false matches.
    :param workers: threads for cell matching (memory-safe — faces are small).
    :param omega_max: vorticity bound for the guarded fit (same softness knob).
    :param disagreement_threshold: score above which a match disagrees with its neighbours;
        ``None`` turns the test off.
    :return: a :class:`FillResult`: one ``GuardedWarp`` per interface (accepted only where
        the interface was filled), the settings used, and what happened at each interface.
    """
    n = len(dataset.sections)
    px, note = stack_pixel_size(dataset)
    st = fill_settings(
        px,
        n_slices=n_slices,
        proj_downscale=proj_downscale,
        half=half,
        search=search,
        mask_radius_px=mask_radius_px,
        grid=grid,
        note=note,
    )
    faces = _faces(dataset, st.n_slices, st.proj_downscale, invert_z)
    warps: List[GuardedWarp] = []
    outcomes: List[str] = []
    # No fill: an identity warp that is not accepted, so nothing counts or applies it.
    identity = fit_guarded_warp(np.empty((0, 2)), np.empty((0, 2)))

    def no_fill(outcome: str) -> None:
        warps.append(replace(identity, accepted=False))
        outcomes.append(outcome)

    need = 2 * (st.half + st.search)  # face pixels a window and its search need on a side
    small = []  # (face height, width, face pixel size) of interfaces too small for the window

    for k in range(n - 1):
        if progress is not None:
            progress(f"image-fill {dataset.interface_label(k)}", k / max(n - 1, 1))
        prep = _interface_prep(dataset, poses, mt_warps, faces, k, st.mask_radius_px)
        if prep is None:
            no_fill(NO_FACES)
            continue
        fixed, moving_al, mask, anchors_A, pxf = prep
        if min(fixed.shape) < need:
            small.append((*fixed.shape, pxf))
            no_fill(FACE_TOO_SMALL)
            continue
        src, dst, _ = block_match(
            fixed,
            moving_al,
            mask,
            method=method,
            grid=st.grid,
            half=st.half,
            search=st.search,
            min_peakiness=min_peakiness,
            workers=workers,
        )
        if len(src) < 4:
            no_fill(TOO_FEW)
            continue
        fit_src, fit_dst = _dedupe(
            np.vstack([src * pxf, anchors_A]), np.vstack([dst * pxf, anchors_A])
        )
        if len(fit_src) < 4:
            no_fill(TOO_FEW)
            continue
        warp = fit_guarded_warp(fit_src, fit_dst, omega_max=omega_max)
        if not warp.accepted:
            warps.append(warp)
            outcomes.append(REFUSED)
            continue
        if (
            disagreement_threshold is not None
            and disagreeing_matches(
                src,
                dst,
                search=st.search,
                tolerance=st.match_tolerance,
                near=st.half / 8,
                threshold=disagreement_threshold,
            ).any()
        ):
            no_fill(DISAGREE)
            continue
        warps.append(warp)
        outcomes.append(FILLED)
    note = None
    if small:
        h, w, pxf = small[0]
        note = (
            f"faces of {w} x {h} pixels ({w * pxf / 1e4:.2f} x {h * pxf / 1e4:.2f} µm) are "
            f"smaller than one window plus its search on both sides ({need} pixels, "
            f"{need * pxf / 1e4:.2f} µm): {len(small)} interface(s) not filled"
        )
    return FillResult(warps=warps, settings=st, outcomes=outcomes, note=note)
