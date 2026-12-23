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
that pass those filters can still pull a smooth fit far from the rest, so a match that
disagrees with its neighbours (:func:`.match.disagreeing_matches`) is dropped before the fit.

**A fill is kept only when it helps where it was not fitted.** Block matching picks the shift
that raises the faces' agreement at each match, so agreement there proves nothing. The kept
matches are split like a chessboard by their grid cell; each half is fitted alone and scored on
the pixels nearest to the other half's matches (:func:`_held_out_scorer`). The fill is used
only when the mean gain of the two halves, divided by its noise, beats both a fixed bar and the
same score of fills fitted to scrambled matches at the same cut (:attr:`FillDetail.bar`).

**A kept fill is held at zero where it does harm.** A fill that helps the face as a whole can
still spoil a part of it: around a false match among neighbours that disagree among themselves,
which the neighbour test cannot single out. Groups of neighbouring matches whose areas agree
worse with the kept fill, where the held-out fills also lose by more than :data:`_CHECK_Z` times
the noise of that loss, become pins, and the fill is refitted once (:func:`_harmful_matches`). A
group is all the connected matches that lose, so it can hold good neighbours of the false ones;
one whose area is too small to measure that noise in is left alone. The refit is not checked
again: the guard must accept it, and it may sit on another rung of the ladder.

**The fill is zero at the joins.** The export moves the upper face's ends by half the fill and
the lower face's by minus half, each at its own position, so a joined pair stays joined only if
the fill is zero at both of its ends: both ends of every chained join are pinned (``joins`` of
:func:`image_residual_warps`). The pins are met exactly on the first rung of the guard's
smoothing ladder; a smoother rung smooths them like the matches, so there the fill can pull a
joined pair apart. Where it pulls one further than the join decision finds right joins apart in
19 of 20 cases (:func:`_pin_radius`, from the cut's own fitted offsets), the pair is held exactly
at both ends and the fill refitted, until no pair is beyond (:func:`_hold_far_joins`). Holding
every pin exactly instead made the faces agree worse at 7 seams of the shared cases (EXP-023);
holding only the pairs pulled that far changes a few pairs a cut (EXP-024).
"""

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import partial
from numbers import Real

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, map_coordinates
from scipy.spatial import Delaunay, QhullError, cKDTree
from scipy.stats import chi2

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
from pandorica.stitch.matching.matcher import _T_DOF
from pandorica.stitch.pipeline.core import _t_radius
from pandorica.stitch.pipeline.parallel import CutPool, cut_pool

__all__ = [
    "FillDetail",
    "FillOutcome",
    "FillResult",
    "FillSettings",
    "NullSpread",
    "WarpCheck",
    "check_mt_warps",
    "fill_settings",
    "image_residual_warps",
    "read_faces",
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

# The held-out check (see _held_out_scorer): the faces are compared after a band-pass filter (a
# Gaussian of 1 face pixel minus one of 12), on a mask eroded by 4 pixels on every side that
# must keep at least 500 pixels.
_CHECK_SIGMAS = (1.0, 12.0)
_CHECK_ERODE = 9
_CHECK_MIN_PX = 500
# For the check a warp is evaluated every 4 face pixels and interpolated linearly between:
# evaluating it at every pixel of a 1024 x 1024 face took most of the check's time (4 s a
# field). On a rough test field (600 pairs, 30 Å of noise each) 99% of pixels are within
# 0.012 pixels of the exact field (at most 0.25); on a smooth one within 0.0002.
_CHECK_FIELD_STEP = 4
# A fill is kept only when its held-out gain clears its own noise and beats what fills that
# carry no information reach at the same cut (FillDetail.passes). The noise is the gain's
# standard error from resampling tiles of the scored pixels 500 times (a fixed seed, so a run
# repeats exactly), the larger of the two tile sizes in _CHECK_TILES ("blocked"; 128 px only
# where there are at least _CHECK_MIN_TILES of them). A fill and the image are smooth over more
# than one 64 px tile, so neighbouring tiles move together and 64 px tiles alone underestimate
# the noise. A score is gain / noise: how many times its noise a fill gains. The fills that carry
# no information: _NULL_FILLS fills fitted to the same matches with every displacement turned by
# its own random angle ("scrambled"); a scrambled fill the guard refuses, or that cannot be
# scored, is not applied and counts as 0. Their mean is the cut's centre.
# Measured on 75 filled cuts of 7 stacks, 19 scrambled fills each (the design note
# docs/superpowers/specs/2026-12-20-user-case-fixes-design.md): inside a cut the scrambled fills'
# scores spread 1.23 with 64 px tiles, 1.06 blocked to 128 px (0.93 to 256 px, which keeps 59
# real fills of 75 against 66: too strict); the centre moves from cut to cut, -4.5 to +2.3, so no
# one bar fits every cut. With this rule 2.3% of scrambled fills pass both tests (6.0% the second
# alone) and 66 of the 75 real fills are kept. _CHECK_Z is the risk accepted for each test, 1 in
# 20: a choice, not a measurement.
_CHECK_TILES = (64, 128)
_CHECK_RESAMPLES = 500
_CHECK_Z = 1.645
_CHECK_SEED = 0
_NULL_FILLS = 4
# Fewer tiles than this and the resampling cannot measure the spread: no standard error.
_CHECK_MIN_TILES = 10
# A fill may pull a joined pair apart by no more than the join decision finds right joins apart
# in all but this share of cases (:func:`_pin_radius`): the same 1 in 20 as _CHECK_Z, a choice.
_PIN_ALPHA = 0.05


@dataclass(frozen=True)
class FillSettings:
    """The image fill's settings for one stack (see :func:`fill_settings`).

    ``pixel_size`` is the stack's full-resolution pixel size (Å; ``None`` without a volume);
    ``half``, ``search`` and ``mask_radius_px`` are in face pixels; ``note`` is a message for
    the log (for example sections whose pixel sizes differ); ``match_tolerance`` is the
    displacement noise (face pixels) the test for disagreeing matches allows
    (:func:`.match.disagreeing_matches`).
    """

    pixel_size: float | None
    proj_downscale: int
    n_slices: int
    half: int
    search: int
    mask_radius_px: int
    grid: int
    note: str | None = None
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


class FillOutcome(StrEnum):
    """What happened at an interface (:attr:`FillResult.outcomes`). The values are the words
    of the log and the summary."""

    FILLED = "filled"
    TOO_FEW = "too few matches"
    REFUSED = "refused by the guard"
    NOT_BETTER = "not shown to help"
    NO_FACES = "no faces"
    FACE_TOO_SMALL = "too small for the window"


@dataclass(frozen=True)
class NullSpread:
    """How far the scores of the scrambled fills spread inside one cut, pooled over a run's
    cuts: ``sd`` with ``df`` degrees of freedom. The keep rule takes it to be 1 (the blocked noise
    is the noise of one score); a run whose spread is outside what chance gives around 1 is
    flagged, as data unlike the 7 stacks it was measured on."""

    variance: float
    df: int

    @classmethod
    def pooled(cls, groups) -> "NullSpread | None":
        """From the scores of each cut (a cut with fewer than 2 adds nothing); ``None`` without
        a degree of freedom."""
        ss, df = 0.0, 0
        for z in groups:
            z = np.asarray(z, dtype=float)
            if len(z) >= 2:
                ss += float(((z - z.mean()) ** 2).sum())
                df += len(z) - 1
        return cls(ss / df, df) if df else None

    @property
    def sd(self) -> float:
        return float(np.sqrt(self.variance))

    @property
    def chance(self) -> tuple[float, float]:
        """The 90% range of ``sd`` that chance gives around 1 with ``df`` degrees of freedom."""
        lo, hi = chi2.ppf([0.05, 0.95], self.df)
        return float(np.sqrt(lo / self.df)), float(np.sqrt(hi / self.df))

    def as_dict(self) -> dict:
        """``{"sd", "df", "chance"}``, for the record."""
        return {"sd": self.sd, "df": self.df, "chance": list(self.chance)}

    def describe(self) -> str:
        """``"fills from scrambled matches spread 1.04 times their noise at a cut (36 degrees of
        freedom; the rule takes 1, chance gives 0.80 to 1.19)"``, with a warning outside."""
        lo, hi = self.chance
        text = (
            f"fills from scrambled matches spread {self.sd:.2f} times their noise at a cut "
            f"({self.df} degrees of freedom; the rule takes 1, chance gives {lo:.2f} to {hi:.2f})"
        )
        if self.sd > hi:
            text += ": more than chance, so the fill may keep fills that do not help"
        elif self.sd < lo:
            text += ": less than chance, so the fill may leave out fills that help"
        return text


@dataclass(frozen=True)
class FillDetail:
    """What the fill of one cut measured: the image matches it kept and those it dropped as
    disagreeing with their neighbours, and for each held-out half the faces' agreement on the
    pixels the half was not fitted on, ``(without, with)`` its fill (``None`` where the half
    could not be scored: fewer than 4 matches in the other half, refused by the guard, too few
    pixels; so a cut with 4 to 7 kept matches is always "not shown to help"). ``halves`` is
    empty where the check did not run. ``noise`` is the standard error of the mean gain of the
    two halves (:func:`_held_out_scorer`), ``None`` where a half was not scored. ``null_z`` holds
    the scores (gain / noise) of the fills fitted to scrambled matches at this cut (0 for one that
    could not be scored), empty where none were fitted."""

    kept: int
    dropped: int
    halves: tuple[tuple[float, float] | None, ...] = ()
    noise: float | None = None
    null_z: tuple[float, ...] = ()
    # kept matches held at zero in regions where the kept fill did harm, and the fill refitted
    # without them; the halves, noise and scores above are those of the fill before the refit
    pinned: int = 0
    # joined pairs held exactly at both ends because the fill pulled them apart by more than
    # the join decision finds right joins apart (:func:`_hold_far_joins`; counted whether the
    # fill is kept or not), and the largest pull of a joined pair the kept fill leaves (Å; None
    # without a radius for its joins or without a kept fill)
    held: int = 0
    pull_left: float | None = None

    @property
    def gain(self) -> float | None:
        """The mean over the two halves of (agreement with the fill − without); ``None`` unless
        both halves were scored."""
        if len(self.halves) != 2 or any(h is None for h in self.halves):
            return None
        return float(np.mean([h[1] - h[0] for h in self.halves]))

    @property
    def z(self) -> float | None:
        """The gain in noise units; ``None`` without a gain or a noise."""
        if self.gain is None or not self.noise:
            return None
        return self.gain / self.noise

    @property
    def centre(self) -> float | None:
        """The mean score of the scrambled fills; ``None`` without them."""
        return float(np.mean(self.null_z)) if self.null_z else None

    @property
    def bar(self) -> float | None:
        """The score the fill must beat: the larger of its own noise, :data:`_CHECK_Z`, and the
        scrambled fills at this cut, ``centre + _CHECK_Z * sqrt(1 + 1/k)`` (``k`` scrambled
        fills; the root widens the bar for a centre known from k fills only). ``None`` without
        scrambled fills."""
        if self.centre is None:
            return None
        k = len(self.null_z)
        return max(_CHECK_Z, self.centre + _CHECK_Z * float(np.sqrt(1 + 1 / k)))

    @property
    def passes(self) -> bool:
        """The fill's score is above its :attr:`bar`."""
        return self.z is not None and self.bar is not None and self.z > self.bar

    def as_dict(self) -> dict | None:
        """``{"gain", "noise", "z", "null_z", "centre", "bar", "kept", "pinned", "held",
        "pull_left"}`` for the record; ``None`` where the fill was not scored."""
        if self.z is None:
            return None
        return {
            "gain": self.gain,
            "noise": self.noise,
            "z": self.z,
            "null_z": list(self.null_z),
            "centre": self.centre,
            "bar": self.bar,
            "kept": self.passes,
            "pinned": self.pinned,
            "held": self.held,
            "pull_left": self.pull_left,
        }

    def describe(self) -> str:
        """``"33 matches (4 dropped as disagreeing), held-out agreement 0.124 -> 0.151 and
        0.118 -> 0.139, gain 0.024 ± 0.006 (4.0 times its noise; fills from scrambled matches
        +0.4 here, so the bar is 2.2)"``."""
        text = f"{self.kept} match{'' if self.kept == 1 else 'es'}"
        if self.dropped:
            text += f" ({self.dropped} dropped as disagreeing)"
        if self.halves:
            scores = [
                "not scored" if h is None else f"{h[0]:.3f} -> {h[1]:.3f}" for h in self.halves
            ]
            text += f", held-out agreement {' and '.join(scores)}"
        if self.noise is not None and self.gain is not None:
            text += f", gain {self.gain:.3f} ± {self.noise:.3f}"
            if self.z is not None:
                text += f" ({self.z:.1f} times its noise"
                if self.bar is not None:
                    text += (
                        f"; fills from scrambled matches {self.centre:+.1f} here, so the bar is "
                        f"{self.bar:.1f}"
                    )
                text += ")"
        if self.pinned:
            text += (
                f"; held at zero around {self.pinned} match{'' if self.pinned == 1 else 'es'}, "
                "where it made the faces agree worse"
            )
        if self.held:
            text += (
                f"; {self.held} joined pair{'' if self.held == 1 else 's'} held exactly, "
                "where it pulled them apart more than right joins are"
            )
        return text


@dataclass(frozen=True)
class WarpCheck:
    """The image check of a cut's microtubule warp (:func:`check_mt_warps`): the faces'
    agreement aligned by the pose alone and by the pose and the warp, on the same pixels, and
    the standard error of their difference (:func:`_blocked_noise`)."""

    pose: float
    warp: float
    noise: float

    @property
    def z(self) -> float:
        """How much better the faces agree with the warp than without it, in times its noise."""
        return (self.warp - self.pose) / self.noise

    @property
    def kept(self) -> bool:
        """The warp is kept unless the faces agree better without it by more than
        :data:`_CHECK_Z` times the noise. The joins already support the warp, so the image
        overrules them only when its own verdict is larger than its noise."""
        return self.pose - self.warp <= _CHECK_Z * self.noise

    def as_dict(self) -> dict:
        """``{"pose", "warp", "noise", "kept", "z"}``, for the record and the report."""
        return {
            "pose": self.pose,
            "warp": self.warp,
            "noise": self.noise,
            "kept": self.kept,
            "z": self.z,
        }

    def describe(self) -> str:
        """``"faces agree 0.081 with the rotation and shift alone, 0.055 with the warp
        (± 0.004: worse by 6.5 times the noise with the warp, refused beyond 1.6)"``."""
        side = "better" if self.z >= 0 else "worse"
        return (
            f"faces agree {self.pose:.3f} with the rotation and shift alone, {self.warp:.3f} "
            f"with the warp (± {self.noise:.3f}: {side} by {abs(self.z):.1f} times the noise "
            f"with the warp, refused beyond {_CHECK_Z:.1f})"
        )


@dataclass
class FillResult:
    """What :func:`image_residual_warps` did: one warp per interface, the settings used, and
    one :class:`FillOutcome` per interface. Only a filled interface has
    an accepted warp. ``note`` is a message for the log (faces too small for the window);
    ``details`` has one :class:`FillDetail` per interface (``None`` where nothing was
    matched)."""

    warps: list[GuardedWarp]
    settings: FillSettings
    outcomes: list[FillOutcome]
    note: str | None = None
    details: list[FillDetail | None] = field(default_factory=list)
    spread: NullSpread | None = None

    def summary(self) -> str:
        """``"2/10 interfaces filled (6 too few matches, 2 refused by the guard)"``."""
        n = len(self.outcomes)
        head = f"{self.outcomes.count(FillOutcome.FILLED)}/{n} interfaces filled"
        rest = [
            f"{self.outcomes.count(o)} {o}"
            for o in FillOutcome
            if o is not FillOutcome.FILLED and self.outcomes.count(o)
        ]
        return head + (f" ({', '.join(rest)})" if rest else "")

    def notes(self) -> list[str]:
        """Messages for the log: the settings' note, the fill's, then the run's spread of
        fills from scrambled matches."""
        spread = self.spread.describe() if self.spread else None
        return [n for n in (self.settings.note, self.note, spread) if n]

    def cut_lines(self, labels: Sequence[str]) -> list[str]:
        """One line per interface that has faces: ``"sec01->sec02: filled, 33 matches ..."``."""
        lines = []
        for k, outcome in enumerate(self.outcomes):
            if outcome is FillOutcome.NO_FACES:
                continue
            detail = self.details[k] if k < len(self.details) else None
            lines.append(f"{labels[k]}: {outcome}" + (f", {detail.describe()}" if detail else ""))
        return lines

    def pulled_apart(
        self, join_fit: Sequence[dict | None] | None
    ) -> list[tuple[int, float, float]]:
        """``(interface, pull, limit)`` (Å) for each kept fill that still pulls a joined pair
        apart further than right joins are (:func:`_pin_radius`, from ``join_fit`` as passed to
        :func:`image_residual_warps`): where the guard refused the refit that would hold it
        (:func:`_hold_far_joins`)."""
        out = []
        for k, detail in enumerate(self.details):
            if detail is None or detail.pull_left is None or join_fit is None:
                continue
            limit = _pin_radius(join_fit[k])
            if limit is not None and detail.pull_left > limit:
                out.append((k, detail.pull_left, limit))
        return out


def fill_settings(
    pixel_size: float | None,
    *,
    n_slices: int | None = None,
    proj_downscale: int | None = None,
    half: int | None = None,
    search: int | None = None,
    mask_radius_px: int | None = None,
    grid: int = 16,
    note: str | None = None,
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


def _full_pixel_size(section) -> float | None:
    """A section's full-resolution pixel size (Å): resolved on loading, else the in-memory
    volume's, else the volume header's (an Amira file)."""
    if section.pixel_size_full:
        return float(section.pixel_size_full)
    if section._volume is not None:
        return float(section.pixel_size)
    from pandorica.io.volume import open_volume_file

    px = open_volume_file(section.image_path).pixel_size
    return float(px) if px else None


def stack_pixel_size(dataset: Dataset) -> tuple[float | None, str | None]:
    """The full-resolution pixel size (Å) the image fill uses: the first calibrated volume's,
    and a note when another section's differs from it by more than 1% (a loaded stack has one
    pixel size, :func:`pandorica.stitch.dataset.common_pixel_size`, so only a stack built in
    memory gets that note). A placeholder size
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


def _first_of_each(points: np.ndarray, flags: np.ndarray, tol: float = 1.0):
    """The indices, in order, of the points kept when each point within ``tol`` Å of an earlier
    kept point is dropped, and for each kept point whether it or a point it dropped is flagged.
    A thin-plate-spline system is singular if two control points coincide (an image match
    landing on a pin, a repeated pin). By distance, not by rounding to a grid: two points on
    either side of a grid line would both be kept."""
    points = np.asarray(points, float)
    keep = np.ones(len(points), bool)
    owner = np.arange(len(points))
    if len(points) > 1:
        pairs = cKDTree(points).query_pairs(tol, output_type="ndarray")
        for i, j in pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]:
            if keep[i] and keep[j]:  # pairs come by their first point: i is settled here
                keep[j], owner[j] = False, i
    flagged = np.zeros(len(points), bool)
    np.logical_or.at(flagged, owner, np.asarray(flags, bool))
    idx = np.flatnonzero(keep)
    return idx, flagged[idx]


def _dedupe(src: np.ndarray, dst: np.ndarray, tol: float = 1.0):
    """Drop near-coincident source points (within ``tol`` Å): keeps the first of each
    (:func:`_first_of_each`)."""
    if len(src) == 0:
        return src, dst
    idx, _ = _first_of_each(src, np.zeros(len(src), bool), tol)
    return src[idx], dst[idx]


def _faces(dataset: Dataset, n_slices: int, proj_downscale: int):
    """Per-section (top_proj, bottom_proj, px_face); reads only each volume's face slices."""
    out = []
    ns = max(1, n_slices // max(proj_downscale, 1))
    for s in dataset.sections:
        if not s.has_volume():
            out.append((None, None, 1.0))
            continue
        vol = s.open_volume(downscale=proj_downscale)
        top = np.asarray(geo.zmax_face(vol, "top", ns), np.float32)
        bot = np.asarray(geo.zmax_face(vol, "bottom", ns), np.float32)
        out.append((top, bot, s.pixel_size))
        s.drop_volume()
    return out


def _interface_prep(fixed, moving, pxf, rel, mt_warp, top_xy, bottom_xy, mask_radius_px):
    """Resample one cut's moving face into the fixed face's frame and build the MT mask.

    :param fixed / moving: the top face of the lower section and the bottom face of the
        upper one; ``pxf`` is the face pixel size (Å).
    :param rel: the upper section's pose relative to the lower one (Å).
    :param mt_warp: the cut's microtubule warp, or ``None``; applied when accepted.
    :param top_xy / bottom_xy: the microtubule ends at the two faces (Å, each section's frame).
    :return: ``(moving_aligned, mask, anchors_A)``. ``mask`` True = MT present; ``anchors_A``
        are the MT ends (Å, the lower section's frame) used both for the mask and as
        zero-displacement warp anchors.
    """
    undone = None
    if mt_warp is not None and mt_warp.accepted:
        nodes = _Nodes(fixed.shape)
        undone = _Undone(nodes, nodes.field(mt_warp, pxf))
    inv = make_inverse_map(geo.pose_to_pixel(rel, pxf), warp=undone)
    moving_al = warp_volume_slicewise(moving[None], inv, out_hw=fixed.shape, dtype=np.float32)[0]
    anchors = []
    if len(top_xy):
        anchors.append(top_xy)
    if len(bottom_xy):
        anchors.append(apply_pose(rel, bottom_xy))
    anchors_A = np.vstack(anchors) if anchors else np.empty((0, 2))
    mask = _mt_mask(anchors_A / pxf, fixed.shape, mask_radius_px)
    return moving_al, mask, anchors_A


@dataclass(frozen=True)
class _FillCut:
    """The settings of the fill of one cut (see :func:`image_residual_warps`)."""

    settings: FillSettings
    method: str
    min_peakiness: float
    omega_max: float
    disagreement_threshold: float | None
    threads: int  # block-matching threads


def _distinct(src: np.ndarray, near: float) -> np.ndarray:
    """Indices of the matches that are not copies: a match within ``near`` (face pixels) of an
    earlier distinct one is its copy, as :func:`.match.disagreeing_matches` defines them."""
    first: list[int] = []
    for i, p in enumerate(src):
        if not first or np.linalg.norm(src[first] - p, axis=1).min() > near:
            first.append(i)
    return np.array(first, dtype=np.intp)


def _match_rho(src: np.ndarray, near: float, pxf: float) -> float | None:
    """The fill's length scale (Å): the median nearest-neighbour spacing of the distinct image
    matches; ``None`` (the fit's own) with fewer than two."""
    first = _distinct(src, near)
    return geo.median_nn_spacing(src[first]) * pxf if len(first) >= 2 else None


def _fit_fill(src, dst, pxf, pins_A, rho, omega_max, held=None) -> GuardedWarp | None:
    """The guarded fit of image matches ``src -> dst`` (face pixels) with ``pins_A`` (Å) held
    at zero displacement; ``None`` with fewer than 4 points after near-duplicates are removed.
    The pins are met exactly on the guard's first rung only (a smoother rung smooths them like
    the matches), except those marked in ``held`` (one boolean per pin), met exactly on every
    rung; with any held, a pin wins over a match at the same place."""
    if held is None or not np.any(held):
        fit_src, fit_dst = _dedupe(np.vstack([src * pxf, pins_A]), np.vstack([dst * pxf, pins_A]))
        if len(fit_src) < 4:
            return None
        return fit_guarded_warp(fit_src, fit_dst, omega_max=omega_max, rho=rho)
    at = np.vstack([pins_A, src * pxf])
    to = np.vstack([pins_A, dst * pxf])
    keep, exact = _first_of_each(at, np.r_[np.asarray(held, bool), np.zeros(len(src), bool)])
    if len(keep) < 4:
        return None
    return fit_guarded_warp(at[keep], to[keep], omega_max=omega_max, rho=rho, exact=exact)


def _pin_radius(fit: dict | None) -> float | None:
    """How far apart (Å) the join decision finds right joins at the face in all but
    :data:`_PIN_ALPHA` of cases: the radius its fitted offset, a 2-D Student-t of scale
    ``offset_sd`` (:func:`.matcher._continuation_log_ratio`), exceeds with that chance (about
    3.7 times the scale); ``None`` without the fit. A spread that is not a positive number of Å
    is refused: it would hold no pair (not a number) or every pair (zero or less)."""
    if not fit or "offset_sd" not in fit:
        return None
    sd = fit["offset_sd"]
    if not isinstance(sd, Real) or not 0 < sd < np.inf:
        raise ValueError(f"join_fit: offset_sd must be a positive number of Å, not {sd!r}")
    return _t_radius(_PIN_ALPHA, _T_DOF) * float(sd)


def _join_pull(warp: GuardedWarp, pins_A, n: int) -> np.ndarray:
    """How far ``warp`` pulls each of ``n`` joined pairs apart (Å). The first ``2 n`` pins are
    the pairs' top-face ends, then their partners (:func:`_join_pins`); the export moves the
    upper end by half the fill and the lower end by minus half, each at its own place, so the
    pair moves apart by half the sum of the fill at its two ends."""
    d = warp.displacement(np.asarray(pins_A[: 2 * n], float))
    return np.linalg.norm(d[:n] + d[n:], axis=1) / 2


def _hold_far_joins(fit, warp: GuardedWarp, pins_A, n: int, radius_A, held: np.ndarray):
    """``(warp, held)``: the fill with every joined pair it would pull apart by more than
    ``radius_A`` held exactly at both ends. A pair beyond is added to ``held`` (one boolean per
    pin; the first ``2 n`` pins are the pairs' ends) and ``fit(held)`` refits, until no pair is
    added; the set only grows, so this ends. Where the guard refuses a refit, the last fill
    it accepted stays, with the pins it held (:attr:`FillDetail.pull_left` shows what is
    left, and the command line warns: :meth:`FillResult.pulled_apart`)."""
    while radius_A is not None and n:
        far = _join_pull(warp, pins_A, n) > radius_A
        more = held.copy()
        more[: 2 * n] |= np.r_[far, far]
        if (more == held).all():
            break
        refit = fit(more)
        if refit is None or not refit.accepted:
            break
        warp, held = refit, more
    return warp, held


def _cell_parity(src: np.ndarray, shape_hw, st: FillSettings) -> np.ndarray:
    """``0`` or ``1`` per match: the colour of its grid cell on a chessboard. The cells are those
    of :func:`.match.block_match`, whose matches start at their cell's centre."""
    h, w = shape_hw
    reach = st.half + st.search
    cys = np.linspace(reach, h - reach, st.grid).astype(int)
    cxs = np.linspace(reach, w - reach, st.grid).astype(int)
    iy = np.abs(src[:, 1][:, None] - cys[None]).argmin(axis=1)
    ix = np.abs(src[:, 0][:, None] - cxs[None]).argmin(axis=1)
    return (iy + ix) % 2


def _data(img: np.ndarray) -> np.ndarray:
    """Where a face has data: finite and not padding (exactly 0)."""
    img = np.asarray(img)
    return np.isfinite(img) & (img != 0)


def _band_pass(img: np.ndarray, data: np.ndarray | None = None) -> np.ndarray:
    """The face after a band-pass filter: a Gaussian of 1 face pixel minus one of 12.

    With ``data`` (where the face has data), only those pixels count: each Gaussian of the face
    is divided by the same Gaussian of the data mask (a normalised convolution), so the jump to
    padding does not spread into the data (the wide Gaussian would carry it some 30 pixels in);
    0 outside ``data``."""
    lo, hi = _CHECK_SIGMAS
    img = np.asarray(img, np.float32)
    if data is None:
        return gaussian_filter(img, lo) - gaussian_filter(img, hi)
    x = np.where(data, img, 0.0).astype(np.float32)
    m = data.astype(np.float32)
    parts = []
    for sigma in (lo, hi):
        num, den = gaussian_filter(x, sigma), gaussian_filter(m, sigma)
        parts.append(np.divide(num, den, out=np.zeros_like(num), where=den > 1e-6))
    out = parts[0] - parts[1]
    out[~data] = 0.0
    return out


class _Nodes:
    """A face's nodes every ``step`` pixels (and on the last row and column): a warp is
    evaluated there and interpolated linearly between (see :data:`_CHECK_FIELD_STEP`)."""

    def __init__(self, shape_hw, step: int = _CHECK_FIELD_STEP):
        h, w = shape_hw
        self.ys = np.unique(np.r_[np.arange(0, h, step), h - 1])
        self.xs = np.unique(np.r_[np.arange(0, w, step), w - 1])
        gx, gy = np.meshgrid(self.xs, self.ys)
        self.pts = np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        self.pixels = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)

    def field(self, warp, pxf: float) -> np.ndarray:
        """The displacement (face pixels) of ``warp`` at the nodes, ``[n_y, n_x, 2]``; zero for
        ``None`` or a warp that is not accepted."""
        if warp is None or not warp.accepted:
            return np.zeros((len(self.ys), len(self.xs), 2))
        d = FramedWarp(warp, IDENTITY, coord_to_A=pxf).displacement(self.pts)
        return d.reshape(len(self.ys), len(self.xs), 2)

    def lookup(self, field: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """``field`` (at the nodes) at the points ``pts`` (face pixels, ``(x, y)``), linearly
        interpolated, the nearest node beyond the face."""
        fy = np.interp(pts[:, 1], self.ys, np.arange(len(self.ys)))
        fx = np.interp(pts[:, 0], self.xs, np.arange(len(self.xs)))
        return np.column_stack(
            [map_coordinates(field[..., c], [fy, fx], order=1, mode="nearest") for c in range(2)]
        )

    def undo(self, field: np.ndarray) -> np.ndarray:
        """:meth:`undo_nodes` at every pixel, row by row."""
        if not field.any():
            return np.zeros_like(self.pixels)
        return self.lookup(self.undo_nodes(field), self.pixels)

    def undo_nodes(self, field: np.ndarray, max_iter: int = 50, tol: float = 0.01) -> np.ndarray:
        """At every node ``y``, ``E(y)`` such that ``y - E(y)`` is the point the displacement
        ``x -> x + D(x)`` (``field``, at the nodes) moves onto ``y``: ``E = D(y - E)``, solved at
        the nodes by fixed-point iteration from ``E = D(y)`` (to ``tol`` pixels), as the export
        inverts its fields (``stitch._invert_field``). The first guess ``y - D(y)`` is off by
        about the field's gradient times its size: more than 10 face pixels where a warp
        compresses a face strongly. ``[n_y, n_x, 2]``."""
        e = field.reshape(-1, 2)
        for _ in range(max_iter):
            new = self.lookup(field, self.pts - e)
            done = float(np.abs(new - e).max()) < tol
            e = new
            if done:
                break
        return e.reshape(field.shape)


class _Undone:
    """The exact inverse of a face's displacement as a warp for :func:`.applier.make_inverse_map`,
    whose ``y - displacement(y)`` is then the point that lands on ``y``."""

    accepted = True

    def __init__(self, nodes: _Nodes, field: np.ndarray):
        self._nodes = nodes
        self._e = nodes.undo_nodes(field)

    def displacement(self, xy: np.ndarray) -> np.ndarray:
        return self._nodes.lookup(self._e, np.asarray(xy, dtype=float))


def _tile_sums(a: np.ndarray, b: np.ndarray, tile: np.ndarray) -> np.ndarray:
    """Per tile (``tile`` holds each pixel's tile number), the sums the correlation of ``a`` and
    ``b`` needs: ``[n, Σa, Σb, Σa², Σb², Σab]``, one row per tile present, in tile order."""
    _, inv = np.unique(tile, return_inverse=True)
    a, b = a.astype(np.float64), b.astype(np.float64)
    return np.stack(
        [np.bincount(inv, weights=c) for c in (np.ones_like(a), a, b, a * a, b * b, a * b)],
        axis=-1,
    )


def _ncc_of_sums(sums: np.ndarray) -> np.ndarray:
    """The correlation from summed :func:`_tile_sums` rows (any leading shape; 0 when flat)."""
    n, sa, sb, saa, sbb, sab = np.moveaxis(sums, -1, 0)
    cov = sab - sa * sb / n
    var = (saa - sa * sa / n) * (sbb - sb * sb / n)
    return np.where(var > 0, cov / np.sqrt(np.where(var > 0, var, 1.0)), 0.0)


def _gain_noise(fixed_bp, still_bp, moved_bp, tile, seed: int) -> float | None:
    """The standard error of a held-out gain (agreement with the fill − without) on the scored
    pixels: :data:`_CHECK_RESAMPLES` resamples of their tiles, with replacement, a fixed seed.
    ``None`` with fewer than :data:`_CHECK_MIN_TILES` tiles (too few to measure the spread)."""
    without = _tile_sums(fixed_bp, still_bp, tile)
    with_fill = _tile_sums(fixed_bp, moved_bp, tile)
    n_tiles = len(without)
    if n_tiles < _CHECK_MIN_TILES:
        return None
    pick = np.random.default_rng(seed).integers(0, n_tiles, size=(_CHECK_RESAMPLES, n_tiles))
    gains = _ncc_of_sums(with_fill[pick].sum(axis=1)) - _ncc_of_sums(without[pick].sum(axis=1))
    return float(gains.std(ddof=1))


def _tiles(yy: np.ndarray, xx: np.ndarray, w: int) -> list[np.ndarray]:
    """The tile of each pixel, one array per size of :data:`_CHECK_TILES`."""
    return [(yy // s) * (w // s + 1) + xx // s for s in _CHECK_TILES]


def _blocked_noise(fixed_bp, a_bp, b_bp, tile_sets, seed: int) -> float | None:
    """The standard error of the gain (agreement with ``b`` − with ``a``), blocked: the largest
    of :func:`_gain_noise` over the tile sizes of :data:`_CHECK_TILES` (each pixel's tile per size
    in ``tile_sets``), a coarser size only where it has :data:`_CHECK_MIN_TILES` tiles. ``None``
    when the finest size has too few."""
    ses = [_gain_noise(fixed_bp, a_bp, b_bp, tiles, seed) for tiles in tile_sets]
    if ses[0] is None:
        return None
    return max(se for se in ses if se is not None)


class _CheckFrame:
    """What the image checks of one cut's fill prepare once for a cut and its match positions:
    the band-passed fixed face, the moving face aligned by the pose and the microtubule warp
    (``still_bp``), the pixels usable on both, the chessboard half of each match and the match
    nearest to each pixel."""

    def __init__(self, fixed, moving, pxf, rel, mt_warp, src, cfg: "_FillCut"):
        h, w = fixed.shape
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        self.pxf = pxf
        self.grid_px = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
        # The microtubule warp's field at the nodes, and the face aligned by the pose and it:
        # the same for every fill. With a fill, the two fields are added (as the export adds
        # them) and the sum is undone exactly.
        self.nodes = _Nodes((h, w))
        self.mt_field = self.nodes.field(mt_warp, pxf)
        self.align = _aligner(moving, rel, pxf, (h, w))
        fixed_data = _data(fixed)
        self.fixed_bp = _band_pass(fixed, fixed_data)
        self.still_bp, still_cover = self.align(self.grid_px - self.nodes.undo(self.mt_field))
        self.usable = still_cover & fixed_data
        self.parity = _cell_parity(src, fixed.shape, cfg.settings)
        # Each pixel belongs to the half of its nearest kept match.
        self.nearest = cKDTree(src).query(self.grid_px)[1].reshape(h, w)
        self.pixel_half = self.parity[self.nearest]
        self.tiles = _tiles(yy, xx, w)

    def moved(self, fill: GuardedWarp) -> tuple[np.ndarray, np.ndarray]:
        """The band-passed moving face aligned by the pose, the microtubule warp and ``fill``,
        and the pixels that can be scored with it: usable, covered by the moved face, after an
        erosion by :data:`_CHECK_ERODE`."""
        field = self.mt_field + self.nodes.field(fill, self.pxf)
        moved_bp, cover = self.align(self.grid_px - self.nodes.undo(field))
        erode = np.ones((_CHECK_ERODE, _CHECK_ERODE), bool)
        return moved_bp, binary_erosion(self.usable & cover, erode)


def _held_out_scorer(
    fixed, moving, pxf, rel, mt_warp, src, pins_A, rho, cfg: "_FillCut", held_pins=None
):
    """``score(dst)``: the held-out check of the fill of matches ``src -> dst``, prepared once
    for a cut and its match positions, so fills fitted to other displacements at the same
    positions (the scrambled fills) cost only their fit and their score. Every fill it fits
    holds the pins in ``held_pins`` exactly, the joined pairs the cut's own fill holds.

    The held-out check of one cut's fill: for each half of the kept matches (a chessboard of
    their grid cells), the faces' agreement on the pixels nearest to the *other* half's
    matches, ``(without, with)`` the fill fitted on this half alone; ``None`` for a half that
    cannot be scored. And the noise of the mean gain of the two halves: its standard error,
    ``sqrt(se0² + se1²) / 2``, each half's from resampling its tiles (:func:`_gain_noise`);
    ``None`` unless both halves were scored.

    The agreement is the correlation of the band-passed faces (:func:`_band_pass`), the moving
    face aligned by the pose and the microtubule warp, without and with the half's fill. The
    pixels scored are covered by the moving face in both alignments, are data on both faces
    (:func:`_data`; each face is band-passed on its data only), survive an erosion by
    :data:`_CHECK_ERODE` and number at least :data:`_CHECK_MIN_PX`.
    """
    f = _CheckFrame(fixed, moving, pxf, rel, mt_warp, src, cfg)

    def score(dst, keep: dict | None = None):
        """``(halves, noise)``; with ``keep``, also what :func:`_harmful_matches` reads (the
        frame, each pixel's held-out moved face and where it was scored), when both halves
        were fitted."""
        halves, noise = [], []
        held = np.zeros_like(f.fixed_bp)
        all_scored = np.zeros(f.fixed_bp.shape, bool)
        fitted = 0
        for half in (0, 1):
            fill = _half_fill(f, src, dst, half, pins_A, rho, cfg, held_pins)
            if fill is None:
                halves.append(None)
                continue
            fitted += 1
            moved_bp, ok = f.moved(fill)
            scored = ok & (f.pixel_half != half)
            held[scored] = moved_bp[scored]
            all_scored |= scored
            if scored.sum() < _CHECK_MIN_PX:
                halves.append(None)
                continue
            halves.append(_pair_ncc(f.fixed_bp[scored], f.still_bp[scored], moved_bp[scored]))
            noise.append(
                _blocked_noise(
                    f.fixed_bp[scored],
                    f.still_bp[scored],
                    moved_bp[scored],
                    [t[scored] for t in f.tiles],
                    _CHECK_SEED + half,
                )
            )
        both = len(noise) == 2 and all(x is not None for x in noise)
        if keep is not None and fitted == 2:
            keep.update(frame=f, held=held, scored=all_scored)
        return tuple(halves), (float(np.hypot(*noise)) / 2 if both else None)

    return score


def _half_fill(
    f: _CheckFrame, src, dst, half: int, pins_A, rho, cfg, held_pins=None
) -> GuardedWarp | None:
    """The fill fitted on one chessboard half of the matches alone; ``None`` where it cannot be
    (fewer than 4 matches in the half, or the other half empty) or the guard refuses it."""
    train = f.parity == half
    if not 4 <= train.sum() < len(train):
        return None
    fill = _fit_fill(src[train], dst[train], f.pxf, pins_A, rho, cfg.omega_max, held_pins)
    return fill if fill is not None and fill.accepted else None


def _ncc_by_label(a: np.ndarray, b: np.ndarray, label: np.ndarray, n: int) -> np.ndarray:
    """The correlation of ``a`` and ``b`` over the pixels of each label ``0 .. n-1`` (0 for a
    label without pixels or with a flat side)."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    sums = np.stack(
        [
            np.bincount(label, weights=c, minlength=n)
            for c in (np.ones_like(a), a, b, a * a, b * b, a * b)
        ],
        axis=-1,
    )
    sums[:, 0] = np.maximum(sums[:, 0], 1.0)
    return _ncc_of_sums(sums)


def _neighbour_groups(src: np.ndarray, marked: np.ndarray) -> list[np.ndarray]:
    """The marked matches, grouped where they are neighbours (an edge of the Delaunay
    triangulation of all matches); each marked match alone when there is no triangulation."""
    parent = np.arange(len(src))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    try:
        simplices = Delaunay(src).simplices
    except (QhullError, ValueError):
        simplices = np.zeros((0, 3), int)
    for i, j in np.vstack([simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [0, 2]]]):
        if marked[i] and marked[j]:
            parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in np.flatnonzero(marked):
        groups.setdefault(root(i), []).append(i)
    return [np.array(g) for g in groups.values()]


def _harmful_matches(kept: dict, src: np.ndarray, warp: GuardedWarp) -> np.ndarray:
    """The matches of the regions where a kept fill does harm: ``[n]`` booleans, from what the
    held-out check of the fill's own matches kept (``score(dst, keep)`` of
    :func:`_held_out_scorer`; none flagged where it kept nothing).

    A region is a group of neighbouring matches (:func:`_neighbour_groups`) whose areas (the
    pixels nearest to each) agree worse with the kept fill ``warp`` than without it. The fill was
    fitted there, so that alone proves nothing; the region does harm only when the held-out
    fills (each half fitted alone and scored on the other half's pixels, as the check scores
    them) also lose there by more than :data:`_CHECK_Z` times the noise of that loss, measured
    as the check measures its own (:func:`_blocked_noise`). A region too small to measure the
    noise in (fewer than :data:`_CHECK_MIN_PX` pixels or :data:`_CHECK_MIN_TILES` tiles) is left
    as it is, and so is one whose noise is not positive.
    """
    n = len(src)
    harmful = np.zeros(n, bool)
    if not kept:
        return harmful
    f, held, scored = kept["frame"], kept["held"], kept["scored"]
    kept_bp, kept_ok = f.moved(warp)
    label = f.nearest[kept_ok]
    loses = _ncc_by_label(f.fixed_bp[kept_ok], kept_bp[kept_ok], label, n) < _ncc_by_label(
        f.fixed_bp[kept_ok], f.still_bp[kept_ok], label, n
    )
    for members in _neighbour_groups(src, loses):
        area = np.isin(f.nearest, members) & scored
        if area.sum() < _CHECK_MIN_PX:
            continue
        without, with_fill = _pair_ncc(f.fixed_bp[area], f.still_bp[area], held[area])
        noise = _blocked_noise(
            f.fixed_bp[area],
            f.still_bp[area],
            held[area],
            [t[area] for t in f.tiles],
            _CHECK_SEED,
        )
        if noise is not None and noise > 0 and with_fill - without < -_CHECK_Z * noise:
            harmful[members] = True
    return harmful


def _scrambled(src: np.ndarray, dst: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``dst`` with every displacement ``dst - src`` turned by its own random angle: matches of
    the same size at the same places that carry no information about the alignment."""
    a = rng.uniform(0.0, 2.0 * np.pi, len(src))
    d = dst - src
    return src + np.column_stack(
        [np.cos(a) * d[:, 0] - np.sin(a) * d[:, 1], np.sin(a) * d[:, 0] + np.cos(a) * d[:, 1]]
    )


def _pair_ncc(fixed_bp, a_bp, b_bp) -> tuple[float, float]:
    """The correlation of ``fixed_bp`` with ``a_bp`` and with ``b_bp`` (pixel vectors), from the
    same sums :func:`_gain_noise` resamples, so a gain and its noise are of one computation."""
    one = np.zeros(len(fixed_bp), np.intp)
    return (
        float(_ncc_of_sums(_tile_sums(fixed_bp, a_bp, one)[0])),
        float(_ncc_of_sums(_tile_sums(fixed_bp, b_bp, one)[0])),
    )


def _aligner(moving, rel, pxf: float, shape_hw):
    """``align(y)``: the moving face sampled at the fixed face's pixels mapped back by
    ``y`` (face pixels, ``[h*w, 2]``, the fixed frame) and then by the inverse pose, band-passed,
    on its data only (:func:`_band_pass`), and where it covers the face with data: an image of
    ones sampled alike above 0.5, the face itself finite and not padding (exactly 0), less one
    pixel all round (a pixel interpolated next to padding is part padding)."""
    h, w = shape_hw
    inv_pose = invert_pose(geo.pose_to_pixel(rel, pxf))
    stack = np.stack([np.asarray(moving, np.float32), np.ones_like(moving, np.float32)])

    def align(y):
        at = apply_pose(inv_pose, y)
        coords = np.vstack([at[:, 1], at[:, 0]])
        img, cover = (
            map_coordinates(layer, coords, order=1, mode="constant", cval=0.0).reshape(h, w)
            for layer in stack
        )
        data = binary_erosion((cover > 0.5) & _data(img), np.ones((3, 3), bool))
        return _band_pass(img, data), data

    return align


def _check_mt_warp(fixed, moving, pxf, rel, mt_warp) -> WarpCheck | None:
    """The image check of a cut's microtubule warp: the faces' agreement (as in
    :func:`_held_out_scorer`) aligned by the pose alone and by the pose and the warp, over the whole
    face, on the pixels both alignments cover with data, not padding on the fixed face, eroded
    by :data:`_CHECK_ERODE`; and the standard error of the difference (:func:`_blocked_noise`).
    ``None`` (no decision: the warp is kept) with fewer than :data:`_CHECK_MIN_PX` pixels or
    :data:`_CHECK_MIN_TILES` tiles, or a score that is not a number.
    """
    h, w = fixed.shape
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    grid_px = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    align = _aligner(moving, rel, pxf, (h, w))
    fixed_data = _data(fixed)
    fixed_bp = _band_pass(fixed, fixed_data)
    pose_bp, pose_cover = align(grid_px)
    nodes = _Nodes((h, w))
    warp_bp, warp_cover = align(grid_px - nodes.undo(nodes.field(mt_warp, pxf)))
    scored = binary_erosion(
        pose_cover & warp_cover & fixed_data, np.ones((_CHECK_ERODE, _CHECK_ERODE), bool)
    )
    if scored.sum() < _CHECK_MIN_PX:
        return None
    f, a, b = fixed_bp[scored], pose_bp[scored], warp_bp[scored]
    noise = _blocked_noise(f, a, b, [t[scored] for t in _tiles(yy, xx, w)], _CHECK_SEED)
    if noise is None or noise <= 0:
        return None
    pose, warp = _pair_ncc(f, a, b)
    if not np.isfinite([pose, warp, noise]).all():
        return None
    return WarpCheck(pose, warp, noise)


def read_faces(
    dataset: Dataset,
    *,
    n_slices: int | None = None,
    proj_downscale: int | None = None,
) -> list:
    """Every section's two faces as the fill reads them (:func:`fill_settings` of the stack's
    pixel size, unless ``n_slices`` or ``proj_downscale`` is given): per section
    ``(top, bottom, face pixel size)``, ``(None, None, 1.0)`` without a volume. Read once, they
    serve :func:`check_mt_warps` and :func:`image_residual_warps` (its ``faces``)."""
    px, _ = stack_pixel_size(dataset)
    st = fill_settings(px, n_slices=n_slices, proj_downscale=proj_downscale)
    return _faces(dataset, st.n_slices, st.proj_downscale)


def check_mt_warps(
    dataset: Dataset,
    poses: Sequence[Pose],
    mt_warps: Sequence,
    faces: Sequence,
    *,
    pool: CutPool | None = None,
) -> list[WarpCheck | None]:
    """The image check of every accepted microtubule warp, one entry per cut (``None`` where a
    cut has no accepted warp or only the identity, a face is missing, or too little of the faces
    can be scored).

    The faces (:func:`read_faces`) are compared over their whole area aligned by the pose alone
    and by the pose and the warp (:func:`_check_mt_warp`). A warp whose faces agree worse than
    with the pose alone by more than :data:`_CHECK_Z` times the noise of the difference is not
    kept
    (:attr:`WarpCheck.kept`): the export and the fill must then use the pose alone there, as at
    a cut whose warp the guard refuses.

    :param poses: the absolute pose of each section (Å).
    :param mt_warps: the microtubule warp of each cut.
    :param faces: :func:`read_faces` of the stack.
    :param pool: a pool already open to check the cuts side by side; one at a time without.
    """
    n = len(dataset.sections)
    cuts, tasks = [], []
    for k in range(n - 1):
        fixed, _, pxf = faces[k]
        _, moving, _ = faces[k + 1]
        warp = mt_warps[k]
        if fixed is None or moving is None or warp is None or not warp.accepted:
            continue
        if warp.is_identity:  # too few joins for a warp: nothing to check
            continue
        cuts.append(k)
        rel = compose_poses(invert_pose(poses[k]), poses[k + 1])  # k+1 -> k (Å)
        tasks.append((fixed, moving, pxf, rel, warp))
    with nullcontext(pool) if pool is not None else cut_pool(1) as pool:
        done = pool.map(
            _check_mt_warp, tasks, labels=[f"check {dataset.interface_label(k)}" for k in cuts]
        )
    checks: list[WarpCheck | None] = [None] * (n - 1)
    for k, check in zip(cuts, done, strict=True):
        checks[k] = check
    return checks


def _fill_cut(
    fixed,
    moving,
    pxf,
    rel,
    mt_warp,
    top_xy,
    bottom_xy,
    pins_A,
    seed: int,
    cfg: _FillCut,
    pin_radius_A: float | None = None,
) -> tuple[GuardedWarp | None, FillOutcome, FillDetail | None]:
    """The fill of one cut: its warp (``None`` when there is none to keep), its outcome and what
    it measured. A fill that gains on its held-out halves is compared with
    :data:`_NULL_FILLS` fills fitted to scrambled matches (:func:`_scrambled`, seeded by ``seed``,
    the cut's index, so a run repeats with any number of workers) and kept where its score passes
    its bar (:attr:`FillDetail.passes`). Where the kept fill does harm (:func:`_harmful_matches`),
    those matches become pins and the fill is refitted once without them; the refit replaces it
    when the guard accepts it and at least 4 matches remain, and the detail counts them
    (:attr:`FillDetail.pinned`). A joined pair the fill pulls apart by more than
    ``pin_radius_A`` is held exactly at both ends (:func:`_hold_far_joins`); the halves and the
    scrambled fills hold the same pairs, and the region step's refit holds them too and may add
    more. The detail counts them (:attr:`FillDetail.held`) with the largest pull of a joined pair
    the kept fill leaves (:attr:`FillDetail.pull_left`).

    :param pins_A: the points (Å, the lower section's frame) where the fill must be zero: both
        ends of the cut's chained joins (the top-face ends, then their partners, as
        :func:`_join_pins` gives them); ``None`` pins every microtubule end of both faces.
    :param pin_radius_A: how far the fill may pull a joined pair apart (:func:`_pin_radius`);
        ``None``: no pair is held beyond the first rung (with ``pins_A`` ``None`` always).
    """
    st = cfg.settings
    if min(fixed.shape) < 2 * (st.half + st.search):  # a window and its search on a side
        return None, FillOutcome.FACE_TOO_SMALL, None
    moving_al, mask, anchors_A = _interface_prep(
        fixed, moving, pxf, rel, mt_warp, top_xy, bottom_xy, st.mask_radius_px
    )
    n_pairs = 0
    if pins_A is None:
        pins_A = anchors_A
    elif pin_radius_A is not None:
        n_pairs = len(pins_A) // 2
    src, dst, _ = block_match(
        fixed,
        moving_al,
        mask,
        method=cfg.method,
        grid=st.grid,
        half=st.half,
        search=st.search,
        min_peakiness=cfg.min_peakiness,
        workers=cfg.threads,
    )
    if len(src) < 4:
        return None, FillOutcome.TOO_FEW, FillDetail(len(src), 0)
    drop = np.zeros(len(src), bool)
    if cfg.disagreement_threshold is not None:
        drop = disagreeing_matches(
            src,
            dst,
            search=st.search,
            tolerance=st.match_tolerance,
            near=st.half / 8,
            threshold=cfg.disagreement_threshold,
        )
    src, dst = src[~drop], dst[~drop]
    detail = FillDetail(len(src), int(drop.sum()))
    if len(src) < 4:
        return None, FillOutcome.TOO_FEW, detail
    rho = _match_rho(src, st.half / 8, pxf)
    warp = _fit_fill(src, dst, pxf, pins_A, rho, cfg.omega_max)
    if warp is None:
        return None, FillOutcome.TOO_FEW, detail
    if not warp.accepted:
        return warp, FillOutcome.REFUSED, detail
    fill_with = partial(_fit_fill, src, dst, pxf, pins_A, rho, cfg.omega_max)
    held = np.zeros(len(pins_A), bool)
    warp, held = _hold_far_joins(fill_with, warp, pins_A, n_pairs, pin_radius_A, held)
    detail = replace(detail, held=int(held[:n_pairs].sum()))
    score = _held_out_scorer(fixed, moving, pxf, rel, mt_warp, src, pins_A, rho, cfg, held)
    kept: dict = {}
    halves, noise = score(dst, kept)
    detail = replace(detail, halves=halves, noise=noise)
    if detail.z is None or detail.z <= 0:  # no gain: no bar can pass it
        return None, FillOutcome.NOT_BETTER, detail
    rng = np.random.default_rng([_CHECK_SEED, seed])
    null_z = []
    for _ in range(_NULL_FILLS):
        got = FillDetail(0, 0, *score(_scrambled(src, dst, rng)))
        null_z.append(got.z if got.z is not None else 0.0)  # not scored: not applied, no gain
    detail = replace(detail, null_z=tuple(null_z))
    if not detail.passes:
        return None, FillOutcome.NOT_BETTER, detail
    # Where the kept fill does harm, it is held at zero: those matches become pins, and the
    # fill is refitted once (kept as it was when fewer than 4 matches would remain, or the guard
    # refuses the refit).
    harmful = _harmful_matches(kept, src, warp)
    if harmful.any() and (~harmful).sum() >= 4:
        held_at = np.vstack([pins_A, src[harmful] * pxf])
        refit_with = partial(
            _fit_fill, src[~harmful], dst[~harmful], pxf, held_at, rho, cfg.omega_max
        )
        held_too = np.r_[held, np.zeros(int(harmful.sum()), bool)]
        refit = refit_with(held_too)
        if refit is not None and refit.accepted:
            refit, held_too = _hold_far_joins(
                refit_with, refit, held_at, n_pairs, pin_radius_A, held_too
            )
            warp, held = refit, held_too[: len(pins_A)]
            detail = replace(detail, pinned=int(harmful.sum()), held=int(held[:n_pairs].sum()))
    if n_pairs:
        detail = replace(detail, pull_left=float(_join_pull(warp, pins_A, n_pairs).max()))
    return warp, FillOutcome.FILLED, detail


def _join_pins(top, bottom, rel: Pose, joins) -> np.ndarray:
    """Both ends of every join ``(reference id, moving id)`` (Å, the lower section's frame):
    the top-face end as it is, the bottom-face end posed by ``rel``. A pair whose ends are not
    both at the faces is skipped."""
    rows_t = {int(i): r for r, i in enumerate(top.ids)}
    rows_b = {int(i): r for r, i in enumerate(bottom.ids)}
    found = [
        (rows_t[int(a)], rows_b[int(b)])
        for a, b, *_ in joins
        if int(a) in rows_t and int(b) in rows_b
    ]
    if not found:
        return np.empty((0, 2))
    t, b = (np.array(x, dtype=np.intp) for x in zip(*found, strict=True))
    return np.vstack([top.xy[t], apply_pose(rel, bottom.xy[b])])


def image_residual_warps(
    dataset: Dataset,
    poses: Sequence[Pose],
    mt_warps: Sequence | None = None,
    *,
    method: str = "ncc",
    n_slices: int | None = None,
    proj_downscale: int | None = None,
    grid: int = 16,
    half: int | None = None,
    search: int | None = None,
    min_peakiness: float = 4.0,
    mask_radius_px: int | None = None,
    omega_max: float = 0.3,
    disagreement_threshold: float | None = 3.0,
    joins: Sequence[Sequence[tuple[int, int]]] | None = None,
    faces: Sequence | None = None,
    workers: int = 1,
    progress=None,
    pool: CutPool | None = None,
    join_fit: Sequence[dict | None] | None = None,
) -> FillResult:
    """
    Per-interface image-fill warps (length ``n-1``), in each section-k Å frame.

    ``n_slices``, ``proj_downscale``, ``half``, ``search`` and ``mask_radius_px`` left as
    ``None`` follow the stack's pixel size (:func:`fill_settings`); a value given is used.

    The moving bottom face of section ``k+1`` is resampled into section ``k``'s
    frame under the rigid pose + MT warp, then masked block-matched (``method`` —
    see :func:`.match.block_match`) to section ``k``'s top face over the MT-free
    region. A match that is a peak on the edge of the search region or disagrees with the
    matches around it (:func:`.match.disagreeing_matches`) is dropped: a few false matches can
    pull a smooth fit far from the rest. The other shifts, with both ends of every chained join
    pinned to zero (``joins``), are fit to a guarded TPS whose length scale is the spacing of
    the matches. The fit is kept only when it improves the faces where it was not fitted by
    more than its own noise and more than fills fitted to scrambled matches at the same cut
    (:func:`_held_out_scorer`, :attr:`FillDetail.passes`); otherwise the outcome is "not shown to
    help". Too few matches (fewer
    than 4), or a face smaller than one window plus its search on both sides (``2 * (half +
    search)`` face pixels: a small field of view at fine pixels) → an identity warp that is
    not accepted.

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
    :param workers: processes that fill the interfaces side by side (see
        :func:`.parallel.cut_pool`). An interface filled in this process (one worker, or a
        single interface) matches its cells with as many threads as the pool has processes.
    :param progress: optional ``(message, fraction)`` callback fired as an interface is
        finished.
    :param pool: a pool already open (it overrides ``workers``, for the threads too), shared
        with the stitch.
    :param omega_max: vorticity bound for the guarded fit (same softness knob).
    :param disagreement_threshold: score above which a match disagrees with its neighbours;
        ``None`` turns the test off.
    :param joins: per interface, the ``(reference id, moving id)`` of its chained joins
        (extra items, such as a cost, are ignored; empty at a cut that is not chained). The
        fill is held at zero at both ends of each, so the export keeps the pair joined (exactly
        on the guard's first rung, and on every rung for a pair the fill would pull apart by
        more than ``join_fit`` allows; see the module notes); a pair whose ends the fill does
        not find at the faces is skipped. ``None`` holds the fill at zero at every microtubule
        end of both faces.
    :param faces: the faces already read by :func:`read_faces` with the same ``n_slices`` and
        ``proj_downscale``; ``None`` reads them here.
    :param join_fit: per interface, what the join decision fitted there (``offset_sd``, the
        scale of a right join's offset; ``None`` or an empty dict where it fitted nothing): a
        joined pair the fill would pull apart by more than right joins are found apart
        (:func:`_pin_radius`) is held exactly at both ends on every rung. ``None``: no pair is
        held beyond the first rung.
    :return: a :class:`FillResult`: one ``GuardedWarp`` per interface (accepted only where
        the interface was filled), the settings used, what happened at each interface and what
        each measured.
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
    if joins is not None and len(joins) != n - 1:
        raise ValueError(f"joins has {len(joins)} entries; the stack has {n - 1} cuts")
    if join_fit is not None and len(join_fit) != n - 1:
        raise ValueError(f"join_fit has {len(join_fit)} entries; the stack has {n - 1} cuts")
    if faces is None:
        faces = _faces(dataset, st.n_slices, st.proj_downscale)
    # The faces are read once; each task gets its cut's two faces, its relative pose,
    # its microtubule warp and the microtubule ends at the two faces.
    cuts, tasks, radii = [], [], []
    for k in range(n - 1):
        fixed, _, pxf = faces[k]
        _, moving, _ = faces[k + 1]
        if fixed is None or moving is None:
            continue
        cuts.append(k)
        rel = compose_poses(invert_pose(poses[k]), poses[k + 1])  # k+1 -> k (Å)
        top = face_endpoints(dataset.sections[k].coords, "top")
        bottom = face_endpoints(dataset.sections[k + 1].coords, "bottom")
        tasks.append(
            [
                fixed,
                moving,
                pxf,
                rel,
                mt_warps[k] if mt_warps is not None else None,
                top.xy,
                bottom.xy,
                None if joins is None else _join_pins(top, bottom, rel, joins[k]),
                k,
            ]
        )
        radii.append(None if joins is None or join_fit is None else _pin_radius(join_fit[k]))
    with nullcontext(pool) if pool is not None else cut_pool(workers) as pool:
        in_workers = pool.workers > 1 and len(tasks) > 1
        cfg = _FillCut(
            st,
            method,
            min_peakiness,
            omega_max,
            disagreement_threshold,
            1 if in_workers else pool.workers,
        )
        finished: list[int] = []

        def done(i: int) -> None:
            finished.append(i)
            if progress is not None:
                k = cuts[i]
                progress(f"image-fill {dataset.interface_label(k)}", len(finished) / len(tasks))

        filled = pool.map(
            _fill_cut,
            [(*t, cfg, r) for t, r in zip(tasks, radii, strict=True)],
            labels=[dataset.interface_label(k) for k in cuts],
            done=done,
        )
    spread = NullSpread.pooled([d.null_z for _, _, d in filled if d is not None and d.null_z])

    # No fill: an identity warp that is not accepted, so nothing counts or applies it.
    no_fill = replace(fit_guarded_warp(np.empty((0, 2)), np.empty((0, 2))), accepted=False)
    warps: list[GuardedWarp] = [no_fill] * (n - 1)
    outcomes: list[FillOutcome] = [FillOutcome.NO_FACES] * (n - 1)
    details: list[FillDetail | None] = [None] * (n - 1)
    small = []  # (face height, width, face pixel size) of interfaces too small for the window
    for k, (warp, outcome, detail) in zip(cuts, filled, strict=True):
        warps[k] = warp if warp is not None else no_fill
        outcomes[k] = outcome
        details[k] = detail
        if outcome is FillOutcome.FACE_TOO_SMALL:
            small.append((*faces[k][0].shape, faces[k][2]))
    need = 2 * (st.half + st.search)  # face pixels a window and its search need on a side
    note = None
    if small:
        h, w, pxf = small[0]
        note = (
            f"faces of {w} x {h} pixels ({w * pxf / 1e4:.2f} x {h * pxf / 1e4:.2f} µm) are "
            f"smaller than one window plus its search on both sides ({need} pixels, "
            f"{need * pxf / 1e4:.2f} µm): {len(small)} interface(s) not filled"
        )
    return FillResult(
        warps=warps,
        settings=st,
        outcomes=outcomes,
        note=note,
        details=details,
        spread=spread,
    )
