"""
Sections stored with the other contrast.

The tomograms of a stack are stored with dense matter dark, as a rule. A section written the
other way round (dense matter bright: inverted by some processing step) looks like another
image to the image step, which then finds no rotation (on the demo stack, a cut 176° off
that still joined). This step finds such a section before the image step and reads it
flipped.

The evidence is the grey values of the faces the image step reads anyway. A face's histogram
has a long tail on the dense side: a dark tail (negative asymmetry) where dense is dark. Over
the four test stacks and the four shared cases (109 sections, 218 faces) 210 faces have a dark
tail (asymmetry -0.37 to -0.16) and the other 8 are too uniform to lean either way; none has a
bright one, which the demo's inverted section has (+0.14). It depends on no microtubule
profile, which a flattened microtubule changes.

1. Each face's asymmetry: ``(q99 + q01 - 2 q50) / (q99 - q01)`` of its nonzero values (0 is
   no data). A section whose faces all lean one way has that sign.
2. The sign more sections have is the stack's (a tie: dense dark). A section with the other
   sign is a suspect.
3. A suspect (or a run of them, side by side) is flipped only when the image step's own
   evidence agrees: at its cuts with the other sections the rotation sweep finds more support
   with it flipped than as stored. A suspect the images do not confirm is read as stored.

Flipping reads each value ``v`` as ``c - v``, which undoes an inversion made the same way
exactly: no value is lost or clipped, and padding that was 0 before the inversion is 0 again.
``c`` is one of the constants files are inverted with (:data:`MIRRORS`: 0, a negation; the
largest value of a bit depth, 255 for 8 bits, 4095 for 12; for an integer type its own
``min + max``) that the type holds exactly, not below the largest value on the section's faces
unless it is 0, and of those the one that puts the median grey value of the section's faces
nearest the other sections'. (A value inside the section above ``c``, which its faces do not
show, is clipped in an integer type.) So 12-bit
values in a 16-bit file, inverted as ``4095 - v``, come back at their own level, not near
white. Every value is mirrored, 0 too: inverting a file turned its brightest voxels into 0, so
a 0 there is data, not the "no data" 0 the image steps leave out elsewhere (padding added after
the inversion reads bright).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pandorica.stitch import geometry as geo

__all__ = [
    "MIRRORS",
    "ContrastReport",
    "InvertedVolume",
    "check_contrast",
    "face_asymmetry",
    "flip_values",
    "mirror_constant",
]

_MAX_VALUES = 1_000_000  # values a face's quantiles are taken from (a fixed stride past it)
# The constants files are inverted with: 0 (a negation) and the largest value of each bit depth
# (1 for data scaled to 0-1; 255, 1023, 4095, 16383, 32767, 65535 for 8 to 16 bits).
MIRRORS = (0, 1, 255, 1023, 4095, 16383, 32767, 65535)


def _face_values(slab) -> tuple[np.ndarray, float] | None:
    """``(q01, q50, q99)`` of a face's grey values and their largest, leaving out values that
    are 0 or not finite (no data); ``None`` with fewer than 100 values."""
    v = np.asarray(slab).ravel()
    v = v[np.isfinite(v) & (v != 0)] if np.issubdtype(v.dtype, np.floating) else v[v != 0]
    if v.size < 100:
        return None
    largest = float(v.max())
    if v.size > _MAX_VALUES:
        v = v[:: v.size // _MAX_VALUES]
    return np.quantile(v.astype(np.float64), (0.01, 0.5, 0.99)), largest


def _asymmetry(q) -> float | None:
    if q is None or not q[2] > q[0]:
        return None
    q01, q50, q99 = q
    return float((q99 + q01 - 2.0 * q50) / (q99 - q01))


def face_asymmetry(slab) -> float | None:
    """The tail asymmetry of a face's grey values, ``(q99 + q01 - 2 q50) / (q99 - q01)``:
    negative when the long tail is dark. Values that are 0 or not finite (no data) are left
    out; ``None`` with fewer than 100 values or a flat face."""
    values = _face_values(slab)
    return None if values is None else _asymmetry(values[0])


def mirror_constant(dtype, largest: float, level: float) -> float:
    """The ``c`` a section is flipped with, ``v -> c - v`` (module docstring): of
    :data:`MIRRORS` (and an integer type's ``min + max``) that the type holds exactly, at least
    the section's ``largest`` value unless 0 or the type's own, the one nearest ``level`` (the
    ``c`` that would put the section's median grey value at the other sections')."""
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        own = int(info.min) + int(info.max)
        cands = [c for c in MIRRORS if info.min <= c <= info.max and (c >= largest or c == 0)]
        cands = [c for c in cands if c or info.min < 0] + [own]
    else:  # half precision holds 0 to 1023 exactly, not 4095 and up
        with np.errstate(over="ignore"):  # a mirror too large for the type reads as inf: refused
            cands = [c for c in MIRRORS if float(dtype.type(c)) == c and (c >= largest or c == 0)]
    return float(min(cands, key=lambda c: (abs(c - level), c)))


def flip_values(a, pivot: float) -> np.ndarray:
    """``a`` with its contrast mirrored, read as ``pivot - a`` in its own type (integers rounded,
    integers and half precision kept in the type's range). A volume is flipped one slice at a
    time, so no copy wider than one slice is made."""
    a = np.asarray(a)
    if a.ndim == 3:
        out = np.empty_like(a)
        for i in range(len(a)):
            out[i] = flip_values(a[i], pivot)
        return out
    if np.issubdtype(a.dtype, np.integer):
        info = np.iinfo(a.dtype)
        flipped = np.rint(pivot - a.astype(np.float64))
        return np.clip(flipped, info.min, info.max).astype(a.dtype)
    if a.dtype == np.float16:  # exact in single precision, then kept finite
        top = float(np.finfo(np.float16).max)
        return np.clip(np.float32(pivot) - a.astype(np.float32), -top, top).astype(np.float16)
    return (pivot - a).astype(a.dtype, copy=False)


class InvertedVolume:
    """A lazy ``[Z, Y, X]`` volume read with its contrast mirrored about ``pivot``
    (:func:`flip_values`); anything else is the reader's."""

    def __init__(self, inner, pivot: float):
        self._inner = inner
        self._pivot = float(pivot)

    def __getattr__(self, name):
        if name == "_inner" or "_inner" not in self.__dict__:
            raise AttributeError(name)
        found = getattr(self._inner, name)
        if name == "crop":  # the reader's box, flipped too (a reader without one has none here)

            def crop(lo_zyx, hi_zyx):
                block, lo = found(lo_zyx, hi_zyx)
                return flip_values(block, self._pivot), lo

            return crop
        return found

    def __len__(self) -> int:
        return len(self._inner)

    def __repr__(self) -> str:
        return f"InvertedVolume({self._inner!r}, {self._pivot:g})"

    def __array__(self, dtype=None, copy=None):
        arr = self[:]
        return arr if dtype is None else arr.astype(dtype, copy=False)

    def __getitem__(self, key):
        return flip_values(self._inner[key], self._pivot)


@dataclass
class ContrastReport:
    """What :func:`check_contrast` found."""

    asymmetry: list[list[float | None]]  # each section's faces read (bottom, top), in order
    reference: int  # -1: dense dark (the rule), +1: dense bright
    tie: bool = False  # as many sections of each sign: the rule (dense dark) decided
    suspects: list[int] = field(default_factory=list)
    flipped: list[int] = field(default_factory=list)
    pivots: dict[int, float] = field(default_factory=dict)  # flipped section -> its c
    # (first, last) section of each run of suspects -> (support as stored, support flipped)
    support: dict[tuple[int, int], tuple[float, float]] = field(default_factory=dict)

    def lines(self, names: list[str]) -> list[str]:
        """Log lines: one for the stack, one for each run of suspects."""
        n = len(self.asymmetry)
        dense = "dark" if self.reference < 0 else "bright"
        out = []
        if not self.suspects:
            out.append(f"contrast: dense parts {dense} in all {n} sections")
        for (a, b), (stored, flipped) in self.support.items():
            run = names[a] if a == b else f"{names[a]} to {names[b]}"
            kept = a in self.flipped
            others = "as many sections the other way; the rule:" if self.tie else "most sections"
            c = self.pivots.get(a, 0.0)
            mirror = f"v -> {c:g} - v" if c else "v -> -v"
            out.append(
                f"contrast: {run} has dense parts {'bright' if self.reference < 0 else 'dark'} "
                f"({others} {dense}); the images agree {'better' if kept else 'no better'} "
                f"flipped (support {stored:.0f} as stored, {flipped:.0f} flipped): "
                + (f"read flipped, {mirror}" if kept else "read as stored")
            )
        return out


def _sign(values: list[float | None]) -> int:
    seen = [v for v in values if v is not None]
    if seen and all(v > 0 for v in seen):
        return 1
    if seen and all(v < 0 for v in seen):
        return -1
    return 0


def _runs(ks: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for k in sorted(ks):
        if out and k == out[-1][1] + 1:
            out[-1] = (out[-1][0], k)
        else:
            out.append((k, k))
    return out


def check_contrast(
    dataset,
    *,
    load_downscale: int = 2,
    n_slices: int = 10,
    metric: str = "ncc",
    match_search: int | None = None,
    workers: int = 1,
) -> ContrastReport | None:
    """
    Find the sections stored with the other contrast and read them flipped (module
    docstring). Reads the faces :func:`~pandorica.stitch.image_pose.image_only_poses` reads
    with its defaults (``load_downscale``, ``n_slices``): the top of each section but the
    last and the bottom of each but the first. A flipped section's
    :attr:`~pandorica.stitch.dataset.Section.contrast_pivot` is set (an in-memory volume is
    replaced by its flipped copy). Each face is read once, and the faces at a suspect's cuts
    once more.

    :return: the report; ``None`` with fewer than two sections or a section without a volume.
    """
    from pandorica.stitch.image_pose import MATCH_GRID, _agree_rotation, match_settings

    sections = dataset.sections
    n = len(sections)
    if n < 2 or not all(s.has_volume() for s in sections):
        return None
    ns = max(1, n_slices // max(load_downscale, 1))

    def slab(k: int, face: str):
        vol = sections[k].open_volume(downscale=load_downscale)
        return geo.face_slab(vol, face, ns)

    asym: list[list[float | None]] = []
    level: list[list[float]] = []  # each section's faces' median grey values
    largest: list[float] = []  # each section's largest value on its faces
    dtypes: list = []
    for k in range(n):
        faces = [face for face, used in (("bottom", k > 0), ("top", k < n - 1)) if used]
        slabs = [slab(k, face) for face in faces]
        values = [_face_values(a) for a in slabs]
        asym.append([None if v is None else _asymmetry(v[0]) for v in values])
        level.append([float(v[0][1]) for v in values if v is not None])
        largest.append(max((v[1] for v in values if v is not None), default=0.0))
        dtypes.append(slabs[0].dtype)
    signs = [_sign(v) for v in asym]
    reference = 1 if signs.count(1) > signs.count(-1) else -1
    report = ContrastReport(asym, reference, tie=signs.count(1) == signs.count(-1))
    report.suspects = [k for k, sg in enumerate(signs) if sg == -reference]
    # a suspect has the other sign, so the stack's sign has at least one section with values
    others = [m for k in range(n) if k not in report.suspects for m in level[k]]

    def pivot(k: int) -> float:
        level_c = float(np.median(others)) + float(np.median(level[k]))
        return mirror_constant(dtypes[k], largest[k], level_c)

    for a, b in _runs(report.suspects):
        stored = flipped = 0.0
        cuts = ([(a - 1, a, "moving")] if a > 0 else []) + (
            [(b, b + 1, "fixed")] if b < n - 1 else []
        )
        for k, k1, side in cuts:
            top, bottom = slab(k, "top"), slab(k1, "bottom")
            fixed = np.asarray(top.max(axis=0), np.float32)
            moving = np.asarray(bottom.max(axis=0), np.float32)
            if side == "fixed":
                fixed_f, moving_f = flip_values(top, pivot(k)).max(axis=0), moving
            else:
                fixed_f, moving_f = fixed, flip_values(bottom, pivot(k1)).max(axis=0)
            mk = match_settings(fixed.shape, metric, MATCH_GRID, match_search, workers)
            center = np.array([moving.shape[1] / 2.0, moving.shape[0] / 2.0])
            stored += _agree_rotation(fixed, moving, center, mk=mk)[0]["support"]
            flipped += _agree_rotation(
                np.asarray(fixed_f, np.float32), np.asarray(moving_f, np.float32), center, mk=mk
            )[0]["support"]
        report.support[(a, b)] = (stored, flipped)
        if flipped > stored:
            report.flipped += list(range(a, b + 1))
    for k in report.flipped:
        s = sections[k]
        s.contrast_pivot = report.pivots[k] = pivot(k)
        vol = s._volume
        if vol is not None and vol.flags.writeable:  # in place, a slice at a time: no copy
            for i in range(len(vol)):
                vol[i] = flip_values(vol[i], s.contrast_pivot)
        elif vol is not None:
            s._volume = flip_values(vol, s.contrast_pivot)
    return report
