# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Serial-section dataset model for the stitcher.

A *dataset* is a folder of serial sections, each with an Amira image ``.am``
and a matching ``*_spatialGraph.am`` (microtubules). Format-level discovery
and pairing live in :mod:`pandorica.io.amira`
(:func:`pandorica.io.amira.sort_tomogram_files`); this module wraps the
discovered pairs into the stitcher-domain :class:`Section` / :class:`Dataset`
data model, eagerly loading the small spatial graphs and leaving the
multi-GB volumes lazy.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from os import listdir
from os.path import basename, isdir, isfile, join, splitext
from typing import Any

import numpy as np

from pandorica.io.amira import sort_tomogram_files

# Shown when a folder has files but none can be paired into stitchable sections.
# Kept short (≤ a few lines) so it renders cleanly inside the PANDORICA log header.
_EXPECTED_LAYOUT = (
    "Expected per section — rename so the image and its graph pair:\n"
    "  <name>_sec01.am | .mrc | .rec | .tif | .tiff   image  (Amira: defines 'Lattice')\n"
    "  <name>_sec01_spatialGraph.am | .mod           graph  (Amira spatial graph or IMOD model)\n"
    "The graph name must contain the image name; add a 'secNN' index."
)
_KNOWN_EXTS = (".am", ".mrc", ".rec", ".tif", ".tiff", ".mod")
_NO_LOAD_OPTIONS = {"pixel_size": None, "force_pixel_size": None, "imod_objects": None}
_MIXED_FORMATS = (
    "the stack mixes Amira volumes with MRC or TIFF volumes; convert them to one format (the "
    "output format follows the input)"
)


def _raise_no_sections(folder: str, load_errors: list[str] | None = None) -> None:
    """Raise a friendly, actionable error explaining why no sections were found."""
    if not isdir(folder):
        raise FileNotFoundError(f"Dataset folder does not exist: {folder!r}")

    all_files = [f for f in listdir(folder) if isfile(join(folder, f))]
    known = [f for f in all_files if f.lower().endswith(_KNOWN_EXTS)]

    lines = ["No stitchable sections found in this folder:", f"  {folder}", ""]
    if not all_files:
        lines.append("The folder is empty.")
    elif not known:
        lines.append(
            f"Found {len(all_files)} file(s) but no volumes (.am, .mrc, .rec, .tif, .tiff) "
            "or graphs (.am, .mod)."
        )
    else:
        lines.append(f"Found {len(known)} volume or graph file(s), but none define an image")
        lines.append("'Lattice', so nothing could be paired into sections.")
        if load_errors:
            lines.append("(Some '.am' files also failed to parse as graphs.)")
    lines.append("")
    lines.append(_EXPECTED_LAYOUT)
    raise FileNotFoundError("\n".join(lines))


def _stem(path: str | None, index: int) -> str:
    """Filename stem without the ``_spatialGraph`` suffix (``sectionNN`` if no path)."""
    if path is None:
        return f"section{index:02d}"
    stem = splitext(basename(path))[0]
    if stem.endswith("_spatialGraph"):
        stem = stem[: -len("_spatialGraph")]
    return stem


def _common_prefix(strings: list[str]) -> str:
    """Longest common leading text of ``strings``, character by character (what
    ``os.path.commonprefix`` did; it is deprecated from Python 3.15)."""
    if not strings:
        return ""
    lo, hi = min(strings), max(strings)
    n = 0
    while n < min(len(lo), len(hi)) and lo[n] == hi[n]:
        n += 1
    return lo[:n]


def _derive_names(stems: list[str]) -> list[str]:
    """
    Compact, **unique** per-section labels from their filename stems.

    Prefers a ``secNN`` token when every section has one (e.g. ``sec09``); otherwise
    strips the longest common prefix + suffix so only the distinguishing part
    remains (e.g. ``…_metaphase02_4`` → ``4``). Falls back to index-suffixing if
    anything still collides — so interface labels (and ``coarse_gt.json`` keys) are
    never ambiguous.
    """
    secs = [re.search(r"sec\d+", s, re.IGNORECASE) for s in stems]
    if stems and all(secs):
        names = [m.group() for m in secs]
    elif len(stems) > 1:
        pre = _common_prefix(stems)
        suf = _common_prefix([s[::-1] for s in stems])[::-1]
        names = []
        for s in stems:
            end = len(s) - len(suf)
            core = s[len(pre) : end] if len(pre) < end else s
            names.append(core.strip("._- ") or s)
    else:
        names = list(stems)

    seen: dict = {}
    out: list[str] = []
    for i, n in enumerate(names):
        n = n or f"section{i:02d}"
        if n in seen:
            n = f"{n}_{i}"
        seen[n] = True
        out.append(n)
    return out


@dataclass
class Section:
    """One serial section: its graph (eager) and volume (lazy)."""

    name: str
    index: int
    image_path: str | None
    coord_path: str | None
    coords: np.ndarray  # [N, 4] [id, x, y, z] in physical units (Å), or empty
    pixel_size: float = 1.0  # reliable only after the volume header is read
    # (x, y, z) Å position of the volume's voxel (0, 0, 0) in the graph's frame (the
    # BoundingBox origin); set when the volume is read.
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3), repr=False)
    # "amira" | "mrc" | "tiff" for the volume, "amira" | "imod" for the graph; set on loading.
    volume_format: str | None = None
    graph_format: str | None = None
    # Full-resolution pixel size (Å) resolved on loading for MRC, TIFF and IMOD sections
    # (from --pixel-size or a header), and for every section under --force-pixel-size; None
    # keeps the volume header's, as for Amira.
    pixel_size_full: float | None = None
    # Where pixel_size_full came from: "header", "--pixel-size", "model" or
    # "--force-pixel-size", or how the volume was resampled to it; set on loading.
    pixel_size_source: str | None = None
    # ((x, y, z) Å of the file's voxels, (x, y, z) axes resampled) when the volume is read on
    # cubes of the stack's pixel size (pixel_size_full; see _harmonise_voxels); None reads it
    # as it is.
    resample: tuple[tuple[float, float, float], tuple[bool, bool, bool]] | None = None
    # When the volume is stored with the other contrast: each value v is read as
    # contrast_pivot - v (pandorica.stitch.contrast.flip_values); None reads it as stored.
    contrast_pivot: float | None = None
    _volume: np.ndarray | None = field(default=None, repr=False)
    # The track clean-up at the start of a stitch (--refine-tracks; see
    # pandorica.stitch.refine.start.refine_sections). All None when it did not run on this
    # section. refine_flags and refine_piece are row-aligned with coords: the flags (1 moved
    # by jerk smoothing, 2 one of the two points of a join inside the section) and the
    # original Amira edge index each row came from.
    refine_flags: np.ndarray | None = field(default=None, repr=False)
    refine_piece: np.ndarray | None = field(default=None, repr=False)
    # (id, end) of a merged piece -> (original id, original end); end 0 is the piece's first
    # row in coords, 1 its last. Pieces that were not merged have no entry.
    refine_origin: dict[tuple[int, int], tuple[int, int]] | None = field(default=None, repr=False)
    # The removed pieces: (original id, points [n, 3] in the section frame, reason), the
    # reason 1 an exact copy, 2 very short, 3 lying on a longer piece of the section.
    refine_removed: list[tuple[int, np.ndarray, int]] | None = field(default=None, repr=False)
    # What loading cut from the graph because it lay outside the volume (see
    # :func:`clip_to_volume`); None when nothing did, or with no volume.
    outside_volume: "OutsideCut | None" = field(default=None, repr=False)

    def describe(self) -> str:
        """One line for the log: formats, pixel size and where it came from."""
        vol = f"{self.volume_format} volume" if self.volume_format else "no volume"
        graph = f"{self.graph_format} graph" if self.graph_format else "no graph"
        px, src = self.pixel_size_full, self.pixel_size_source
        if px is None and self.volume_format == "amira":
            from pandorica.io.volume import open_volume_file

            px, src = open_volume_file(self.image_path).pixel_size, "Amira header"
        if px is None:
            return f"{vol}, {graph}, coordinates in Å"
        return f"{vol}, {graph}, {px:g} Å pixels ({src})"

    @property
    def n_mts(self) -> int:
        return int(self.coords[:, 0].max()) + 1 if len(self.coords) else 0

    def has_volume(self) -> bool:
        return self.image_path is not None

    def load_volume(self, downscale: int = 1, force: bool = False) -> np.ndarray:
        """
        Load (and cache) this section's ``[Z, Y, X]`` volume, optionally downsampled.

        ``downscale`` decimates all three axes by that integer step (cheap, lossy)
        — use it to preview/export a multi-GB stack quickly. The pixel size and origin are
        set as :meth:`open_volume` sets them.
        """
        if self.image_path is None:
            raise ValueError(f"section {self.name!r} has no image volume")
        if self._volume is not None and not force:
            return self._volume
        self._volume = np.asarray(self._open(downscale))
        return self._volume

    def open_volume(self, downscale: int = 1):
        """
        This section's ``[Z, Y, X]`` volume for slab-wise reading, optionally downsampled.

        Returns the loaded array when one is cached (in-memory sections, or after
        :meth:`load_volume`), unchanged. Otherwise returns the lazy volume of the file's type
        (Amira, MRC or TIFF; see :func:`pandorica.io.volume.open_volume_file`), which reads
        only the slices asked for. Sets :attr:`pixel_size` (the full-resolution pixel size
        × ``downscale``) and :attr:`origin` (Amira: the BoundingBox corner; MRC and TIFF: 0,
        the index frame).

        :raises ValueError: an MRC or TIFF volume with no calibration and no
            :attr:`pixel_size_full` (pass ``--pixel-size``).
        """
        if self.image_path is None:
            raise ValueError(f"section {self.name!r} has no image volume")
        if self._volume is not None:
            return self._volume
        return self._open(downscale)

    def _open(self, downscale: int):
        from pandorica.io.volume import open_volume_file

        vol = open_volume_file(self.image_path, downscale=downscale)
        self.origin = np.asarray(vol.origin, dtype=float)
        # the flip first: it undoes an inversion of the values the file stores, exactly, so the
        # resampling then interpolates the true values
        if self.contrast_pivot is not None:
            from pandorica.stitch.contrast import InvertedVolume

            vol = InvertedVolume(vol, self.contrast_pivot)
        if self.resample is not None:
            from pandorica.io.resample import ResampledVolume

            spacing, axes = self.resample
            vol = ResampledVolume(vol, spacing, self.pixel_size_full, axes)
        px = self.pixel_size_full or vol.pixel_size
        if px:
            self.pixel_size = float(px) * downscale
        elif vol.format != "amira":
            raise ValueError(
                f"{basename(self.image_path)}: no pixel size in the file; pass --pixel-size (Å)"
            )
        return vol

    def drop_volume(self) -> None:
        self._volume = None


@dataclass
class Dataset:
    """An ordered stack of :class:`Section`."""

    folder: str
    sections: list[Section]
    # Messages for the log from loading (reader warnings, ignored options, unpaired files).
    notes: list[str] = field(default_factory=list)
    # Messages from loading the run lists as warnings: things the user should check.
    warnings: list[str] = field(default_factory=list)
    # The loading options (load_dataset's pixel_size, force_pixel_size, imod_objects), kept in
    # stitch_record.json so `pandorica score` reloads the stack the same way.
    load_options: dict[str, Any] = field(default_factory=lambda: dict(_NO_LOAD_OPTIONS))
    # Graph files that could not be read, as "<file>: <error>"; their sections have no graph.
    load_errors: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.sections)

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.sections]

    def coords_list(self) -> list[np.ndarray]:
        return [s.coords for s in self.sections]

    def interface_label(self, k: int) -> str:
        return f"{self.sections[k].name}->{self.sections[k + 1].name}"


def _graph_format(path: str) -> str:
    ext = splitext(path)[1].lower()
    return "imod" if ext == ".mod" else "amira"


def _note_replaced(notes: list[str], name: str, what: str, own: float | None, force: float) -> None:
    """Note a file's own pixel size that --force-pixel-size replaces (when it differs)."""
    if own is not None and abs(own - force) > 0.01 * own:
        notes.append(f"{name}: {what} {own:g} Å replaced by --force-pixel-size {force:g} Å")


def _open_header(
    img: str,
    pixel_size: float | None,
    notes: list[str],
    force_pixel_size: float | None = None,
):
    """Open an MRC or TIFF volume's header; return it and its resolved pixel size (Å):
    ``force_pixel_size`` when given, else the header's or ``pixel_size``."""
    import warnings

    from pandorica.io.volume import open_volume_file

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vol = open_volume_file(img)
    notes.extend(str(w.message) for w in caught)
    own = vol.pixel_size
    name = basename(img)
    if force_pixel_size is not None:
        _note_replaced(notes, name, "header", own, force_pixel_size)
        return vol, float(force_pixel_size)
    if pixel_size is not None:
        if own is not None and abs(own - pixel_size) > 0.01 * own:
            raise ValueError(
                f"{name}: --pixel-size {pixel_size:g} Å differs from the file's own "
                f"{own:g} Å; leave the option out or correct the file"
            )
        return vol, float(pixel_size)
    if own is None:
        raise ValueError(
            f"{name}: no pixel size in the file (header {vol.spacing[0]:g} Å counts as none); "
            "pass --pixel-size (Å)"
        )
    return vol, float(own)


def _same_size(s: float, ref: float, n: int) -> bool:
    """Whether a voxel size ``s`` is ``ref`` for an axis of ``n`` voxels: the two put the
    axis's far end less than half a voxel of ``ref`` apart."""
    return abs(s - ref) * max(int(n) - 1, 1) < 0.5 * ref


def _voxel_text(spacing) -> str:
    sp = [float(v) for v in np.broadcast_to(np.asarray(spacing, dtype=float), (3,))]
    if sp[1] == sp[0] and sp[2] == sp[0]:
        return f"{sp[0]:g} Å"
    return f"{sp[0]:g} × {sp[1]:g} × {sp[2]:g} Å (x, y, z)"


def _voxel_spacing(vol, px, forced: bool, notes: list[str]) -> tuple[float, float, float] | None:
    """``(x, y, z)`` Å of one full-resolution voxel of a volume whose pixel size is ``px``:
    an MRC header's three spacings (scaled to ``px`` when ``--pixel-size`` replaced a close
    one; an axis the header leaves uncalibrated is taken as ``px``, with a note), an Amira
    BoundingBox's extent over each axis; cubes for a TIFF, an MRC without a calibration and
    under ``--force-pixel-size``. An axis within half a voxel of ``px`` at its far end counts as
    ``px`` (:func:`_same_size`). ``None`` without a volume or a pixel size."""
    from pandorica.io._raw import is_placeholder
    from pandorica.io.resample import full_dims

    if vol is None or not px:
        return None
    px = float(px)
    if forced:
        return (px, px, px)
    n = full_dims(vol)[::-1]  # x, y, z
    if vol.format == "mrc":
        sp = [float(v) for v in getattr(vol, "spacing", (px, px, px))]
        if is_placeholder(sp[0]):
            return (px, px, px)
        own = [px * v / sp[0] if not is_placeholder(v) else px for v in sp]
        bare = [axis for axis, v in zip("yz", sp[1:], strict=True) if is_placeholder(v)]
        if bare:
            notes.append(
                f"{basename(vol.path)}: the header gives no {' or '.join(bare)} spacing; "
                f"taken as x's ({px:g} Å)"
            )
    elif vol.format == "amira":
        lo = np.asarray(getattr(vol, "origin", (0.0, 0.0, 0.0)), dtype=float)
        hi = np.asarray(getattr(vol, "physical_size", lo), dtype=float)
        own = [  # rounded as the x pixel size is (:func:`pandorica.io.amira._pixel_size_A`)
            (
                round(float((hi[a] - lo[a]) / (n[a] - 1)), 3)
                if a and n[a] > 1 and hi[a] > lo[a]
                else px
            )
            for a in range(3)
        ]
    else:
        return (px, px, px)
    return tuple(px if _same_size(v, px, k) else v for v, k in zip(own, n, strict=True))


def common_pixel_size(sizes) -> tuple[float, int]:
    """The stack's pixel size: the one most volumes share (``sizes``: each volume's pixel size
    and its largest number of voxels along x or y), counting a size within half a voxel of it
    at the far end (:func:`_same_size`) as the same; on a tie the finest. Also how many
    volumes share it."""
    cands = sorted({float(p) for p, _ in sizes})
    count = {c: sum(_same_size(p, c, n) for p, n in sizes) for c in cands}
    best = max(cands, key=lambda c: (count[c], -c))
    return best, count[best]


def _harmonise_voxels(sections: list, grids: list, notes: list[str], warns: list[str]) -> None:
    """Put every volume of the stack on cubes of one pixel size (:func:`common_pixel_size`):
    a section whose voxels differ from it along an axis (by half a voxel or more at the
    axis's far end) is read resampled (:class:`~pandorica.io.resample.ResampledVolume`), its
    ``pixel_size_full`` the stack's, with a note. Graphs are in Å and stay as they are.
    A section whose own voxels are not cubes also gets a warning naming the axis that differs: a
    wrong spacing in a header stretches the section, so for z the warning sets its thickness
    beside its graph's. It names ``--force-pixel-size`` when only that axis is off the stack's
    size, else the header.

    :param grids: each section's ``((x, y, z) Å a voxel, (Z, Y, X) voxels)``, or ``None``.
    """
    have = [(s, g) for s, g in zip(sections, grids, strict=True) if g is not None]
    if not have:
        return
    pc, shared = common_pixel_size([(sp[0], max(dims[1:])) for _, (sp, dims) in have])
    for s, (sp, dims) in have:
        axes = tuple(not _same_size(v, pc, k) for v, k in zip(sp, dims[::-1], strict=True))
        if not any(axes):
            continue
        s.resample = (tuple(float(v) for v in sp), axes)
        src = s.pixel_size_source or ("Amira header" if s.volume_format == "amira" else None)
        s.pixel_size_source = f"resampled from {_voxel_text(sp)}" + (f", {src}" if src else "")
        s.pixel_size_full = pc
        name = basename(s.image_path)
        if axes[0] or axes[1]:
            if shared > 1:
                why = f"the pixel size of {shared} of the stack's {len(have)} volumes"
            elif len(have) > 1:
                why = "the finest of the stack's pixel sizes (no two volumes share one)"
            else:
                why = "its x spacing"
            notes.append(f"{name}: {_voxel_text(sp)} voxels read resampled to {pc:g} Å, {why}")
        odd = _odd_axes(sp, dims[::-1])
        if odd:  # its own voxels are not cubes
            nz = dims[0]
            thick = ""
            if odd == [2]:
                z = s.coords[:, 3] if len(s.coords) else np.empty(0)
                span = f"; its graph spans {np.ptp(z):.0f} Å in z" if len(z) else ""
                thick = (
                    f", so the section is {nz * sp[2]:.0f} Å thick "
                    f"({nz * sp[0]:.0f} Å with cubes){span}"
                )
            others_at_stack = not any(axes[a] for a in range(3) if a not in odd)
            fix = (
                f"run with --force-pixel-size {pc:g}"
                if len(odd) == 1 and others_at_stack
                else "correct it in the header"
            )
            which = " and ".join("xyz"[a] for a in odd)
            warns.append(
                f"{name}: voxels of {_voxel_text(sp)} (not cubes) read resampled to {pc:g} Å "
                f"cubes{thick}. If the header's {which} spacing is wrong, {fix}"
            )


def _odd_axes(spacing, n_xyz) -> list[int]:
    """The axes (0 x, 1 y, 2 z) whose voxel size matches neither other axis's
    (:func:`_same_size` over the longer axis): ``[]`` for cubes, one axis when the other two
    agree, all three when none do."""

    def same(a: int, b: int) -> bool:
        return _same_size(spacing[a], spacing[b], max(n_xyz[a], n_xyz[b]))

    return [a for a in range(3) if not any(same(a, b) for b in range(3) if b != a)]


def _origin_shift(idx: np.ndarray, vol, spacing) -> np.ndarray | None:
    """The volume's header origin (Å, either sign) when moving the graph by it makes every
    point fit the volume, else ``None``. Amira places an MRC at its header origin, so a graph
    traced there is offset by it from the index frame. ``spacing``: Å a voxel, x y z."""
    from pandorica.io.volume import points_outside

    origin = np.asarray(getattr(vol, "imod_origin", (0.0, 0.0, 0.0)), dtype=float)
    if not np.any(np.abs(origin) > 0.01 * spacing):
        return None
    for shift in (origin, -origin):
        n_out, n_beyond = points_outside(idx - shift / spacing, vol.dims)
        if n_out == 0 and n_beyond == 0:
            return shift
    return None


def _check_inside(coords: np.ndarray, vol, spacing, img: str, coord: str) -> None:
    """Stop when an Å graph does not lie in its volume's index frame (see
    :func:`pandorica.io.volume.points_outside`), naming the header origin when the graph
    fits once moved by it. Points just past the faces are cut by :func:`clip_to_volume`.
    ``spacing``: Å a voxel, x y z (:func:`_voxel_spacing`)."""
    from pandorica.io.volume import points_outside

    if not len(coords):
        return
    nz, ny, nx = vol.dims
    spacing = np.asarray(spacing, dtype=float)
    idx = coords[:, 1:4] / spacing
    n_out, n_beyond = points_outside(idx, vol.dims)
    shift = _origin_shift(idx, vol, spacing) if (n_out or n_beyond) else None
    if shift is not None:
        raise ValueError(
            f"{basename(coord)}: the graph fits {basename(img)} only when moved by the "
            f"volume's header origin ({', '.join(f'{v:g}' for v in shift)} Å in x, y, z); it "
            "was probably traced in Amira, which places an MRC volume at its header origin. "
            "Subtract the origin from the graph's points (in Amira: translate the graph by "
            "the negative origin and apply the transform) and save it again"
        )
    if n_out:
        hint = "the graph must be drawn in the volume's index frame"
        if np.any(spacing != spacing[0]):
            cube_out, _ = points_outside(coords[:, 1:4] / spacing[0], vol.dims)
            if not cube_out:  # the header's spacing differs between axes; cubes would fit
                hint = (
                    f"with cubes of {spacing[0]:g} Å it fits, so the header's spacing may be "
                    f"wrong: run with --force-pixel-size {spacing[0]:g}"
                )
        raise ValueError(
            f"{basename(coord)}: {n_out} of {len(coords)} points lie outside "
            f"{basename(img)} ({nx} x {ny} x {nz} voxels of {_voxel_text(spacing)}, placed from "
            f"0); {hint}"
        )


# A part of a microtubule that comes back into the volume after a stretch outside is joined
# back when it is longer than this share of the stack's overshoot strokes (the traced line past
# the face at cut ends, drawn where the tomogram has no data): one-sided, as the image rules'
# 1.645 (95%).
_REJOIN_QUANTILE = 0.95
# Fewer overshoot strokes than this: the longest one stands in for the quantile.
_REJOIN_MIN_STROKES = 20


@dataclass(frozen=True)
class OutsideCut:
    """What :func:`clip_to_volume` cut from one section's graph."""

    cut: int  # microtubules cut where their line crosses a face of the volume
    removed: int  # microtubules wholly outside, removed
    rejoined: int  # microtubules whose parts inside were joined back over a stretch outside
    dropped: int  # parts inside left out: too short after a stretch outside (only the longest kept)
    points: int  # points dropped, or moved onto a face (a stretch outside joined back)
    voxels: float  # the farthest point outside, in voxels of its axis past the volume's face
    rejoin_min: float  # Å: the shortest part joined back (see rejoin_length)
    unplaced: int = 0  # points without a position (not finite), dropped

    def note(self, graph: str) -> str:
        parts = []
        if self.cut:
            parts.append(
                f"{self.cut} microtubule{'s' if self.cut != 1 else ''} cut where they "
                "cross its faces"
            )
        if self.rejoined:
            parts.append(
                f"{self.rejoined} that left it and came back for at least "
                f"{self.rejoin_min:.0f} Å joined back along its face"
            )
        if self.dropped:
            parts.append(
                f"{self.dropped} part{'s' if self.dropped != 1 else ''} shorter than "
                f"{self.rejoin_min:.0f} Å after a stretch outside left out"
            )
        if self.removed:
            parts.append(f"{self.removed} wholly outside removed")
        out = []
        if self.points:
            out.append(
                f"{self.points} points lay outside the volume (up to {self.voxels:.1f} voxels "
                "past its faces), drawn where the tomogram has no data: " + "; ".join(parts)
            )
        if self.unplaced:
            out.append(f"{self.unplaced} points without a position (not a number) dropped")
        return f"{graph}: " + "; ".join(out)

    def as_dict(self) -> dict:
        return {
            "cut": self.cut,
            "removed": self.removed,
            "rejoined": self.rejoined,
            "dropped_parts": self.dropped,
            "points": self.points,
            "voxels_beyond": round(self.voxels, 2),
            "rejoin_min_A": round(self.rejoin_min, 1),
        } | ({"unplaced": self.unplaced} if self.unplaced else {})


def volume_box(vol, px) -> tuple[np.ndarray, np.ndarray]:
    """The volume's outer faces ``(lo, hi)`` in Å, x y z, in its graph's frame: half a voxel
    past the outermost voxel centres, the first of which sits at the volume's origin (Amira:
    the BoundingBox corner; MRC and TIFF: 0). ``px``: Å a voxel, one number or x y z."""
    from pandorica.io.resample import full_dims

    nz, ny, nx = full_dims(vol)
    origin = np.asarray(getattr(vol, "origin", (0.0, 0.0, 0.0)), dtype=float)
    if np.ndim(px):
        px = np.asarray(px, dtype=float)
    lo = origin - px / 2
    hi = origin + (np.array([nx, ny, nz], dtype=float) - 1) * px + px / 2
    return lo, hi


def _length(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def _lines(coords: np.ndarray, inside: np.ndarray):
    """Each microtubule in file order: ``(rows, inside[rows])``."""
    ids = coords[:, 0]
    order = np.argsort(ids, kind="stable")
    sid = ids[order]
    starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
    ends = np.r_[starts[1:], len(sid)]
    for k in np.argsort(order[starts], kind="stable"):
        rows = order[starts[k] : ends[k]]
        yield rows, inside[rows]


def _segment_inside(a: np.ndarray, b: np.ndarray, lo, hi) -> tuple[float, float] | None:
    """The part ``[t0, t1]`` of the segment ``a + t (b - a)``, ``0 <= t <= 1``, inside the box
    (Liang and Barsky), or ``None``."""
    t0, t1 = 0.0, 1.0
    d = b - a
    for k in range(3):
        if d[k] == 0.0:
            if a[k] < lo[k] or a[k] > hi[k]:
                return None
            continue
        ta, tb = (lo[k] - a[k]) / d[k], (hi[k] - a[k]) / d[k]
        t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
        if t0 > t1:
            return None
    return t0, t1


def _pieces(p: np.ndarray, lo, hi) -> list[list[float]]:
    """The stretches of a line (points ``p``) inside the box, as ``[start, stop]`` positions
    along it (point index plus the fraction of the next segment)."""
    if len(p) == 1:
        return [[0.0, 0.0]] if np.all((p[0] >= lo) & (p[0] <= hi)) else []
    out, cur = [], None
    for i in range(len(p) - 1):
        r = _segment_inside(p[i], p[i + 1], lo, hi)
        if r is None:
            if cur is not None:
                out.append(cur)
                cur = None
            continue
        s, e = i + r[0], i + r[1]
        if cur is not None and abs(cur[1] - s) < 1e-9:
            cur[1] = e
        else:
            if cur is not None:
                out.append(cur)
            cur = [s, e]
    if cur is not None:
        out.append(cur)
    return out


def _at(p: np.ndarray, s: float, lo, hi) -> np.ndarray:
    i = min(int(np.floor(s)), len(p) - 1)
    pt = p[i] if i == len(p) - 1 else p[i] + (s - i) * (p[i + 1] - p[i])
    return np.clip(pt, lo, hi)


def _span(p: np.ndarray, s: float, e: float, lo, hi) -> np.ndarray:
    """The line from position ``s`` to ``e``: its two ends and the points between, each put
    inside the box (a stretch outside between two pieces is laid on the face)."""
    mid = np.arange(int(np.floor(s)) + 1, int(np.ceil(e)))
    line = np.concatenate(
        [_at(p, s, lo, hi)[None, :], np.clip(p[mid], lo, hi), _at(p, e, lo, hi)[None, :]]
    )
    keep = np.r_[True, np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-6]
    return line[keep]


def overshoot_strokes(coords: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> list[float]:
    """The length (Å, along the line) of each microtubule's line past the face at a cut end:
    from where it crosses the face to its last point."""
    if not len(coords):
        return []
    xyz = coords[:, 1:4]
    inside = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    if inside.all():
        return []
    out = []
    for rows, ins in _lines(coords, inside):
        if ins.all():
            continue
        p = xyz[rows]
        pieces = _pieces(p, lo, hi)
        if not pieces:
            continue
        s, e = pieces[0][0], pieces[-1][1]
        if s > 0:
            i = int(np.floor(s))
            out.append(_length(np.r_[p[: i + 1], _at(p, s, -np.inf, np.inf)[None, :]]))
        if e < len(p) - 1:
            i = int(np.ceil(e))
            out.append(_length(np.r_[_at(p, e, -np.inf, np.inf)[None, :], p[i:]]))
    return out


def rejoin_length(strokes: Sequence[float]) -> float:
    """The shortest part of a microtubule joined back after a stretch outside its volume (Å):
    longer than the stack's overshoot strokes (:func:`overshoot_strokes`, pooled over its
    sections) at ``_REJOIN_QUANTILE``; the longest stroke when there are fewer than
    ``_REJOIN_MIN_STROKES``; 0 (every part joined back) with none."""
    if not len(strokes):
        return 0.0
    if len(strokes) < _REJOIN_MIN_STROKES:
        return float(max(strokes))
    return float(np.quantile(np.asarray(strokes, dtype=float), _REJOIN_QUANTILE))


def clip_to_volume(
    coords: np.ndarray, lo: np.ndarray, hi: np.ndarray, spacing, rejoin_min: float = 0.0
) -> tuple[np.ndarray, OutsideCut | None]:
    """
    Cut a graph to its volume: the tomogram has no data outside it, so anything drawn there
    is an artifact of the tracing.

    Each microtubule keeps the part of its line inside the box ``[lo, hi]`` (Å, x y z; see
    :func:`volume_box`), ending where the line crosses a face; one whose line never enters
    the box is removed. One that leaves the volume and comes back keeps its longest part
    inside, and a neighbouring part joins it, its stretch outside laid on the face, when that
    part is at least ``rejoin_min`` Å long (:func:`rejoin_length`); the first shorter one ends
    the microtubule, at the face, on its side. Ids are kept and the rows keep their order. A
    point without a position (not finite) is dropped on its own. A graph with every point
    inside is returned unchanged. ``spacing``: Å a voxel, one number or x y z, to say how far
    the farthest point lies past a face in voxels of that axis.

    :return: ``(coords, cut)``; ``cut`` is ``None`` when nothing lay outside.
    """
    if not len(coords):
        return coords, None
    placed = np.isfinite(coords[:, 1:4]).all(axis=1)
    n_unplaced = int(np.count_nonzero(~placed))
    if n_unplaced:
        coords = coords[placed]
    xyz = coords[:, 1:4]
    inside = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    if inside.all() and not n_unplaced:
        return coords, None
    sp = np.broadcast_to(np.asarray(spacing, dtype=float), (3,))
    past = np.maximum(lo - xyz, xyz - hi)[~inside] / sp  # voxels of each axis past its faces
    voxels = float(past.max()) if len(past) else 0.0
    n_cut = n_removed = n_rejoined = n_dropped = n_points = 0
    blocks = []
    for rows, ins in _lines(coords, inside):
        if ins.all():
            blocks.append(coords[rows])
            continue
        p = xyz[rows]
        pieces = _pieces(p, lo, hi)
        lengths = [_length(_span(p, s, e, lo, hi)) for s, e in pieces]
        if not pieces or max(lengths) == 0.0:
            n_removed += 1
            n_points += len(rows)
            continue
        best = int(np.argmax(lengths))
        first = last = best
        while first > 0 and lengths[first - 1] >= rejoin_min:
            first -= 1
        while last < len(pieces) - 1 and lengths[last + 1] >= rejoin_min:
            last += 1
        n_dropped += (first > 0) + (last < len(pieces) - 1)
        n_rejoined += last > first
        s, e = pieces[first][0], pieces[last][1]
        line = _span(p, s, e, lo, hi)
        idx = np.arange(len(p))
        n_points += int(np.count_nonzero((idx < s) | (idx > e)))  # dropped
        n_points += int(np.count_nonzero(~ins & (idx > s) & (idx < e)))  # laid on the face
        n_cut += s > 0 or e < len(p) - 1
        block = np.empty((len(line), coords.shape[1]), dtype=coords.dtype)
        block[:, 0] = coords[rows[0], 0]
        block[:, 1:4] = line
        blocks.append(block)
    new = np.concatenate(blocks) if blocks else np.empty((0, coords.shape[1]), coords.dtype)
    return new, OutsideCut(
        int(n_cut),
        int(n_removed),
        int(n_rejoined),
        int(n_dropped),
        int(n_points),
        float(voxels),
        float(rejoin_min),
        n_unplaced,
    )


def _section_box(vol, spacing):
    """The volume's faces (:func:`volume_box`), its pixel size and its voxel spacing (x y z),
    or ``None`` (no volume, or no pixel size known)."""
    if vol is None or spacing is None:
        return None
    sp = np.asarray(spacing, dtype=float)
    lo, hi = volume_box(vol, sp if np.any(sp != sp[0]) else float(sp[0]))
    return lo, hi, float(sp[0]), sp


def _clip_sections(sections: list, boxes: list, notes: list[str], warns: list[str]) -> None:
    """Cut every section's graph to its volume (:func:`clip_to_volume`), with one joining-back
    length for the stack, from all its overshoot strokes. An Amira graph is placed first
    (:func:`_amira_drawn_from_zero`). A section that loses more than half its microtubules this
    way gets a warning: its graph may belong to another volume."""
    boxes = list(boxes)
    from_zero = [False] * len(sections)
    for k, (s, box) in enumerate(zip(sections, boxes, strict=True)):
        if box is not None and _amira_drawn_from_zero(s, box, notes):
            from_zero[k] = True
            xy0 = np.r_[box[0][:2] + box[3][:2] / 2.0, 0.0]
            boxes[k] = (box[0] - xy0, box[1] - xy0, *box[2:])
    strokes = []
    for s, box in zip(sections, boxes, strict=True):
        if box is not None:
            strokes += overshoot_strokes(s.coords, box[0], box[1])
    rejoin_min = rejoin_length(strokes)
    for k, (s, box) in enumerate(zip(sections, boxes, strict=True)):
        if box is None:
            continue
        n_mts = len(np.unique(s.coords[:, 0])) if len(s.coords) else 0
        s.coords, s.outside_volume = clip_to_volume(
            s.coords, box[0], box[1], box[3], rejoin_min=rejoin_min
        )
        graph = basename(s.coord_path or s.name)
        if s.outside_volume is not None:
            notes.append(s.outside_volume.note(graph))
            if s.outside_volume.removed > n_mts / 2:
                warns.append(
                    f"{graph}: {s.outside_volume.removed} of its {n_mts} microtubules lie "
                    f"wholly outside {basename(s.image_path)} and were removed; is it the "
                    "graph of that volume?"
                )
        if not from_zero[k]:
            _to_index_frame(s, box, notes)


def _amira_drawn_from_zero(s, box, notes: list[str]) -> bool:
    """Whether an Amira section's graph is drawn from its volume's first voxel rather than at
    the volume's BoundingBox origin, where Amira places it: true only when the volume has an
    x, y origin and more of the graph's points fit inside it in x, y drawn from the first voxel
    (as a graph made for a copy of the volume without the origin is), with a note."""
    if s.volume_format != "amira" or not len(s.coords):
        return False
    lo, hi = box[0][:2], box[1][:2]
    xy0 = lo + box[3][:2] / 2.0  # the first voxel's centre (Å)
    if not np.any(np.abs(xy0) > 1e-6 * box[2]):
        return False
    xy = s.coords[:, 1:3]

    def fit(q):
        return int(np.count_nonzero(np.all((q >= lo) & (q <= hi), axis=1)))

    at_origin, drawn_from_zero = fit(xy), fit(xy + xy0)
    if drawn_from_zero <= at_origin:
        return False
    notes.append(
        f"{basename(s.coord_path or s.name)}: drawn from the first voxel of "
        f"{basename(s.image_path)}, not at its BoundingBox origin ({xy0[0]:g}, {xy0[1]:g}) Å: "
        f"{drawn_from_zero} of its {len(xy)} points fit so, {at_origin} as Amira places it; "
        "read as drawn"
    )
    return True


def _to_index_frame(s, box, notes: list[str]) -> None:
    """Move an Amira section's graph by minus its volume's x, y origin (the BoundingBox corner),
    in place, so that it is in the volume's index frame as an MRC or TIFF section's graph is:
    every later step places the volume from its first voxel and the graph by its own x, y. Z is
    kept (the export takes the volume's Z origin off itself). A volume cropped in Amira keeps its
    place in the graph's frame through this origin."""
    if s.volume_format != "amira" or not len(s.coords):
        return
    xy0 = box[0][:2] + box[3][:2] / 2.0  # the first voxel's centre (Å)
    if not np.any(np.abs(xy0) > 1e-6 * box[2]):
        return
    s.coords = s.coords.copy()
    s.coords[:, 1:3] -= xy0
    notes.append(
        f"{basename(s.coord_path or s.name)}: moved by ({-xy0[0]:g}, {-xy0[1]:g}) Å in x, y, the "
        f"volume's BoundingBox origin, so that it sits on {basename(s.image_path)}"
    )


def _imod_points(
    coord: str,
    img: str | None,
    vol,
    px_full: float | None,
    pixel_size: float | None,
    imod_objects,
    notes: list[str],
    force_pixel_size: float | None = None,
    spacing=None,
) -> tuple[np.ndarray, float, str | None]:
    """An IMOD model's microtubules in Å, checked against its volume; the pixel size and
    where it came from (``None`` with a volume: the volume's). The checks compare the files'
    own values; ``force_pixel_size`` changes only the conversion to Å. With a volume, its
    voxel ``spacing`` (x, y, z; :func:`_voxel_spacing`) converts each axis."""
    from pandorica.io.imod import (
        check_model_frame,
        check_model_on_volume,
        model_pixel_size_A,
        model_points_A,
        read_imod_model,
    )

    model = read_imod_model(coord)
    name = basename(coord)
    if vol is not None:
        notes.extend(check_model_on_volume(model, vol, coord, img, imod_objects))
        px, source = px_full, None
    else:
        check_model_frame(model, coord)
        own = model_pixel_size_A(model)
        if force_pixel_size is not None:
            _note_replaced(notes, name, "model", own, force_pixel_size)
            px, source = float(force_pixel_size), "--force-pixel-size"
        elif pixel_size is not None:
            if own is not None and abs(own - pixel_size) > 0.01 * own:
                raise ValueError(
                    f"{name}: --pixel-size {pixel_size:g} Å differs from the model's own {own:g} Å"
                )
            px, source = float(pixel_size), "--pixel-size"
        elif own is not None:
            px, source = own, "model"
        else:
            raise ValueError(f"{name}: no pixel size in the model; pass --pixel-size (Å)")
    scale = np.asarray(spacing, dtype=float) if (vol is not None and spacing is not None) else px
    coords = model_points_A(model, scale, imod_objects)
    if not len(coords):
        notes.append(
            f"{name}: no microtubules (no open contours with two or more points"
            + (f" in objects {list(imod_objects)}" if imod_objects is not None else "")
            + ")"
        )
    return coords, px, source


def load_dataset(
    folder: str,
    *,
    pixel_size: float | None = None,
    force_pixel_size: float | None = None,
    imod_objects: Sequence[int] | None = None,
) -> Dataset:
    """
    Discover and load a serial-section dataset folder.

    Volumes may be Amira (``.am``), MRC (``.mrc``, ``.rec``) or TIFF stacks (``.tif``,
    ``.tiff``); graphs Amira spatial graphs (``.am``) or IMOD models (``.mod``). Graphs are
    read eagerly; volumes are left unloaded, only MRC and TIFF headers are read here, to
    resolve pixel sizes and check that each graph belongs to its volume. Sections without a
    graph get an empty ``[0, 4]`` coords array so they still appear in the stack
    (volume-only stitching is still possible, but the MT pipelines need graphs). A stack of
    Amira files takes exactly the path it took before other formats were added.

    :param folder: directory of section volumes and graphs.
    :param pixel_size: pixel size in Å for files without a calibration (TIFF stacks,
        uncalibrated MRC files, IMOD models in pixels without a volume). A file with its own
        calibration that differs by more than 1% stops the load; Amira files ignore it.
    :param force_pixel_size: pixel size in Å that replaces every file's own value: MRC and
        TIFF headers, Amira volume bounding boxes (their origin is kept) and the conversion
        of IMOD models (their checks against the volume use the files' own values). Amira
        graphs are in Å and are never rescaled. Not with ``pixel_size``.
    :param imod_objects: object numbers (from 1) to read from IMOD models; default every
        open object.
    :return: a :class:`Dataset` in stack order; :attr:`Dataset.notes` holds messages for
        the log.
    :raises ValueError: a pairing or file that cannot be read correctly (see the message).
    """
    from pandorica.io.amira import read_segmented_points
    from pandorica.io.volume import volume_format

    if not isdir(folder):
        _raise_no_sections(folder)  # says the folder does not exist
    if pixel_size is not None and not pixel_size > 0:
        raise ValueError(f"--pixel-size must be positive, got {pixel_size!r}")
    if force_pixel_size is not None and not force_pixel_size > 0:
        raise ValueError(f"--force-pixel-size must be positive, got {force_pixel_size!r}")
    if pixel_size is not None and force_pixel_size is not None:
        raise ValueError("--pixel-size and --force-pixel-size: use one of them")
    from pandorica.io.resample import full_dims

    image_paths, coord_paths = sort_tomogram_files(folder)
    if not image_paths and not coord_paths:
        _raise_no_sections(folder)

    # sort_tomogram_files pairs by image; if there are graphs but no images
    # (graph-only folder) fall back to pairing on the graph list.
    pairs: list[tuple[str | None, str | None]]
    if image_paths:
        pairs = list(zip(image_paths, coord_paths, strict=True))
    else:
        pairs = [(None, c) for c in sorted(coord_paths)]

    notes: list[str] = []
    formats = {volume_format(img) for img, _ in pairs if img is not None}
    if "amira" in formats and len(formats) > 1:
        raise ValueError(_MIXED_FORMATS)
    if image_paths:
        paired = {c for c in coord_paths if c is not None}
        all_graphs = [
            join(folder, f)
            for f in sorted(listdir(folder))
            if not f.startswith(".") and splitext(f)[1].lower() in (".mod", ".am")
        ]
        for g in all_graphs:
            if g in paired or g in image_paths or splitext(g)[1].lower() != ".mod":
                continue
            gstem = splitext(basename(g))[0].lower()
            beside = [i for i in image_paths if splitext(basename(i))[0].lower() in gstem]
            if beside:  # an Amira volume with its own Amira graph (sort_tomogram_files)
                notes.append(
                    f"{basename(g)}: an IMOD model next to the Amira volume "
                    f"{basename(beside[0])}, which has an Amira graph; IMOD models pair only "
                    "with MRC or TIFF volumes; not used"
                )
            else:
                notes.append(f"{basename(g)}: pairs with no volume (name stems differ); not used")
    graph_formats = {_graph_format(c) for _, c in pairs if c is not None}
    if pixel_size is not None and (
        "amira" in formats or (not formats and graph_formats <= {"amira"})
    ):
        notes.append(f"--pixel-size {pixel_size:g} Å ignored for Amira files (they are in Å)")

    names = _derive_names([_stem(coord or img, i) for i, (img, coord) in enumerate(pairs)])
    sections: list[Section] = []
    boxes: list = []  # each section's volume faces and pixel size, or None
    grids: list = []  # each section's voxel spacing (x, y, z) and size (Z, Y, X), or None
    load_errors: list[str] = []
    for i, (img, coord) in enumerate(pairs):
        vfmt = volume_format(img) if img is not None else None
        gfmt = _graph_format(coord) if coord is not None else None
        vol = px_full = px_source = head = None
        if vfmt in ("mrc", "tiff"):
            vol, px_full = _open_header(img, pixel_size, notes, force_pixel_size)
            px_source = "--pixel-size" if pixel_size is not None else "header"
            head = vol
        elif vfmt == "amira":
            from pandorica.io.volume import open_volume_file

            head = open_volume_file(img)  # the header only
            if force_pixel_size is not None:
                _note_replaced(notes, basename(img), "header", head.pixel_size, force_pixel_size)
        own_px = force_pixel_size or px_full or getattr(head, "pixel_size", None)
        spacing = _voxel_spacing(head, own_px, force_pixel_size is not None, notes)
        coords = np.empty((0, 4))
        if gfmt == "amira":
            try:
                c = read_segmented_points(coord)
            except Exception as e:  # noqa: BLE001 — malformed / misclassified .am
                load_errors.append(f"{basename(coord)}: {e}")
                c = None
            if c is not None and len(c):
                coords = np.asarray(c, dtype=float)
            if vol is not None:
                _check_inside(coords, vol, spacing, img, coord)
                if vfmt == "tiff":
                    notes.append(
                        f"{basename(coord)}: an Amira graph on a TIFF stack; the TIFF is read "
                        "with IMOD's row order (first stored row at the top in Y) and Amira's "
                        "row order for TIFF was not checked"
                    )
        elif gfmt == "imod":
            if vfmt == "amira":
                raise ValueError(
                    f"{basename(coord)}: an IMOD model cannot be paired with the Amira volume "
                    f"{basename(img)} (3dmod cannot open Amira files, so the model was drawn "
                    "on another image); pair the model with the MRC it was drawn on"
                )
            coords, px_full, src = _imod_points(
                coord, img, vol, px_full, pixel_size, imod_objects, notes, force_pixel_size, spacing
            )
            px_source = src or px_source
        boxes.append(_section_box(head, spacing) if len(coords) else None)
        grids.append(None if spacing is None else (spacing, full_dims(head)))
        if force_pixel_size is not None:
            px_full, px_source = float(force_pixel_size), "--force-pixel-size"
        sections.append(
            Section(
                name=names[i],
                index=i,
                image_path=img,
                coord_path=coord,
                coords=coords,
                volume_format=vfmt,
                graph_format=gfmt,
                pixel_size_full=px_full,
                pixel_size_source=px_source,
            )
        )

    warns: list[str] = []
    _clip_sections(sections, boxes, notes, warns)
    _harmonise_voxels(sections, grids, notes, warns)

    # Files were found but none yielded usable content (no image volume and no
    # parseable microtubule graph) — explain and suggest the expected layout.
    if not any(s.image_path is not None or len(s.coords) for s in sections):
        _raise_no_sections(folder, load_errors)

    load_options = {
        "pixel_size": pixel_size,
        "force_pixel_size": force_pixel_size,
        "imod_objects": None if imod_objects is None else [int(o) for o in imod_objects],
    }
    return Dataset(
        folder=folder,
        sections=sections,
        notes=notes,
        warnings=warns,
        load_options=load_options,
        load_errors=load_errors,
    )


def stack_volume_type(dataset: Dataset) -> tuple[str | None, np.dtype | None]:
    """The output volume format and data type of a stack: ``("amira" | "mrc", dtype)``.

    Amira volumes give an Amira volume; MRC and TIFF volumes give an MRC volume. Reads
    headers only. ``(None, None)`` when no section has a volume.

    :raises ValueError: sections of different data types, or Amira volumes mixed with MRC or
        TIFF volumes.
    """
    import warnings

    from pandorica.io.volume import open_volume_file

    seen = []  # (name, format, dtype)
    for s in dataset.sections:
        if s._volume is not None:
            seen.append((s.name, "amira", np.dtype(s._volume.dtype)))
        elif s.image_path is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # reported when the stack was loaded
                v = open_volume_file(s.image_path)
            seen.append((s.name, "amira" if v.format == "amira" else "mrc", np.dtype(v.dtype)))
    if not seen:
        return None, None
    if len({f for _, f, _ in seen}) > 1:
        raise ValueError(_MIXED_FORMATS)
    types = {t for _, _, t in seen}
    if len(types) > 1:
        listing = ", ".join(f"{n} {t}" for n, _, t in seen)
        raise ValueError(
            f"sections have different data types ({listing}); convert them to one type "
            "(the stitched volume keeps the input type)"
        )
    return seen[0][1], seen[0][2]


def stack_formats_line(dataset: Dataset) -> str:
    """One line for the log: the formats (and volume data type) read and written."""
    vfmts = sorted({s.volume_format for s in dataset.sections if s.volume_format})
    gfmts = sorted({s.graph_format for s in dataset.sections if s.graph_format})
    ins: list[str] = []
    outs: list[str] = []
    if vfmts:
        vol_fmt, dtype = stack_volume_type(dataset)
        ins.append(f"{', '.join(vfmts)} volumes ({np.dtype(dtype).name})")
        outs.append(f"{vol_fmt} volume ({np.dtype(dtype).name})")
    if gfmts:
        ins.append(f"{', '.join(gfmts)} graphs")
        outs.append(f"{graph_output_format(dataset)} graph")
    return f"in: {', '.join(ins) or 'nothing'}; out: {', '.join(outs) or 'nothing'}"


def graph_output_format(dataset: Dataset) -> str:
    """``"imod"`` when every section that has a graph has an IMOD model, else ``"amira"``."""
    fmts = {s.graph_format for s in dataset.sections if s.graph_format is not None}
    return "imod" if fmts == {"imod"} else "amira"
