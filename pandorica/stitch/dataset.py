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
    # "--force-pixel-size"; set on loading.
    pixel_size_source: str | None = None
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
        px = self.pixel_size_full or vol.pixel_size
        if px:
            self.pixel_size = float(px) * downscale
        elif vol.format != "amira":
            raise ValueError(
                f"{basename(self.image_path)}: no pixel size in the file; " "pass --pixel-size (Å)"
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


def _origin_shift(idx: np.ndarray, vol, px: float) -> np.ndarray | None:
    """The volume's header origin (Å, either sign) when moving the graph by it makes every
    point fit the volume, else ``None``. Amira places an MRC at its header origin, so a graph
    traced there is offset by it from the index frame."""
    from pandorica.io.volume import points_outside

    origin = np.asarray(getattr(vol, "imod_origin", (0.0, 0.0, 0.0)), dtype=float)
    if not np.any(np.abs(origin) > 0.01 * px):
        return None
    for shift in (origin, -origin):
        n_out, n_beyond, _ = points_outside(idx - shift / px, vol.dims)
        if n_out == 0 and n_beyond == 0:
            return shift
    return None


def _check_inside(
    coords: np.ndarray, vol, px: float, img: str, coord: str, notes: list[str]
) -> None:
    """Stop when an Å graph does not lie in its volume's index frame (see
    :func:`pandorica.io.volume.points_outside`), naming the header origin when the graph
    fits once moved by it; note points past the Z faces."""
    from pandorica.io.volume import points_outside

    if not len(coords):
        return
    nz, ny, nx = vol.dims
    idx = coords[:, 1:4] / px
    n_out, n_beyond, over = points_outside(idx, vol.dims)
    shift = _origin_shift(idx, vol, px) if (n_out or n_beyond) else None
    if shift is not None:
        raise ValueError(
            f"{basename(coord)}: the graph fits {basename(img)} only when moved by the "
            f"volume's header origin ({', '.join(f'{v:g}' for v in shift)} Å in x, y, z); it "
            "was probably traced in Amira, which places an MRC volume at its header origin. "
            "Subtract the origin from the graph's points (in Amira: translate the graph by "
            "the negative origin and apply the transform) and save it again"
        )
    if n_out:
        raise ValueError(
            f"{basename(coord)}: {n_out} of {len(coords)} points lie outside "
            f"{basename(img)} ({nx} x {ny} x {nz} voxels of {px:g} Å, placed from 0); the graph "
            "must be drawn in the volume's index frame"
        )
    if n_beyond:
        notes.append(
            f"{basename(coord)}: {n_beyond} of {len(coords)} points lie beyond the Z faces of "
            f"{basename(img)} (up to {over:.1f} slices); kept"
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
) -> tuple[np.ndarray, float, str | None]:
    """An IMOD model's microtubules in Å, checked against its volume; the pixel size and
    where it came from (``None`` with a volume: the volume's). The checks compare the files'
    own values; ``force_pixel_size`` changes only the conversion to Å."""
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
                    f"{name}: --pixel-size {pixel_size:g} Å differs from the model's own "
                    f"{own:g} Å"
                )
            px, source = float(pixel_size), "--pixel-size"
        elif own is not None:
            px, source = own, "model"
        else:
            raise ValueError(f"{name}: no pixel size in the model; pass --pixel-size (Å)")
    coords = model_points_A(model, px, imod_objects)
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
    load_errors: list[str] = []
    for i, (img, coord) in enumerate(pairs):
        vfmt = volume_format(img) if img is not None else None
        gfmt = _graph_format(coord) if coord is not None else None
        vol = px_full = px_source = None
        if vfmt in ("mrc", "tiff"):
            vol, px_full = _open_header(img, pixel_size, notes, force_pixel_size)
            px_source = "--pixel-size" if pixel_size is not None else "header"
        elif vfmt == "amira" and force_pixel_size is not None:
            from pandorica.io.volume import open_volume_file

            own = open_volume_file(img).pixel_size  # the header only
            _note_replaced(notes, basename(img), "header", own, force_pixel_size)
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
                _check_inside(coords, vol, px_full, img, coord, notes)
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
                coord, img, vol, px_full, pixel_size, imod_objects, notes, force_pixel_size
            )
            px_source = src or px_source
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
