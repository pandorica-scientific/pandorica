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
from dataclasses import dataclass, field
from os import listdir
from os.path import basename, isdir, isfile, join, splitext
from typing import List, Optional, Tuple

import numpy as np

from pandorica.io.amira import sort_tomogram_files

# Shown when a folder has files but none can be paired into stitchable sections.
# Kept short (≤ a few lines) so it renders cleanly inside the PANDORICA log header.
_EXPECTED_LAYOUT = (
    "Expected per section — rename so the image and its graph pair:\n"
    "  <name>_sec01.am               image  (defines 'Lattice')\n"
    "  <name>_sec01_spatialGraph.am  graph  (defines 'VERTEX'/'EDGE')\n"
    "The graph name must contain the image name; add a 'secNN' index."
)


def _raise_no_sections(folder: str, load_errors: Optional[List[str]] = None) -> None:
    """Raise a friendly, actionable error explaining why no sections were found."""
    if not isdir(folder):
        raise FileNotFoundError(f"Dataset folder does not exist: {folder!r}")

    all_files = [f for f in listdir(folder) if isfile(join(folder, f))]
    am_files = [f for f in all_files if f.lower().endswith(".am")]

    lines = ["No stitchable sections found in this folder:", f"  {folder}", ""]
    if not all_files:
        lines.append("The folder is empty.")
    elif not am_files:
        lines.append(f"Found {len(all_files)} file(s) but no Amira '.am' files.")
    else:
        lines.append(f"Found {len(am_files)} '.am' file(s), but none define an image")
        lines.append("'Lattice', so nothing could be paired into sections.")
        if load_errors:
            lines.append("(Some '.am' files also failed to parse as graphs.)")
    lines.append("")
    lines.append(_EXPECTED_LAYOUT)
    raise FileNotFoundError("\n".join(lines))


def _stem(path: Optional[str], index: int) -> str:
    """Filename stem without the ``_spatialGraph`` suffix (``sectionNN`` if no path)."""
    if path is None:
        return f"section{index:02d}"
    stem = splitext(basename(path))[0]
    if stem.endswith("_spatialGraph"):
        stem = stem[: -len("_spatialGraph")]
    return stem


def _common_prefix(strings: List[str]) -> str:
    """Longest common leading text of ``strings``, character by character (what
    ``os.path.commonprefix`` did; it is deprecated from Python 3.15)."""
    if not strings:
        return ""
    lo, hi = min(strings), max(strings)
    n = 0
    while n < min(len(lo), len(hi)) and lo[n] == hi[n]:
        n += 1
    return lo[:n]


def _derive_names(stems: List[str]) -> List[str]:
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
    out: List[str] = []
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
    image_path: Optional[str]
    coord_path: Optional[str]
    coords: np.ndarray  # [N, 4] [id, x, y, z] in physical units (Å), or empty
    pixel_size: float = 1.0  # reliable only after the volume header is read
    # (x, y, z) Å position of the volume's voxel (0, 0, 0) in the graph's frame (the
    # BoundingBox origin); set when the volume is read.
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3), repr=False)
    _volume: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def n_mts(self) -> int:
        return int(self.coords[:, 0].max()) + 1 if len(self.coords) else 0

    def has_volume(self) -> bool:
        return self.image_path is not None

    def load_volume(self, downscale: int = 1, force: bool = False) -> np.ndarray:
        """
        Load (and cache) this section's ``[Z, Y, X]`` volume, optionally downsampled.

        ``downscale`` decimates all three axes by that integer step (cheap, lossy)
        — use it to preview/export a multi-GB stack quickly. The true pixel size is
        read from the image header here and written back to :attr:`pixel_size`
        (scaled by ``downscale``), and the BoundingBox origin to :attr:`origin`.
        """
        if self.image_path is None:
            raise ValueError(f"section {self.name!r} has no image volume")
        if self._volume is not None and not force:
            return self._volume

        from pandorica.io.amira import read_amira_volume

        vol, px, _physical_size, origin = read_amira_volume(self.image_path)
        vol = np.asarray(vol)
        self.origin = np.asarray(origin, dtype=float)
        if downscale > 1:
            vol = vol[::downscale, ::downscale, ::downscale]
        if px:
            self.pixel_size = float(px) * downscale
        self._volume = vol
        return vol

    def open_volume(self, downscale: int = 1):
        """
        This section's ``[Z, Y, X]`` volume for slab-wise reading, optionally downsampled.

        Returns the loaded array when one is cached (in-memory sections, or after
        :meth:`load_volume`), unchanged. Otherwise returns a
        :class:`~pandorica.io.amira.LazyAmiraVolume`, which reads only the slices asked
        for; like :meth:`load_volume` it sets :attr:`pixel_size` (scaled by ``downscale``)
        and :attr:`origin` from the header.
        """
        if self.image_path is None:
            raise ValueError(f"section {self.name!r} has no image volume")
        if self._volume is not None:
            return self._volume

        from pandorica.io.amira import LazyAmiraVolume

        vol = LazyAmiraVolume(self.image_path, downscale=downscale)
        self.origin = np.asarray(vol.origin, dtype=float)
        if vol.pixel_size:
            self.pixel_size = float(vol.pixel_size) * downscale
        return vol

    def drop_volume(self) -> None:
        self._volume = None


@dataclass
class Dataset:
    """An ordered stack of :class:`Section`."""

    folder: str
    sections: List[Section]

    def __len__(self) -> int:
        return len(self.sections)

    @property
    def names(self) -> List[str]:
        return [s.name for s in self.sections]

    def coords_list(self) -> List[np.ndarray]:
        return [s.coords for s in self.sections]

    def interface_label(self, k: int) -> str:
        return f"{self.sections[k].name}->{self.sections[k + 1].name}"


def load_dataset(folder: str) -> Dataset:
    """
    Discover and load a serial-section dataset folder.

    Graphs are read eagerly via :func:`pandorica.io.amira.read_segmented_points`;
    volumes are left unloaded. Sections without a graph get an empty ``[0, 4]``
    coords array so they still appear in the stack (volume-only stitching is still
    possible, but the MT pipelines need graphs).

    :param folder: directory containing ``.am`` images and ``*_spatialGraph.am``.
    :return: a :class:`Dataset` in stack order.
    """
    from pandorica.io.amira import read_segmented_points

    if not isdir(folder):
        _raise_no_sections(folder)  # says the folder does not exist
    image_paths, coord_paths = sort_tomogram_files(folder)
    if not image_paths and not coord_paths:
        _raise_no_sections(folder)

    # sort_tomogram_files pairs by image; if there are graphs but no images
    # (graph-only folder) fall back to pairing on the graph list.
    pairs: List[Tuple[Optional[str], Optional[str]]]
    if image_paths:
        pairs = list(zip(image_paths, coord_paths))
    else:
        pairs = [(None, c) for c in sorted(coord_paths)]

    names = _derive_names([_stem(coord or img, i) for i, (img, coord) in enumerate(pairs)])
    sections: List[Section] = []
    load_errors: List[str] = []
    for i, (img, coord) in enumerate(pairs):
        coords = np.empty((0, 4))
        if coord is not None and coord.endswith(".am"):
            try:
                c = read_segmented_points(coord)
            except Exception as e:  # noqa: BLE001 — malformed / misclassified .am
                load_errors.append(f"{basename(coord)}: {e}")
                c = None
            if c is not None and len(c):
                coords = np.asarray(c, dtype=float)
        sections.append(
            Section(name=names[i], index=i, image_path=img, coord_path=coord, coords=coords)
        )

    # Files were found but none yielded usable content (no image volume and no
    # parseable microtubule graph) — explain and suggest the expected layout.
    if not any(s.image_path is not None or len(s.coords) for s in sections):
        _raise_no_sections(folder, load_errors)

    return Dataset(folder=folder, sections=sections)
