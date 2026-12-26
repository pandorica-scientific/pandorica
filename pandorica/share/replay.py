# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Rerunning a case bundle: ``pandorica replay BUNDLE OUT``.

:func:`replay` writes the bundle's ``inputs/`` (each graph, each volume's header stub) to
``OUT/.bundle_inputs/`` by their file names only, then runs the stitch on that folder with the
bundle's own settings. While it runs, :func:`pandorica.io.volume.volume_overlay` answers every
open of a header stub with a :class:`BundleVolume`, which serves the planes the run read from
``volumes/<section>/read_d<d>`` and full-resolution boxes from ``volumes/<section>/full``. The
export runs as if it wrote the stitched volume (:class:`ReplaySource`): the same canvas, z
mapping and graph, the volume not written; the clean-up's density step reads its blocks from
``stitched/density/`` (:class:`BundleCrops`), and a block the bundle lacks, or every block when
the replay places the sections otherwise than the bundle's run, is rebuilt from the ``full``
arrays by the stitched-box builder (:mod:`pandorica.share.stitched`) with the replay's own
placement. :func:`compare` then checks the outputs against the bundle's ``run/`` copies and
writes ``OUT/replay_check.txt``.

A read of something the bundle does not hold raises
:class:`~pandorica.share.errors.MissingBundleData` naming it: nothing is ever filled with zeros.
Only the density step goes on without a block: another version may choose other joins, and so ask
for places the bundle's run never read. It leaves what needs the block unmeasured, and the check
says so.
Bundles come from users and are not trusted: entries are read only by the names the manifest
lists, an input whose name is not a plain file name is refused, ``.npy`` files are loaded
without pickles and every array's ``.zarray`` is checked.
"""

from __future__ import annotations

import inspect
import io
import itertools
import json
import os
import shutil
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pandorica.io._raw import ZIndexedVolume, _check_downscale, _clip_box
from pandorica.share.bundle import Bundle
from pandorica.share.errors import MissingBundleData
from pandorica.share.store import _ALLOWED_DTYPES

INPUTS_FOLDER = ".bundle_inputs"  # in the output folder: the bundle's inputs/, extracted
CHECK_NAME = "replay_check.txt"
# The outputs a replay must give byte for byte, when the bundle holds them.
COMPARED = (
    "stitched_spatialGraph.am",
    "stitched_spatialGraph_removed.am",
    "stitched_model.mod",
    "stitch_record.json",
)
_IMOD_GRAPH = "stitched_model.mod"
_AMIRA_GRAPH = "stitched_spatialGraph.am"  # beside an IMOD graph, the bundle's Amira copy
_RECORD = "stitch_record.json"
# run_stitch's result: the compared files it wrote
_WRITTEN = ("graph", "removed", "record")
# run_stitch's arguments a replay sets itself, whatever the bundle says.
_FIXED = ("input_dir", "output_dir", "share", "share_consent", "replay", "log")
_FORMATS = ("amira", "mrc", "tiff")
_OPTIONAL = ("dims", "spacing", "imod_origin", "tilt_angles", "flipped_rows", "physical_size")
_DENSITY_PREFIX = "stitched/density/"


# --------------------------------------------------------------------------- #
# Checking what the manifest says
# --------------------------------------------------------------------------- #
def _number(value, what: str) -> float:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not ok or not np.isfinite(value):
        raise ValueError(f"the bundle's manifest: {what} must be a number")
    return float(value)


def _whole(value, what: str, least: int = 0) -> int:
    ok = isinstance(value, int) and not isinstance(value, bool) and value >= least
    if not ok:
        raise ValueError(f"the bundle's manifest: {what} must be a whole number >= {least}")
    return int(value)


def _triple(value, what: str, kind) -> tuple:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"the bundle's manifest: {what} must hold three values")
    return tuple(kind(v, what) for v in value)


def _plain_name(name: str) -> bool:
    """A file name with no folder in it: what ``inputs/`` may hold."""
    bad = ("/", "\\", "\0") + ((":",) if os.name == "nt" else ())
    return (
        bool(name)
        and name not in (".", "..")
        and not any(b in name for b in bad)
        and os.path.basename(name) == name
    )


def _header(section: str, entry: dict) -> dict:
    """A section's header attributes, as the reader gave them, checked."""
    h = entry.get("header")
    if not isinstance(h, dict):
        raise MissingBundleData("the bundle's manifest holds no header for the volume", section)
    if h.get("format") not in _FORMATS:
        raise ValueError(f"the bundle's manifest: section {section} has no known volume format")
    if h.get("dtype") not in _ALLOWED_DTYPES:
        raise ValueError(f"the bundle's manifest: section {section}'s volume type is not allowed")
    px = h.get("pixel_size")
    out = {
        "format": h["format"],
        "dtype": np.dtype(h["dtype"]),
        "shape": _triple(h.get("shape"), f"{section}'s shape", lambda v, w: _whole(v, w, 1)),
        "pixel_size": None if px is None else _number(px, f"{section}'s pixel size"),
        "origin": np.array(_triple(h.get("origin"), f"{section}'s origin", _number)),
    }
    if out["pixel_size"] is not None and out["pixel_size"] <= 0:
        raise ValueError(f"the bundle's manifest: section {section}'s pixel size must be > 0")
    for name in _OPTIONAL:
        if name not in h:
            continue
        v = h[name]
        if name == "flipped_rows":
            if not isinstance(v, bool):
                raise ValueError(
                    f"the bundle's manifest: {section}'s flipped_rows is not true/false"
                )
            out[name] = v
        elif name == "dims":
            out[name] = _triple(v, f"{section}'s dims", lambda x, w: _whole(x, w, 1))
        elif v is None:
            out[name] = None
        else:
            out[name] = _triple(v, f"{section}'s {name}", _number)
    return out


def _sections(bundle: Bundle, inputs: dict[str, str]) -> dict[str, dict]:
    """The manifest's sections by name, each with its volume's and graph's file names checked:
    plain names, each an entry of ``inputs/``. An entry of ``inputs/`` that no section names is
    refused: the stack loader would read it as one more file of the stack."""
    listed = bundle.manifest.get("sections")
    if not isinstance(listed, list) or not listed:
        raise ValueError("the bundle's manifest lists no sections")
    out: dict[str, dict] = {}
    for entry in listed:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name or name in out:
            raise ValueError("the bundle's manifest: each section needs its own name")
        for key in ("volume", "graph"):
            v = entry.get(key)
            if v is None:
                continue
            if not isinstance(v, str) or not _plain_name(v):
                raise ValueError(
                    f"the bundle's manifest: section {name} names the {key} {v} with a path, "
                    "not a file name: refused"
                )
            if v not in inputs:
                raise MissingBundleData(f"inputs/{v} is not an entry of the bundle", name)
        out[name] = entry
    named = {s.get(k) for s in out.values() for k in ("volume", "graph")}
    extra = sorted(set(inputs) - named)
    if extra:
        raise ValueError(f"the bundle entry inputs/{extra[0]} is no section's file: refused")
    return out


def _inputs(bundle: Bundle) -> dict[str, str]:
    """The entries of ``inputs/`` by file name. A name with a folder in it (``..``, a
    separator) or two names that differ only in letter case are refused."""
    out: dict[str, str] = {}
    lower: dict[str, str] = {}
    for name in bundle.names():
        if not name.startswith("inputs/"):
            continue
        base = name[len("inputs/") :]
        if not _plain_name(base):
            raise ValueError(f"the bundle entry {name} is not a file name in inputs/: refused")
        if base.lower() in lower:
            raise ValueError(
                f"the bundle entries {lower[base.lower()]} and {name} differ only in letter case"
            )
        lower[base.lower()] = name
        out[base] = name
    return out


_KINDS = {bool: "true or false", int: "a whole number", float: "a number", str: "a text"}


def _is_kind(value, kind) -> bool:
    if isinstance(value, bool) or kind is bool:
        return isinstance(value, bool) and kind is bool
    return isinstance(value, (int, float) if kind is float else kind)


def _check_setting(key: str, value, annotation) -> None:
    """A bundle's setting checked against ``run_stitch``'s annotation (``bool``, ``int``,
    ``float``, ``str``, or one of them ``| None``): a value of another type is refused, naming
    the setting, before anything runs. An annotation of another form is not checked."""
    union = typing.get_origin(annotation) in (typing.Union, types.UnionType)
    allowed = typing.get_args(annotation) if union else (annotation,)
    kinds = [t for t in allowed if t in _KINDS]
    may_be_none = type(None) in allowed
    if len(kinds) + may_be_none != len(allowed) or not kinds:
        return
    if (value is None and may_be_none) or (
        value is not None and any(_is_kind(value, t) for t in kinds)
    ):
        return
    wanted = [_KINDS[t] for t in kinds] + (["none"] if may_be_none else [])
    raise ValueError(
        f"the bundle's manifest: setting {key} = {value!r} is not {' or '.join(wanted)}: refused"
    )


# Values an older pandorica recorded that this one spells another way: setting -> {old: new}.
# Before 1.17.0, use_gpu None meant what True means now (the GPU when one is found).
_RENAMED_VALUES = {"use_gpu": {None: True}}


def _settings(bundle: Bundle, run_stitch) -> tuple[dict, list[str]]:
    """The run's settings as ``run_stitch`` takes them now, and the notes: one on all the
    settings it does not take (dropped), one on each that the bundle does not hold (the default
    is used)."""
    raw = bundle.manifest.get("settings")
    if not isinstance(raw, dict):
        raise ValueError("the bundle's manifest holds no settings")
    params = inspect.signature(run_stitch).parameters
    settings, notes, dropped = {}, [], []
    for key, value in raw.items():
        if key in _FIXED:
            continue
        if key not in params or params[key].kind is not inspect.Parameter.KEYWORD_ONLY:
            dropped.append(f"{key} = {value!r}")
            continue
        if value is not None and not isinstance(value, (bool, int, float, str)):
            raise ValueError(f"the bundle's manifest: setting {key} is not a plain value")
        renamed = _RENAMED_VALUES.get(key, {})
        if value in renamed:
            notes.append(f"setting {key} = {value!r} read as {renamed[value]!r} (its meaning)")
            value = renamed[value]
        _check_setting(key, value, params[key].annotation)
        settings[key] = value
    if dropped:
        notes.append(f"settings this pandorica no longer has, ignored: {', '.join(dropped)}")
    for key, p in params.items():
        annotated = p.annotation is not inspect.Parameter.empty
        if annotated and key not in raw and key not in _FIXED:
            notes.append(f"setting {key} is not in the bundle: its default {p.default!r} is used")
    return settings, notes


# --------------------------------------------------------------------------- #
# The stand-in volumes
# --------------------------------------------------------------------------- #
def _spans(values) -> str:
    """``0-4, 9`` for the values 0, 1, 2, 3, 4, 9."""
    values = sorted({int(v) for v in values})
    runs: list[list[int]] = []
    for v in values:
        if runs and v == runs[-1][1] + 1:
            runs[-1][1] = v
        else:
            runs.append([v, v])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def _box_text(lo, hi) -> str:
    """A box ``[lo, hi)`` as ``z 0-15, y 64-127, x 0-63`` (inclusive)."""
    return ", ".join(
        f"{axis} {int(a)}-{int(b) - 1}" for axis, a, b in zip("zyx", lo, hi, strict=True)
    )


class BundleVolume(ZIndexedVolume):
    """
    A section's volume as a bundle holds it: what the stitch reads of a volume reader, served
    from the bundle alone.

    The header attributes are the reader's, as the manifest records them: ``format``,
    ``dtype``, ``pixel_size`` (full resolution, or ``None``), ``origin``, ``shape`` (``ceil(n /
    d)`` per axis) and, where the reader had them, ``dims``, ``spacing``, ``imod_origin``,
    ``tilt_angles``, ``flipped_rows`` and ``physical_size``. ``vol[k]`` and ``vol[a:b]`` read the
    planes the run read at this downscale (``volumes/<section>/read_d<d>``); :meth:`crop` reads
    full-resolution boxes (``volumes/<section>/full``). A plane or box the bundle lacks raises
    :class:`~pandorica.share.errors.MissingBundleData` naming the section, the downscale and the
    planes or the box.

    :param bundle: the open :class:`~pandorica.share.bundle.Bundle`.
    :param section: the section's name in the manifest.
    :param downscale: the decimation the stitch asked for.
    :param path: the file the stitch opened (the header stub); its name only names the volume.
    """

    def __init__(self, bundle: Bundle, section: str, downscale: int = 1, path=None):
        entry = next(
            (
                s
                for s in bundle.manifest.get("sections") or []
                if isinstance(s, dict) and s.get("name") == section
            ),
            None,
        )
        if entry is None:
            raise MissingBundleData(f"the bundle's manifest has no section {section}", section)
        h = _header(section, entry)
        d = _check_downscale(downscale)
        self.bundle = bundle
        self.section = section
        self.path = str(path) if path is not None else f"{bundle.path.name}:{section}"
        self.format = h["format"]
        self.downscale = d
        self.dtype = h["dtype"].newbyteorder("=")
        self.full_shape = h["shape"]
        self.shape = tuple(-(-n // d) for n in self.full_shape)
        self.pixel_size = h["pixel_size"]
        self.origin = h["origin"]
        for name in _OPTIONAL:
            if name in h:
                setattr(self, name, h[name])
        self._planes = None  # read_d<d>, opened at the first read

    def _array(self, name: str, shape, what: str):
        try:
            arr = self.bundle.array(f"volumes/{self.section}/{name}")
        except MissingBundleData:
            raise MissingBundleData(what, self.section) from None
        if tuple(arr.shape) != tuple(shape) or arr.dtype.newbyteorder("=") != self.dtype:
            raise ValueError(
                f"volumes/{self.section}/{name} is {arr.shape} {arr.dtype}; the section's header "
                f"says {tuple(shape)} {self.dtype}"
            )
        return arr

    def _read(self, ks: range) -> np.ndarray:
        ny, nx = self.shape[1:]
        if not len(ks):
            return np.empty((0, ny, nx), self.dtype)
        d = self.downscale
        if self._planes is None:
            what = (
                f"the bundle lacks {'plane' if len(ks) == 1 else 'planes'} {_spans(ks)} at "
                f"downscale {d}: it holds no planes read at that downscale"
            )
            self._planes = self._array(f"read_d{d}", self.shape, what)
        arr = self._planes
        gy, gx = arr.grid[1:]
        missing = [
            k
            for k in ks
            if not all(arr.has_chunk((k, iy, ix)) for iy in range(gy) for ix in range(gx))
        ]
        if missing:
            word = "plane" if len(missing) == 1 else "planes"
            raise MissingBundleData(
                f"the bundle lacks {word} {_spans(missing)} at downscale {d}", self.section
            )
        if ks.step == 1:
            out = arr.read((ks.start, 0, 0), (ks.stop, ny, nx))
        else:
            out = np.stack([arr.read((k, 0, 0), (k + 1, ny, nx))[0] for k in ks])
        return out.astype(self.dtype, copy=False)

    def crop(self, lo_zyx, hi_zyx) -> tuple[np.ndarray, np.ndarray]:
        """
        The full-resolution block ``[lo, hi)`` (voxel indices ``z, y, x``), clipped to the
        volume, and its first voxel, as :meth:`pandorica.io._raw.RawVolume.crop` gives them.

        :raises ValueError: on a decimated view (``downscale > 1``).
        :raises MissingBundleData: when the bundle lacks part of the box.
        """
        if self.downscale != 1:
            raise ValueError(
                f"{self.section}: crop needs a full-resolution view (downscale 1, not "
                f"{self.downscale})"
            )
        lo, hi = _clip_box(self.full_shape, lo_zyx, hi_zyx)
        if np.any(hi <= lo):
            return np.empty(tuple(int(v) for v in hi - lo), self.dtype), lo
        box = _box_text(lo, hi)
        arr = self._array(
            "full",
            self.full_shape,
            f"the bundle lacks the box {box} at full resolution: it holds no full-resolution "
            "boxes",
        )
        try:
            block = arr.read(lo, hi)
        except MissingBundleData as e:
            raise MissingBundleData(
                f"the bundle lacks part of the box {box} at full resolution ({e.what})",
                self.section,
            ) from None
        return block.astype(self.dtype, copy=False), lo


# --------------------------------------------------------------------------- #
# The density step's blocks
# --------------------------------------------------------------------------- #
def _same_array(a, b) -> bool:
    """The same field to the last bit: both absent, or of one type, shape and bytes."""
    if a is None or b is None:
        return a is None and b is None
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _load_block(bundle: Bundle, name: str, shape) -> np.ndarray:
    """One stored block (``.npy`` without pickles), checked against its listed shape."""
    try:
        block = np.load(io.BytesIO(bundle.read_bytes(name)), allow_pickle=False)
    except MissingBundleData:
        raise
    except Exception as e:  # noqa: BLE001 - a damaged or crafted file: say which
        raise ValueError(f"{name} is not a readable block: {type(e).__name__}: {e}") from None
    if not isinstance(block, np.ndarray) or block.shape != tuple(shape):
        raise ValueError(f"{name} does not hold the {tuple(shape)} block the manifest lists")
    if np.dtype(block.dtype).newbyteorder("<").str not in _ALLOWED_DTYPES:
        raise ValueError(f"{name}: blocks of type {block.dtype} are not allowed")
    return block


class BundleCrops:
    """
    The blocks of the stitched volume the density step read, served from the bundle
    (``stitched/density/``) as :meth:`pandorica.io._raw.KeptCrops.crop` served them: the same
    clipping, the same first voxel, the same values. What
    :class:`~pandorica.stitch.refine.end.MergedRefine` and
    :class:`~pandorica.stitch.refine.density.Probe` use of a ``KeptCrops``: ``shape``, ``dtype``,
    :meth:`keep`, :meth:`crop` and ``read_back`` (always 0: nothing is read from a file).

    A block is found by its clipped box. The stored blocks apply only to a stitched volume of
    the bundle's own geometry: the export calls :meth:`match` with its geometry first, and when
    any of it differs, no stored block is served (``stored`` turns ``False``). A box not served
    from the bundle is rendered by ``builder`` (``builder.render(lo, hi)``, the stitched-box
    builder, made with the replay's own geometry) when one is given, else raises
    :class:`~pandorica.share.errors.MissingBundleData` naming the box.

    :param bundle: the open :class:`~pandorica.share.bundle.Bundle`.
    :param builder: what renders a box not served from the bundle, or ``None``.
    :param stored: whether the bundle's blocks may be served (:meth:`match` may turn it off).
    :param make_builder: ``geometry -> builder``, called by :meth:`match` with the replay's
        export geometry (the builder then places the sections as the replay does), or
        ``None``.
    """

    def __init__(self, bundle: Bundle, builder=None, stored: bool = True, make_builder=None):
        from pandorica.share.capture import GEOMETRY_JSON, ExportGeometry

        self.bundle = bundle
        self.builder = builder
        self.make_builder = make_builder
        self.stored = bool(stored)
        self.read_back = 0
        self.shape: tuple[int, int, int] | None = None
        self.dtype: np.dtype | None = None
        self.listed: list[tuple] = []  # the boxes keep() was told, clipped
        self.absent: list[tuple] = []  # of those, the ones neither served nor buildable
        self.lacking: list[str] = []  # the reads that failed, each by its message
        self.differs: list[str] = []  # what of the replay's geometry is not the bundle's
        # The bundle's geometry, as geometry/export.json stores it, and its node fields.
        self._stored_geometry: dict | None = None
        self._stored_fields: list = []
        if GEOMETRY_JSON in bundle.names():
            g = ExportGeometry.load(bundle)
            self.shape = (g.full_z, g.hc, g.wc)
            self.dtype = np.dtype(g.dtype).newbyteorder("=")
            self._stored_geometry = json.loads(bundle.read_bytes(GEOMETRY_JSON))
            self._stored_fields = g.fields
        self._blocks = self._listed_blocks()

    def match(self, geometry) -> None:
        """
        Check the replay's export geometry against the bundle's, exactly (every value to the
        last bit: the pixel size, the decimation, the canvas and its offset, the slice counts
        and section sizes, the frames and their inverses, the node grid and its fields, the
        volume type, the z origins): the stored blocks were cut from a volume of the bundle's
        geometry and apply to no other. When any of it differs, no stored block is served, and
        without a builder this raises :class:`~pandorica.share.errors.MissingBundleData`.
        Either way the boxes are clipped to this geometry's volume from here on, and
        ``make_builder``, when given, makes the builder with this geometry.

        :param geometry: the replay's :class:`~pandorica.share.capture.ExportGeometry`.
        """
        differs = self.differs = self._differences(geometry)
        self.shape = (geometry.full_z, geometry.hc, geometry.wc)
        self.dtype = np.dtype(geometry.dtype).newbyteorder("=")
        if self.make_builder is not None:
            self.builder = self.make_builder(geometry)
        if not differs:
            return
        self.stored = False
        if self.builder is None:
            raise MissingBundleData(
                "the stitched volume's geometry differs from the bundle's: its density blocks do "
                f"not apply (differs: {', '.join(differs)})"
            )

    def _differences(self, geometry) -> list[str]:
        """What of ``geometry`` is not exactly the bundle's (the warp device aside: it decides
        no placement)."""
        if self._stored_geometry is None:
            return ["the bundle holds no geometry/export.json"]
        # The values as the bundle stores them: JSON keeps every float exactly.
        now = json.loads(json.dumps(geometry.to_dict()))
        keys = sorted((set(now) | set(self._stored_geometry)) - {"device"})
        differs = [k for k in keys if now.get(k) != self._stored_geometry.get(k)]
        if "fields" not in differs and not all(
            _same_array(a, b) for a, b in zip(geometry.fields, self._stored_fields, strict=True)
        ):
            differs.append("fields")
        return differs

    def _listed_blocks(self) -> dict[tuple, tuple[str, tuple]]:
        """The manifest's ``density_blocks``, checked: ``(lo, shape) -> (entry, shape)``."""
        listed = self.bundle.manifest.get("density_blocks", [])
        if not isinstance(listed, list):
            raise ValueError("the bundle's manifest: density_blocks must be a list")
        names = set(self.bundle.names())
        out: dict[tuple, tuple[str, tuple]] = {}
        for b in listed:
            name = b.get("name") if isinstance(b, dict) else None
            if not isinstance(name, str) or not name.startswith(_DENSITY_PREFIX):
                raise ValueError(
                    "the bundle's manifest: a density block has no name in stitched/density/"
                )
            if name not in names:
                raise MissingBundleData(f"{name} is listed but not an entry of the bundle")
            lo = _triple(b.get("lo"), f"{name}'s first voxel", _whole)
            shape = _triple(b.get("shape"), f"{name}'s shape", _whole)
            if self.shape is not None and any(
                a + n > m for a, n, m in zip(lo, shape, self.shape, strict=True)
            ):
                raise ValueError(f"{name} lies outside the stitched volume {self.shape}")
            out[(lo, shape)] = (name, shape)
        return out

    def _key(self, lo_zyx, hi_zyx):
        if self.shape is None:
            raise MissingBundleData(
                "the bundle holds no geometry/export.json: the stitched volume's blocks cannot be "
                "placed"
            )
        lo, hi = _clip_box(self.shape, lo_zyx, hi_zyx)
        return (tuple(int(v) for v in lo), tuple(int(v) for v in hi - lo)), lo, hi

    def keep(self, boxes) -> None:
        """
        The boxes ``(lo, hi)`` the density step may read, as a ``KeptCrops`` is told them.

        The bundle's blocks were checked when it was opened. A box it lacks is noted in
        :attr:`absent` and raises only when it is read: the step lists spare boxes it reads
        only when the first ones lie on empty data, and a run keeps only what it read.
        """
        for lo_zyx, hi_zyx in boxes:
            key, lo, hi = self._key(lo_zyx, hi_zyx)
            self.listed.append(key)
            served = (self.stored and key in self._blocks) or np.any(hi <= lo)
            if not served and self.builder is None:
                self.absent.append(key)

    def crop(self, lo_zyx, hi_zyx) -> tuple[np.ndarray, np.ndarray]:
        """The block ``[lo, hi)`` clipped to the stitched volume, and its first voxel. A block
        that cannot be served is noted in :attr:`lacking` as it raises."""
        try:
            return self._crop(lo_zyx, hi_zyx)
        except MissingBundleData as e:
            self.lacking.append(str(e))
            raise

    def _crop(self, lo_zyx, hi_zyx) -> tuple[np.ndarray, np.ndarray]:
        key, lo, hi = self._key(lo_zyx, hi_zyx)
        if np.any(hi <= lo):
            return np.empty(key[1], self.dtype), lo
        found = self._blocks.get(key) if self.stored else None
        if found is not None:
            return _load_block(self.bundle, *found), lo
        if self.builder is not None:
            try:
                return np.asarray(self.builder.render(lo, hi)), lo
            except MissingBundleData as e:
                why = (
                    "the bundle lacks the block"
                    if self.stored
                    else "the bundle's density blocks do not apply to this stitched volume "
                    f"(differs: {', '.join(self.differs)}), and it cannot rebuild the block"
                )
                raise MissingBundleData(
                    f"{why} {_box_text(lo, hi)} of the stitched volume (the density step reads "
                    f"it): {e.what}",
                    e.section,
                ) from None
        if not self.stored:
            raise MissingBundleData(
                f"the block {_box_text(lo, hi)} of the stitched volume has no builder: the "
                "bundle's density blocks do not apply to this stitched volume"
            )
        raise MissingBundleData(
            f"the bundle lacks the block {_box_text(lo, hi)} of the stitched volume (the density "
            "step reads it)"
        )


class ReplaySource:
    """
    What ``run_stitch(replay=...)`` passes to ``export_stitched(replay=...)``: the export then
    does all it does when it writes a volume but write it, checks its geometry against the
    bundle's (:meth:`BundleCrops.match`), and the density step reads :attr:`crops`. ``builder``
    renders the boxes the bundle does not serve; ``make_builder`` makes one from the replay's
    export geometry (:class:`BundleCrops`). ``str()`` is the bundle's path (the log's
    ``replay`` setting).
    """

    def __init__(self, bundle: Bundle, builder=None, make_builder=None):
        self.bundle = bundle
        self.path = Path(bundle.path)
        self.crops = BundleCrops(bundle, builder, make_builder=make_builder)

    def __str__(self) -> str:
        return str(self.path)

    def __repr__(self) -> str:
        return f"ReplaySource({str(self.path)!r})"


# --------------------------------------------------------------------------- #
# The check
# --------------------------------------------------------------------------- #
@dataclass
class Comparison:
    """
    A replay against the bundle it came from.

    :param same: every output the bundle holds came out byte for byte (the record once its
        ``pandorica_version`` is set equal).
    :param verdict: one line: ``same as the bundle`` or what differs.
    :param files: each output compared, and how it compared.
    :param cuts: per cut its ``label``, what became of its joins (:func:`join_changes`, in the
        record's terms) and the largest move of its pose (``pose_A``, ``pose_deg``).
    :param machine: the machine the bundle was made on, when it is not this one.
    :param notes: what the replay changed about the run (settings dropped or defaulted).
    :param lines: ``replay_check.txt``, line by line.
    """

    same: bool
    verdict: str
    files: dict[str, str] = field(default_factory=dict)
    cuts: list[dict] = field(default_factory=list)
    machine: str | None = None
    notes: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "same": self.same,
            "verdict": self.verdict,
            "files": dict(self.files),
            "cuts": [dict(c) for c in self.cuts],
            "machine": self.machine,
            "notes": list(self.notes),
        }


def _describe_machine(m) -> str:
    """``Linux x86_64 with openblas 0.3.27``: the system, the processor and the
    linear-algebra library, as the manifest's ``machine`` records them."""
    if not isinstance(m, dict):
        return "a machine the bundle does not describe"
    lib = m.get("linear_algebra") if isinstance(m.get("linear_algebra"), dict) else {}
    name, version = str(lib.get("name") or "unknown"), str(lib.get("version") or "unknown")
    lib_text = name if version == "unknown" else f"{name} {version}"
    processor = str(m.get("processor") or "").split(" (")[0]
    head = " ".join(v for v in (str(m.get("system") or ""), processor) if v)
    return f"{head or 'an unknown system'} with {lib_text}"


def _decides(m) -> tuple:
    """What decides how the fits round: the system, the processor, the linear-algebra library
    and its version, the thread settings."""
    if not isinstance(m, dict):
        return (None,)
    lib = m.get("linear_algebra") if isinstance(m.get("linear_algebra"), dict) else {}
    threads = m.get("threads") if isinstance(m.get("threads"), dict) else {}
    return (
        str(m.get("system")),
        str(m.get("processor")),
        str(lib.get("name")),
        str(lib.get("version")),
        tuple(sorted((str(k), str(v)) for k, v in threads.items())),
    )


def _this_machine() -> dict:
    from pandorica.stitch.cli import _machine

    return _machine(0)


def _version_set_equal(replayed: bytes, bundled: bytes) -> tuple[bytes, tuple | None]:
    """The replay's record with its ``pandorica_version`` set to the bundle's, and the two
    versions when they differ."""
    try:
        old = json.loads(bundled)["pandorica_version"]
        new = json.loads(replayed)["pandorica_version"]
    except Exception:  # noqa: BLE001 - not a record: compared as it is
        return replayed, None
    if old == new or not isinstance(old, str) or not isinstance(new, str):
        return replayed, None
    was = f'"pandorica_version": {json.dumps(new)}'.encode()
    now = f'"pandorica_version": {json.dumps(old)}'.encode()
    return replayed.replace(was, now, 1), (old, new)


def cut_joins(record: dict) -> list[tuple[str, set, set | None]]:
    """A stitch record's cuts, checked: each one's label, its joins and its possible joins, a
    join as ``(edge_a, end_a, edge_b, end_b)``. The possible ones are ``None`` where the record
    has no such group: it was written before 1.20.0, or stitched from the images alone."""
    cuts = []
    for it in record["interfaces"]:
        label = it["label"]
        if not isinstance(label, str):
            raise ValueError("an interface label is not text")
        groups = [it["joins"], [p["join"] for p in it.get("possible") or []]]
        for j in itertools.chain(*groups):
            if not isinstance(j, list) or len(j) != 4 or not all(isinstance(v, int) for v in j):
                raise ValueError(f"a join of {label} is not four whole numbers")
        sure, possible = ({tuple(j) for j in group} for group in groups)
        cuts.append((label, sure, possible if "possible" in it else None))
    return cuts


def join_changes(before: tuple, now: tuple) -> dict:
    """
    What became of a cut's joins.

    :param before: ``(sure, possible)``, two sets of joins; ``possible`` is ``None`` for a
        record with one group (:func:`cut_joins`), and ``sure`` then holds all its joins.
    :param now: the same of the later record.
    :return: ``before``, ``now``, ``possible_before``, ``possible_now``: how many joins each
        group has (``None``: no such group); ``kept``: how many stayed sure; and, each a sorted
        list of joins: ``added`` (sure now, in neither group before), ``removed`` (sure before,
        in neither group now), ``to_possible``, ``to_sure`` (went from one group to the other),
        ``possible_added`` and ``possible_removed`` (possible in one record, in neither group of
        the other).
    """
    (sure_b, possible_b), (sure_n, possible_n) = before, now
    maybe_b, maybe_n = possible_b or set(), possible_n or set()
    lists = {
        "added": sure_n - sure_b - maybe_b,
        "removed": sure_b - sure_n - maybe_n,
        "to_possible": sure_b & maybe_n,
        "to_sure": maybe_b & sure_n,
        "possible_added": maybe_n - maybe_b - sure_b,
        "possible_removed": maybe_b - maybe_n - sure_n,
    }
    return {
        "before": len(sure_b),
        "now": len(sure_n),
        "possible_before": None if possible_b is None else len(possible_b),
        "possible_now": None if possible_n is None else len(possible_n),
        "kept": len(sure_b & sure_n),
        **{name: [list(j) for j in sorted(joins)] for name, joins in lists.items()},
    }


# How the check names a join's change: the list of join_changes, and the words for it.
_CHANGES = (
    ("added", "new"),
    ("to_sure", "now sure"),
    ("to_possible", "now possible"),
    ("removed", "gone"),
)
_POSSIBLE_CHANGES = (("possible_added", "new possible"), ("possible_removed", "possible gone"))


def _changes(cut: dict) -> list[tuple[str, list]]:
    """What changed among a cut's joins (:func:`join_changes`): ``[(words, joins)]``. Against a
    record with one group of joins, a new possible join is no change to its joins."""
    names = _CHANGES if cut["possible_before"] is None else _CHANGES + _POSSIBLE_CHANGES
    return [(words, cut[name]) for name, words in names if cut[name]]


def _changes_text(cuts: list[dict]) -> str | None:
    """``joins changed at 2 of 5 cuts (3 new, 1 gone)``, or ``None`` where none did."""
    changed = [c for c in map(_changes, cuts) if c]
    if not changed:
        return None
    count: dict[str, int] = {}
    for words, joins in itertools.chain(*changed):
        count[words] = count.get(words, 0) + len(joins)
    text = ", ".join(f"{count[w]} {w}" for _, w in _CHANGES + _POSSIBLE_CHANGES if w in count)
    return f"joins changed at {len(changed)} of {len(cuts)} cuts ({text})"


def _cut_text(cut: dict) -> str:
    """Where the bundle's joins at one cut went, and what is new."""
    n = {name: len(cut[name]) for name, _ in _CHANGES + _POSSIBLE_CHANGES}
    one_group = cut["possible_before"] is None
    text = (
        f"{cut['before']} {'joins' if one_group else 'sure joins'} in the bundle: "
        f"{cut['kept']} still sure, {n['to_possible']} now possible, {n['removed']} gone"
    )
    if not one_group:
        still = cut["possible_before"] - n["to_sure"] - n["possible_removed"]
        text += (
            f"; {cut['possible_before']} possible joins: {n['to_sure']} now sure, "
            f"{still} still possible, {n['possible_removed']} gone"
        )
    return f"{text}; new: {n['added']} sure, {n['possible_added']} possible"


def _record(data: bytes):
    """A record's cuts (:func:`cut_joins`) and poses, checked: ``(cuts, [Pose] | None)``."""
    from pandorica.stitch.transform.solver import Pose

    r = json.loads(data)
    cuts = cut_joins(r)
    try:
        poses = [Pose.from_dict(p) for p in r["poses"]]
    except Exception:  # noqa: BLE001 - the joins are still compared
        poses = None
    return cuts, poses


def _field_corners(manifest: dict) -> list[np.ndarray | None]:
    """Each section's field (Å, its graph's frame, which loading puts on the volume's first
    voxel): the corners of its volume, from the header's shape and pixel size; ``None`` for a
    section without a volume."""
    settings = manifest.get("settings") if isinstance(manifest.get("settings"), dict) else {}
    out = []
    for entry in manifest.get("sections") or []:
        try:
            h = _header(str(entry.get("name")), entry)
            px = settings.get("force_pixel_size") or h["pixel_size"] or settings.get("pixel_size")
            _, ny, nx = h["shape"]
            w, hgt = nx * _number(px, "pixel size"), ny * _number(px, "pixel size")
            corners = np.array([[0.0, 0.0], [w, 0.0], [0.0, hgt], [w, hgt]])
            out.append(corners)
        except Exception:  # noqa: BLE001 - no volume: the pose is compared at the origin
            out.append(None)
    return out


def _pose_change(before, now, corners) -> tuple[float, float]:
    """The largest move of a pose over ``corners`` (Å; the origin when ``None``) and the change
    of its angle (degrees)."""
    pts = np.zeros((1, 2)) if corners is None else corners
    moved = np.linalg.norm(now.apply(pts) - before.apply(pts), axis=1)
    turn = abs((now.angle - before.angle + 180.0) % 360.0 - 180.0)
    return float(moved.max()), float(turn)


def _cuts(bundled: bytes, replayed: bytes, corners) -> tuple[list[dict], list[str]]:
    """Per cut of the bundle's record: what became of its joins in the replay's
    (:func:`join_changes`), and the largest change of the cut's pose (the upper section on the
    lower, as the score compares poses)."""
    notes: list[str] = []
    try:
        cuts_b, poses_b = _record(bundled)
    except Exception as e:  # noqa: BLE001 - a crafted or damaged record
        return [], [f"the bundle's stitch_record.json could not be read: {type(e).__name__}: {e}"]
    try:
        cuts_n, poses_n = _record(replayed)
    except Exception as e:  # noqa: BLE001
        return [], [f"the replay's stitch_record.json could not be read: {type(e).__name__}: {e}"]
    now = {label: groups for label, *groups in cuts_n}
    out = []
    for k, (label, *before) in enumerate(cuts_b):
        if label not in now:
            notes.append(f"the cut {label} of the bundle is not in the replay's record")
            continue
        entry = {"label": label, **join_changes(before, now[label])}
        entry |= {"pose_A": None, "pose_deg": None}
        ok = poses_b is not None and poses_n is not None and len(poses_b) == len(poses_n)
        if ok and k + 1 < len(poses_b):
            rel_b = poses_b[k].inverse().compose(poses_b[k + 1])
            rel_n = poses_n[k].inverse().compose(poses_n[k + 1])
            field_k = corners[k + 1] if k + 1 < len(corners) else None
            entry["pose_A"], entry["pose_deg"] = _pose_change(rel_b, rel_n, field_k)
        out.append(entry)
    if _one_group(out):
        notes.append(
            "the bundle's record is from before 1.20.0 and has one group of joins: each is looked "
            "for among the replay's sure and possible joins"
        )
    return out, notes


def _one_group(cuts: list[dict]) -> bool:
    """Whether the bundle's record has one group of joins where the replay's has two."""
    return any(c["possible_before"] is None and c["possible_now"] is not None for c in cuts)


def compare(bundle, output_dir, notes=(), written=None) -> Comparison:
    """
    Compare a replay's outputs in ``output_dir`` with the bundle's ``run/`` copies and write
    ``output_dir/replay_check.txt``.

    The graphs are compared byte for byte (beside an IMOD model, the bundle's Amira copy of
    the graph is not an output of the replay and is left out), the record byte for byte once
    its ``pandorica_version`` is set equal to the bundle's. Per cut: which joins are still sure, now
    possible, gone or new, and the largest move of the cut's pose (Å, over the upper section's
    field) and of its angle (degrees). When the bundle was made on another machine (system,
    processor, linear-algebra library, thread settings) the verdict names it: differences in the
    last digits are expected there.

    :param bundle: a :class:`~pandorica.share.bundle.Bundle` or its path.
    :param notes: lines for the check's notes (what :func:`replay` changed about the run).
    :param written: what the replay wrote (``run_stitch``'s result): only the graphs and the
        record it names are its outputs, whatever else ``output_dir`` holds. ``None``: the files
        ``output_dir`` holds are taken as the outputs.
    """
    from pandorica import __version__

    if not isinstance(bundle, Bundle):
        with Bundle(bundle) as b:
            return compare(b, output_dir, notes, written)
    out = Path(output_dir)
    m = bundle.manifest
    run = {n[len("run/") :] for n in bundle.names() if n.startswith("run/")}
    expected = [n for n in COMPARED if n in run]
    if _IMOD_GRAPH in run and _AMIRA_GRAPH in expected:
        expected.remove(_AMIRA_GRAPH)
    if written is None:
        produced = [n for n in COMPARED if (out / n).is_file()]
    else:
        wrote = {os.path.basename(str(written[k])) for k in _WRITTEN if written.get(k)}
        produced = [n for n in COMPARED if n in wrote]
    if _IMOD_GRAPH in produced and _AMIRA_GRAPH in produced and _AMIRA_GRAPH not in expected:
        produced.remove(_AMIRA_GRAPH)
    names = expected + [n for n in produced if n not in expected]
    notes = list(notes)
    cuts: list[dict] = []
    if _RECORD in expected and _RECORD in produced:
        cuts, more = _cuts(
            bundle.read_bytes(f"run/{_RECORD}"), (out / _RECORD).read_bytes(), _field_corners(m)
        )
        notes += more
    files: dict[str, str] = {}
    differs: list[str] = []
    versions = None
    for name in names:
        if name not in expected:
            files[name] = "written by the replay, not in the bundle"
            differs.append(f"{name} not in the bundle")
            continue
        if name not in produced:
            files[name] = "in the bundle, not written by the replay"
            differs.append(f"{name} not written")
            continue
        bundled = bundle.read_bytes(f"run/{name}")
        replayed = (out / name).read_bytes()
        if name == _RECORD:
            replayed, versions = _version_set_equal(replayed, bundled)
        if replayed != bundled:
            files[name] = "differs"
            differs.append(name)
        elif name == _RECORD and versions is not None:
            files[name] = (
                "same bytes once pandorica_version is set equal "
                f"(bundle {versions[0]}, replay {versions[1]})"
            )
        else:
            files[name] = "same bytes"
    if _RECORD not in expected:
        notes.append(
            f"the bundle holds no {_RECORD}: its run did not finish (status {m.get('status')})"
        )
    same = bool(names) and not differs and _RECORD in expected
    made, here = m.get("machine"), _this_machine()
    machine = None if _decides(made) == _decides(here) else _describe_machine(made)
    if same:
        verdict = "same as the bundle"
        if machine is not None:
            verdict += f", which was made on {machine}"
    else:
        what = list(differs)
        changed = _changes_text(cuts)
        if changed is not None:
            what.append(changed)
        if not names:
            what.append("nothing to compare")
        verdict = "differs: " + "; ".join(what) if what else "differs"
        if machine is not None:
            verdict += (
                f"; the bundle was made on {machine}: differences in the last digits are expected"
            )
    comparison = Comparison(same, verdict, files, cuts, machine, notes)
    comparison.lines = _check_lines(bundle, comparison, __version__, _describe_machine(here))
    (out / CHECK_NAME).write_text("\n".join(comparison.lines) + "\n", encoding="utf-8")
    return comparison


def _check_lines(bundle: Bundle, c: Comparison, version: str, here: str) -> list[str]:
    m = bundle.manifest
    lines = [
        "PANDORICA replay check",
        "",
        f"  bundle   : {bundle.path.name}",
        f"  made by  : pandorica {m.get('pandorica_version')} on "
        f"{_describe_machine(m.get('machine'))}, the run {m.get('status')}",
        f"  replayed : pandorica {version} on {here}",
        f"  verdict  : {c.verdict}",
        "",
        "Outputs (the replay's against the bundle's run/ copies)",
    ]
    width = max((len(n) for n in c.files), default=0)
    lines += [f"  {name:<{width}} : {state}" for name, state in c.files.items()]
    if c.cuts:
        lines += ["", "Cuts (the joins in the record's terms: edge and end in each section)"]
        for cut in c.cuts:
            if cut["pose_A"] is None:
                pose = "the pose not compared"
            else:
                pose = f"the pose moved at most {cut['pose_A']:.2f} Å and {cut['pose_deg']:.4f}°"
            lines.append(f"  {cut['label']}: {_cut_text(cut)}; {pose}")
            lines += [f"    {words:<13} {j}" for words, joins in _changes(cut) for j in joins]
    if c.notes:
        lines += ["", "Notes"] + [f"  {note}" for note in c.notes]
    return lines


# --------------------------------------------------------------------------- #
# The replay
# --------------------------------------------------------------------------- #
def _fresh_folder(path: Path) -> Path:
    """``path`` as an empty folder: whatever was there (a folder, a file, a link) removed."""
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)
    path.mkdir()
    return path


def write_inputs(bundle: Bundle, folder: Path) -> dict[str, str]:
    """
    Write the bundle's ``inputs/`` into ``folder`` (new and empty) under each entry's file
    name only, checked against the manifest (:func:`_inputs`, :func:`_sections`); a file is
    never written through a link.

    :return: the volumes' header stubs written, ``{real path: section name}``, for
        :func:`inputs_overlay`.
    """
    inputs = _inputs(bundle)
    sections = _sections(bundle, inputs)
    for base, entry in inputs.items():
        with open(Path(folder) / base, "xb") as f:
            f.write(bundle.read_bytes(entry))
    return {
        os.path.realpath(Path(folder) / s["volume"]): name
        for name, s in sections.items()
        if s.get("volume")
    }


def inputs_overlay(bundle: Bundle, stubs: dict[str, str]):
    """The volume overlay under which each header stub :func:`write_inputs` wrote opens as its
    section's :class:`BundleVolume` (a context manager)."""
    from pandorica.io.volume import volume_overlay

    def resolve(path, downscale):
        section = stubs.get(os.path.realpath(path))
        return None if section is None else BundleVolume(bundle, section, downscale, path)

    return volume_overlay(resolve)


def replay(bundle_path, output_dir, log=print, **overrides) -> dict:
    """
    Rerun a case bundle into ``output_dir`` and check the result against the bundle.

    Steps: the manifest read; ``inputs/`` written to ``output_dir/.bundle_inputs/`` (emptied
    first) under each entry's file name only; the stitch run there with the bundle's settings
    (``run_stitch``; the input and output folders replaced, without sharing, ``replay`` set),
    every volume served by a :class:`BundleVolume`; then :func:`compare`. A setting the
    current ``run_stitch`` does not take is dropped, one the bundle lacks takes its default, and
    a block of the stitched volume the density step asks for and the bundle cannot give is not
    measured: ``replay_check.txt`` notes each.

    :param bundle_path: the bundle (``pandorica_case_*.zip``).
    :param output_dir: where the replay writes its outputs (made when missing).
    :param log: receives the run's terminal lines, as ``run_stitch``'s ``log``.
    :param overrides: settings that replace the bundle's (``workers``, ``use_gpu`` ...).
    :return: the dict ``run_stitch`` returns, plus ``comparison`` (a :class:`Comparison`) and
        ``check`` (the path of ``replay_check.txt``).
    :raises MissingBundleData: the run needed something the bundle does not hold.
    :raises ValueError: the bundle is not a well-formed case bundle (an input with a path in
        its name, a malformed manifest); ``output_dir`` holds a stitch run's results (its
        ``stitch_record.json`` without a ``replay_check.txt``), which the replay would overwrite.
    """
    from pandorica.share.stitched import StitchedView, bundle_source
    from pandorica.stitch.cli import run_stitch

    fixed = sorted(set(overrides) & set(_FIXED))
    if fixed:
        raise TypeError(f"replay sets {', '.join(fixed)} itself")
    out = Path(output_dir)
    if (out / _RECORD).exists() and not (out / CHECK_NAME).exists():
        raise ValueError(
            f"OUTPUT holds a stitch run's results: choose an empty folder ({out} has "
            f"{_RECORD} and no {CHECK_NAME}; an earlier replay's folder may be used again)"
        )
    with Bundle(bundle_path) as bundle:
        _sections(bundle, _inputs(bundle))  # a malformed bundle is refused before any write
        settings, notes = _settings(bundle, run_stitch)
        settings.update(overrides)
        out.mkdir(parents=True, exist_ok=True)
        folder = _fresh_folder(out / INPUTS_FOLDER)
        stubs = write_inputs(bundle, folder)
        # A density block the bundle lacks, or every block when this replay places the
        # sections otherwise, is rebuilt from the bundle's full arrays, placed as this
        # replay's export places them. The builder reads the bundle's full arrays only from
        # its first render on: a replay the stored blocks serve whole never touches them.
        source = ReplaySource(
            bundle,
            make_builder=lambda geometry: StitchedView(
                geometry, make_source=lambda: bundle_source(bundle)
            ),
        )

        with inputs_overlay(bundle, stubs):
            written = run_stitch(
                str(folder),
                str(out),
                **settings,
                share=False,
                share_consent=None,
                replay=source,
                log=log,
            )
        lacking = source.crops.lacking
        if lacking:
            notes.append(
                "the clean-up's image step asked for places the bundle does not hold, and did not "
                f"measure what needs them ({len(lacking)}); the first: {lacking[0]}"
            )
        comparison = compare(bundle, out, notes, written)
    return {**written, "comparison": comparison, "check": str(out / CHECK_NAME)}
