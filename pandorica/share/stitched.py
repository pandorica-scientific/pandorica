# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The stitched-box builder: any box of the stitched volume, rendered from full-resolution boxes
of its sections as the export writes it on the processor.

How exact: bit for bit on the machine and linear-algebra library that made the bundle
(measured on macOS with Accelerate). Elsewhere, rare voxels may differ by one grey level: the
pose's matrix product may round a window's sampling coordinates otherwise than the whole
canvas' in their last bit (see :func:`pandorica.stitch.stitch._window_coords`).

:class:`StitchedView` places each section as the export placed it (an
:class:`~pandorica.share.capture.ExportGeometry`) and warps the section boxes a *source* gives
through the export's own per-slice step (:func:`pandorica.stitch.stitch._warp_window`): the
same output points, the same inverse warp field of each slice (warm-started slice by slice
from the section's first, as the export finds it), the same interpolation and rounding. A
replay uses it to rebuild the density blocks a bundle lacks or that do not apply
(:func:`bundle_source`: the bundle's ``full`` arrays); the seam inspector uses it, in lenient
mode, to show crops around the seam ends (what the bundle lacks is black).

A volume written on a graphics card differs from the processor's by at most one grey level:
the card truncates where the processor rounds (``pandorica/stitch/accel.py``). The density
blocks a bundle stores keep a replay exact on every device.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict

import numpy as np

from pandorica.share.errors import MissingBundleData

KEEP_EVERY = 16  # the builder always keeps the inverse field of every this-many-th slice
# The most bytes of inverse fields the builder keeps for one section: every slice it computes
# while they fit (see _Inverses for what it drops beyond). A field of a node per pixel
# (coarse_px 0) on a 4096 px canvas alone fills it: only every KEEP_EVERY-th is kept then.
FIELD_CACHE_BYTES = 256 * 2**20
Z_BLOCK = 16  # slices sampled from one source box (the depth of a full array's chunk)


def _box_text(lo, hi) -> str:
    """A box ``[lo, hi)`` as messages name it: ``z 0-15, y 64-127, x 0-63``."""
    return ", ".join(
        f"{axis} {int(a)}-{int(b) - 1}" for axis, a, b in zip("zyx", lo, hi, strict=True)
    )


class _Inverses:
    """
    The inverse warp field of each slice of one section, as the export's warm-started
    sequence gives it (:class:`~pandorica.stitch.stitch._SliceInverse`, asked from the
    section's first slice in order).

    Keeps the field of every slice it computes while the fields it holds fit in
    :data:`FIELD_CACHE_BYTES`. Beyond, it drops the least recently used of those the render
    under way does not ask for (:attr:`needed`); when none is left, the newest of those it
    asks for (the new one first). A render asks its slices in order: dropping the least
    recently used of them would drop, each time, the very slices the next render over them
    asks next; this way a later render computes only those that do not fit. The field of every
    :data:`KEEP_EVERY`-th slice is never dropped (a budget too small for one field keeps just
    those, as before), and the last slice computed is held besides, to go on from. Any other
    slice is reached from the nearest kept one at or below it, through the same steps the
    export took, so to the same bits.
    """

    def __init__(self, grid, bottom, top, n_slices: int):
        self._args = (grid, bottom, top, int(n_slices))
        self.warped = bottom is not None or top is not None
        self.budget = int(FIELD_CACHE_BYTES)
        self.kept: OrderedDict[int, np.ndarray] = OrderedDict()  # least recently used first
        self.held = 0  # the bytes of the fields in kept
        self.needed = range(0)  # the slices the render under way asks for
        self._sequence = None
        self._at: int | None = None  # the last slice computed
        self._e = None  # and its field

    def _new(self):
        from pandorica.stitch.stitch import _SliceInverse

        return _SliceInverse(*self._args)

    def _keep(self, s: int, e: np.ndarray) -> None:
        self.kept[s] = e
        self.held += e.nbytes
        if self.held <= self.budget:
            return
        others = [t for t in self.kept if t % KEEP_EVERY]  # least recently used first
        spare = [t for t in others if t not in self.needed]
        asked = [t for t in reversed(others) if t in self.needed]  # the newest first: s
        for t in spare + asked:
            self.held -= self.kept.pop(t).nbytes
            if self.held <= self.budget:
                return

    def __call__(self, k: int):
        """Slice ``k``'s node field, or ``None`` when no warp applies."""
        if not self.warped:
            return None
        if k in self.kept:
            self.kept.move_to_end(k)
            return self.kept[k]
        if self._at == k:
            return self._e
        j = max((s for s in self.kept if s <= k), default=None)
        if self._at is not None and self._at < k and (j is None or self._at >= j):
            sequence, at, e = self._sequence, self._at, self._e  # go on
        elif j is None:
            sequence, at, e = self._new(), None, None  # from the first slice
        else:
            sequence, at, e = self._new(), j, self.kept[j]  # from the nearest kept slice
            sequence.resume(j, e)
        for s in range(0 if at is None else at + 1, k + 1):
            e = sequence(s)
            self._keep(s, e)
        self._sequence, self._at, self._e = sequence, k, e
        return e


class _Needs:
    """
    What the samples of one window read of a section ``h x w``. scipy's ``mode="constant"``
    gives 0 for a sample outside ``[0, n - 1]`` on any axis and reads nothing for it; a sample
    inside reads the voxels ``floor`` and ``floor + 1`` of each axis (``floor + 1`` left out at
    the section's last voxel, where its weight is 0).
    """

    def __init__(self, coords: np.ndarray, h: int, w: int):
        r, c = coords
        self.inside = (r >= 0) & (r <= h - 1) & (c >= 0) & (c <= w - 1)
        self.any = bool(self.inside.any())
        if not self.any:
            return
        self.r0 = np.floor(r[self.inside]).astype(np.int64)
        self.c0 = np.floor(c[self.inside]).astype(np.int64)
        self.r1 = np.minimum(self.r0 + 1, h - 1)
        self.c1 = np.minimum(self.c0 + 1, w - 1)
        self.rows = (int(self.r0.min()), int(self.r1.max()) + 1)
        self.cols = (int(self.c0.min()), int(self.c1.max()) + 1)

    def held(self, cover: np.ndarray, r_lo: int, c_lo: int) -> np.ndarray:
        """Of the samples inside, those whose four voxels ``cover`` (a box from row ``r_lo``
        and column ``c_lo``) holds."""
        r0, r1, c0, c1 = self.r0 - r_lo, self.r1 - r_lo, self.c0 - c_lo, self.c1 - c_lo
        return cover[r0, c0] & cover[r0, c1] & cover[r1, c0] & cover[r1, c1]


class StitchedView:
    """
    Boxes of the stitched volume, rendered as the export on the processor writes them.

    :param geometry: how the export placed each section
        (:class:`~pandorica.share.capture.ExportGeometry`): a bundle's, or the one a replay's
        export computed.
    :param source: ``source(section_index, lo, hi, lenient) -> (data, coverage)``: the box
        ``[lo, hi)`` (voxels ``z, y, x`` of the section volume as the export read it, inside
        it) in the volume's type, and ``coverage``, a ``bool`` mask of the voxels it holds, or
        ``None`` when it holds them all. With ``lenient`` a source fills what it lacks with 0;
        without, it may raise :class:`~pandorica.share.errors.MissingBundleData` instead. The
        builder asks leniently and checks the voxels each sample reads itself. A source may
        name itself in messages (``holder``) and say which decimation it serves
        (``downscale``). :func:`bundle_source` and :func:`volume_source` make one.
    :param make_source: instead of ``source``, what makes it (no arguments), called on the
        first render: a view that never renders never makes its source (a replay's builder,
        when the bundle serves every block).

    How exact: to the bit on the machine and linear-algebra library that wrote the volume
    (measured on macOS with Accelerate). Elsewhere, rare voxels may differ by one grey level:
    the pose's matrix product may round a window's sampling coordinates otherwise than the
    whole canvas' in their last bit (:func:`pandorica.stitch.stitch._window_coords`).

    Memory: per section, the inverse fields of the slices computed, up to
    :data:`FIELD_CACHE_BYTES` (:class:`_Inverses` says which it drops), and always of every
    :data:`KEEP_EVERY`-th slice and of the last one computed; per render, the source box and
    the sampling coordinates of :data:`Z_BLOCK` slices of the window. :meth:`render` holds a
    lock: two threads may render at once.
    """

    def __init__(self, geometry, source=None, *, make_source=None):
        if (source is None) == (make_source is None):
            raise ValueError("a stitched view needs a source, or a way to make one")
        self.geometry = geometry
        self._source = source
        self._make_source = make_source
        self.shape = (geometry.full_z, geometry.hc, geometry.wc)
        self.dtype = np.dtype(geometry.dtype).newbyteorder("=")
        self._out_dtype = np.dtype(geometry.dtype)  # what the export casts to
        self._grid = geometry.grid()
        self._inverses: dict[int, _Inverses] = {}
        self._lock = threading.Lock()

    @property
    def source(self):
        """The source; made on first use when the view was given ``make_source`` (a render
        holds the lock, so it is made once)."""
        if self._source is None:
            self._source = self._make_source()
        return self._source

    @property
    def _holder(self) -> str:
        return getattr(self.source, "holder", "the source")

    def render(self, lo_zyx, hi_zyx, lenient: bool = False):
        """
        The box ``[lo, hi)`` of the stitched volume (voxels ``z, y, x``, inside it), in the
        volume's type (native byte order).

        :param lenient: fill each voxel whose samples read what the source lacks with 0, and
            return ``(block, coverage)``: ``coverage`` is ``False`` exactly there (a voxel
            that reads nothing, beyond every section, is covered and 0, as the export wrote
            it).
        :raises MissingBundleData: without ``lenient``, when a sample reads a voxel the
            source lacks, naming the section and the voxels.
        :raises ValueError: for a box that does not lie inside the stitched volume.
        """
        lo = np.asarray(lo_zyx, dtype=np.int64).reshape(-1)
        hi = np.asarray(hi_zyx, dtype=np.int64).reshape(-1)
        if lo.shape != (3,) or hi.shape != (3,):
            raise ValueError("a box has three axes (z, y, x)")
        if np.any(lo < 0) or np.any(hi > self.shape) or np.any(hi < lo):
            raise ValueError(
                f"the box {tuple(int(v) for v in lo)}..{tuple(int(v) for v in hi)} does not lie "
                f"inside the stitched volume {self.shape}"
            )
        out = np.zeros(tuple(int(v) for v in hi - lo), self._out_dtype)
        cover = np.ones(out.shape, bool)
        if out.size:
            with self._lock:
                self._render(lo, hi, out, cover, lenient)
        out = out.astype(self.dtype, copy=False)
        return (out, cover) if lenient else out

    def _render(self, lo, hi, out, cover, lenient) -> None:
        from pandorica.stitch.stitch import _window_points

        g = self.geometry
        source = self.source
        d = getattr(source, "downscale", None)
        if d is not None and int(d) != g.downscale:
            if not lenient:
                raise MissingBundleData(
                    f"{self._holder} are at downscale {int(d)}: they do not serve a stitched "
                    f"volume made at downscale {g.downscale}"
                )
            source = _holds_nothing
        names = getattr(self.source, "names", None)
        if names is not None and list(names) != list(g.names):
            raise ValueError(
                f"{self._holder} hold the sections {', '.join(names)}; the stitched volume is "
                f"made of {', '.join(g.names)}"
            )
        window = (int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2]))
        pts = _window_points(window)
        for i, (z0, n) in enumerate(zip(g.z0, g.n_slices, strict=True)):
            a, b = max(int(lo[0]), z0) - z0, min(int(hi[0]), z0 + n) - z0
            if a >= b:
                continue
            at = slice(z0 + a - int(lo[0]), z0 + b - int(lo[0]))
            box = (lo, hi)
            self._section(source, i, a, b, window, pts, box, out[at], cover[at], lenient)

    def _fields(self, i: int) -> _Inverses:
        """Section ``i``'s inverse fields, as the export blends them: the low face carries
        +½ of the cut below, the high face −½ of the cut above."""
        if i not in self._inverses:
            f = self.geometry.fields
            low = f[i - 1] if i >= 1 else None
            high = f[i] if i < len(f) else None
            bottom = 0.5 * low if low is not None else None
            top = -0.5 * high if high is not None else None
            self._inverses[i] = _Inverses(self._grid, bottom, top, self.geometry.n_slices[i])
        return self._inverses[i]

    def _section(self, source, i, a, b, window, pts, box, out, cover, lenient) -> None:
        """Slices ``a..b-1`` of section ``i`` into ``out`` (and ``cover``), :data:`Z_BLOCK`
        slices from one source box at a time."""
        from pandorica.stitch.stitch import _window_coords

        g = self.geometry
        h, w = g.section_hw[i]
        inv = g.inverses[i]
        fields = self._fields(i)
        fields.needed = range(a, b)  # over the budget, these are the last fields dropped
        coords = needs = last = None
        k0 = a
        while k0 < b:
            k1 = min(b, (k0 // Z_BLOCK + 1) * Z_BLOCK)
            block = []
            for k in range(k0, k1):
                e = fields(k)
                if coords is None or e is not last:  # a section without a warp: once
                    coords = _window_coords(inv, pts, self._grid, e, window)
                    needs = _Needs(coords, h, w)
                    last = e
                block.append((coords, needs))
            at = slice(k0 - a, k1 - a)
            self._sample(source, i, k0, k1, block, window, box, out[at], cover[at], lenient)
            k0 = k1

    def _sample(self, source, i, k0, k1, block, window, box, out, cover, lenient) -> None:
        """Slices ``k0..k1-1`` of section ``i`` from one source box: the smallest that holds
        every voxel their samples read."""
        from pandorica.stitch.stitch import _warp_window

        reading = [n for _, n in block if n.any]
        if not reading:
            return  # every sample lies beyond the section: 0, as the export wrote it
        r_lo, r_hi = min(n.rows[0] for n in reading), max(n.rows[1] for n in reading)
        c_lo, c_hi = min(n.cols[0] for n in reading), max(n.cols[1] for n in reading)
        lo, hi = (k0, r_lo, c_lo), (k1, r_hi, c_hi)
        data, have = source(i, lo, hi, True)
        data = np.asarray(data)
        want = (k1 - k0, r_hi - r_lo, c_hi - c_lo)
        if data.shape != want or (have is not None and np.shape(have) != want):
            raise ValueError(
                f"the source gave {data.shape} voxels for the box {_box_text(lo, hi)} of "
                f"section {self.geometry.names[i]}"
            )
        hw = out.shape[1:]
        for j, (coords, needs) in enumerate(block):
            if not needs.any:
                continue
            held = None if have is None else needs.held(np.asarray(have[j]), r_lo, c_lo)
            lacking = held is not None and not held.all()
            if lacking and not lenient:
                raise self._missing(i, k0 + j, needs, ~held, box)
            sl, _ = _warp_window(
                data[j],
                None,
                None,
                self._grid,
                None,
                window,
                self._out_dtype,
                src_lo=(r_lo, c_lo),
                coords=coords,
            )
            if lacking:
                dark = np.zeros(needs.inside.shape, bool)
                dark[needs.inside] = ~held
                dark = dark.reshape(hw)
                sl[dark] = 0
                cover[j][dark] = False
            out[j] = sl

    def _missing(self, i, k, needs, bad, box) -> MissingBundleData:
        """The error for the samples ``bad`` of slice ``k`` of section ``i``: the box of the
        voxels they read (some of which may be held)."""
        rows = np.concatenate([needs.r0[bad], needs.r1[bad]])
        cols = np.concatenate([needs.c0[bad], needs.c1[bad]])
        among = _box_text((k, rows.min(), cols.min()), (k + 1, rows.max() + 1, cols.max() + 1))
        return MissingBundleData(
            f"the box {_box_text(*box)} of the stitched volume is made from voxels of the "
            f"section that are not in {self._holder}, among {among}",
            self.geometry.names[i],
        )


def _holds_nothing(section_index, lo, hi, lenient):
    """A source that holds no voxel (in lenient mode, for sources of another decimation)."""
    shape = tuple(int(b) - int(a) for a, b in zip(lo, hi, strict=True))
    return np.zeros(shape, np.uint8), np.zeros(shape, bool)


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
class BundleSource:
    """
    A case bundle's ``full`` arrays (``volumes/<section>/full``, full resolution, sparse, in
    the input's type) as a :class:`StitchedView`'s source. The sections are taken in the order
    of the bundle's ``geometry/export.json`` (else of its manifest). Lenient, a chunk the bundle
    lacks is 0 and not covered (all of a section without a ``full`` array); strict, it raises
    :class:`~pandorica.share.errors.MissingBundleData` naming the box.
    """

    holder = "the bundle's full-resolution boxes"
    downscale = 1

    def __init__(self, bundle):
        self.bundle = bundle
        self.names = self._names(bundle)
        self._arrays: dict[str, object] = {}

    @staticmethod
    def _names(bundle) -> list[str]:
        from pandorica.share.capture import GEOMETRY_JSON

        listed = None
        if GEOMETRY_JSON in bundle.names():
            d = json.loads(bundle.read_bytes(GEOMETRY_JSON))
            listed = d.get("names") if isinstance(d, dict) else None
        if listed is None:
            sections = bundle.manifest.get("sections")
            if isinstance(sections, list):
                listed = [s.get("name") if isinstance(s, dict) else None for s in sections]
        if not isinstance(listed, list) or not listed:
            raise ValueError("the bundle names no sections")
        if not all(isinstance(n, str) and n for n in listed) or len(set(listed)) < len(listed):
            raise ValueError("the bundle's sections need a name each")
        return list(listed)

    def _array(self, name: str):
        """The section's ``full`` array, or ``None`` when the bundle holds none."""
        if name not in self._arrays:
            try:
                self._arrays[name] = self.bundle.array(f"volumes/{name}/full")
            except MissingBundleData:
                self._arrays[name] = None
        return self._arrays[name]

    def __call__(self, section_index: int, lo, hi, lenient: bool):
        name = self.names[section_index]
        shape = tuple(int(b) - int(a) for a, b in zip(lo, hi, strict=True))
        arr = self._array(name)
        if arr is None:
            if not lenient:
                raise MissingBundleData(
                    f"the bundle lacks the box {_box_text(lo, hi)} at full resolution: it "
                    "holds no full-resolution boxes of the section",
                    name,
                )
            return np.zeros(shape, np.uint8), np.zeros(shape, bool)
        native = arr.dtype.newbyteorder("=")
        if lenient:
            data, cover = arr.read_lenient(lo, hi)
            return data.astype(native, copy=False), cover
        try:
            data = arr.read(lo, hi)
        except MissingBundleData as e:
            raise MissingBundleData(
                f"the bundle lacks part of the box {_box_text(lo, hi)} at full resolution "
                f"({e.what})",
                name,
            ) from None
        return data.astype(native, copy=False), None


def bundle_source(bundle) -> BundleSource:
    """The ``full`` arrays of an open :class:`~pandorica.share.bundle.Bundle` as a builder's
    source (:class:`BundleSource`)."""
    return BundleSource(bundle)


class VolumeSource:
    """
    Section volumes as a :class:`StitchedView`'s source; they hold every voxel.

    :param volumes: per section, its volume as the export read it (``None`` for a section
        without one): a reader of :mod:`pandorica.io` (a box through ``crop`` at full
        resolution, else from whole slices) or an array.
    """

    holder = "the section volumes"

    def __init__(self, volumes):
        self.volumes = list(volumes)

    def __call__(self, section_index: int, lo, hi, lenient: bool):
        from pandorica.io._raw import ZIndexedVolume

        vol = self.volumes[section_index]
        if vol is None:
            raise ValueError(f"no volume was given for section {section_index}, which has slices")
        (z0, y0, x0), (z1, y1, x1) = (tuple(int(v) for v in p) for p in (lo, hi))
        if hasattr(vol, "crop") and getattr(vol, "downscale", 1) == 1:
            block, _ = vol.crop((z0, y0, x0), (z1, y1, x1))
        elif isinstance(vol, ZIndexedVolume):
            block = vol[z0:z1][:, y0:y1, x0:x1]
        else:
            block = vol[z0:z1, y0:y1, x0:x1]
        return np.asarray(block), None


def volume_source(volumes) -> VolumeSource:
    """Section volumes (readers or arrays, one per section) as a builder's source
    (:class:`VolumeSource`)."""
    return VolumeSource(volumes)
