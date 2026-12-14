# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Slab-by-slab volume views shared by the format readers.

:class:`ZIndexedVolume` is the interface the stitcher reads volumes through: ``vol[k]``
(one Z index), ``vol[a:b:s]`` (a Z slice), ``len(vol)``, ``vol.shape``, ``vol.dtype`` and
``np.asarray(vol)``. Only the slices asked for are read, so a caller that walks a volume
slab by slab never holds a multi-GB volume. :class:`RawVolume` implements it for a raw
C-order lattice stored at a byte offset in a file (binary Amira lattices, MRC files).

Arrays always come out in this machine's byte order, whatever the file's.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from os import path as _osp
from os import remove, replace

import numpy as np

# Pixel sizes below this (Å) are placeholders, not calibrations: IMOD writes 1.0 Å when a
# file has no calibration, and binning such a file gives 2.0 Å. The stitcher's matching works
# in fixed lengths in Å, so a placeholder taken for a pixel size would wreck it.
PLACEHOLDER_PX_A = 2.5


def is_placeholder(px: float | None) -> bool:
    """True when ``px`` (Å) is missing, not positive, or below :data:`PLACEHOLDER_PX_A`."""
    return px is None or not np.isfinite(px) or px < PLACEHOLDER_PX_A


def f32(x: float) -> float:
    """A value read from a 32-bit float header field, as the shortest decimal that stores to
    the same 32-bit number: a cell of 2048 x 23.2 Å reads as 47513.6, not 47513.6015625.

    So a pixel size written as 23.2 Å reads back as 23.2 Å, as the decimal text of an Amira
    header gives it, and the same data stitch the same in either format.
    """
    return float(str(np.float32(x)))


class PartialFileWriter:
    """A file written as its data come, that exists under its name only when complete.

    The base of the volume writers. The bytes go to ``<path>.partial``; :meth:`close` checks
    that all ``nbytes`` data bytes came and then renames the file to ``path``, replacing an
    earlier file there only at that moment. An error, a wrong byte count or :meth:`abort`
    removes the partial file. If the rename itself fails (on Windows, an earlier file open in
    another program), the partial file is kept and the error names it.

    Subclasses implement ``_begin(f)`` (the header, before any data), ``_data(view)`` (a flat
    byte view of one :meth:`write`), ``_slab_end()`` and ``_finish(f)`` (after the last data).
    A context manager: leaving it normally closes, leaving it with an error aborts.
    """

    def __init__(self, path: str, nbytes: int):
        self.path = str(path)
        self.partial_path = self.path + ".partial"
        self.nbytes = int(nbytes)
        self.written = 0
        self._done = False
        self._f = open(self.partial_path, "wb")  # noqa: SIM115 - closed by close() or abort()
        try:
            self._begin(self._f)
        except BaseException:
            self.abort()
            raise

    def write(self, buf) -> None:
        """Append the data bytes of ``buf`` (bytes, or any C-contiguous array or buffer)."""
        view = memoryview(buf).cast("B")
        if self.written + view.nbytes > self.nbytes:
            raise ValueError(
                f"{_osp.basename(self.path)}: {self.written + view.nbytes} data bytes, "
                f"expected {self.nbytes}"
            )
        self._data(view)
        self.written += view.nbytes

    def end_slab(self) -> None:
        """Mark the end of one slab of slices (a section): see the subclass."""
        self._slab_end()

    def close(self) -> None:
        """Finish the file and give it its name; raises if a data byte is missing."""
        if self._done:
            return
        try:
            self._slab_end()
            if self.written != self.nbytes:
                raise ValueError(
                    f"{_osp.basename(self.path)}: {self.written} data bytes written, "
                    f"expected {self.nbytes}"
                )
            self._finish(self._f)
            self._f.close()
        except BaseException:
            self.abort()
            raise
        self._done = True
        try:
            replace(self.partial_path, self.path)
        except OSError as e:
            raise OSError(
                f"{_osp.basename(self.path)} is complete but could not replace the file of "
                f"that name ({e}); the new volume is in {self.partial_path}"
            ) from e

    def abort(self) -> None:
        """Stop writing and remove the partial file (nothing once the file was renamed)."""
        if self._done:
            return
        self._done = True
        with suppress(OSError):
            self._f.close()
        with suppress(OSError):
            remove(self.partial_path)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False

    def _begin(self, f) -> None:
        pass

    def _data(self, view: memoryview) -> None:
        self._f.write(view)

    def _slab_end(self) -> None:
        pass

    def _finish(self, f) -> None:
        pass


class BackgroundWriter:
    """Hand a writer's ``write`` and ``end_slab`` calls to one background thread.

    The caller goes on (warping the next chunk) while the drive writes. One worker runs
    the calls in the order given, so the file cannot depend on timing. The caller waits
    only while the bytes not yet written, plus the new buffer, would pass
    ``max_pending_bytes``; one buffer is always accepted, however large. A buffer handed to
    :meth:`write` belongs to the writer from then on: the caller must not change it.

    A call that fails in the worker raises its own exception in the caller, at the next
    :meth:`write`, :meth:`end_slab` or :meth:`close`; the caller never waits on a dead
    worker, as it waits on the calls, not on a queue. Then, and on :meth:`abort` or an error
    inside the ``with`` block, the calls not started are cancelled and the worker is waited
    for before the sink is aborted, so the sink's file is not removed while it is written.

    :param sink: a writer with ``write``, ``end_slab``, ``close`` and ``abort``, such as
        :class:`PartialFileWriter`.
    """

    def __init__(self, sink, max_pending_bytes: int = 512 << 20):
        self._sink = sink
        self._max = int(max_pending_bytes)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pandorica-writer")
        self._pending: deque[tuple[Future, int]] = deque()
        self._bytes = 0
        self._closed = False

    def write(self, buf) -> None:
        self._submit(self._sink.write, buf, nbytes=memoryview(buf).nbytes)

    def end_slab(self) -> None:
        self._submit(self._sink.end_slab)

    def close(self) -> None:
        """Wait for every call, stop the worker and close the sink."""
        if self._closed:
            return
        self._collect(wait_all=True)
        self._closed = True
        self._pool.shutdown(wait=True)
        self._sink.close()

    def abort(self) -> None:
        """Cancel the calls not started, wait for the worker, then abort the sink."""
        if self._closed:
            return
        self._closed = True
        for fut, _ in self._pending:
            fut.cancel()
        self._pending.clear()
        self._bytes = 0
        try:
            self._pool.shutdown(wait=True, cancel_futures=True)
        finally:  # a second Ctrl-C while waiting must not leave the partial file behind
            self._sink.abort()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False

    def _submit(self, fn, *args, nbytes: int = 0) -> None:
        if self._closed:
            raise ValueError("the writer is closed")
        self._collect(need=nbytes)
        self._pending.append((self._pool.submit(fn, *args), nbytes))
        self._bytes += nbytes

    def _collect(self, need: int = 0, wait_all: bool = False) -> None:
        """Take finished calls off the list, and wait for the oldest while ``need`` more
        bytes would pass the bound (or for all, with ``wait_all``). A failed call aborts
        the writer and raises its exception here."""
        while self._pending and (
            wait_all or self._pending[0][0].done() or self._bytes + need > self._max
        ):
            fut, n = self._pending.popleft()
            self._bytes -= n
            try:
                fut.result()
            except BaseException:
                self.abort()
                raise


# The most bytes a KeptCrops holds by default (a box past it is read back when asked for).
_KEPT_BUDGET_BYTES = 256 << 20


def _clip_box(shape, lo_zyx, hi_zyx) -> tuple[np.ndarray, np.ndarray]:
    """The box ``[lo, hi)`` (voxel indices ``z, y, x``) clipped to a volume of ``shape``:
    both corners inside it and ``lo <= hi`` (an empty box when it misses the volume)."""
    shape = np.asarray(shape)
    lo = np.clip(np.asarray(lo_zyx, dtype=np.int64), 0, shape)
    hi = np.maximum(np.clip(np.asarray(hi_zyx, dtype=np.int64), 0, shape), lo)
    return lo, hi


class KeptCrops:
    """
    Boxes of a volume kept from its slices as they are written, served as the file serves them.

    A step that reads small boxes of a volume the export is writing gets them from here,
    without reading the file back: on a spinning disk each slice of a box read back costs a
    seek (about 11 ms). :meth:`keep` names the boxes before the first slice is written;
    :meth:`write` takes the slices in Z order (through :class:`CopyingWriter`); :meth:`crop`
    answers as :meth:`RawVolume.crop` on the written file answers: the same clipping, the same
    first voxel, the same values in this machine's byte order. A box not kept (or not yet
    complete) is read from the file at ``path`` and counted in :attr:`read_back`.

    :param shape_zyx: the volume's ``(nz, ny, nx)``.
    :param dtype: the type the file's reader gives (the slices may come little-endian).
    :param path: the file the volume is written to.
    :param budget_bytes: the most bytes kept; a box past it is read back when asked for.
    :param on_crop: called with ``(lo, block)`` for every block :meth:`crop` returns, kept or
        read back: the clipped box's first voxel and a read-only view of the block (the case
        bundle keeps them). ``None``: nothing is called.
    """

    def __init__(
        self,
        shape_zyx,
        dtype,
        path: str,
        budget_bytes: int = _KEPT_BUDGET_BYTES,
        on_crop=None,
    ):
        self.shape = tuple(int(v) for v in shape_zyx)
        self.dtype = np.dtype(dtype).newbyteorder("=")
        self.path = path
        self.budget_bytes = int(budget_bytes)
        self.on_crop = on_crop
        self.kept_bytes = 0
        self.read_back = 0
        self._boxes: dict[tuple, tuple] = {}  # (lo, hi) asked -> (clipped lo, block)
        self._z = 0  # slices written so far (they come in Z order)
        self._file = None

    @staticmethod
    def _key(lo_zyx, hi_zyx) -> tuple:
        return tuple(int(v) for v in lo_zyx) + tuple(int(v) for v in hi_zyx)

    def keep(self, boxes: Iterable[tuple]) -> None:
        """
        Keep the boxes ``(lo, hi)`` (voxel indices ``z, y, x``, as :meth:`crop` is asked them,
        before clipping), in order of priority: a box is kept if it still fits the budget,
        else left to be read back. A box given twice is kept once.

        :raises ValueError: once a slice was written.
        """
        if self._z:
            raise ValueError("boxes are kept only before the first slice is written")
        for lo_zyx, hi_zyx in boxes:
            key = self._key(lo_zyx, hi_zyx)
            if key in self._boxes:
                continue
            lo, hi = _clip_box(self.shape, lo_zyx, hi_zyx)
            nbytes = int(np.prod(hi - lo)) * self.dtype.itemsize
            if self.kept_bytes + nbytes > self.budget_bytes:
                continue
            self._boxes[key] = (lo, np.empty(tuple(hi - lo), dtype=self.dtype))
            self.kept_bytes += nbytes

    def write(self, buf) -> None:
        """
        Copy the parts of the kept boxes in ``buf``: one slice ``[ny, nx]`` or several
        ``[k, ny, nx]``, next in Z order.

        :raises ValueError: when ``buf`` is not whole slices.
        """
        a = np.asarray(buf)
        ny, nx = self.shape[1:]
        if a.size % (ny * nx):
            raise ValueError(f"the volume is written in whole slices of {ny} x {nx} voxels")
        a = a.reshape(-1, ny, nx)
        z0, z1 = self._z, self._z + len(a)
        for lo, block in self._boxes.values():
            bz, by, bx = (int(v) for v in lo)
            nz, ny_b, nx_b = block.shape
            a0, a1 = max(z0, bz), min(z1, bz + nz)
            if a0 < a1:
                block[a0 - bz : a1 - bz] = a[a0 - z0 : a1 - z0, by : by + ny_b, bx : bx + nx_b]
        self._z = z1

    def crop(self, lo_zyx, hi_zyx) -> tuple[np.ndarray, np.ndarray]:
        """The block ``[lo, hi)``, clipped to the volume, and its first voxel (as
        :meth:`RawVolume.crop`): from memory when the box was kept and all its slices came,
        else read from the file."""
        entry = self._boxes.get(self._key(lo_zyx, hi_zyx))
        if entry is not None and self._z >= entry[0][0] + len(entry[1]):  # all its slices came
            block, lo = entry[1].copy(), entry[0].copy()
        else:
            if self._file is None:
                from pandorica.io.volume import open_volume_file  # imports this module

                self._file = open_volume_file(self.path)
            self.read_back += 1
            block, lo = self._file.crop(lo_zyx, hi_zyx)
        if self.on_crop is not None:
            view = np.asarray(block).view()
            view.flags.writeable = False
            self.on_crop(np.array(lo), view)
        return block, lo


class CopyingWriter:
    """Hand each buffer to every tap (a :class:`KeptCrops`, the run report's seam keeper; each
    has ``write(buf)``) as a read-only view, then to ``writer`` (``write`` and ``end_slab``, as
    :class:`BackgroundWriter` takes them)."""

    def __init__(self, writer, *taps):
        self._writer = writer
        self._taps = taps

    def write(self, buf) -> None:
        view = np.asarray(buf).view()
        view.flags.writeable = False
        for tap in self._taps:
            tap.write(view)
        self._writer.write(buf)

    def end_slab(self) -> None:
        self._writer.end_slab()


def copy_slab_files(slabs: Iterable[str], writer, block: int = 1 << 20) -> None:
    """Feed each raw slab file to ``writer`` in ``block``-byte reads, ``end_slab()`` after each."""
    for sp in slabs:
        with open(sp, "rb") as src:
            for buf in iter(lambda f=src: f.read(block), b""):
                writer.write(buf)
        writer.end_slab()


class ZIndexedVolume:
    """A read-only ``[Z, Y, X]`` volume read by Z index or Z slice.

    Subclasses set ``path``, ``format``, ``downscale``, ``shape`` (after decimation) and
    ``dtype`` (native), and implement :meth:`_read`. ``downscale`` decimates all three axes:
    Z indices count decimated slices.
    """

    ndim = 3
    path: str
    format: str
    downscale: int
    shape: tuple[int, int, int]
    dtype: np.dtype

    def __len__(self) -> int:
        return self.shape[0]

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self.path!r}, downscale={self.downscale}, "
            f"shape={self.shape}, dtype={self.dtype})"
        )

    def __getitem__(self, key) -> np.ndarray:
        n = self.shape[0]
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            k = int(key) + (n if int(key) < 0 else 0)
            if not 0 <= k < n:
                raise IndexError(f"slice {int(key)} out of range for a volume of {n} slices")
            return self._read(range(k, k + 1))[0]
        if isinstance(key, slice):
            return self._read(range(*key.indices(n)))
        raise TypeError(
            f"{type(self).__name__} takes one Z index or one Z slice, not {type(key).__name__}"
        )

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        arr = self[:]
        return arr if dtype is None else arr.astype(dtype, copy=False)

    def _read(self, ks: range) -> np.ndarray:  # pragma: no cover - abstract
        """Decimated slices ``ks`` as one ``[len(ks), Y', X']`` native-order array."""
        raise NotImplementedError


def _check_downscale(downscale) -> int:
    d = int(downscale)
    if d < 1:
        raise ValueError(f"downscale must be >= 1, got {downscale!r}")
    return d


class RawVolume(ZIndexedVolume):
    """A raw C-order ``[Z, Y, X]`` lattice at byte ``offset`` of a file, read slab by slab.

    :param path: the file.
    :param offset: byte offset of the first voxel.
    :param dims: ``(nz, ny, nx)`` of the full-resolution lattice.
    :param file_dtype: the stored data type, with its byte order (``>u2`` for big-endian).
    :param downscale: integer decimation step for all three axes (``>= 1``).
    :param flip_rows: reverse each slice in Y (for files stored top row first). The full
        slice is reversed before it is decimated, so the volume keeps its alignment.
    :param shift_signed_bytes: stored signed bytes come out as ``uint8`` shifted by 128.
    :param error: exception class raised for a file shorter than its header says.
    :raises error: on opening, when the file holds fewer voxels than ``dims`` says.
    """

    format = "raw"

    def __init__(
        self,
        path: str,
        offset: int,
        dims: tuple[int, int, int],
        file_dtype,
        *,
        downscale: int = 1,
        flip_rows: bool = False,
        shift_signed_bytes: bool = False,
        error: type[Exception] = ValueError,
    ):
        d = _check_downscale(downscale)
        self.path = path
        self.downscale = d
        self._dims = tuple(int(n) for n in dims)
        self._file_dtype = np.dtype(file_dtype)
        self._offset = int(offset)
        self._flip = bool(flip_rows)
        self._shift = bool(shift_signed_bytes)
        self._error = error
        if self._shift:
            self.dtype = np.dtype(np.uint8)
        else:
            self.dtype = self._file_dtype.newbyteorder("=")
        self.shape = tuple(-(-n // d) for n in self._dims)
        self._check_size()

    def _check_size(self) -> None:
        nz, ny, nx = self._dims
        voxels = nz * ny * nx
        have = (_osp.getsize(self.path) - self._offset) // self._file_dtype.itemsize
        if have < voxels:
            raise self._error(
                f"{_osp.basename(self.path)}: lattice has {max(have, 0)} voxels, "
                f"expected {voxels}"
            )

    def _read(self, ks: range) -> np.ndarray:
        _, ny, nx = self._dims
        d = self.downscale
        plane = ny * nx
        step_bytes = plane * self._file_dtype.itemsize
        with open(self.path, "rb") as f:
            if d == 1 and ks.step == 1 and len(ks) > 0:
                # One contiguous run of slices: a single read.
                f.seek(self._offset + ks.start * step_bytes)
                out = np.fromfile(f, dtype=self._file_dtype, count=len(ks) * plane)
                if out.size != len(ks) * plane:
                    self._short(ks.stop - 1)
                out = out.reshape(len(ks), ny, nx)
                if self._flip:
                    out = out[:, ::-1, :]
            else:
                out = np.empty((len(ks), self.shape[1], self.shape[2]), self._file_dtype)
                for i, k in enumerate(ks):
                    f.seek(self._offset + k * d * step_bytes)
                    raw = np.fromfile(f, dtype=self._file_dtype, count=plane)
                    if raw.size != plane:
                        self._short(k)
                    sl = raw.reshape(ny, nx)
                    if self._flip:
                        sl = sl[::-1, :]
                    out[i] = sl[::d, ::d]
        return self._native(out)

    def crop(self, lo_zyx, hi_zyx) -> tuple[np.ndarray, np.ndarray]:
        """
        The block ``[lo, hi)`` (voxel indices ``z, y, x``), clipped to the volume.

        Read through a memory map, so only the pages under the block are read: a few
        megabytes out of a stitched volume of many gigabytes. Values come out as slab reads
        give them (native byte order, signed bytes shifted, rows in the volume's order).

        :param lo_zyx / hi_zyx: the block's first and one-past-last voxel per axis; may lie
            partly or wholly outside the volume.
        :return: ``(block, lo)``: the clipped block (empty when the box misses the volume)
            and its first voxel after clipping.
        :raises ValueError: on a decimated view (``downscale > 1``): crops are full
            resolution only.
        """
        if self.downscale != 1:
            raise ValueError(
                f"{_osp.basename(self.path)}: crop needs a full-resolution view "
                f"(downscale 1, not {self.downscale})"
            )
        lo, hi = _clip_box(self._dims, lo_zyx, hi_zyx)
        stored = np.memmap(
            self.path, dtype=self._file_dtype, mode="r", offset=self._offset, shape=self._dims
        )
        ny = self._dims[1]
        if self._flip:  # row y of the volume is stored row ny - 1 - y
            rows = slice(ny - hi[1], ny - lo[1])
            block = np.array(stored[lo[0] : hi[0], rows, lo[2] : hi[2]])[:, ::-1, :]
        else:
            block = np.array(stored[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]])
        del stored
        return self._native(block), lo

    def _native(self, out: np.ndarray) -> np.ndarray:
        """Stored values to the output type: native byte order, signed bytes shifted."""
        if self._shift:
            # Wrap to uint8, then shift by 128: -128 -> 0, 127 -> 255.
            u = np.ascontiguousarray(out).view(np.uint8)
            np.add(u, 128, out=u, casting="unsafe")
            return u
        if not self._file_dtype.isnative:
            return np.ascontiguousarray(out).astype(self.dtype)
        return np.ascontiguousarray(out) if self._flip else out

    def _short(self, k: int) -> None:
        raise self._error(
            f"{_osp.basename(self.path)}: file changed since it was opened "
            f"(slice {k} is cut short)"
        )
