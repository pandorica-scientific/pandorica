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
