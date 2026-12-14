# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Arrays in a ZIP, in the Zarr version 2 layout (no compression), written by our own code."""

from __future__ import annotations

import itertools
import json
import zipfile

import numpy as np

from pandorica.share.errors import MissingBundleData

CHUNKS_PLANE = (1, 256, 256)
CHUNKS_FULL = (16, 64, 64)

MAX_CHUNK_BYTES = 64 * 1024 * 1024
_ALLOWED_DTYPES = ("|u1", "|i1", "<u2", "<i2", "<f2", "<f4")
MAX_META_BYTES = 1024 * 1024


def _section_of(name: str) -> str | None:
    parts = name.split("/")
    return parts[1] if len(parts) > 2 and parts[0] == "volumes" else None


def _little(dtype) -> np.dtype:
    dt = np.dtype(dtype)
    return dt if dt.byteorder in ("|", "<") or dt.itemsize == 1 else dt.newbyteorder("<")


def _dtype_text(dt: np.dtype) -> str:
    return dt.str if dt.itemsize > 1 else "|" + dt.str[1:]


def _grid(shape, chunks) -> tuple[int, ...]:
    return tuple(-(-n // c) for n, c in zip(shape, chunks, strict=True))


class ArrayWriter:
    """One array: whole chunks written as they come, the metadata when closed."""

    def __init__(
        self, zf: zipfile.ZipFile, name: str, shape, chunks, dtype, attrs=None, on_write=None
    ):
        self.zf = zf
        self.name = name.strip("/")
        self.shape = tuple(int(n) for n in shape)
        self.chunks = tuple(int(c) for c in chunks)
        self.dtype = _little(dtype)
        self.attrs = dict(attrs or {})
        if len(self.shape) != 3 or len(self.chunks) != 3:
            raise ValueError("arrays are three-dimensional")
        if min(self.shape) < 1 or min(self.chunks) < 1:
            raise ValueError("shape and chunks must be positive")
        self.nbytes = 0
        self._on_write = on_write
        self._written: set[tuple[int, int, int]] = set()
        self._closed = False

    @property
    def chunks_written(self) -> int:
        return len(self._written)

    @property
    def _chunk_bytes(self) -> int:
        return int(np.prod(self.chunks)) * self.dtype.itemsize

    def write_chunk(self, index, block) -> None:
        index = tuple(int(i) for i in index)
        if self._closed:
            raise ValueError(f"{self.name} is closed")
        grid = _grid(self.shape, self.chunks)
        if len(index) != 3 or any(i < 0 or i >= g for i, g in zip(index, grid, strict=True)):
            raise ValueError(f"chunk {index} lies outside {self.name}")
        if index in self._written:
            raise ValueError(f"chunk {index} of {self.name} was written twice")
        block = np.asarray(block)
        if block.shape != self.chunks:
            raise ValueError(f"chunk {index} of {self.name} must have shape {self.chunks}")
        data = np.ascontiguousarray(block, dtype=self.dtype).tobytes()
        self.zf.writestr(
            zipfile.ZipInfo(f"{self.name}/{'.'.join(map(str, index))}"),
            data,
            compress_type=zipfile.ZIP_STORED,
        )
        self._written.add(index)
        self.nbytes += len(data)
        if self._on_write is not None:
            self._on_write(len(data))

    def write_region(self, lo_zyx, data) -> None:
        data = np.asarray(data)
        lo = tuple(int(v) for v in lo_zyx)
        hi = tuple(a + n for a, n in zip(lo, data.shape, strict=True))
        for ax in range(3):
            if lo[ax] % self.chunks[ax] or hi[ax] > self.shape[ax]:
                raise ValueError("a region must start on a chunk and lie inside the array")
            if hi[ax] % self.chunks[ax] and hi[ax] != self.shape[ax]:
                raise ValueError("a region must fill its chunks completely")
        ranges = [
            range(lo[ax] // self.chunks[ax], -(-hi[ax] // self.chunks[ax])) for ax in range(3)
        ]
        for index in itertools.product(*ranges):
            sel = tuple(
                slice(i * c - a, min((i + 1) * c, b) - a)
                for i, c, a, b in zip(index, self.chunks, lo, hi, strict=True)
            )
            part = data[sel]
            block = np.zeros(self.chunks, self.dtype)
            block[: part.shape[0], : part.shape[1], : part.shape[2]] = part
            self.write_chunk(index, block)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        meta = {
            "zarr_format": 2,
            "shape": list(self.shape),
            "chunks": list(self.chunks),
            "dtype": _dtype_text(self.dtype),
            "compressor": None,
            "fill_value": 0,
            "order": "C",
            "filters": None,
            "dimension_separator": ".",
        }
        for entry, content in ((".zarray", meta), (".zattrs", self.attrs)):
            self.zf.writestr(
                zipfile.ZipInfo(f"{self.name}/{entry}"),
                json.dumps(content, indent=1).encode(),
                compress_type=zipfile.ZIP_STORED,
            )


def _read_small(zf: zipfile.ZipFile, name: str) -> bytes:
    if zf.getinfo(name).file_size > MAX_META_BYTES:
        raise ValueError(f"{name} is too large")
    return zf.read(name)


def _positive_triple(value, what: str) -> tuple[int, ...]:
    ok = isinstance(value, list) and len(value) == 3
    ok = ok and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in value)
    if not ok:
        raise ValueError(f".zarray {what} must be three positive integers")
    return tuple(value)


class ArrayReader:
    """One array of a bundle, checked before it is trusted."""

    def __init__(self, zf: zipfile.ZipFile, name: str):
        self.zf = zf
        self.name = name.strip("/")
        try:
            meta = json.loads(_read_small(zf, f"{self.name}/.zarray"))
        except KeyError:
            raise MissingBundleData(
                f"array {self.name} has no .zarray", _section_of(name)
            ) from None
        if not isinstance(meta, dict):
            raise ValueError(".zarray must be a JSON object")
        if meta.get("zarr_format") != 2:
            raise ValueError(".zarray is not Zarr format 2")
        if meta.get("compressor") is not None or meta.get("filters"):
            raise ValueError(".zarray uses a compressor or filter; bundles hold raw chunks")
        if meta.get("order", "C") != "C":
            raise ValueError(".zarray order must be C")
        if meta.get("dimension_separator", ".") != ".":
            raise ValueError(".zarray dimension separator must be '.'")
        text = meta.get("dtype")
        if not isinstance(text, str) or text not in _ALLOWED_DTYPES:
            raise ValueError(f".zarray type {text!r} is not allowed")
        self.dtype = np.dtype(text)
        self.shape = _positive_triple(meta.get("shape"), "shape")
        self.chunks = _positive_triple(meta.get("chunks"), "chunks")
        self._chunk_bytes = int(np.prod(self.chunks)) * self.dtype.itemsize
        if self._chunk_bytes > MAX_CHUNK_BYTES:
            raise ValueError(".zarray chunks are larger than 64 MiB")
        try:
            attrs = json.loads(_read_small(zf, f"{self.name}/.zattrs"))
        except KeyError:
            attrs = {}
        self.attrs = attrs if isinstance(attrs, dict) else {}

    @property
    def grid(self) -> tuple[int, ...]:
        return _grid(self.shape, self.chunks)

    def _entry(self, index) -> str:
        return f"{self.name}/{'.'.join(str(int(i)) for i in index)}"

    def has_chunk(self, index) -> bool:
        return self._entry(index) in self.zf.NameToInfo

    def _check_box(self, lo, hi):
        lo = tuple(int(v) for v in lo)
        hi = tuple(int(v) for v in hi)
        if len(lo) != 3 or len(hi) != 3:
            raise ValueError("a box has three axes")
        if any(a < 0 or b <= a or b > n for a, b, n in zip(lo, hi, self.shape, strict=True)):
            raise ValueError(f"box {lo}..{hi} lies outside {self.name} {self.shape}")
        return lo, hi

    def _fill(self, lo, hi, lenient: bool):
        lo, hi = self._check_box(lo, hi)
        out = np.zeros(tuple(b - a for a, b in zip(lo, hi, strict=True)), self.dtype)
        cover = np.zeros(out.shape, bool)
        missing = []
        ranges = [range(a // c, -(-b // c)) for a, b, c in zip(lo, hi, self.chunks, strict=True)]
        for index in itertools.product(*ranges):
            if not self.has_chunk(index):
                missing.append(index)
                continue
            entry = self._entry(index)
            if self.zf.getinfo(entry).file_size != self._chunk_bytes:
                raise ValueError(f"chunk {index} of {self.name} has the wrong size")
            raw = self.zf.read(entry)
            block = np.frombuffer(raw, self.dtype).reshape(self.chunks)
            src = tuple(
                slice(max(a, i * c) - i * c, min(b, (i + 1) * c) - i * c)
                for i, c, a, b in zip(index, self.chunks, lo, hi, strict=True)
            )
            dst = tuple(
                slice(max(a, i * c) - a, min(b, (i + 1) * c) - a)
                for i, c, a, b in zip(index, self.chunks, lo, hi, strict=True)
            )
            out[dst] = block[src]
            cover[dst] = True
        return out, cover, missing

    def read(self, lo, hi) -> np.ndarray:
        out, _, missing = self._fill(lo, hi, False)
        if missing:
            spans = " x ".join(
                f"{min(m[ax] for m in missing)}-{max(m[ax] for m in missing)}" for ax in range(3)
            )
            raise MissingBundleData(
                f"{self.name}: {len(missing)} chunk(s) not in the bundle, chunk index ranges "
                f"(z x y x x) {spans}; first {'.'.join(map(str, missing[0]))}",
                _section_of(self.name),
            )
        return out

    def read_lenient(self, lo, hi):
        out, cover, _ = self._fill(lo, hi, True)
        return out, cover
