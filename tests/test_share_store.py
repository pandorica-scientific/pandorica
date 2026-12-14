# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Arrays in a ZIP in the Zarr version 2 layout."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from pandorica.share.errors import MissingBundleData
from pandorica.share.store import ArrayReader, ArrayWriter


def _source(shape, dtype="<u2", seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 60000, size=shape).astype(dtype)


def _write_all(zf, name, src, chunks, skip=(), attrs=None):
    w = ArrayWriter(zf, name, src.shape, chunks, src.dtype, attrs)
    cz, cy, cx = chunks
    for iz in range(-(-src.shape[0] // cz)):
        for iy in range(-(-src.shape[1] // cy)):
            for ix in range(-(-src.shape[2] // cx)):
                if (iz, iy, ix) in skip:
                    continue
                block = np.zeros(chunks, src.dtype)
                part = src[
                    iz * cz : (iz + 1) * cz,
                    iy * cy : (iy + 1) * cy,
                    ix * cx : (ix + 1) * cx,
                ]
                block[: part.shape[0], : part.shape[1], : part.shape[2]] = part
                w.write_chunk((iz, iy, ix), block)
    w.close()
    return w


def test_a_written_array_reads_back_box_by_box(tmp_path):
    src = _source((11, 23, 29))
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        _write_all(zf, "volumes/sec01/full", src, (4, 8, 8))
    rng = np.random.default_rng(1)
    with zipfile.ZipFile(path) as zf:
        r = ArrayReader(zf, "volumes/sec01/full")
        assert r.shape == src.shape and r.chunks == (4, 8, 8)
        assert r.dtype == np.dtype("<u2")
        for _ in range(20):
            lo = [int(rng.integers(0, n - 1)) for n in src.shape]
            hi = [int(rng.integers(a + 1, n + 1)) for a, n in zip(lo, src.shape, strict=True)]
            got = r.read(tuple(lo), tuple(hi))
            want = src[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
            assert np.array_equal(got, want)


def test_edge_chunks_are_stored_whole_as_zarr_wants(tmp_path):
    src = _source((5, 9, 9))
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        _write_all(zf, "x", src, (4, 8, 8))
    with zipfile.ZipFile(path) as zf:
        assert zf.getinfo("x/1.1.1").file_size == 4 * 8 * 8 * 2
        assert zf.getinfo("x/0.0.0").file_size == 4 * 8 * 8 * 2


def test_the_zarray_is_zarr_version_2_without_compression(tmp_path):
    src = _source((5, 9, 9))
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        _write_all(zf, "x", src, (4, 8, 8), attrs={"kind": "full"})
    with zipfile.ZipFile(path) as zf:
        assert json.loads(zf.read("x/.zarray")) == {
            "zarr_format": 2,
            "shape": [5, 9, 9],
            "chunks": [4, 8, 8],
            "dtype": "<u2",
            "compressor": None,
            "fill_value": 0,
            "order": "C",
            "filters": None,
            "dimension_separator": ".",
        }
        assert json.loads(zf.read("x/.zattrs")) == {"kind": "full"}
        assert ArrayReader(zf, "x").attrs == {"kind": "full"}


def test_a_missing_chunk_raises_naming_the_array_and_the_chunk(tmp_path):
    src = _source((8, 16, 16))
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        _write_all(zf, "volumes/sec01/full", src, (4, 8, 8), skip={(1, 0, 1)})
    with zipfile.ZipFile(path) as zf:
        r = ArrayReader(zf, "volumes/sec01/full")
        assert not r.has_chunk((1, 0, 1)) and r.has_chunk((0, 0, 0))
        with pytest.raises(MissingBundleData, match=r"volumes/sec01/full.*chunk") as e:
            r.read((0, 0, 0), (8, 16, 16))
        assert e.value.section == "sec01"
        assert np.array_equal(r.read((0, 0, 0), (4, 16, 16)), src[:4])


def test_lenient_reads_fill_zero_and_return_the_coverage(tmp_path):
    src = _source((8, 16, 16))
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        _write_all(zf, "x", src, (4, 8, 8), skip={(1, 0, 1)})
    with zipfile.ZipFile(path) as zf:
        data, cov = ArrayReader(zf, "x").read_lenient((2, 2, 2), (8, 16, 16))
        assert data.shape == cov.shape == (6, 14, 14)
        assert not cov[2:, :6, 6:].any() and not data[2:, :6, 6:].any()
        assert cov[:2].all()
        assert np.array_equal(data[cov], src[2:, 2:, 2:][cov])


def test_a_chunk_written_twice_is_refused(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w", zipfile.ZIP_STORED) as zf:
        w = ArrayWriter(zf, "x", (4, 8, 8), (4, 8, 8), np.uint8)
        w.write_chunk((0, 0, 0), np.zeros((4, 8, 8), np.uint8))
        with pytest.raises(ValueError, match="twice"):
            w.write_chunk((0, 0, 0), np.zeros((4, 8, 8), np.uint8))
        assert w.chunks_written == 1 and w.nbytes == 256
        w.close()


def test_write_region_pads_planes_past_the_edge(tmp_path):
    src = _source((3, 300, 270))
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        w = ArrayWriter(zf, "q", src.shape, (1, 256, 256), src.dtype)
        for z in range(3):
            w.write_region((z, 0, 0), src[z : z + 1])
        assert w.chunks_written == 12
        w.close()
    with zipfile.ZipFile(path) as zf:
        assert zf.getinfo("q/2.1.1").file_size == 256 * 256 * 2
        r = ArrayReader(zf, "q")
        assert np.array_equal(r.read((0, 0, 0), src.shape), src)


def test_a_crafted_zarray_is_refused(tmp_path):
    base = {
        "zarr_format": 2,
        "shape": [4, 8, 8],
        "chunks": [4, 8, 8],
        "dtype": "<u2",
        "compressor": None,
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": ".",
    }
    crafted = {
        "object": {"dtype": "|O"},
        "compressor": {"compressor": {"id": "zlib", "level": 1}},
        "huge": {"shape": [1 << 40] * 3, "chunks": [1 << 10] * 3},
        "format3": {"zarr_format": 3},
        "flat": {"shape": [4, 8], "chunks": [4, 8]},
        "zero": {"shape": [0, 8, 8]},
        "wide": {"dtype": "<u8"},
    }
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("good/.zarray", json.dumps(base))
        for key, change in crafted.items():
            zf.writestr(f"{key}/.zarray", json.dumps({**base, **change}))
    with zipfile.ZipFile(path) as zf:
        ArrayReader(zf, "good")
        for key in crafted:
            with pytest.raises(ValueError):
                ArrayReader(zf, key)


def test_a_refused_write_region_writes_nothing(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w", zipfile.ZIP_STORED) as zf:
        w = ArrayWriter(zf, "q", (2, 300, 300), (1, 256, 256), np.uint8)
        for lo, shape in (((0, 3, 0), (1, 256, 256)), ((0, 0, 0), (1, 100, 300))):
            with pytest.raises(ValueError):
                w.write_region(lo, np.zeros(shape, np.uint8))
        assert w.chunks_written == 0 and w.nbytes == 0
        w.close()


def test_a_chunk_of_the_wrong_size_is_refused_before_reading(tmp_path):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        _write_all(zf, "x", _source((4, 8, 8)), (4, 8, 8))
    with zipfile.ZipFile(path) as zf:
        r = ArrayReader(zf, "x")
        zf.getinfo("x/0.0.0").file_size = 5
        with pytest.raises(ValueError, match="size"):
            r.read((0, 0, 0), (1, 1, 1))


def test_zarray_and_zattrs_reads_are_capped(tmp_path):
    base = {
        "zarr_format": 2, "shape": [4, 8, 8], "chunks": [4, 8, 8], "dtype": "<u2",
        "compressor": None, "fill_value": 0, "order": "C", "filters": None,
        "dimension_separator": ".",
    }  # fmt: skip
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("big/.zarray", json.dumps({**base, "pad": "x" * (2 << 20)}))
        zf.writestr("att/.zarray", json.dumps(base))
        zf.writestr("att/.zattrs", json.dumps({"pad": "x" * (2 << 20)}))
    with zipfile.ZipFile(path) as zf:
        for name in ("big", "att"):
            with pytest.raises(ValueError, match="large"):
                ArrayReader(zf, name)


@pytest.mark.parametrize("dtype", [">u2", "u2", "=u2", "<u1", "|u2", "<i1"])
def test_dtype_needs_the_exact_prefix(tmp_path, dtype):
    base = {
        "zarr_format": 2, "shape": [4, 8, 8], "chunks": [4, 8, 8], "dtype": dtype,
        "compressor": None, "fill_value": 0, "order": "C", "filters": None,
        "dimension_separator": ".",
    }  # fmt: skip
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("x/.zarray", json.dumps(base))
    with zipfile.ZipFile(path) as zf, pytest.raises(ValueError):
        ArrayReader(zf, "x")
