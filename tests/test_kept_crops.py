# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Crops of a volume kept while it is written, served as the written file serves them (1.14.0)."""

import numpy as np
import pytest

from pandorica.io._raw import BackgroundWriter, CopyingWriter, KeptCrops
from pandorica.io.amira import AmiraVolumeWriter
from pandorica.io.mrc import MrcVolumeWriter
from pandorica.io.volume import open_volume_file

SHAPE = (7, 9, 11)
# Inside; across each face; wholly outside; empty.
BOXES = [
    ((1, 2, 3), (4, 6, 8)),
    ((-2, 1, 1), (3, 5, 5)),
    ((5, 1, 1), (9, 5, 5)),
    ((1, -3, 1), (3, 4, 5)),
    ((1, 6, 1), (3, 12, 5)),
    ((1, 1, -4), (3, 5, 2)),
    ((1, 1, 9), (3, 5, 15)),
    ((-3, -3, -3), (20, 20, 20)),
    ((10, 1, 1), (12, 5, 5)),
    ((2, 3, 4), (2, 5, 6)),
]
TYPES = {
    "amira": [np.uint8, np.int16, np.uint16, np.float32],
    "mrc": [np.uint8, np.int16, np.uint16, np.float32, np.float16],
}


def _volume(dtype, seed=0):
    rng = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        return rng.normal(100.0, 30.0, SHAPE).astype(dtype)
    info = np.iinfo(dtype)
    return rng.integers(info.min, int(info.max) + 1, SHAPE).astype(dtype)


def _sink(fmt, path, dtype):
    if fmt == "amira":
        return AmiraVolumeWriter(str(path), SHAPE, 25.0, dtype=dtype)
    return MrcVolumeWriter(str(path), SHAPE, 25.0, dtype=dtype)


def _write(fmt, path, vol, boxes=(), chunk=1, kept=None, budget=256 << 20):
    """Write ``vol`` through a CopyingWriter in chunks of ``chunk`` slices; the KeptCrops."""
    out_dtype = vol.dtype.newbyteorder("<")
    if kept is None:
        kept = KeptCrops(SHAPE, vol.dtype, str(path), budget_bytes=budget)
        kept.keep([(np.array(lo), np.array(hi)) for lo, hi in boxes])
    with BackgroundWriter(_sink(fmt, path, out_dtype)) as writer:
        out = CopyingWriter(writer, kept)
        for z in range(0, SHAPE[0], chunk):
            block = np.ascontiguousarray(vol[z : z + chunk].astype(out_dtype))
            out.write(block[0] if chunk == 1 else block)
        out.end_slab()
    return kept


def _same(a, b):
    (xa, la), (xb, lb) = a, b
    return (
        xa.dtype == xb.dtype
        and xa.shape == xb.shape
        and np.array_equal(xa, xb)
        and (np.array_equal(la, lb))
    )


@pytest.mark.parametrize(
    "fmt, dtype", [(f, t) for f, types in TYPES.items() for t in types], ids=str
)
def test_kept_crops_equal_the_file_crops(tmp_path, fmt, dtype):
    path = tmp_path / ("v.am" if fmt == "amira" else "v.mrc")
    vol = _volume(dtype)
    kept = _write(fmt, path, vol, BOXES)
    on_file = open_volume_file(str(path))
    for lo, hi in BOXES:
        assert _same(kept.crop(np.array(lo), np.array(hi)), on_file.crop(lo, hi)), (lo, hi)
    assert kept.read_back == 0


def test_buffers_of_one_slice_and_of_several_keep_the_same_crops(tmp_path):
    vol = _volume(np.uint8)
    one = _write("amira", tmp_path / "a.am", vol, BOXES, chunk=1)
    three = _write("amira", tmp_path / "b.am", vol, BOXES, chunk=3)  # 3, 3, then 1
    for lo, hi in BOXES:
        assert _same(one.crop(lo, hi), three.crop(lo, hi))
    assert one.read_back == three.read_back == 0


def test_a_crop_not_kept_is_read_from_the_file(tmp_path):
    path = tmp_path / "v.am"
    kept = _write("amira", path, _volume(np.uint8), BOXES[:1])
    other = ((0, 0, 0), (3, 3, 3))
    assert _same(kept.crop(*other), open_volume_file(str(path)).crop(*other))
    assert kept.read_back == 1


def test_a_crop_not_completely_written_is_read_from_the_file(tmp_path):
    vol = _volume(np.uint8)
    path = tmp_path / "v.am"
    _write("amira", path, vol)  # the complete file
    lo, hi = (1, 2, 3), (6, 6, 8)
    kept = KeptCrops(SHAPE, np.uint8, str(path))
    kept.keep([(np.array(lo), np.array(hi))])
    for z in range(4):  # the box runs to slice 5: not all of it came
        kept.write(np.ascontiguousarray(vol[z]))
    assert _same(kept.crop(lo, hi), open_volume_file(str(path)).crop(lo, hi))
    assert kept.read_back == 1


def test_part_of_a_slice_is_refused(tmp_path):
    kept = KeptCrops(SHAPE, np.uint8, str(tmp_path / "v.am"))
    with pytest.raises(ValueError, match="whole slices"):
        kept.write(np.zeros(SHAPE[1] * SHAPE[2] - 1, dtype=np.uint8))


def test_the_kept_crops_stay_within_the_budget(tmp_path):
    path = tmp_path / "v.am"
    big, small = ((0, 0, 0), (7, 9, 11)), ((1, 1, 1), (2, 2, 2))
    first = ((0, 0, 0), (4, 4, 4))  # 64 bytes
    kept = _write("amira", path, _volume(np.uint8), [first, big, small], budget=100)
    assert kept.kept_bytes <= 100
    on_file = open_volume_file(str(path))
    for lo, hi in [first, small]:  # kept: no read back
        assert _same(kept.crop(lo, hi), on_file.crop(lo, hi))
    assert kept.read_back == 0
    assert _same(kept.crop(*big), on_file.crop(*big))  # skipped: read back
    assert kept.read_back == 1


def test_the_copying_writer_writes_the_same_file(tmp_path):
    vol = _volume(np.int16)
    _write("mrc", tmp_path / "a.mrc", vol, BOXES)
    with BackgroundWriter(_sink("mrc", tmp_path / "b.mrc", vol.dtype.newbyteorder("<"))) as w:
        for z in range(SHAPE[0]):
            w.write(np.ascontiguousarray(vol[z].astype("<i2")))
        w.end_slab()
    assert (tmp_path / "a.mrc").read_bytes() == (tmp_path / "b.mrc").read_bytes()


def test_copying_writer_feeds_every_tap_a_read_only_view():
    seen, written = [], []

    class Tap:
        def write(self, buf):
            seen.append(buf.flags.writeable)
            with pytest.raises(ValueError):
                buf[0, 0, 0] = 1

    class Sink:
        def write(self, buf):
            written.append(buf)

        def end_slab(self):
            pass

    block = np.zeros((2, 3, 4), np.uint8)
    out = CopyingWriter(Sink(), Tap(), Tap())
    out.write(block)
    assert seen == [False, False]
    assert written == [block] and block.flags.writeable
