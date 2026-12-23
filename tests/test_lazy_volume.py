# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Lazy, slab-wise reading of Amira volumes (``LazyAmiraVolume``)."""

import contextlib
import os
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift as nd_shift

from pandorica.io import amira
from pandorica.io.amira import AmiraFormatError, LazyAmiraVolume
from pandorica.stitch import dataset as io
from pandorica.stitch import geometry as geo
from pandorica.stitch import image_pose as ip
from pandorica.stitch import image_warp as iw

_KIND = {
    "byte": ("byte", np.uint8),
    "sbyte": ("sbyte", np.int8),
    "float": ("float", np.dtype("<f4")),
}


_ASCII_KIND = {"ascii": "byte", "ascii_sbyte": "sbyte", "ascii_float": "float"}


def _raw_values(kind, shape, seed=None):
    """The values :func:`_write_lattice` stores for these arguments, in the file's type."""
    rng = np.random.default_rng(sum(shape) if seed is None else seed)
    dtype = _KIND[_ASCII_KIND.get(kind, kind)][1]
    if np.dtype(dtype).kind == "f":
        return rng.normal(size=shape).astype(dtype)
    info = np.iinfo(dtype)
    return rng.integers(info.min, info.max, size=shape, endpoint=True).astype(dtype)


def _values(kind, shape, seed=None):
    """The values a reader of :func:`_write_lattice`'s file returns: an ``sbyte`` lattice
    shifted to ``uint8`` (``-128`` → 0), as Amira shows it."""
    data = _raw_values(kind, shape, seed)
    return (data.astype(np.int16) + 128).astype(np.uint8) if data.dtype == np.int8 else data


def _write_lattice(tmp_path, kind, shape, name=None, sep=" ", seed=None):
    """Write a small Amira lattice of ``shape`` (z, y, x); ``kind`` byte/sbyte/float, or
    ascii/ascii_sbyte/ascii_float for text values separated by ``sep``."""
    nz, ny, nx = shape
    ascii_ = kind in _ASCII_KIND
    amira_type, dtype = _KIND[_ASCII_KIND.get(kind, kind)]
    data = _raw_values(kind, shape, seed)
    magic = "# AmiraMesh 3D ASCII 2.0" if ascii_ else "# AmiraMesh BINARY-LITTLE-ENDIAN 2.1"
    head = "\n".join(
        [
            magic,
            "",
            f"define Lattice {nx} {ny} {nz}",
            "",
            "Parameters {",
            "    Units {",
            '        Coordinates "nm"',
            "    }",
            f"    BoundingBox 5 {5 + 2 * (nx - 1)} 0 {2 * (ny - 1)} 1 {1 + 2 * (nz - 1)},",
            '    CoordType "uniform"',
            "}",
            "",
            f"Lattice {{ {amira_type} Data }} @1",
            "",
            "# Data section follows",
            "@1",
            "",
        ]
    )
    p = str(tmp_path / (name or f"{kind}_{nz}x{ny}x{nx}.am"))
    with open(p, "wb") as f:
        f.write(head.encode("latin-1"))
        if ascii_:  # Python numbers format faster than NumPy scalars, to the same text
            values = data.ravel().tolist()
            text = map("%.9g".__mod__, values) if np.dtype(dtype).kind == "f" else map(str, values)
            f.write(sep.join(text).encode())
        else:
            f.write(data.tobytes())
        f.write(b"\n")
    return p


KEYS = [
    0,
    5,
    -1,
    10,
    slice(None),
    slice(2, 5),
    slice(-3, None),
    slice(None, 3),
    slice(None, None, 2),
    slice(1, 9, 3),
]


@pytest.mark.parametrize("kind", ["byte", "sbyte", "float"])
@pytest.mark.parametrize("d", [1, 2, 3])
def test_lazy_volume_equals_whole_read(tmp_path, kind, d):
    p = _write_lattice(tmp_path, kind, shape=(11, 13, 17))
    ref = _values(kind, (11, 13, 17))[::d, ::d, ::d]
    lv = LazyAmiraVolume(p, downscale=d)
    assert lv.shape == ref.shape and lv.dtype == ref.dtype and len(lv) == ref.shape[0]
    assert lv.ndim == 3
    for key in KEYS:
        if isinstance(key, int) and not -ref.shape[0] <= key < ref.shape[0]:
            continue
        got = lv[key]
        assert got.dtype == ref.dtype and np.array_equal(got, ref[key]), key
    assert np.array_equal(np.asarray(lv), ref)


def test_lazy_volume_header_gives_the_pixel_size_and_corners_in_angstrom(tmp_path):
    # the header's BoundingBox in nm: x 5..37, y 0..24, z 1..21 (2 nm a voxel)
    lv = LazyAmiraVolume(_write_lattice(tmp_path, "byte", shape=(11, 13, 17)))
    assert lv.pixel_size == 20.0
    np.testing.assert_array_equal(lv.physical_size, [370.0, 240.0, 210.0])
    np.testing.assert_array_equal(lv.origin, [50.0, 0.0, 10.0])


def test_lazy_volume_reads_one_slab_not_the_volume(tmp_path):
    p = _write_lattice(tmp_path, "byte", shape=(64, 256, 256))  # 4 MB
    tracemalloc.start()
    lv = LazyAmiraVolume(p)
    _ = lv[3]
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 1_000_000


@pytest.mark.parametrize("kind", ["ascii", "ascii_sbyte", "ascii_float"])
@pytest.mark.parametrize("d", [1, 2, 3])
def test_lazy_ascii_volume_equals_whole_read(tmp_path, kind, d):
    p = _write_lattice(tmp_path, kind, shape=(11, 13, 17))
    ref = _values(kind, (11, 13, 17))[::d, ::d, ::d]
    lv = LazyAmiraVolume(p, downscale=d)
    assert lv.shape == ref.shape and lv.dtype == ref.dtype
    for key in KEYS:
        if isinstance(key, int) and not -ref.shape[0] <= key < ref.shape[0]:
            continue
        got = lv[key]
        assert got.dtype == ref.dtype and np.array_equal(got, ref[key]), key


@pytest.mark.parametrize("sep", ["\n", "\t", "\r\n", "  "])  # Review Focus 1
def test_lazy_ascii_volume_other_whitespace(tmp_path, sep):
    p = _write_lattice(tmp_path, "ascii", shape=(5, 6, 7), sep=sep)
    lv = LazyAmiraVolume(p)
    ref = _values("ascii", (5, 6, 7))
    assert np.array_equal(lv[2:4], ref[2:4]) and np.array_equal(np.asarray(lv), ref)


def test_lazy_ascii_volume_holds_one_slice_not_the_volume(tmp_path):
    p = _write_lattice(tmp_path, "ascii", shape=(32, 256, 256))  # 2 M values, about 8 MB text
    tracemalloc.start()
    lv = LazyAmiraVolume(p)
    _ = lv[31]  # needs the scan of the whole file
    _ = lv[3]
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 1_500_000  # one slice of values is 65,536 bytes; the volume 2 MB


def test_lazy_ascii_volume_short_file_refused_on_first_read(tmp_path):
    p = _write_lattice(tmp_path, "ascii", shape=(5, 6, 7))
    with open(p, "rb") as f:
        text = f.read()
    with open(p, "wb") as f:
        f.write(text[: len(text) - 40])  # drops the last values
    lv = LazyAmiraVolume(p)  # opening reads the header only
    with pytest.raises(AmiraFormatError, match="expected 210"):
        lv[0]


def test_lazy_ascii_volume_ignores_a_second_block(tmp_path):
    p = _write_lattice(tmp_path, "ascii", shape=(5, 6, 7))
    with open(p, "ab") as f:
        f.write(b"\n@2\n9 9 9\n")
    assert np.array_equal(np.asarray(LazyAmiraVolume(p)), _values("ascii", (5, 6, 7)))


def test_lazy_ascii_volume_scans_a_file_once(tmp_path, monkeypatch):  # Review Focus 2
    p = _write_lattice(tmp_path, "ascii", shape=(9, 6, 7))
    calls = []
    real = amira._scan_ascii_offsets  # the scan behind the cached _ascii_slice_offsets
    monkeypatch.setattr(amira, "_scan_ascii_offsets", lambda *a: calls.append(1) or real(*a))
    ref = _values("ascii", (9, 6, 7))
    for d in (2, 4, 1):
        assert np.array_equal(np.asarray(LazyAmiraVolume(p, downscale=d)), ref[::d, ::d, ::d])
    assert len(calls) == 1
    _write_lattice(tmp_path, "ascii", shape=(9, 6, 7), name=os.path.basename(p), seed=99)
    os.utime(p, ns=(1, 1))  # a rewritten file: a new modification time
    new = _values("ascii", (9, 6, 7), seed=99)
    assert not np.array_equal(new, ref)
    assert np.array_equal(np.asarray(LazyAmiraVolume(p)), new)
    assert len(calls) == 2


def test_lazy_ascii_offsets_belong_to_the_layout(tmp_path):  # Review Focus 2
    p = _write_lattice(tmp_path, "ascii", shape=(5, 6, 7), name="v.am")
    old = LazyAmiraVolume(p)  # header read: 5 x 6 x 7
    _write_lattice(tmp_path, "ascii", shape=(4, 9, 7), name="v.am", seed=5)
    os.utime(p, ns=(1, 1))  # rewritten with other dimensions
    with contextlib.suppress(AmiraFormatError):
        old[0]  # the old view reads the new file with its old layout
    new = _values("ascii", (4, 9, 7), seed=5)
    fresh = LazyAmiraVolume(p)
    for k in range(4):
        assert np.array_equal(fresh[k], new[k]), k


@pytest.mark.parametrize("whole", [False, True])
def test_ascii_text_that_is_not_a_number_names_the_file(tmp_path, whole):
    p = _write_lattice(tmp_path, "ascii", shape=(5, 6, 7), name="bad.am")
    raw = Path(p).read_bytes()
    cut = raw.index(b"@1\n") + 3
    vals = raw[cut:].split(b" ")
    vals[100] = b"x"
    with open(p, "wb") as f:
        f.write(raw[:cut] + b" ".join(vals))
    with pytest.raises(AmiraFormatError, match=r"bad\.am"):
        np.asarray(LazyAmiraVolume(p)) if whole else LazyAmiraVolume(p)[0]


def test_lazy_ascii_short_lattice_before_a_second_block_names_the_file(tmp_path):
    p = _write_lattice(tmp_path, "ascii", shape=(5, 6, 7), name="short.am")
    raw = Path(p).read_bytes()
    with open(p, "wb") as f:
        f.write(raw[: len(raw) - 40] + b"\n@2\n1 2 3\n")
    with pytest.raises(AmiraFormatError, match=r"short\.am"):
        LazyAmiraVolume(p)[0]


def test_lazy_volume_truncated_file_fails_on_open(tmp_path):
    p = _write_lattice(tmp_path, "byte", shape=(11, 13, 17))
    with open(p, "r+b") as f:
        f.truncate(os.path.getsize(p) - 500)
    with pytest.raises(AmiraFormatError):
        LazyAmiraVolume(p)


def test_lazy_volume_bad_keys(tmp_path):
    lv = LazyAmiraVolume(_write_lattice(tmp_path, "byte", shape=(11, 13, 17)))
    with pytest.raises(IndexError):
        lv[11]
    with pytest.raises(TypeError):
        lv[0, 1]


# --------------------------------------------------------------------------- #
# Section.open_volume and face_slab on a lazy volume
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("face", ["top", "bottom"])
@pytest.mark.parametrize("n", [1, 3, 100])
def test_face_slab_lazy_equals_array(tmp_path, face, n):
    lv = LazyAmiraVolume(_write_lattice(tmp_path, "byte", shape=(11, 13, 17)), downscale=2)
    got = geo.face_slab(lv, face, n)
    assert isinstance(got, np.ndarray)
    assert np.array_equal(got, geo.face_slab(np.asarray(lv), face, n))


def test_face_slab_reads_only_the_face(tmp_path, monkeypatch):
    lv = LazyAmiraVolume(_write_lattice(tmp_path, "byte", shape=(11, 13, 17)))
    monkeypatch.setattr(LazyAmiraVolume, "__array__", lambda *a, **k: pytest.fail("whole read"))
    assert geo.face_slab(lv, "top", 3).shape == (3, 13, 17)


def _file_section(p, name="a"):
    return io.Section(name=name, index=0, image_path=p, coord_path=None, coords=np.zeros((0, 4)))


def test_open_volume_sets_pixel_size_and_origin(tmp_path):
    a = _file_section(_write_lattice(tmp_path, "byte", shape=(11, 13, 17)))
    lv = a.open_volume(downscale=2)
    assert isinstance(lv, LazyAmiraVolume)
    assert np.array_equal(np.asarray(lv), _values("byte", (11, 13, 17))[::2, ::2, ::2])
    assert a.pixel_size == 40.0  # 20 Å voxels, every second one
    np.testing.assert_array_equal(a.origin, [50.0, 0.0, 10.0])


def test_open_volume_returns_in_memory_array():
    vol = np.arange(60, dtype=np.uint8).reshape(3, 4, 5)
    s = io.Section(
        name="m",
        index=0,
        image_path="mem",
        coord_path=None,
        coords=np.zeros((0, 4)),
        pixel_size=7.0,
    )
    s._volume = vol
    assert s.open_volume(downscale=2) is vol and s.pixel_size == 7.0


def test_open_volume_without_image_raises():
    s = io.Section(name="g", index=0, image_path=None, coord_path=None, coords=np.zeros((0, 4)))
    with pytest.raises(ValueError):
        s.open_volume()


# --------------------------------------------------------------------------- #
# coarse pose and image-fill read faces only
# --------------------------------------------------------------------------- #
def _write_uint8(path, data):
    """Binary byte lattice holding ``data`` ([z, y, x] uint8), 10 Å voxels."""
    nz, ny, nx = data.shape
    head = "\n".join(
        [
            "# AmiraMesh BINARY-LITTLE-ENDIAN 2.1",
            "",
            f"define Lattice {nx} {ny} {nz}",
            "",
            "Parameters {",
            "    Units {",
            '        Coordinates "nm"',
            "    }",
            f"    BoundingBox 0 {nx - 1} 0 {ny - 1} 0 {nz - 1},",
            '    CoordType "uniform"',
            "}",
            "",
            "Lattice { byte Data } @1",
            "",
            "# Data section follows",
            "@1",
            "",
        ]
    )
    with open(path, "wb") as f:
        f.write(head.encode("latin-1"))
        f.write(np.ascontiguousarray(data, np.uint8).tobytes())
        f.write(b"\n")
    return str(path)


def _textured_stack(tmp_path):
    """Two file-backed sections; section 1's bottom face is section 0's top face, shifted."""
    rng = np.random.default_rng(3)
    t = gaussian_filter(rng.normal(0, 1, (128, 128)), 2.0)
    face = (t - t.min()) / np.ptp(t) * 255.0
    vol0 = np.stack([np.roll(face, k, axis=0) for k in range(8)]).astype(np.uint8)
    face1 = nd_shift(vol0[-1].astype(float), (3.0, -5.0), mode="reflect")
    vol1 = np.stack([np.roll(face1, -k, axis=1) for k in range(8)]).astype(np.uint8)
    paths = [_write_uint8(tmp_path / "s0.am", vol0), _write_uint8(tmp_path / "s1.am", vol1)]
    secs = [
        io.Section(name=f"s{i}", index=i, image_path=p, coord_path=None, coords=np.empty((0, 4)))
        for i, p in enumerate(paths)
    ]
    return io.Dataset(folder=str(tmp_path), sections=secs)


def _coarse(ds):
    return ip.image_only_poses(
        ds, load_downscale=2, n_slices=4, match_search=20, log=lambda *a, **k: None
    )


def _no_whole_reads(monkeypatch):
    """Fail any read of every slice of a volume at once (``np.asarray``, ``volume[:]`` ...):
    every read of a lazy volume goes through ``_read``."""
    real = LazyAmiraVolume._read

    def guarded(self, ks):
        if len(self) > 1 and len(ks) == len(self):
            pytest.fail(f"whole volume read: {os.path.basename(self.path)}")
        return real(self, ks)

    monkeypatch.setattr(LazyAmiraVolume, "_read", guarded)


def test_coarse_and_image_fill_do_not_load_whole_volumes(tmp_path, monkeypatch):
    ds = _textured_stack(tmp_path)
    _no_whole_reads(monkeypatch)
    assert len(_coarse(ds)) == 2
    faces = iw._faces(ds, 4, 2)
    assert faces[0][0].shape == (64, 64) and faces[1][1].shape == (64, 64)


def test_coarse_poses_same_from_lazy_and_whole(tmp_path):
    lazy = _coarse(_textured_stack(tmp_path))
    ds = _textured_stack(tmp_path)
    for s in ds.sections:  # in-memory sections, read whole
        s._volume = np.asarray(s.open_volume(downscale=2))
    whole = _coarse(ds)
    assert lazy == whole


@pytest.mark.parametrize("d", [1, 2])
def test_lazy_volume_file_shortened_after_open_raises_format_error(tmp_path, d):
    p = _write_lattice(tmp_path, "byte", shape=(11, 13, 17))
    vol = LazyAmiraVolume(p, downscale=d)
    with open(p, "r+b") as f:
        f.truncate(os.path.getsize(p) - 500)
    with pytest.raises(AmiraFormatError, match="changed since it was opened"):
        vol[len(vol) - 1]


def test_face_slab_accepts_a_plain_list():
    planes = [np.full((3, 4), k, np.uint8) for k in range(5)]
    np.testing.assert_array_equal(geo.face_slab(planes, "top", 2), np.asarray(planes)[-2:])


def test_coarse_reads_each_face_once(tmp_path, monkeypatch):
    calls = []
    orig = LazyAmiraVolume._read

    def counting(self, ks):
        calls.append((os.path.basename(self.path), ks))
        return orig(self, ks)

    monkeypatch.setattr(LazyAmiraVolume, "_read", counting)
    _coarse(_textured_stack(tmp_path))
    # one interface: the top face of s0 and the bottom face of s1, each read once
    assert sorted(name for name, _ in calls) == ["s0.am", "s1.am"]


# ---------------------------------------------------------------- cropped reads (1.14.0)

_BOXES = [
    ((2, 3, 4), (6, 9, 11)),  # inside
    ((-3, 10, -2), (4, 20, 5)),  # over the edges: clipped
    ((0, 0, 0), (11, 13, 17)),  # the whole volume
]


@pytest.mark.parametrize("kind", ["byte", "sbyte", "float"])
@pytest.mark.parametrize("box", _BOXES)
def test_crop_equals_the_same_block_of_a_whole_read(tmp_path, kind, box):
    p = _write_lattice(tmp_path, kind, shape=(11, 13, 17))
    ref = _values(kind, (11, 13, 17))
    lo, hi = np.array(box[0]), np.array(box[1])
    got, at = LazyAmiraVolume(p).crop(lo, hi)
    clo = np.clip(lo, 0, ref.shape)
    chi = np.clip(hi, 0, ref.shape)
    assert np.array_equal(at, clo)
    assert got.dtype == ref.dtype
    assert np.array_equal(got, ref[clo[0] : chi[0], clo[1] : chi[1], clo[2] : chi[2]])


def test_crop_fully_outside_is_empty(tmp_path):
    p = _write_lattice(tmp_path, "byte", shape=(4, 5, 6))
    got, _ = LazyAmiraVolume(p).crop((10, 10, 10), (12, 12, 12))
    assert got.size == 0


def test_crop_refuses_a_decimated_view(tmp_path):
    p = _write_lattice(tmp_path, "byte", shape=(4, 5, 6))
    with pytest.raises(ValueError, match="downscale"):
        LazyAmiraVolume(p, downscale=2).crop((0, 0, 0), (2, 2, 2))


def test_crop_refuses_an_ascii_lattice(tmp_path):
    p = _write_lattice(tmp_path, "ascii", shape=(4, 5, 6))
    with pytest.raises(ValueError, match="ASCII"):
        LazyAmiraVolume(p).crop((0, 0, 0), (2, 2, 2))


@pytest.mark.parametrize("reversed_rows", [True, False])
def test_crop_of_an_mrc_follows_its_row_order(tmp_path, reversed_rows):
    from pandorica.io.mrc import LazyMrcVolume
    from tests.mrc_helpers import make_mrc

    data = np.arange(5 * 7 * 9, dtype=np.int16).reshape(5, 7, 9)
    kw = {"ext_type": b"FEI1", "imod": False, "store_rows_reversed": True, "ext": bytes(128)}
    p = make_mrc(tmp_path / "v.mrc", data, nversion=20140 if reversed_rows else 0, **kw)
    vol = LazyMrcVolume(p)
    ref = vol[:]
    got, at = vol.crop((1, 2, 3), (4, 6, 8))
    assert np.array_equal(at, (1, 2, 3))
    assert np.array_equal(got, ref[1:4, 2:6, 3:8])
