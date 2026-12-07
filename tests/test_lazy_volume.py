# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Lazy, slab-wise reading of Amira volumes (``LazyAmiraVolume``)."""

import os
import tracemalloc

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift as nd_shift

from pandorica.io.amira import AmiraFormatError, LazyAmiraVolume, read_amira_volume
from pandorica.stitch import dataset as io
from pandorica.stitch import geometry as geo
from pandorica.stitch import image_pose as ip
from pandorica.stitch import image_warp as iw

_KIND = {
    "byte": ("byte", np.uint8),
    "sbyte": ("sbyte", np.int8),
    "float": ("float", np.dtype("<f4")),
}


def _write_lattice(tmp_path, kind, shape, name=None):
    """Write a small Amira lattice of ``shape`` (z, y, x); ``kind`` byte/sbyte/float/ascii."""
    nz, ny, nx = shape
    rng = np.random.default_rng(sum(shape))
    ascii_ = kind == "ascii"
    amira_type, dtype = _KIND["byte" if ascii_ else kind]
    if np.dtype(dtype).kind == "f":
        data = rng.normal(size=shape).astype(dtype)
    else:
        info = np.iinfo(dtype)
        data = rng.integers(info.min, info.max, size=shape, endpoint=True).astype(dtype)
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
        if ascii_:
            f.write(" ".join(str(int(v)) for v in data.ravel()).encode())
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
    ref = read_amira_volume(p)[0][::d, ::d, ::d]
    lv = LazyAmiraVolume(p, downscale=d)
    assert lv.shape == ref.shape and lv.dtype == ref.dtype and len(lv) == ref.shape[0]
    assert lv.ndim == 3
    for key in KEYS:
        if isinstance(key, int) and not -ref.shape[0] <= key < ref.shape[0]:
            continue
        got = lv[key]
        assert got.dtype == ref.dtype and np.array_equal(got, ref[key]), key
    assert np.array_equal(np.asarray(lv), ref)


def test_lazy_volume_header_matches_read_amira_volume(tmp_path):
    p = _write_lattice(tmp_path, "byte", shape=(11, 13, 17))
    _, px, phys, origin = read_amira_volume(p)
    lv = LazyAmiraVolume(p)
    assert lv.pixel_size == px
    np.testing.assert_array_equal(lv.physical_size, phys)
    np.testing.assert_array_equal(lv.origin, origin)


def test_lazy_volume_reads_one_slab_not_the_volume(tmp_path):
    p = _write_lattice(tmp_path, "byte", shape=(64, 256, 256))  # 4 MB
    tracemalloc.start()
    lv = LazyAmiraVolume(p)
    _ = lv[3]
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 1_000_000


def test_lazy_volume_ascii_equals_whole_read(tmp_path):
    p = _write_lattice(tmp_path, "ascii", shape=(5, 6, 7))
    ref = read_amira_volume(p)[0]
    lv = LazyAmiraVolume(p, downscale=2)
    assert np.array_equal(np.asarray(lv), ref[::2, ::2, ::2])
    assert np.array_equal(lv[-1], ref[::2, ::2, ::2][-1])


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
@pytest.mark.parametrize("invert_z", [False, True])
@pytest.mark.parametrize("n", [1, 3, 100])
def test_face_slab_lazy_equals_array(tmp_path, face, invert_z, n):
    lv = LazyAmiraVolume(_write_lattice(tmp_path, "byte", shape=(11, 13, 17)), downscale=2)
    got = geo.face_slab(lv, face, n, invert_z)
    assert isinstance(got, np.ndarray)
    assert np.array_equal(got, geo.face_slab(np.asarray(lv), face, n, invert_z))


def test_face_slab_reads_only_the_face(tmp_path, monkeypatch):
    lv = LazyAmiraVolume(_write_lattice(tmp_path, "byte", shape=(11, 13, 17)))
    monkeypatch.setattr(LazyAmiraVolume, "__array__", lambda *a, **k: pytest.fail("whole read"))
    assert geo.face_slab(lv, "top", 3).shape == (3, 13, 17)


def _file_section(p, name="a"):
    return io.Section(name=name, index=0, image_path=p, coord_path=None, coords=np.zeros((0, 4)))


def test_open_volume_sets_pixel_size_and_origin_like_load_volume(tmp_path):
    p = _write_lattice(tmp_path, "byte", shape=(11, 13, 17))
    a, b = _file_section(p, "a"), _file_section(p, "b")
    lv = a.open_volume(downscale=2)
    ref = b.load_volume(downscale=2)
    assert isinstance(lv, LazyAmiraVolume)
    assert np.array_equal(np.asarray(lv), ref)
    assert a.pixel_size == b.pixel_size
    np.testing.assert_array_equal(a.origin, b.origin)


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


def test_coarse_and_image_fill_do_not_load_whole_volumes(tmp_path, monkeypatch):
    ds = _textured_stack(tmp_path)
    monkeypatch.setattr(
        io.Section, "load_volume", lambda *a, **k: pytest.fail("whole volume loaded")
    )
    assert len(_coarse(ds)) == 2
    faces = iw._faces(ds, 4, 2, False)
    assert faces[0][0].shape == (64, 64) and faces[1][1].shape == (64, 64)


def test_coarse_poses_same_from_lazy_and_whole(tmp_path):
    lazy = _coarse(_textured_stack(tmp_path))
    ds = _textured_stack(tmp_path)
    for s in ds.sections:
        s.load_volume(downscale=2)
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
