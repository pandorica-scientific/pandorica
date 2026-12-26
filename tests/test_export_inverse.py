# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The export must put a microtubule and the image of it on the same output pixel.

The graph moves a point ``x`` to ``x + D(x)``; the volume fills pixel ``y`` from the
point that lands there, ``y - E(y)``, with ``E`` the exact inverse of ``D``. Until
1.6.1 the volume used the first-order guess ``E = D(y)``, which put the image up to
~10 px (FemalePN) away from its microtubule, and the graph also ignored each volume's
BoundingBox Z-origin (up to 8 slices on the metaphase stacks). Covered here:

* the canvas node grid (evaluation + bilinear upsampling of the warp fields);
* the exact inverse on that grid, per slice;
* end to end: the image of a microtubule sits under its graph point in the export,
  uniform and Z-blend;
* the volume's BoundingBox origin read in Å, used for the graph's Z.
"""

import io as io_bytes
import os

import numpy as np
import pytest

from pandorica.io.amira import (
    AmiraFormatError,
    LazyAmiraVolume,
    read_segmented_points,
)
from pandorica.stitch import dataset as io
from pandorica.stitch import stitch as st
from pandorica.stitch.transform import warp
from pandorica.stitch.transform.solver import IDENTITY
from tests.cut_maker import make_result


def _canvas_pts(hc: int, wc: int) -> np.ndarray:
    """``[Hc*Wc, 2]`` ``(x, y)`` canvas pixel coords, in the export's order."""
    yy, xx = np.meshgrid(np.arange(hc), np.arange(wc), indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)


class _Field:
    """Stand-in warp with an analytic displacement ``f(xy)``."""

    def __init__(self, f, accepted=True):
        self.accepted = accepted
        self._f = f

    def displacement(self, xy):
        return self._f(np.asarray(xy, float))


def _smooth_tps(hc: int, wc: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.1 * wc, 0.9 * wc, 8)
    ys = np.linspace(0.1 * hc, 0.9 * hc, 8)
    xx, yy = np.meshgrid(xs, ys)
    src = np.column_stack([xx.ravel(), yy.ravel()])
    return warp.fit_guarded_warp(src, src + rng.normal(scale=2.5, size=src.shape))


def _wave(xy):
    """A smooth field of 8 px amplitude whose gradient reaches 0.2: the first-order
    inverse is ~1.6 px off, so the tests below can tell exact from first-order."""
    k = 2 * np.pi / 256.0
    return np.column_stack([8.0 * np.sin(k * xy[:, 1]), 8.0 * np.cos(k * xy[:, 0])])


# --------------------------------------------------------------------------- #
# canvas node grid
# --------------------------------------------------------------------------- #
def test_grid_upsample_matches_full_evaluation_within_subpixel():
    hc, wc = 512, 512
    tps = _smooth_tps(hc, wc)
    assert tps.accepted, "test setup: the spline must pass the guard"
    full = np.asarray(tps.displacement(_canvas_pts(hc, wc)))
    grid = st._CanvasGrid((hc, wc), 8)
    err = np.linalg.norm(grid.upsample(grid.field(tps)) - full, axis=1)
    assert np.median(err) < 0.05, f"median {np.median(err):.4f} px"
    assert np.max(err) < 0.5, f"max {np.max(err):.4f} px"


def test_grid_upsample_equals_lookup_at_pixels():
    hc, wc = 70, 90
    grid = st._CanvasGrid((hc, wc), 8)
    f = grid.field(_Field(_wave))
    pts = _canvas_pts(hc, wc)
    np.testing.assert_allclose(grid.upsample(f), grid.lookup(f, pts), atol=1e-4)


def test_grid_shape_dtype_and_full_resolution_fallback():
    hc, wc = 200, 320
    tps = _smooth_tps(hc, wc)
    full = np.asarray(tps.displacement(_canvas_pts(hc, wc)), np.float32)
    for coarse_px in (0, 4, 8, 16, wc):
        grid = st._CanvasGrid((hc, wc), coarse_px)
        d = grid.upsample(grid.field(tps))
        assert d.shape == (hc * wc, 2) and d.dtype == np.float32
        assert np.isfinite(d).all()
        if coarse_px in (0, wc):  # a node on every pixel: exact, no smoothing
            assert grid.shape == (hc, wc)
            np.testing.assert_allclose(d, full, atol=1e-4)


def test_identity_warp_is_zero_everywhere():
    grid = st._CanvasGrid((64, 96), 8)
    assert np.allclose(grid.upsample(grid.field(warp._identity_warp())), 0.0)


# --------------------------------------------------------------------------- #
# exact inverse
# --------------------------------------------------------------------------- #
def test_invert_field_is_exact_where_first_order_is_not():
    grid = st._CanvasGrid((256, 256), 8)
    d = grid.field(_Field(_wave))
    e, ok = st._invert_field(grid, d)
    assert ok
    y = grid.nodes
    x = y - e.reshape(-1, 2)  # where the volume samples for node y
    # Sources outside the canvas read the field's edge value (they lie outside every
    # section's image in the default export); judge the sources inside it.
    inside = np.all((x >= 0) & (x <= 255), axis=1)
    assert inside.mean() > 0.8
    resid = np.linalg.norm(x + _wave(x) - y, axis=1)[inside]  # the graph's forward map
    assert resid.max() < 0.1, f"exact inverse off by {resid.max():.3f} px"
    x1 = y - d.reshape(-1, 2)  # the old first-order guess
    assert np.linalg.norm(x1 + _wave(x1) - y, axis=1)[inside].max() > 1.0


def test_invert_field_zero_and_warm_start():
    grid = st._CanvasGrid((64, 64), 8)
    z, ok = st._invert_field(grid, np.zeros((*grid.shape, 2)))
    assert ok and not z.any()
    d = grid.field(_Field(lambda xy: 0.5 * _wave(xy)))
    e_cold, _ = st._invert_field(grid, d)
    e_warm, ok = st._invert_field(grid, d, start=e_cold)
    assert ok
    np.testing.assert_allclose(e_warm, e_cold, atol=0.02)


def test_slice_inverse_weights_uniform_and_none():
    grid = st._CanvasGrid((64, 64), 8)
    b = grid.field(_Field(lambda xy: 0.5 * _wave(xy)))
    t = -b
    inv = st._SliceInverse(grid, b, t, 5)
    assert inv.weight(0) == 1.0 and inv.weight(4) == 0.0
    e0 = inv(0)
    np.testing.assert_allclose(e0, st._invert_field(grid, b)[0], atol=0.02)
    e4 = [inv(k) for k in range(1, 5)][-1]
    np.testing.assert_allclose(e4, st._invert_field(grid, t)[0], atol=0.02)
    assert inv.converged

    uni = st._SliceInverse(grid, b, b, 5)
    assert uni(0) is uni(3)  # inverted once for the whole section
    assert st._SliceInverse(grid, None, None, 5)(2) is None


# --------------------------------------------------------------------------- #
# end to end: the image of a microtubule sits under its graph point
# --------------------------------------------------------------------------- #
def _mem_section(name, i, vol, px, coords, origin=None):
    s = io.Section(
        name=name, index=i, image_path="mem", coord_path=None, coords=coords, pixel_size=px
    )
    s._volume = vol
    if origin is not None:
        s.origin = np.asarray(origin, float)
    return s


def _blob_volume(z, hw, cx, cy, sigma=1.5):
    yy, xx = np.mgrid[0:hw, 0:hw].astype(float)
    sl = 250.0 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
    return np.repeat(sl[None], z, axis=0).astype(np.uint8)


def _centroid(img, x, y, r=6):
    x0, y0 = round(x), round(y)
    win = img[y0 - r : y0 + r + 1, x0 - r : x0 + r + 1].astype(float)
    yy, xx = np.mgrid[y0 - r : y0 + r + 1, x0 - r : x0 + r + 1]
    return np.array([(win * xx).sum(), (win * yy).sum()]) / win.sum()


@pytest.mark.parametrize("of", ["the cut", "the image fill"])
def test_export_puts_microtubule_image_under_its_graph_point(tmp_path, monkeypatch, of):
    # Section 1 images one vertical microtubule at (60, 60) on all 9 slices; interface 0
    # warps it by D(u) = 0.2·(u − 20): the Z-blend moves the graph point by a
    # depth-dependent share of that. The exact inverse puts the image under the graph
    # point, which the first-order inverse did not.
    monkeypatch.setattr(io.Section, "drop_volume", lambda self: None)
    z, hw, px = 9, 96, 1.0
    mt0 = np.array([[0, 10.0, 10.0, 0.0], [0, 10.0, 10.0, 8.0]])
    mt1 = np.array([[0, 60.0, 60.0, float(k)] for k in range(z)])
    ds = io.Dataset(
        folder=str(tmp_path),
        sections=[
            _mem_section("s0", 0, np.zeros((z, hw, hw), np.uint8), px, mt0),
            _mem_section("s1", 1, _blob_volume(z, hw, 60.0, 60.0), px, mt1),
        ],
    )
    lin = _Field(lambda u: 0.2 * (u - 20.0))
    warps = {"cuts": [make_result(warp=lin)]} if of == "the cut" else {"image_warps": [lin]}
    written = st.export_stitched(
        ds, [IDENTITY, IDENTITY], str(tmp_path / "out"), write_volume=True, **warps
    )

    vol = np.asarray(LazyAmiraVolume(written["volume"]))
    pts = read_segmented_points(written["graph"])
    sec1 = pts[pts[:, 3] >= z * px - 1e-6]  # section 1 is stacked on top of section 0
    assert len(sec1) == z
    for row in sec1:
        k = round(row[3] / px) - z  # slice within section 1
        share = 0.5 * (1.0 - k / (z - 1))  # +½ W at the low-Z face, none at the top
        assert np.allclose(row[1:3], 60.0 + share * 0.2 * 40.0, atol=1e-6)
        c = _centroid(vol[z + k], row[1], row[2])
        assert np.linalg.norm(c - row[1:3]) < 0.3, f"slice {k}: image {c}, graph {row[1:3]}"


def test_export_graph_z_starts_at_volume_origin(tmp_path, monkeypatch):
    # The volume's slice 0 sits at its BoundingBox Z-origin (4 Å = 2 slices here) in the
    # graph's frame, so the exported graph Z is measured from there.
    monkeypatch.setattr(io.Section, "drop_volume", lambda self: None)
    px = 2.0
    c = np.array([[0, 20.0, 20.0, 4.0], [0, 20.0, 20.0, 12.0]])
    ds = io.Dataset(
        folder=str(tmp_path),
        sections=[
            _mem_section("s0", 0, np.zeros((5, 30, 30), np.uint8), px, c, origin=[0, 0, 4.0]),
        ],
    )
    written = st.export_stitched(ds, [IDENTITY], str(tmp_path / "out"), write_volume=True)
    z = np.sort(read_segmented_points(written["graph"])[:, 3])
    np.testing.assert_allclose(z, [0.0, 8.0], atol=1e-4)


# --------------------------------------------------------------------------- #
# reading the BoundingBox origin
# --------------------------------------------------------------------------- #
def _write_tiny_am(path, origin, unit="\xc5"):
    nx, ny, nz = 4, 3, 2
    ox, oy, oz = origin
    head = "\n".join(
        [
            "# AmiraMesh BINARY-LITTLE-ENDIAN 2.1",
            "",
            f"define Lattice {nx} {ny} {nz}",
            "",
            "Parameters {",
            "    Units {",
            f'        Coordinates "{unit}"',
            "    }",
            f"    BoundingBox {ox} {ox + 30} {oy} {oy + 20} {oz} {oz + 10},",
            '    CoordType "uniform"',
            "}",
            "",
            "Lattice { byte Data } @1",
            "",
            "# Data section follows",
            "@1",
            "",
        ]
    ).encode("latin1")
    with open(path, "wb") as f:  # Amira ends the data with a newline
        f.write(head + bytes(range(1, nx * ny * nz + 1)) + b"\n")


def test_volume_origin_is_read_in_angstrom(tmp_path):
    p = str(tmp_path / "a.am")
    _write_tiny_am(p, (10.0, 0.0, 6.0))
    lv = LazyAmiraVolume(p)
    img, px, origin = np.asarray(lv), lv.pixel_size, lv.origin
    assert img.shape == (2, 3, 4) and px == 10.0
    # voxel (0, 0, 0) is the first data byte, not shifted by the trailing newline
    assert img[0, 0, 0] == 1 and img[-1, -1, -1] == 24
    np.testing.assert_allclose(origin, [10.0, 0.0, 6.0])

    q = str(tmp_path / "nm.am")
    _write_tiny_am(q, (1.0, 0.0, 0.6), unit="nm")
    nm = LazyAmiraVolume(q)
    px_nm, origin_nm = nm.pixel_size, nm.origin
    assert px_nm == 100.0
    np.testing.assert_allclose(origin_nm, [10.0, 0.0, 6.0])

    s = io.Section(name="a", index=0, image_path=p, coord_path=None, coords=np.zeros((0, 4)))
    s.open_volume()
    np.testing.assert_allclose(s.origin, [10.0, 0.0, 6.0])


# --------------------------------------------------------------------------- #
# export reads volumes slab by slab
# --------------------------------------------------------------------------- #
def _write_byte_am(path, vol):
    """Binary byte lattice holding ``vol`` ([z, y, x] uint8) with 1 Å voxels."""
    nz, ny, nx = vol.shape
    head = "\n".join(
        [
            "# AmiraMesh BINARY-LITTLE-ENDIAN 2.1",
            "",
            f"define Lattice {nx} {ny} {nz}",
            "",
            "Parameters {",
            "    Units {",
            '        Coordinates "\xc5"',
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
        f.write(np.ascontiguousarray(vol, np.uint8).tobytes())
        f.write(b"\n")
    return str(path)


def _file_stack(tmp_path):
    """Two file-backed sections of 9 slices (96 x 96), one microtubule each."""
    z, hw = 9, 96
    rng = np.random.default_rng(4)
    vols = [rng.integers(0, 255, (z, hw, hw), endpoint=True).astype(np.uint8) for _ in range(2)]
    mts = [
        np.array([[0, 10.0, 10.0, 0.0], [0, 10.0, 10.0, 8.0]]),
        np.array([[0, 60.0, 60.0, float(k)] for k in range(z)]),
    ]
    secs = []
    for i, (v, mt) in enumerate(zip(vols, mts, strict=True)):
        p = _write_byte_am(tmp_path / f"s{i}.am", v)
        secs.append(io.Section(name=f"s{i}", index=i, image_path=p, coord_path=None, coords=mt))
    return io.Dataset(folder=str(tmp_path), sections=secs)


def _data_bytes(path):
    with open(path, "rb") as f:
        raw = f.read()
    return raw[raw.index(b"\n@1\n") + 4 :]


_POSES = [IDENTITY, IDENTITY.shifted(7.0, -3.0)]


def test_export_does_not_load_whole_volumes(tmp_path, monkeypatch):
    # the export reads every voxel, slab by slab: no single read takes all 9 slices
    ds = _file_stack(tmp_path)
    real = LazyAmiraVolume._read

    def guarded(self, ks):
        if len(ks) == len(self):
            pytest.fail(f"whole volume read: {os.path.basename(self.path)}")
        return real(self, ks)

    monkeypatch.setattr(LazyAmiraVolume, "_read", guarded)
    lin = _Field(lambda u: 0.05 * (u - 20.0))
    written = st.export_stitched(
        ds, _POSES, str(tmp_path / "out"), write_volume=True, image_warps=[lin]
    )
    assert os.path.isfile(written["volume"])


def test_export_volume_same_from_lazy_and_whole(tmp_path, monkeypatch):
    lin = _Field(lambda u: 0.05 * (u - 20.0))
    lazy = st.export_stitched(
        _file_stack(tmp_path), _POSES, str(tmp_path / "lazy"), write_volume=True, image_warps=[lin]
    )
    monkeypatch.setattr(io.Section, "drop_volume", lambda self: None)
    ds = _file_stack(tmp_path)
    for s in ds.sections:  # in-memory sections, read whole
        s._volume = np.asarray(s.open_volume())
    whole = st.export_stitched(
        ds, _POSES, str(tmp_path / "whole"), write_volume=True, image_warps=[lin]
    )
    assert _data_bytes(lazy["volume"]) == _data_bytes(whole["volume"])


def test_cpu_warp_streamed_equals_returned():
    z, hw = 5, 40
    vol = np.random.default_rng(5).integers(0, 255, (z, hw, hw), endpoint=True).astype(np.uint8)
    hc, wc = 48, 52
    grid = st._CanvasGrid((hc, wc), 8)
    pts = _canvas_pts(hc, wc)
    b = 0.5 * grid.field(_Field(_wave))
    inv = IDENTITY.shifted(-3.0, -2.0)
    ref = st._warp_volume_zblend(vol, inv, pts, grid, st._SliceInverse(grid, b, -b, z))
    buf = io_bytes.BytesIO()
    got = st._warp_volume_zblend(vol, inv, pts, grid, st._SliceInverse(grid, b, -b, z), out=buf)
    assert got is buf
    assert buf.getvalue() == np.ascontiguousarray(ref).tobytes()


def _truncate(path, nbytes=500):
    with open(path, "r+b") as f:
        f.truncate(os.path.getsize(path) - nbytes)


def test_export_of_in_memory_sections_needs_no_patching(tmp_path, monkeypatch):
    # Export used to drop section 0's volume after reading its frame size, so an
    # in-memory section (no file to re-read) failed with FileNotFoundError: 'mem'.
    z, hw, px = 5, 40, 1.0
    rng = np.random.default_rng(6)
    vols = [rng.integers(0, 255, (z, hw, hw), endpoint=True).astype(np.uint8) for _ in range(2)]
    mts = [
        np.array([[0, 10.0, 10.0, 0.0], [0, 10.0, 10.0, 4.0]]),
        np.array([[0, 20.0, 20.0, float(k)] for k in range(z)]),
    ]

    def stack():
        secs = [
            _mem_section(f"s{i}", i, v.copy(), px, mt)
            for i, (v, mt) in enumerate(zip(vols, mts, strict=True))
        ]
        return io.Dataset(folder=str(tmp_path), sections=secs)

    got = st.export_stitched(stack(), _POSES, str(tmp_path / "plain"), write_volume=True)
    monkeypatch.setattr(io.Section, "drop_volume", lambda self: None)
    ref = st.export_stitched(stack(), _POSES, str(tmp_path / "kept"), write_volume=True)
    assert _data_bytes(got["volume"]) == _data_bytes(ref["volume"])


def test_export_checks_every_volume_before_warping(tmp_path, monkeypatch):
    ds = _file_stack(tmp_path)
    _truncate(ds.sections[1].image_path)
    calls = []
    orig = st._warp_volume_zblend

    def counting(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    monkeypatch.setattr(st, "_warp_volume_zblend", counting)
    with pytest.raises(AmiraFormatError):
        st.export_stitched(ds, _POSES, str(tmp_path / "out"), write_volume=True)
    assert calls == []


def test_graph_only_export_ignores_a_bad_later_volume(tmp_path):
    # The up-front check is for the volume: a graph-only export reads no volume data
    # and must keep working when a later section's volume file is bad.
    ds = _file_stack(tmp_path)
    _truncate(ds.sections[1].image_path)
    written = st.export_stitched(ds, _POSES, str(tmp_path / "out"), write_volume=False)
    assert os.path.isfile(written["graph"])


def test_export_same_from_lazy_and_whole_downscaled_mixed_frames(tmp_path, monkeypatch):
    # Frames of different sizes and slice counts that 2 does not divide, at downscale 2.
    rng = np.random.default_rng(8)
    shapes = [(9, 75, 81), (7, 63, 97), (11, 80, 70)]
    paths = [
        _write_byte_am(
            tmp_path / f"m{i}.am", rng.integers(0, 255, sh, endpoint=True).astype(np.uint8)
        )
        for i, sh in enumerate(shapes)
    ]
    mts = [
        np.array([[0, 30.0, 30.0, 0.0], [0, 30.0 + i, 30.0, sh[0] - 1.0]])
        for i, sh in enumerate(shapes)
    ]
    poses = [
        IDENTITY,
        IDENTITY.shifted(7.0, -3.0),
        IDENTITY.shifted(-4.0, 5.0),
    ]
    lin = _Field(lambda u: 0.05 * (u - 20.0))

    def stack():
        secs = [
            io.Section(name=f"m{i}", index=i, image_path=p, coord_path=None, coords=mt.copy())
            for i, (p, mt) in enumerate(zip(paths, mts, strict=True))
        ]
        return io.Dataset(folder=str(tmp_path), sections=secs)

    kw = {"downscale": 2, "write_volume": True, "image_warps": [lin, lin]}
    lazy = st.export_stitched(stack(), poses, str(tmp_path / "lazy"), **kw)
    monkeypatch.setattr(io.Section, "drop_volume", lambda self: None)
    ds = stack()
    for s in ds.sections:  # in-memory sections, read whole
        s._volume = np.asarray(s.open_volume(downscale=2))
    whole = st.export_stitched(ds, poses, str(tmp_path / "whole"), **kw)
    assert _data_bytes(lazy["volume"]) == _data_bytes(whole["volume"])
    assert _data_bytes(lazy["graph"]) == _data_bytes(whole["graph"])


def test_torch_warp_of_lazy_volume_equals_array(tmp_path):
    pytest.importorskip("torch")
    from pandorica.stitch import accel

    vol = np.random.default_rng(9).integers(0, 255, (9, 80, 88), endpoint=True).astype(np.uint8)
    lazy = LazyAmiraVolume(_write_byte_am(tmp_path / "v.am", vol), downscale=2)
    arr = vol[::2, ::2, ::2]
    hc, wc = 48, 52
    grid = st._CanvasGrid((hc, wc), 8)
    pts = _canvas_pts(hc, wc)
    b = 0.5 * grid.field(_Field(_wave))
    inv = IDENTITY.shifted(-3.0, -2.0)
    z = arr.shape[0]
    ref = accel.warp_volume_torch(
        arr, inv, pts, grid, st._SliceInverse(grid, b, -b, z), device="cpu", chunk=2
    )
    got = accel.warp_volume_torch(
        lazy, inv, pts, grid, st._SliceInverse(grid, b, -b, z), device="cpu", chunk=2
    )
    np.testing.assert_array_equal(got, ref)
