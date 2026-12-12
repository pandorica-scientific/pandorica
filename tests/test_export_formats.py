# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The export writes the input's format and data type: Amira -> Amira, MRC/TIFF -> MRC,
Amira graph -> Amira graph, IMOD model -> IMOD model."""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from pandorica.io.amira import LazyAmiraVolume
from pandorica.io.imod import index_from_model, read_imod_model, write_imod_model
from pandorica.io.mrc import LazyMrcVolume, read_mrc_header
from pandorica.stitch import stitch as st
from pandorica.stitch.dataset import load_dataset
from pandorica.stitch.transform.solver import IDENTITY
from tests.imod_helpers import needs_imod, run_imod
from tests.mrc_helpers import make_mrc

SHAPE = (6, 40, 50)  # z, y, x
PX = 10.0
MT = np.array(
    [
        [0, 105.0, 125.0, 10.0],
        [0, 115.0, 135.0, 30.0],
        [0, 125.0, 145.0, 50.0],
        [1, 300.0, 200.0, 0.0],
        [1, 305.0, 215.0, 40.0],
    ]
)


def _values(dt):
    dt = np.dtype(dt)
    n = int(np.prod(SHAPE))
    if dt.kind == "f":
        return np.linspace(-700.25, 900.75, n).astype(dt).reshape(SHAPE)
    info = np.iinfo(dt)
    return np.linspace(info.min, info.max, n).astype(dt).reshape(SHAPE)


def _export(folder, out, **kw):
    ds = load_dataset(str(folder), **kw.pop("load", {}))
    poses = [IDENTITY] * len(ds)
    return st.export_stitched(ds, poses, str(out), write_volume=True, use_gpu=False, **kw)


def _mrc_stack(tmp_path, dt, n=1, byte_order="<", model=True):
    nz, ny, nx = SHAPE
    vols = []
    for i in range(n):
        v = _values(dt)
        vols.append(v)
        make_mrc(
            tmp_path / f"sec0{i + 1}.mrc",
            v,
            byte_order=byte_order,
            cell=(nx * PX, ny * PX, nz * PX),
        )
        if model:
            write_imod_model(str(tmp_path / f"sec0{i + 1}.mod"), MT, PX, (nx, ny, nz))
    return vols


@pytest.mark.parametrize("dt", ["i2", "u2", "f4", "f2"])
def test_cpu_export_keeps_type_and_values(tmp_path, dt):
    (tmp_path / "in").mkdir()
    (vol,) = _mrc_stack(tmp_path / "in", dt)
    w = _export(tmp_path / "in", tmp_path / "out")
    assert w["volume"].endswith("stitched_volume.mrc")
    out = LazyMrcVolume(w["volume"])
    assert out.dtype == np.dtype(dt)
    assert out.shape == SHAPE
    np.testing.assert_array_equal(out[:], vol)  # identity pose: the voxels come back exactly
    assert out.pixel_size == pytest.approx(PX)


def test_amira_16bit_in_amira_16bit_out(tmp_path):
    from tests.test_io_amira_types import _amira

    folder = tmp_path / "in"
    folder.mkdir()
    vol = _values("u2")
    _amira(folder / "sec01.am", vol, "ushort")
    w = _export(folder, tmp_path / "out")
    assert w["volume"].endswith("stitched_volume.am")
    assert "Lattice { ushort Data } @1" in Path(w["volume"]).read_bytes()[:3000].decode("latin-1")
    np.testing.assert_array_equal(LazyAmiraVolume(w["volume"])[:], vol)


def test_big_endian_input_written_little_endian(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    (vol,) = _mrc_stack(folder, "i2", byte_order=">")
    w = _export(folder, tmp_path / "out")
    assert read_mrc_header(w["volume"]).byte_order == "<"
    np.testing.assert_array_equal(LazyMrcVolume(w["volume"])[:], vol)


def test_tiff_in_mrc_out(tmp_path):
    from pandorica.io.tiff import LazyTiffVolume

    folder = tmp_path / "in"
    folder.mkdir()
    pages = _values("u1")
    assert cv2.imwritemulti(str(folder / "sec01.tif"), list(pages))
    w = _export(folder, tmp_path / "out", load={"pixel_size": PX})
    assert w["volume"].endswith(".mrc")
    np.testing.assert_array_equal(
        LazyMrcVolume(w["volume"])[:], LazyTiffVolume(str(folder / "sec01.tif"))[:]
    )


def test_imod_in_imod_out(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    _mrc_stack(folder, "u1")
    w = _export(folder, tmp_path / "out")
    assert w["graph"].endswith("stitched_model.mod")
    out = read_imod_model(w["graph"])
    src = read_imod_model(str(folder / "sec01.mod"))
    a = np.vstack([c.points for c in out.objects[0].contours])
    b = np.vstack([c.points for c in src.objects[0].contours])
    np.testing.assert_allclose(a, b, atol=1e-3)
    assert (out.xmax, out.ymax, out.zmax) == (SHAPE[2], SHAPE[1], SHAPE[0])
    assert out.pixsize == pytest.approx(PX)


def test_amira_graph_on_mrc_gives_amira_graph(tmp_path):
    from pandorica.io.amira import write_spatial_graph

    folder = tmp_path / "in"
    folder.mkdir()
    _mrc_stack(folder, "u1", model=False)
    write_spatial_graph(str(folder / "sec01_spatialGraph.am"), MT)
    w = _export(folder, tmp_path / "out")
    assert w["volume"].endswith(".mrc") and w["graph"].endswith("stitched_spatialGraph.am")


def test_two_sections_stack_in_z(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    vols = _mrc_stack(folder, "i2", n=2)
    w = _export(folder, tmp_path / "out")
    out = LazyMrcVolume(w["volume"])
    assert out.shape == (2 * SHAPE[0], SHAPE[1], SHAPE[2])
    np.testing.assert_array_equal(out[SHAPE[0] :], vols[1])
    m = read_imod_model(w["graph"])
    z = np.vstack([c.points for c in m.objects[0].contours])[:, 2]
    assert z.max() > SHAPE[0]  # the second section's points sit on its slices


def test_downscale_2_mrc_imod(tmp_path):  # Review Focus 4
    folder = tmp_path / "in"
    folder.mkdir()
    (_vol,) = _mrc_stack(folder, "u1")
    w = _export(folder, tmp_path / "out", downscale=2)
    out = LazyMrcVolume(w["volume"])
    assert out.shape == (3, 20, 25)
    assert out.pixel_size == pytest.approx(2 * PX)
    m = read_imod_model(w["graph"])
    assert m.pixsize == pytest.approx(2 * PX) and (m.xmax, m.ymax, m.zmax) == (25, 20, 3)
    idx = index_from_model(np.vstack([c.points for c in m.objects[0].contours]))
    np.testing.assert_allclose(idx, MT[:, 1:] / (2 * PX), atol=1e-3)


def test_force_pixel_size_carried_to_downscaled_mrc(tmp_path):  # plan Review Focus 4
    folder = tmp_path / "in"
    folder.mkdir()
    _mrc_stack(folder, "u1", n=2, model=False)
    w = _export(folder, tmp_path / "out", downscale=2, load={"force_pixel_size": 12.0})
    assert LazyMrcVolume(w["volume"]).pixel_size == pytest.approx(24.0)


def test_warp_float16_cpu():
    grid = st._CanvasGrid((4, 5), 8)
    yy, xx = np.mgrid[0:4, 0:5]
    pts = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)
    vol = np.linspace(-3.5, 7.25, 2 * 4 * 5).astype(np.float16).reshape(2, 4, 5)
    out = st._warp_volume_zblend(vol, IDENTITY, pts, grid, lambda k: None, dtype=np.float16)
    assert out.dtype == np.float16
    np.testing.assert_array_equal(out, vol)


def _torch_device():
    try:
        from pandorica.stitch import accel

        dev = accel.pick_device(True)
    except Exception:  # noqa: BLE001
        return None
    return None if dev in (None, "cpu") else dev


@pytest.mark.skipif(_torch_device() is None, reason="no GPU (CUDA or MPS) for torch")
def test_gpu_keeps_negative_values():
    from pandorica.stitch import accel

    grid = st._CanvasGrid((4, 5), 8)
    yy, xx = np.mgrid[0:4, 0:5]
    pts = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)
    vol = np.linspace(-1000, 1000, 2 * 4 * 5).astype(np.int16).reshape(2, 4, 5)
    out = accel.warp_volume_torch(
        vol, IDENTITY, pts, grid, lambda k: None, device=_torch_device(), dtype=np.int16
    )
    assert out.dtype == np.int16 and out.min() < -900
    np.testing.assert_allclose(out, vol, atol=1)


def _ball_mask(mrc):
    return LazyMrcVolume(mrc)[:] > 128


@needs_imod
def test_overlay_matches_imodmop(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    _mrc_stack(folder, "u1")
    w = _export(folder, tmp_path / "out")
    sc_in, sc_out = str(tmp_path / "in_scat.mod"), str(tmp_path / "out_scat.mod")
    for src, dst in ((str(folder / "sec01.mod"), sc_in), (w["graph"], sc_out)):
        txt = dst + ".txt"
        run_imod("model2point", "-contour", src, txt)
        run_imod("point2model", "-scat", "-sphere", "2", txt, dst)
    a, b = str(tmp_path / "a.mrc"), str(tmp_path / "b.mrc")
    run_imod(
        "imodmop", "-3dscat", "-mask", "255", "-mode", "0", sc_in, str(folder / "sec01.mrc"), a
    )
    run_imod("imodmop", "-3dscat", "-mask", "255", "-mode", "0", sc_out, w["volume"], b)
    assert _ball_mask(a).sum() > 0
    np.testing.assert_array_equal(_ball_mask(a), _ball_mask(b))
    assert os.path.getsize(a) > 0
