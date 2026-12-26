"""
How the export writes the stitched volume (1.12.0): once, straight into its file.

Until 1.12.0 each section was warped into a temporary file on the output drive and the
temporary files were then copied into the stitched volume, and the warp field of every
interface was evaluated twice (for the top of one section and the bottom of the next).
The volume must not change by a byte: the reference below rebuilds it from the unchanged
pieces (fields, inverse, slice warp) the way the code of commit 2ff5844 assembled it, and
writes it with that commit's writers (kept in ``tests/test_volume_writers.py``).
"""

import builtins
import os
from pathlib import Path

import numpy as np
import pytest

from pandorica.stitch import accel
from pandorica.stitch import dataset as io
from pandorica.stitch import stitch as st
from pandorica.stitch.dataset import load_dataset
from pandorica.stitch.transform.solver import IDENTITY, invert_pose, make_pose
from tests.test_export_formats import _mrc_stack
from tests.test_export_inverse import _smooth_tps, _write_byte_am
from tests.test_volume_writers import _old_amira, _old_mrc

_Z, _HW = 9, 96
_POSES = [IDENTITY, make_pose(2.0, 7.0, -3.0), make_pose(-1.5, -4.0, 5.0)]


def _amira_stack(tmp_path, with_volume=(True, True, True)) -> io.Dataset:
    """Three byte sections of 9 x 96 x 96 at 1 Å, one microtubule each."""
    rng = np.random.default_rng(5)
    secs = []
    for i, has in enumerate(with_volume):
        mt = np.array([[0, 30.0 + 10 * i, 40.0, 0.0], [0, 30.0 + 10 * i, 40.0, 8.0]])
        p = None
        if has:
            vol = rng.integers(0, 256, (_Z, _HW, _HW), dtype=np.uint8)
            p = _write_byte_am(tmp_path / f"s{i}.am", vol)
        secs.append(io.Section(name=f"s{i}", index=i, image_path=p, coord_path=None, coords=mt))
    return io.Dataset(folder=str(tmp_path), sections=secs)


def _warps(hw=_HW):
    return [_smooth_tps(hw, hw, seed=1), _smooth_tps(hw, hw, seed=2)]


def _reference(ds, poses, warps, path, *, gpu=None, chunk=2):
    """The stitched volume as the code of 2ff5844 built it: every interface field evaluated
    for each face, each section warped into a slab file, the slabs joined by the old writer."""
    sec0 = next(s for s in ds.sections if s.has_volume())
    first = sec0.open_volume()  # opening reads the pixel size of an MRC section
    px = sec0.pixel_size
    h, w = first.shape[1], first.shape[2]
    poses_px = [st.pose_to_pixel(p, px) for p in poses]
    hc, wc, offset = st._corner_bbox(poses_px, [(h, w)] * len(poses_px))
    yy, xx = np.meshgrid(np.arange(hc), np.arange(wc), indexing="ij")
    out_pts = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)
    grid = st._CanvasGrid((hc, wc), 8)

    def frame_off(j):
        return poses_px[j].shifted(float(offset[0]), float(offset[1]))

    def iface(k):
        if 0 <= k < len(warps):
            sw = st._SumWarp([warps[k]])
            return sw if sw.accepted else None
        return None

    slabs, full_z, dtype = [], 0, None
    for i, s in enumerate(ds.sections):
        if not s.has_volume():
            continue
        vol = s.open_volume()
        dtype = np.dtype(vol.dtype).newbyteorder("<")
        wb, wt = iface(i - 1), iface(i)
        bottom = 0.5 * grid.field(st.FramedWarp(wb, frame_off(i - 1), px)) if wb else None
        top = -0.5 * grid.field(st.FramedWarp(wt, frame_off(i), px)) if wt else None
        inverse = st._SliceInverse(grid, bottom, top, vol.shape[0])
        sp = Path(path).parent / f"ref_slab{i}.dat"
        with open(sp, "wb") as f:
            if gpu is None:
                st._warp_volume_zblend(
                    vol, invert_pose(frame_off(i)), out_pts, grid, inverse, dtype=dtype, out=f
                )
            else:
                accel.warp_volume_torch(
                    vol,
                    invert_pose(frame_off(i)),
                    out_pts,
                    grid,
                    inverse,
                    device=gpu,
                    chunk=chunk,
                    dtype=dtype,
                    out=f,
                )
        slabs.append(str(sp))
        full_z += vol.shape[0]
    shape = (full_z, hc, wc)
    if str(path).endswith(".mrc"):
        _old_mrc(str(path), slabs, shape, px, dtype=dtype, label="stitched volume")
    else:
        _old_amira(str(path), slabs, shape, px, dtype=dtype)
    return str(path)


def _gpu_device():
    try:
        import torch
    except ImportError:
        return None
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


# --------------------------------------------------------------------------- #
# the same bytes as before
# --------------------------------------------------------------------------- #
def test_export_volume_same_as_before_amira(tmp_path):
    ds = _amira_stack(tmp_path)
    got = st.export_stitched(ds, _POSES, str(tmp_path / "out"), image_warps=_warps())
    ref = _reference(_amira_stack(tmp_path), _POSES, _warps(), tmp_path / "ref.am")
    assert Path(got["volume"]).read_bytes() == Path(ref).read_bytes()


def test_export_volume_same_as_before_mrc_16bit(tmp_path):
    folder = tmp_path / "stack"
    folder.mkdir()
    _mrc_stack(folder, "i2", n=3)
    poses = [IDENTITY, make_pose(1.0, 30.0, -20.0), make_pose(-2.0, -10.0, 40.0)]
    warps = _warps(40)
    got = st.export_stitched(
        load_dataset(str(folder)), poses, str(tmp_path / "out"), image_warps=warps
    )
    ref = _reference(load_dataset(str(folder)), poses, warps, tmp_path / "ref.mrc")
    assert got["volume"].endswith(".mrc")
    assert Path(got["volume"]).read_bytes() == Path(ref).read_bytes()


def test_export_skips_a_section_without_volume(tmp_path, monkeypatch):
    from pandorica.io._raw import PartialFileWriter

    slab_ends = []
    real_end = PartialFileWriter.end_slab
    monkeypatch.setattr(
        PartialFileWriter, "end_slab", lambda self: (slab_ends.append(1), real_end(self))[1]
    )
    ds = _amira_stack(tmp_path, with_volume=(True, False, True))
    got = st.export_stitched(ds, _POSES, str(tmp_path / "out"), image_warps=_warps())
    assert len(slab_ends) == 2  # one per section written: the MRC statistics restart there
    ref = _reference(
        _amira_stack(tmp_path, with_volume=(True, False, True)),
        _POSES,
        _warps(),
        tmp_path / "ref.am",
    )
    assert Path(got["volume"]).read_bytes() == Path(ref).read_bytes()


@pytest.mark.skipif(_gpu_device() is None, reason="no GPU (CUDA or MPS) for torch")
def test_gpu_export_same_as_before(tmp_path):
    dev = _gpu_device()
    ds = _amira_stack(tmp_path)
    got = st.export_stitched(
        ds, _POSES, str(tmp_path / "out"), image_warps=_warps(), use_gpu=True, gpu_chunk=2
    )
    ref = _reference(_amira_stack(tmp_path), _POSES, _warps(), tmp_path / "ref.am", gpu=dev)
    assert Path(got["volume"]).read_bytes() == Path(ref).read_bytes()


# --------------------------------------------------------------------------- #
# written once
# --------------------------------------------------------------------------- #
def test_each_interface_field_is_evaluated_once(tmp_path, monkeypatch):
    calls = []
    real = st._CanvasGrid.field

    def counting(self, warp):
        calls.append(warp)
        return real(self, warp)

    monkeypatch.setattr(st._CanvasGrid, "field", counting)
    st.export_stitched(_amira_stack(tmp_path), _POSES, str(tmp_path / "out"), image_warps=_warps())
    assert len(calls) == 2  # was 4: the top of one section and the bottom of the next


def test_export_writes_no_temporary_files(tmp_path, monkeypatch):
    opened = []
    real_open = builtins.open

    def spying(file, mode="r", *args, **kwargs):
        if any(c in mode for c in "wax+"):
            opened.append(os.path.basename(str(file)))
        return real_open(file, mode, *args, **kwargs)

    ds = _amira_stack(tmp_path)
    monkeypatch.setattr(builtins, "open", spying)
    st.export_stitched(ds, _POSES, str(tmp_path / "out"), image_warps=_warps())
    monkeypatch.setattr(builtins, "open", real_open)
    assert not [f for f in opened if "_tmp_sec" in f]
    outputs = {f.name for f in (tmp_path / "out").iterdir()}
    assert set(opened) <= outputs | {"stitched_volume.am.partial"}
    assert "stitched_volume.am.partial" in opened


def test_failed_export_keeps_the_earlier_output(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    (out / "stitched_volume.am").write_bytes(b"earlier")
    real = st._warp_volume_zblend
    seen = []

    def failing_second(*args, **kwargs):
        seen.append(1)
        if len(seen) == 2:
            raise RuntimeError("warp failed")
        return real(*args, **kwargs)

    monkeypatch.setattr(st, "_warp_volume_zblend", failing_second)
    with pytest.raises(RuntimeError, match="warp failed"):
        st.export_stitched(_amira_stack(tmp_path), _POSES, str(out), image_warps=_warps())
    assert (out / "stitched_volume.am").read_bytes() == b"earlier"
    assert sorted(f.name for f in out.iterdir()) == ["stitched_volume.am"]


# --------------------------------------------------------------------------- #
# integer types converted on the device
# --------------------------------------------------------------------------- #
def _limits_volume(dt: str) -> np.ndarray:
    """Every slice holds the type's limits, zero and values one apart, among random values."""
    info = np.iinfo(np.dtype(dt))
    rng = np.random.default_rng(8)
    vol = rng.integers(info.min, info.max, (3, 16, 17), endpoint=True).astype(dt)
    special = [info.min, info.min + 1, 0, 1, 2, info.max - 2, info.max - 1, info.max]
    special = np.array([v for v in special if info.min <= v <= info.max], dtype=dt)
    vol[:, 0, : len(special)] = special
    vol[:, 1, : len(special)] = special[::-1]
    return vol


def _half_pixel_warp(vol, device, **kw):
    """The volume sampled half a pixel off, so samples fall on quarter and half steps."""
    _, h, w = vol.shape
    grid = st._CanvasGrid((h, w), 8)
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32) + 0.5
    return accel.warp_volume_torch(
        vol, IDENTITY, pts, grid, lambda k: None, device=device, chunk=2, **kw
    )


@pytest.mark.parametrize("dt", ["u1", "i2", "u2"])
def test_device_conversion_same_bytes(dt, monkeypatch):
    import torch

    dev = _gpu_device() or "cpu"
    vol = _limits_volume(dt)
    uploaded = []
    real = torch.as_tensor

    def spying(data, *args, **kwargs):
        if isinstance(data, np.ndarray) and data.ndim == 3 and data.shape[1:] == vol.shape[1:]:
            uploaded.append(data.dtype)
        return real(data, *args, **kwargs)

    monkeypatch.setattr(torch, "as_tensor", spying)
    got = _half_pixel_warp(vol, dev, dtype=np.dtype(dt))
    assert uploaded and all(u == np.dtype(dt) for u in uploaded)  # sent in its own type
    monkeypatch.setattr(accel, "_DEVICE_CASTS", {})
    ref = _half_pixel_warp(vol, dev, dtype=np.dtype(dt))
    assert got.dtype == ref.dtype == np.dtype(dt)
    assert got.tobytes() == ref.tobytes()


def test_torch_warp_of_views_and_foreign_byte_order():
    dev = _gpu_device() or "cpu"
    vol = _limits_volume("u2")
    native = _half_pixel_warp(np.ascontiguousarray(vol[::-1]), dev, dtype=np.uint16)
    view = _half_pixel_warp(vol[::-1], dev, dtype=np.uint16)
    swapped = _half_pixel_warp(vol.astype(">u2"), dev, dtype=np.uint16)
    assert view.tobytes() == native.tobytes()
    assert swapped.tobytes() == _half_pixel_warp(vol, dev, dtype=np.uint16).tobytes()


def test_export_stops_cleanly_when_the_writer_fails(tmp_path, monkeypatch):
    from pandorica.io.amira import AmiraVolumeWriter

    real = AmiraVolumeWriter._data
    calls = []

    def disk_full(self, view):
        calls.append(1)
        if len(calls) == 2:
            raise OSError(28, "No space left on device")
        return real(self, view)

    monkeypatch.setattr(AmiraVolumeWriter, "_data", disk_full)
    out = tmp_path / "out"
    ds = _amira_stack(tmp_path)
    caught = []

    def run():
        try:
            st.export_stitched(ds, _POSES, str(out), image_warps=_warps())
        except OSError as e:
            caught.append(e)

    import threading

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(30)
    assert not t.is_alive(), "the export hung on a failed writer"
    assert len(caught) == 1 and "No space left" in str(caught[0])
    assert not (out / "stitched_volume.am").exists()
    assert not (out / "stitched_volume.am.partial").exists()
