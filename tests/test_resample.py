"""One pixel size for the stack: volumes of another pixel size, or with voxels that are not
cubes, read resampled (pandorica.io.resample, dataset._harmonise_voxels; 1.17.0)."""

import os
from pathlib import Path

import numpy as np
import pytest

from pandorica.io.amira import write_amira_volume_streamed, write_spatial_graph
from pandorica.io.resample import ResampledVolume, resampled_length, tent_weights
from pandorica.stitch.dataset import common_pixel_size, load_dataset
from tests.mrc_helpers import make_mrc


class _Array:
    """A plain array as a lazy reader at ``downscale`` (decimating every axis)."""

    def __init__(self, a, downscale=1):
        self.a = np.asarray(a)
        self.downscale = downscale
        self.dims = self.a.shape
        self.shape = tuple(-(-n // downscale) for n in self.a.shape)
        self.dtype = self.a.dtype
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(key)
        d = self.downscale
        return self.a[::d, ::d, ::d][key]


def _ramp(shape, spacing):
    """Values that are a linear function of the physical position (x, y, z Å)."""
    z, y, x = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    sx, sy, sz = spacing
    return (3.0 * x * sx + 2.0 * y * sy + 1.0 * z * sz).astype(np.float32)


# --------------------------------------------------------------------------- #
# the view
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ratio", [0.6, 1.0, 1.7, 3.0])
def test_tent_rows_sum_to_one(ratio):
    n_in = 30
    w = tent_weights(resampled_length(n_in, 1.0, ratio), n_in, ratio)
    assert np.allclose(np.asarray(w.sum(axis=1)).ravel(), 1.0)


@pytest.mark.parametrize("target", [25.0, 37.0])  # finer and coarser than 30 Å
def test_a_linear_ramp_stays_linear(target):
    shape, spacing = (20, 30, 40), (30.0, 30.0, 39.0)
    vol = ResampledVolume(_Array(_ramp(shape, spacing)), spacing, target)
    got = np.asarray(vol[:], dtype=float)
    want = _ramp(vol.shape, (target, target, target))
    # away from the faces, where a coarser grid's tent has old voxels on one side only
    margin = (np.array(vol.shape) * 0.15).astype(int) + 2
    inner = tuple(slice(1, n - m) for n, m in zip(vol.shape, margin, strict=True))
    assert np.abs(got - want)[inner].max() < 1e-2


def test_size_keeps_the_first_voxel_and_the_extent():
    vol = ResampledVolume(_Array(np.zeros((11, 21, 31), np.uint8)), (30.0, 30.0, 39.0), 25.0)
    assert vol.dims == (round(10 * 39 / 25) + 1, round(20 * 30 / 25) + 1, round(30 * 30 / 25) + 1)
    assert vol.pixel_size == 25.0 and vol.spacing == (25.0, 25.0, 25.0)
    assert vol.dtype == np.uint8


def test_slice_reads_match_one_read_and_read_each_slice_once():
    a = _ramp((20, 15, 17), (30.0, 30.0, 30.0))
    inner = _Array(a)
    vol = ResampledVolume(inner, (30.0, 30.0, 30.0), 25.0)
    whole = vol[:]
    inner2 = _Array(a)
    vol2 = ResampledVolume(inner2, (30.0, 30.0, 30.0), 25.0)
    for k in range(vol2.shape[0]):
        assert np.array_equal(vol2[k], whole[k])
    read = [k for key in inner2.reads for k in range(*key.indices(a.shape[0]))]
    assert read == sorted(set(read))  # going up the volume, no slice read twice
    assert np.array_equal(vol[3:8], whole[3:8]) and np.array_equal(vol[-2], whole[-2])


def test_downscale_gives_the_decimated_grid():
    spacing = (30.0, 30.0, 39.0)
    a = _ramp((40, 30, 50), spacing)
    full = ResampledVolume(_Array(a), spacing, 25.0)
    half = ResampledVolume(_Array(a, 2), spacing, 25.0)
    assert half.shape == tuple(-(-n // 2) for n in full.dims)
    got = np.asarray(half[:], dtype=float)
    assert got.shape == half.shape
    # voxel j of the half grid sits where voxel 2j of the full one does: the ramp's value there
    want = _ramp(half.shape, (50.0, 50.0, 50.0))
    inner = tuple(slice(1, n - 3) for n in half.shape)
    assert np.abs(got - want)[inner].max() < 1e-2


def test_integers_round_and_nan_reads_as_no_data():
    a = np.broadcast_to((np.arange(8) * 10).astype(np.uint8), (6, 7, 8))
    out = ResampledVolume(_Array(a), (30.0,) * 3, 25.0)[:]
    # new voxel j sits at old x = j * 25 / 30, where the ramp is 10 x: rounded to whole values
    j = np.arange(1, 8)
    assert out.dtype == np.uint8 and out[2, 3, 1:8].tolist() == np.rint(j * 250 / 30).tolist()
    f = np.ones((6, 7, 8), np.float32)
    f[3, 3, 3] = np.nan
    out = ResampledVolume(_Array(f), (30.0,) * 3, 25.0)[:]
    assert np.isfinite(out).all() and out.min() < 1.0


def test_an_axis_left_out_keeps_its_voxels():
    a = _ramp((10, 12, 14), (23.2, 23.2, 30.0))
    vol = ResampledVolume(_Array(a), (23.2, 23.2, 30.0), 23.2, axes=(False, False, True))
    assert vol.shape[1:] == (12, 14)
    assert np.array_equal(np.asarray(vol[0]), a[0].astype(np.float32))


def test_crop_matches_the_slices():
    a = _ramp((12, 14, 16), (30.0, 30.0, 30.0))
    vol = ResampledVolume(_Array(a), (30.0,) * 3, 25.0)
    block, lo = vol.crop((2, 3, 4), (6, 9, 11))
    assert np.array_equal(block, vol[:][2:6, 3:9, 4:11]) and lo.tolist() == [2, 3, 4]


# --------------------------------------------------------------------------- #
# the stack's pixel size
# --------------------------------------------------------------------------- #
def test_the_most_common_pixel_size_wins():
    assert common_pixel_size([(25.0, 1000), (30.0, 1000), (25.0, 1000)]) == (25.0, 2)


def test_a_tie_goes_to_the_finest():
    assert common_pixel_size([(30.0, 1000), (25.0, 1000)]) == (25.0, 1)


def test_sizes_half_a_voxel_apart_at_the_far_edge_count_as_one():
    # 23.2 and 23.205 put a 1,000-voxel axis's far end 5 Å (0.2 voxel) apart; 23.25, 50 Å
    assert common_pixel_size([(23.2, 1000), (23.205, 1000), (23.25, 1000)])[1] == 2


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
SHAPE = (6, 40, 50)  # z, y, x
MT = np.array([[0, 105.0, 125.0, 10.0], [0, 115.0, 135.0, 30.0], [0, 125.0, 145.0, 50.0]])


def _vol():
    return (np.arange(np.prod(SHAPE)) % 200).astype("u1").reshape(SHAPE)


def _mrc(path, px=(10.0, 10.0, 10.0)):
    nz, ny, nx = SHAPE
    return make_mrc(path, _vol(), cell=(nx * px[0], ny * px[1], nz * px[2]))


def _stack(tmp_path, sizes):
    for i, px in enumerate(sizes):
        _mrc(tmp_path / f"sec{i:02d}.mrc", px)
        write_spatial_graph(str(tmp_path / f"sec{i:02d}.am"), MT)
    return load_dataset(str(tmp_path))


def test_one_pixel_size_reads_every_volume_as_it_is(tmp_path):
    ds = _stack(tmp_path, [(10.0,) * 3] * 3)
    assert all(s.resample is None for s in ds.sections)
    assert not any("resampled" in n for n in ds.notes)
    assert type(ds.sections[1].open_volume()).__name__ != "ResampledVolume"


def test_a_volume_of_another_pixel_size_is_resampled_and_noted(tmp_path):
    ds = _stack(tmp_path, [(10.0,) * 3, (12.0,) * 3, (10.0,) * 3])
    s = ds.sections[1]
    assert s.resample == ((12.0, 12.0, 12.0), (True, True, True))
    assert s.pixel_size_full == 10.0 and "resampled from 12 Å" in s.describe()
    assert any("sec01.mrc" in n and "resampled to 10 Å" in n and "2 of" in n for n in ds.notes)
    vol = s.open_volume()
    nz, ny, nx = SHAPE
    assert vol.shape == tuple(round((n - 1) * 1.2) + 1 for n in (nz, ny, nx))
    assert s.pixel_size == 10.0
    assert ds.sections[0].resample is None and ds.sections[2].resample is None


@pytest.mark.filterwarnings("ignore:.*differs between axes")
def test_voxels_taller_than_wide_are_resampled_in_z_only(tmp_path):
    ds = _stack(tmp_path, [(10.0, 10.0, 14.0)])
    s = ds.sections[0]
    assert s.resample == ((10.0, 10.0, 14.0), (False, False, True))
    assert s.open_volume().shape == (8, *SHAPE[1:])  # 5 x 14 / 10 = 7 steps
    # a warning, as a wrong z spacing in a header stretches the section: its thickness both
    # ways, the graph's span and the option that reads cubes
    (warning,) = ds.warnings
    assert "not cubes" in warning and "84 Å thick (60 Å with cubes)" in warning
    assert "graph spans 40 Å" in warning and "--force-pixel-size 10" in warning


@pytest.mark.filterwarnings("ignore:.*differs between axes")
def test_voxels_not_cubes_of_another_pixel_size_get_the_note_and_the_warning(tmp_path):
    ds = _stack(tmp_path, [(10.0,) * 3, (12.0, 12.0, 24.0), (10.0,) * 3])
    assert any("sec01.mrc" in n and "resampled to 10 Å" in n for n in ds.notes)
    (warning,) = ds.warnings
    assert "sec01.mrc" in warning and "144 Å thick (72 Å with cubes)" in warning
    assert warning.endswith("correct it in the header")  # --force-pixel-size would set x, y too


@pytest.mark.filterwarnings("ignore:.*differs between axes")
def test_voxels_wider_in_y_are_warned_about_by_their_axis(tmp_path):
    ds = _stack(tmp_path, [(10.0, 15.0, 10.0)])
    (warning,) = ds.warnings
    assert "header's y spacing is wrong" in warning and "thick" not in warning
    assert warning.endswith("run with --force-pixel-size 10")
    assert any("resampled to 10 Å, its x spacing" in n for n in ds.notes)


def test_two_volumes_of_two_sizes_are_put_on_the_finer(tmp_path):
    ds = _stack(tmp_path, [(10.0,) * 3, (12.0,) * 3])
    assert any("the finest of the stack's pixel sizes" in n for n in ds.notes)


@pytest.mark.filterwarnings("ignore:.*differs between axes")
def test_a_graph_that_fits_only_with_cubes_names_the_option(tmp_path):
    # z spacing 5 Å makes the volume 30 Å thick; the graph spans 40 Å and fits with 10 Å cubes
    with pytest.raises(ValueError, match="run with --force-pixel-size 10"):
        _stack(tmp_path, [(10.0, 10.0, 5.0)])


def test_a_header_without_a_z_spacing_reads_cubes_with_a_note(tmp_path):
    nz, ny, nx = SHAPE
    make_mrc(tmp_path / "sec00.mrc", _vol(), cell=(nx * 10.0, ny * 10.0, nz * 1.0))
    write_spatial_graph(str(tmp_path / "sec00.am"), MT)
    ds = load_dataset(str(tmp_path))
    assert ds.sections[0].resample is None and not ds.warnings
    assert "sec00.mrc: the header gives no z spacing; taken as x's (10 Å)" in ds.notes


@pytest.mark.filterwarnings("ignore:.*differs between axes")
@pytest.mark.parametrize("view", ["resampled", "inverted"])
def test_a_view_at_downscale_two_serves_the_stitched_view_s_boxes(tmp_path, view):
    from pandorica.io.mrc import LazyMrcVolume
    from pandorica.share.stitched import volume_source
    from pandorica.stitch.contrast import InvertedVolume

    path = _mrc(tmp_path / "sec00.mrc", (10.0, 10.0, 15.0))
    inner = LazyMrcVolume(path, downscale=2)
    vol = (
        ResampledVolume(inner, (10.0, 10.0, 15.0), 10.0, axes=(False, False, True))
        if view == "resampled"
        else InvertedVolume(inner, 255.0)
    )
    block, _ = volume_source([vol])(0, (1, 2, 3), (3, 10, 12), lenient=False)
    assert np.array_equal(block, np.asarray(vol[1:3])[:, 2:10, 3:12])


def test_a_graph_reaching_the_top_of_a_tall_voxel_volume_is_inside(tmp_path):
    # z up to 70 Å fits 6 slices of 15 Å (centres 0..75 Å), not 6 of 10 Å
    _mrc(tmp_path / "sec00.mrc", (10.0, 10.0, 15.0))
    tall = MT.copy()
    tall[:, 3] = [10.0, 40.0, 70.0]
    write_spatial_graph(str(tmp_path / "sec00.am"), tall)
    ds = load_dataset(str(tmp_path))
    assert ds.sections[0].outside_volume is None
    assert np.array_equal(ds.sections[0].coords, tall)


def _amira(path, z_extent):
    nz = SHAPE[0]
    raw = str(path) + ".raw"
    Path(raw).write_bytes(_vol().tobytes())
    write_amira_volume_streamed(str(path), [raw], SHAPE, 10.0)
    os.remove(raw)
    head, sep, rest = Path(path).read_bytes().partition(b"@1")
    old = f"0 {(nz - 1) * 10.0}".encode()
    assert head.count(old) == 1
    Path(path).write_bytes(head.replace(old, f"0 {z_extent}".encode()) + sep + rest)


def test_an_amira_volume_stretched_in_z_is_resampled_and_keeps_its_graph(tmp_path):
    _amira(tmp_path / "sec00.am", 70.0)  # 6 slices over 70 Å: 14 Å apart
    tall = MT.copy()
    tall[:, 3] = [10.0, 40.0, 64.0]
    write_spatial_graph(str(tmp_path / "sec00_SpatialGraph.am"), tall)
    ds = load_dataset(str(tmp_path))
    s = ds.sections[0]
    assert s.resample is not None and s.resample[1] == (False, False, True)
    assert s.resample[0][2] == pytest.approx(14.0)
    assert ds.sections[0].outside_volume is None
    assert s.open_volume().shape[0] == 8  # 5 x 14 / 10 = 7 steps


def test_force_pixel_size_reads_cubes(tmp_path):
    for i, px in enumerate([(10.0,) * 3, (12.0, 12.0, 20.0)]):
        _mrc(tmp_path / f"sec{i:02d}.mrc", px)
    ds = load_dataset(str(tmp_path), force_pixel_size=11.0)
    assert all(s.resample is None for s in ds.sections)
