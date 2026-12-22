# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Loading stacks of MRC, TIFF and Amira volumes with Amira graphs or IMOD models."""

import os
import shutil
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from pandorica.io.amira import (
    read_segmented_points,
    sort_tomogram_files,
    write_amira_volume_streamed,
    write_spatial_graph,
)
from pandorica.io.imod import model_points_A, read_imod_model, write_imod_model
from pandorica.stitch.dataset import graph_output_format, load_dataset, stack_volume_type
from tests.mrc_helpers import make_mrc

SHAPE = (6, 40, 50)  # z, y, x
MT = np.array(
    [
        [0, 105.0, 125.0, 10.0],
        [0, 115.0, 135.0, 30.0],
        [0, 125.0, 145.0, 50.0],
        [1, 300.0, 200.0, 0.0],
        [1, 305.0, 215.0, 40.0],
    ]
)


def _vol(dt="u1"):
    return (np.arange(np.prod(SHAPE)) % 200).astype(dt).reshape(SHAPE)


def _mrc(path, dt="u1", px=10.0):
    nz, ny, nx = SHAPE
    return make_mrc(path, _vol(dt), cell=(nx * px, ny * px, nz * px))


def _tif(path):
    assert cv2.imwritemulti(str(path), list(_vol()))
    return str(path)


def _am(path, px=10.0):
    raw = str(path) + ".raw"
    Path(raw).write_bytes(_vol().tobytes())
    write_amira_volume_streamed(str(path), [raw], SHAPE, px)
    os.remove(raw)
    return str(path)


def _mod(path, coords=MT, px=10.0):
    nz, ny, nx = SHAPE
    write_imod_model(str(path), coords, px, (nx, ny, nz))
    return str(path)


def _graph(path, coords=MT):
    write_spatial_graph(str(path), coords)
    return str(path)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def test_mrc_with_imod_models(tmp_path):
    for i in (1, 2):
        _mrc(tmp_path / f"sec0{i}.mrc")
        _mod(tmp_path / f"sec0{i}.mod")
    ds = load_dataset(str(tmp_path))
    assert len(ds) == 2
    for s in ds.sections:
        assert s.volume_format == "mrc" and s.graph_format == "imod"
        assert s.pixel_size_full == pytest.approx(10.0)
        ref = model_points_A(read_imod_model(s.coord_path), 10.0)
        np.testing.assert_allclose(s.coords, ref)
        np.testing.assert_allclose(s.coords[:, 1:], MT[:, 1:], atol=1e-3)
    assert graph_output_format(ds) == "imod"
    assert stack_volume_type(ds) == ("mrc", np.dtype("u1"))


def test_imod_with_amira_volume_refused(tmp_path):
    _am(tmp_path / "sec01.am")
    _mod(tmp_path / "sec01.mod")
    with pytest.raises(ValueError, match="MRC it was drawn on"):
        load_dataset(str(tmp_path))


def test_amira_graph_on_mrc_volume_accepted(tmp_path):
    _mrc(tmp_path / "sec01.mrc")
    _graph(tmp_path / "sec01_spatialGraph.am")
    ds = load_dataset(str(tmp_path))
    s = ds.sections[0]
    assert s.volume_format == "mrc" and s.graph_format == "amira"
    np.testing.assert_allclose(s.coords, read_segmented_points(s.coord_path))
    assert graph_output_format(ds) == "amira"


def test_amira_graph_outside_mrc_volume_refused(tmp_path):
    _mrc(tmp_path / "sec01.mrc")
    shifted = MT.copy()
    shifted[:, 3] += 116.0  # drawn in a frame offset by an origin: beyond the 6 slices
    _graph(tmp_path / "sec01_spatialGraph.am", shifted)
    with pytest.raises(ValueError, match="outside"):
        load_dataset(str(tmp_path))


def test_amira_graph_on_tiff_noted(tmp_path):
    _tif(tmp_path / "sec01.tif")
    _graph(tmp_path / "sec01_spatialGraph.am")
    ds = load_dataset(str(tmp_path), pixel_size=10.0)
    assert any("row order" in n for n in ds.notes)


def test_pixel_size_override(tmp_path):
    _tif(tmp_path / "sec01.tif")
    _tif(tmp_path / "sec02.tif")
    ds = load_dataset(str(tmp_path), pixel_size=9.0)
    assert [s.pixel_size_full for s in ds.sections] == [9.0, 9.0]
    assert stack_volume_type(ds) == ("mrc", np.dtype("u1"))


def test_tiff_without_pixel_size_refused(tmp_path):
    _tif(tmp_path / "sec01.tif")
    with pytest.raises(ValueError, match="--pixel-size"):
        load_dataset(str(tmp_path))


def test_pixel_size_conflict_refused(tmp_path):
    _mrc(tmp_path / "sec01.mrc", px=15.0)
    with pytest.raises(ValueError, match="15"):
        load_dataset(str(tmp_path), pixel_size=12.0)


def test_pixel_size_agreeing_accepted(tmp_path):
    _mrc(tmp_path / "sec01.mrc", px=15.0)
    ds = load_dataset(str(tmp_path), pixel_size=15.05)
    assert ds.sections[0].pixel_size_full == pytest.approx(15.05)


def test_pixel_size_ignored_for_amira(tmp_path):
    _am(tmp_path / "sec01.am")
    _graph(tmp_path / "sec01_spatialGraph.am")
    plain = load_dataset(str(tmp_path))
    ds = load_dataset(str(tmp_path), pixel_size=99.0)
    assert any("ignored" in n for n in ds.notes)
    np.testing.assert_array_equal(ds.sections[0].coords, plain.sections[0].coords)
    assert ds.sections[0].pixel_size_full is None
    ds.sections[0].open_volume()
    assert ds.sections[0].pixel_size == pytest.approx(10.0)


def test_placeholder_needs_pixel_size(tmp_path):
    _mrc(tmp_path / "sec01.mrc", px=1.0)
    with pytest.raises(ValueError, match="--pixel-size"):
        load_dataset(str(tmp_path))
    ds = load_dataset(str(tmp_path), pixel_size=2.0)  # small real pixels are allowed
    assert ds.sections[0].pixel_size_full == pytest.approx(2.0)


def test_mrc_reader_warning_becomes_note(tmp_path):
    nz, ny, nx = SHAPE
    make_mrc(tmp_path / "sec01.mrc", _vol(), cell=(nx * 10.0, ny * 10.0, nz * 20.0))
    ds = load_dataset(str(tmp_path))
    assert any("spacing" in n for n in ds.notes)


def _set_units(p, pixsize, units, minx_scale=None):
    b = bytearray(Path(p).read_bytes())
    struct.pack_into(">fi", b, 8 + 128 + 4 * 20, pixsize, units)
    if minx_scale is not None:
        i = b.index(b"MINX") + 8
        struct.pack_into(">3f", b, i, *([minx_scale] * 3))
        struct.pack_into(">3f", b, i + 36, *([minx_scale] * 3))
    Path(p).write_bytes(bytes(b))


def test_imod_graph_only_pixel_size(tmp_path):
    p = _mod(tmp_path / "sec01.mod")
    ds = load_dataset(str(tmp_path))
    s = ds.sections[0]
    assert s.image_path is None and s.graph_format == "imod"
    assert s.pixel_size_full == pytest.approx(10.0)
    np.testing.assert_allclose(s.coords[:, 1:], MT[:, 1:], atol=1e-3)
    _set_units(p, 1.0, 0, minx_scale=1.0)  # pixels, no calibration anywhere
    with pytest.raises(ValueError, match="--pixel-size"):
        load_dataset(str(tmp_path))
    ds = load_dataset(str(tmp_path), pixel_size=10.0)
    assert ds.sections[0].pixel_size_full == pytest.approx(10.0)


def test_imod_objects_option(tmp_path):
    fx = os.path.join(os.path.dirname(__file__), "data", "imod")
    shutil.copy(os.path.join(fx, "full.mrc"), tmp_path / "sec01.mrc")
    shutil.copy(os.path.join(fx, "objects.mod"), tmp_path / "sec01.mod")
    # objects.mod was made without an image: no MINX, points inside full.mrc
    assert load_dataset(str(tmp_path)).sections[0].n_mts == 2
    assert load_dataset(str(tmp_path), imod_objects=[2]).sections[0].n_mts == 0
    with pytest.raises(ValueError, match="no object 4"):
        load_dataset(str(tmp_path), imod_objects=[4])


def test_mixed_volume_formats_refused(tmp_path):
    _am(tmp_path / "sec01.am")
    _mrc(tmp_path / "sec02.mrc")
    with pytest.raises(ValueError, match="Amira"):
        load_dataset(str(tmp_path))


def test_mixed_types_refused(tmp_path):
    _mrc(tmp_path / "sec01.mrc", dt="u1")
    _mrc(tmp_path / "sec02.mrc", dt="u2")
    ds = load_dataset(str(tmp_path))
    with pytest.raises(ValueError, match="uint16"):
        stack_volume_type(ds)


def test_duplicate_stem_refused(tmp_path):
    _mrc(tmp_path / "sec01.mrc")
    _mrc(tmp_path / "sec01.rec")
    with pytest.raises(ValueError, match="sec01"):
        sort_tomogram_files(str(tmp_path))


def test_unpaired_graph_noted(tmp_path):
    _mrc(tmp_path / "sec01.mrc")
    _mod(tmp_path / "sec01.mod")
    _mod(tmp_path / "extra.mod")
    ds = load_dataset(str(tmp_path))
    assert len(ds) == 1
    assert any("extra.mod" in n for n in ds.notes)


def test_csv_not_listed(tmp_path):
    _mrc(tmp_path / "sec01.mrc")
    (tmp_path / "sec01.csv").write_text("1,2,3\n")
    _images, coords = sort_tomogram_files(str(tmp_path))
    assert coords == [None]


def test_upper_case_extensions(tmp_path):  # Review Focus 1
    _mrc(tmp_path / "SEC01.MRC")
    _mod(tmp_path / "SEC01.MOD")
    s = load_dataset(str(tmp_path)).sections[0]
    assert s.volume_format == "mrc" and s.graph_format == "imod" and s.n_mts == 2


def test_model_without_microtubules_noted(tmp_path):  # Review Focus 3
    fx = os.path.join(os.path.dirname(__file__), "data", "imod")
    shutil.copy(os.path.join(fx, "full.mrc"), tmp_path / "sec01.mrc")
    shutil.copy(os.path.join(fx, "objects.mod"), tmp_path / "sec01.mod")
    ds = load_dataset(str(tmp_path), imod_objects=[2, 3])  # closed and scattered only
    assert ds.sections[0].n_mts == 0
    assert any("sec01.mod" in n and "no microtubules" in n for n in ds.notes)


def test_graph_output_format_ignores_sections_without_graph(tmp_path):  # Review Focus 5
    _mrc(tmp_path / "sec01.mrc")
    _mod(tmp_path / "sec01.mod")
    _mrc(tmp_path / "sec02.mrc")
    ds = load_dataset(str(tmp_path))
    assert ds.sections[1].graph_format is None
    assert graph_output_format(ds) == "imod"


def test_amira_stack_loads_as_before(tmp_path):
    from tests.test_amira_golden import _synthetic_amira_stack

    folder = _synthetic_amira_stack(tmp_path)
    ds = load_dataset(folder)
    assert ds.notes == []
    for s in ds.sections:
        assert s.volume_format == "amira" and s.graph_format == "amira"
        assert s.pixel_size_full is None
        np.testing.assert_array_equal(s.coords, read_segmented_points(s.coord_path))
    assert stack_volume_type(ds) == ("amira", np.dtype("u1"))
    assert graph_output_format(ds) == "amira"


def _move_bounding_box(path, x0, y0, z0=0.0):
    """Place an Amira volume written from 0 at ``(x0, y0, z0)`` Å, as Amira's crop does."""
    raw = Path(path).read_bytes()
    i = raw.index(b"BoundingBox ")
    j = raw.index(b",", i)
    f = [float(v) for v in raw[i:j].split()[1:]]
    box = (
        f"BoundingBox {x0 + f[0]:g} {x0 + f[1]:g} {y0 + f[2]:g} {y0 + f[3]:g}"
        f" {z0 + f[4]:g} {z0 + f[5]:g}"
    )
    Path(path).write_bytes(raw[:i] + box.encode() + raw[j:])


@pytest.mark.parametrize(
    "origin", [(1000.0, -500.0, 0.0), (1000.0, -500.0, 20.0), (0.0, 0.0, 20.0)]
)
def test_amira_graph_moved_into_its_volume_index_frame(tmp_path, origin):
    # An Amira graph sits in the frame its volume's BoundingBox places the volume in; every later
    # step places the volume from its first voxel, so the load moves the graph by minus the x, y
    # origin (before 1.17.0: the stitched graph lay off its volume by the origin). Z is kept.
    x0, y0, z0 = origin
    _move_bounding_box(_am(tmp_path / "sec01.am"), x0, y0, z0)
    _graph(tmp_path / "sec01_spatialGraph.am", MT + np.array([0.0, x0, y0, z0]))
    ds = load_dataset(str(tmp_path))
    want = MT + np.array([0.0, 0.0, 0.0, z0])
    np.testing.assert_allclose(ds.sections[0].coords, want, atol=1e-6)
    moved = [n for n in ds.notes if "BoundingBox origin" in n]
    assert len(moved) == (1 if (x0 or y0) else 0)


def test_amira_graph_drawn_from_the_first_voxel_is_read_as_drawn(tmp_path):
    # A graph made for a copy of the volume without its BoundingBox origin lies wholly outside
    # the volume as Amira places it; it is read as drawn, with a note, not cut away.
    _move_bounding_box(_am(tmp_path / "sec01.am"), 1000.0, -500.0)
    _graph(tmp_path / "sec01_spatialGraph.am", MT)
    ds = load_dataset(str(tmp_path))
    np.testing.assert_allclose(ds.sections[0].coords, MT, atol=1e-6)
    assert ds.sections[0].outside_volume is None and ds.warnings == []
    assert any("drawn from the first voxel" in n for n in ds.notes)


def test_a_graph_mostly_outside_its_amira_volume_is_warned_about(tmp_path):
    _am(tmp_path / "sec01.am")
    _graph(tmp_path / "sec01_spatialGraph.am", MT + np.array([0.0, 5000.0, 5000.0, 0.0]))
    ds = load_dataset(str(tmp_path))
    assert ds.sections[0].outside_volume.removed == 2
    assert any("is it the graph of that volume" in w for w in ds.warnings)


def test_cli_exposes_new_options():
    from click.testing import CliRunner

    from pandorica.cli import main

    out = CliRunner().invoke(main, ["stitch", "--help"]).output
    assert "--pixel-size" in out and "--imod-objects" in out and "--force-pixel-size" in out


def test_amira_graph_z_overshoot_cut(tmp_path):  # cut on loading, not kept
    _mrc(tmp_path / "sec01.mrc")
    over = MT.copy()
    over[0, 3] = 65.0  # 6.5 slices: one beyond the last slice (5), within a quarter
    _graph(tmp_path / "sec01_spatialGraph.am", over)
    ds = load_dataset(str(tmp_path))
    assert ds.sections[0].n_mts == 2
    assert any("outside the volume" in n for n in ds.notes)
    assert ds.sections[0].coords[:, 3].max() <= 5.5 * ds.sections[0].pixel_size_full + 1e-9


# --------------------------------------------------------------------------- #
# final review fixes
# --------------------------------------------------------------------------- #
FX = os.path.join(os.path.dirname(__file__), "data", "imod")


@pytest.mark.parametrize(
    "fixture, match", [("flip.mod", "imodtrans -Y -T"), ("nobit10.mod", "3dmod")]
)
def test_graph_only_model_frame_checked(tmp_path, fixture, match):  # review Important 1
    shutil.copy(os.path.join(FX, fixture), tmp_path / "sec01.mod")
    with pytest.raises(ValueError, match=match):
        load_dataset(str(tmp_path))


def test_mrc_with_two_graphs_refused(tmp_path, monkeypatch):  # review Important 3
    _mrc(tmp_path / "sec01.mrc")
    _mod(tmp_path / "sec01.mod")
    _graph(tmp_path / "sec01_spatialGraph.am")
    with pytest.raises(
        ValueError, match=r"sec01\.mod.*sec01_spatialGraph\.am|sec01_spatialGraph\.am.*sec01\.mod"
    ):
        load_dataset(str(tmp_path))


def test_stray_model_next_to_amira_stack_ignored(tmp_path, monkeypatch):  # review Important 3
    import pandorica.io.amira as amira

    _am(tmp_path / "sec01.am")
    _graph(tmp_path / "sec01_spatialGraph.am")
    _mod(tmp_path / "sec01.mod")
    real = amira.listdir
    monkeypatch.setattr(
        amira, "listdir", lambda p: sorted(real(p), key=lambda f: not f.endswith(".mod"))
    )
    ds = load_dataset(str(tmp_path))
    assert ds.sections[0].coord_path.endswith("sec01_spatialGraph.am")
    assert ds.sections[0].n_mts == 2
    assert any("sec01.mod" in n and "Amira" in n for n in ds.notes)
    assert not any("name stems differ" in n for n in ds.notes)


def test_missing_object_names_the_file(tmp_path):  # review Important 4
    _mrc(tmp_path / "sec01.mrc")
    _mod(tmp_path / "sec01.mod")
    with pytest.raises(ValueError, match=r"sec01\.mod: no object 4"):
        load_dataset(str(tmp_path), imod_objects=[4])


def _deep_mrc(path, origin_z):
    return make_mrc(
        path,
        np.zeros((40, 40, 50), np.uint8),
        cell=(500.0, 400.0, 400.0),
        origin=(0.0, 0.0, origin_z),
    )


def test_amira_graph_offset_by_mrc_origin_refused(tmp_path):  # review Important 5
    _deep_mrc(tmp_path / "sec01.mrc", 50.0)  # origin 5 slices
    g = np.array([[0, 100.0, 100.0, 50.0], [0, 110.0, 100.0, 440.0]])  # index 5..44 of 0..39
    _graph(tmp_path / "sec01_spatialGraph.am", g)
    with pytest.raises(ValueError, match="origin"):
        load_dataset(str(tmp_path))


def test_amira_graph_overshoot_with_mrc_origin_cut_to_the_volume(tmp_path):  # cut on loading
    _deep_mrc(tmp_path / "sec01.mrc", 50.0)
    g = np.array([[0, 100.0, 100.0, -30.0], [0, 110.0, 100.0, 420.0]])  # index -3..42: both faces
    _graph(tmp_path / "sec01_spatialGraph.am", g)
    ds = load_dataset(str(tmp_path))
    z = ds.sections[0].coords[:, 3]
    assert z.min() == pytest.approx(-5.0) and z.max() == pytest.approx(395.0)  # 40 slices of 10 Å
    assert ds.sections[0].outside_volume.cut == 1
    assert any("outside the volume" in n for n in ds.notes)


def test_section_describes_formats_and_pixel_source(tmp_path):  # review Important 6
    from pandorica.stitch.dataset import stack_formats_line

    _mrc(tmp_path / "sec01.mrc")
    _mod(tmp_path / "sec01.mod")
    s = load_dataset(str(tmp_path)).sections[0]
    assert s.describe() == "mrc volume, imod graph, 10 Å pixels (header)"
    t = tmp_path / "t"
    t.mkdir()
    _tif(t / "sec01.tif")
    ds = load_dataset(str(t), pixel_size=12.5)
    assert ds.sections[0].describe() == "tiff volume, no graph, 12.5 Å pixels (--pixel-size)"
    assert stack_formats_line(ds) == "in: tiff volumes (uint8); out: mrc volume (uint8)"
    a = tmp_path / "a"
    a.mkdir()
    _am(a / "sec01.am")
    _graph(a / "sec01_spatialGraph.am")
    ds = load_dataset(str(a))
    assert ds.sections[0].describe() == "amira volume, amira graph, 10 Å pixels (Amira header)"
    assert stack_formats_line(ds) == (
        "in: amira volumes (uint8), amira graphs; out: amira volume (uint8), amira graph"
    )


# --------------------------------------------------------------------------- #
# --force-pixel-size
# --------------------------------------------------------------------------- #
def test_force_pixel_size_replaces_mrc_header_and_converts_imod(tmp_path):
    _mrc(tmp_path / "sec01.mrc", px=10.0)
    _mod(tmp_path / "sec01.mod", px=10.0)
    ds = load_dataset(str(tmp_path), force_pixel_size=12.0)
    s = ds.sections[0]
    assert s.pixel_size_full == 12.0 and s.pixel_size_source == "--force-pixel-size"
    np.testing.assert_allclose(s.coords[:, 1:], MT[:, 1:] * 1.2, atol=1e-3)
    assert "sec01.mrc: header 10 Å replaced by --force-pixel-size 12 Å" in ds.notes
    assert s.describe() == "mrc volume, imod graph, 12 Å pixels (--force-pixel-size)"


def test_force_pixel_size_lets_a_true_A_graph_fit_a_miscalibrated_mrc(tmp_path):
    _mrc(tmp_path / "sec01.mrc", px=5.0)  # header too small: the graph overruns the volume
    _graph(tmp_path / "sec01_spatialGraph.am")  # in true Å for 10 Å pixels
    with pytest.raises(ValueError, match="outside"):
        load_dataset(str(tmp_path))
    ds = load_dataset(str(tmp_path), force_pixel_size=10.0)
    s = ds.sections[0]
    np.testing.assert_array_equal(s.coords, read_segmented_points(s.coord_path))
    assert s.pixel_size_full == 10.0


def test_force_pixel_size_on_amira_keeps_graph_and_origin(tmp_path):
    _am(tmp_path / "sec01.am", px=10.0)
    _graph(tmp_path / "sec01_spatialGraph.am")
    plain = load_dataset(str(tmp_path))
    ds = load_dataset(str(tmp_path), force_pixel_size=12.0)
    np.testing.assert_array_equal(ds.sections[0].coords, plain.sections[0].coords)
    plain.sections[0].open_volume()
    ds.sections[0].open_volume()
    assert ds.sections[0].pixel_size == 12.0
    np.testing.assert_array_equal(ds.sections[0].origin, plain.sections[0].origin)
    assert "sec01.am: header 10 Å replaced by --force-pixel-size 12 Å" in ds.notes
    assert ds.sections[0].describe() == (
        "amira volume, amira graph, 12 Å pixels (--force-pixel-size)"
    )


def test_force_pixel_size_graph_only_amira_unchanged(tmp_path):
    _graph(tmp_path / "sec01_spatialGraph.am")
    ds = load_dataset(str(tmp_path), force_pixel_size=12.0)
    s = ds.sections[0]
    np.testing.assert_array_equal(s.coords, read_segmented_points(s.coord_path))
    assert s.describe() == "no volume, amira graph, 12 Å pixels (--force-pixel-size)"


def test_force_pixel_size_tiff_and_model_without_volume(tmp_path):
    _tif(tmp_path / "sec01.tif")
    ds = load_dataset(str(tmp_path), force_pixel_size=9.0)
    assert ds.sections[0].pixel_size_full == 9.0 and ds.notes == []
    m = tmp_path / "m"
    m.mkdir()
    _mod(m / "sec01.mod", px=10.0)
    ds = load_dataset(str(m), force_pixel_size=12.0)
    np.testing.assert_allclose(ds.sections[0].coords[:, 1:], MT[:, 1:] * 1.2, atol=1e-3)
    assert "sec01.mod: model 10 Å replaced by --force-pixel-size 12 Å" in ds.notes


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"pixel_size": 10.0, "force_pixel_size": 10.0}, "use one of them"),
        ({"force_pixel_size": 0.0}, "must be positive"),
    ],
)
def test_force_pixel_size_refusals(tmp_path, kw, match):
    _mrc(tmp_path / "sec01.mrc")
    with pytest.raises(ValueError, match=match):
        load_dataset(str(tmp_path), **kw)
