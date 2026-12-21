# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""IMOD points in the stitcher's frame, and the checks that a model was drawn on its volume.

Expected values come from IMOD itself: the fixtures were made by IMOD's programs
(``tests/data/imod/make_fixtures.sh``), the half-pixel rule from IMOD's own painting of
points (``imodmop``), and converted models from ``imodtrans -i``.
"""

import os
import struct
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from pandorica.io.imod import (
    ImodFormatError,
    check_model_on_volume,
    index_from_model,
    microtubule_contours,
    model_pixel_size_A,
    model_points_A,
    read_imod_model,
    write_imod_model,
)
from pandorica.io.mrc import LazyMrcVolume
from pandorica.io.tiff import LazyTiffVolume

FIX = os.path.join(os.path.dirname(__file__), "data", "imod")

# rot.mrc has Y smaller than Z, and bin2.mrc was binned in X and Y only: both warn by design.
pytestmark = pytest.mark.filterwarnings(
    "ignore:.*(smaller than Z size|spacing differs).*:UserWarning"
)


def _fx(name):
    return os.path.join(FIX, name)


def _model(name):
    return read_imod_model(_fx(name))


def _check(model_name, volume, cls=LazyMrcVolume):
    return check_model_on_volume(_model(model_name), cls(_fx(volume)), _fx(model_name), _fx(volume))


def test_half_pixel_rule_matches_imodmop():
    m = _model("half.mod")
    idx = index_from_model(np.vstack([c.points for o in m.objects for c in o.contours]))
    painted = LazyMrcVolume(_fx("half_painted.mrc"))[:] > 128
    lab, n = ndimage.label(painted)
    assert n == 2
    centres = np.array(ndimage.center_of_mass(painted, lab, [1, 2]))[:, ::-1]  # (x, y, z)
    order = np.argsort(centres[:, 0])
    np.testing.assert_allclose(idx[np.argsort(idx[:, 0])], centres[order], atol=0.15)


def test_points_in_angstrom():
    m = _model("on_full.mod")
    a = model_points_A(m, 10.0)
    assert a.shape == (5, 4)
    assert list(a[:, 0]) == [0, 0, 0, 1, 1]
    np.testing.assert_allclose(a[0, 1:], [150.0, 120.0, 30.0], atol=1e-3)
    np.testing.assert_allclose(a[4, 1:], [305.0, 215.0, 60.0], atol=1e-3)


def test_model_on_its_subvolume_accepted():
    assert isinstance(_check("on_sub.mod", "sub.mrc"), list)


def test_subvolume_model_on_full_volume_refused():
    with pytest.raises(ImodFormatError, match="imodtrans -i"):
        _check("on_sub.mod", "full.mrc")


def test_converted_model_matches_imodtrans():
    _check("sub_on_full.mod", "full.mrc")
    a = index_from_model(
        np.vstack([c.points for c in _model("sub_on_full.mod").objects[0].contours])
    )
    b = index_from_model(np.vstack([c.points for c in _model("on_sub.mod").objects[0].contours]))
    np.testing.assert_allclose(a, b + np.array([10, 5, 2]), atol=1e-3)


def test_rotated_volume_model_accepted():
    _check("on_rot.mod", "rot.mrc")


def test_rotated_model_on_unrotated_volume_refused():
    with pytest.raises(ImodFormatError, match="imodtrans -i"):
        _check("on_rot.mod", "full.mrc")


def test_flip_flag_refused():
    with pytest.raises(ImodFormatError, match="flipped"):
        _check("flip.mod", "full.mrc")


def test_spacing_mismatch_refused():
    with pytest.raises(ImodFormatError, match="pixel"):
        _check("on_full.mod", "bin2.mrc")


def test_tiff_placeholder_spacing_accepted():
    _check("on_tif.mod", "pattern.tif", cls=LazyTiffVolume)


def test_points_outside_refused(tmp_path):
    c = np.array([[0, 100.0, 100.0, 30.0], [0, 530.0, 100.0, 40.0]])  # x index 52.5 > 50 + 1
    p = str(tmp_path / "out.mod")
    write_imod_model(p, c, 10.0, (50, 40, 12))
    with pytest.raises(ImodFormatError, match="outside"):
        check_model_on_volume(
            read_imod_model(p), LazyMrcVolume(_fx("full.mrc")), p, _fx("full.mrc")
        )


def test_points_just_outside_tolerated(tmp_path):
    c = np.array([[0, -5.0, 100.0, -5.0], [0, 500.0, 100.0, 40.0]])  # index -0.5 .. 50
    p = str(tmp_path / "out.mod")
    write_imod_model(p, c, 10.0, (50, 40, 12))
    check_model_on_volume(read_imod_model(p), LazyMrcVolume(_fx("full.mrc")), p, _fx("full.mrc"))


def test_missing_bit10_refused():
    with pytest.raises(ImodFormatError, match="3dmod"):
        _check("nobit10.mod", "full.mrc")


def test_objects_selection_and_missing_object():
    m = _model("objects.mod")
    assert len(microtubule_contours(m)) == 2  # only the open object
    assert len(microtubule_contours(m, [1])) == 2
    assert microtubule_contours(m, [2]) == []  # closed: not microtubules
    with pytest.raises(ImodFormatError) as e:
        microtubule_contours(m, [4])
    msg = str(e.value)
    for text in ("1", "2", "3", "open", "closed", "scattered"):
        assert text in msg


def test_short_contours_dropped(tmp_path):
    c = np.array([[0, 100.0, 100.0, 30.0], [0, 110.0, 100.0, 40.0], [1, 200.0, 200.0, 50.0]])
    p = str(tmp_path / "out.mod")
    write_imod_model(p, c, 10.0, (50, 40, 12))
    assert len(microtubule_contours(read_imod_model(p))) == 1


def _set_units(p, pixsize, units):
    b = bytearray(Path(p).read_bytes())
    struct.pack_into(">fi", b, 8 + 128 + 4 * 20, pixsize, units)  # after 20 header words
    Path(p).write_bytes(bytes(b))


def test_model_pixel_size_units(tmp_path):
    p = str(tmp_path / "out.mod")
    write_imod_model(p, np.array([[0, 1.0, 1.0, 1.0], [0, 2.0, 2.0, 2.0]]), 10.0, (5, 5, 5))
    assert model_pixel_size_A(read_imod_model(p)) == pytest.approx(10.0)
    _set_units(p, 1.2, -9)  # 1.2 nm
    assert model_pixel_size_A(read_imod_model(p)) == pytest.approx(12.0)
    _set_units(p, 1.0, 0)  # pixels: fall back to MINX spacing (10 Å)
    assert model_pixel_size_A(read_imod_model(p)) == pytest.approx(10.0)


def test_model_pixel_size_placeholder():
    assert model_pixel_size_A(_model("on_tif.mod")) is None  # 1.0 Å from an uncalibrated image


def test_z_overshoot_not_refused(tmp_path):  # cut on loading (item 9), not noted here
    # Graphs traced past a trimmed volume's faces (curated data: 2-11 slices of ~80).
    c = np.array([[0, 100.0, 100.0, 50.0], [0, 110.0, 100.0, 140.0]])  # z index 14 of 12 slices
    p = str(tmp_path / "out.mod")
    write_imod_model(p, c, 10.0, (50, 40, 12))
    notes = check_model_on_volume(
        read_imod_model(p), LazyMrcVolume(_fx("full.mrc")), p, _fx("full.mrc")
    )
    assert not any("beyond" in n for n in notes)


def test_z_far_outside_refused(tmp_path):
    c = np.array([[0, 100.0, 100.0, 50.0], [0, 110.0, 100.0, 160.0]])  # 5 slices > 25% of 12
    p = str(tmp_path / "out.mod")
    write_imod_model(p, c, 10.0, (50, 40, 12))
    with pytest.raises(ImodFormatError, match="outside"):
        check_model_on_volume(
            read_imod_model(p), LazyMrcVolume(_fx("full.mrc")), p, _fx("full.mrc")
        )
