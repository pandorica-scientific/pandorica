# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""IMOD binary models: reading files made by IMOD, and writing files IMOD reads."""

import os
import struct
from pathlib import Path

import numpy as np
import pytest

from pandorica.io.imod import ImodFormatError, read_imod_model, write_imod_model
from tests.imod_helpers import needs_imod, run_imod

FIX = os.path.join(os.path.dirname(__file__), "data", "imod")


def _fx(name):
    return os.path.join(FIX, name)


def _pts(name):
    rows = np.loadtxt(_fx(name))
    return {int(c): rows[rows[:, 0] == c, 1:] for c in np.unique(rows[:, 0])}


def test_reads_objects_and_contours():
    m = read_imod_model(_fx("objects.mod"))
    assert len(m.objects) == 3
    o_open, o_closed, o_scat = m.objects
    assert o_open.is_open and not o_open.is_scattered
    assert not o_closed.is_open and not o_closed.is_scattered
    assert o_scat.is_scattered
    pts = _pts("pts_full.txt")
    assert len(o_open.contours) == 2
    for k, c in enumerate(o_open.contours, start=1):
        np.testing.assert_allclose(c.points, pts[k], atol=1e-5)


def test_reads_header():
    m = read_imod_model(_fx("on_full.mod"))
    assert (m.xmax, m.ymax, m.zmax) == (50, 40, 12)
    assert m.flags & (1 << 10)


def test_reads_minx_of_subvolume_model():
    m = read_imod_model(_fx("on_sub.mod"))
    assert m.minx is not None
    np.testing.assert_allclose(m.minx.cscale, [10, 10, 10])
    np.testing.assert_allclose(m.minx.ctrans, [-100, -50, -20])
    np.testing.assert_allclose(m.minx.crot, [0, 0, 0])


def test_skips_mesh_and_other_chunks():
    m = read_imod_model(_fx("meshed.mod"))
    assert len(m.objects) == 1 and len(m.objects[0].contours) == 2
    np.testing.assert_allclose(m.objects[0].contours[1].points[0], [10, 10, 4])


def test_skips_unknown_sized_chunk(tmp_path):
    b = Path(_fx("on_full.mod")).read_bytes()
    i = b.rindex(b"IEOF")
    p = tmp_path / "extra.mod"
    p.write_bytes(b[:i] + b"ZZZZ" + struct.pack(">i", 8) + bytes(8) + b[i:])
    m = read_imod_model(str(p))
    assert len(m.objects[0].contours) == 2


@pytest.mark.parametrize("head", [b"IMODV1.1", b"NOTAMODEL"])
def test_refuses_not_imod(tmp_path, head):
    p = tmp_path / "bad.mod"
    p.write_bytes(head + bytes(300))
    with pytest.raises(ImodFormatError, match="IMOD"):
        read_imod_model(str(p))


def test_refuses_cut_file(tmp_path):
    b = Path(_fx("on_full.mod")).read_bytes()
    p = tmp_path / "cut.mod"
    p.write_bytes(b[: len(b) // 2])
    with pytest.raises(ImodFormatError, match="ends"):
        read_imod_model(str(p))


def _coords():
    return np.array(
        [
            [0, 105.0, 125.0, 30.0],
            [0, 115.0, 135.0, 50.0],
            [0, 125.0, 145.0, 70.0],
            [1, 300.0, 200.0, 40.0],
            [1, 305.0, 215.0, 60.0],
        ]
    )


def test_writer_round_trip(tmp_path):
    p = str(tmp_path / "out.mod")
    write_imod_model(p, _coords(), 10.0, (64, 48, 6))
    m = read_imod_model(p)
    assert len(m.objects) == 1
    o = m.objects[0]
    assert o.name == "microtubules" and o.is_open and not o.is_scattered
    assert len(o.contours) == 2
    np.testing.assert_allclose(o.contours[0].points[0], [10.5 + 0.5, 12.5 + 0.5, 3.0], atol=1e-4)
    np.testing.assert_allclose(o.contours[1].points[1], [30.5 + 0.5, 21.5 + 0.5, 6.0], atol=1e-4)
    assert all(c.flags & 16 for c in o.contours)  # "wild", as point2model sets
    assert m.units == -10 and m.pixsize == pytest.approx(10.0)
    assert (m.xmax, m.ymax, m.zmax) == (64, 48, 6)
    assert m.flags & (1 << 10) and m.flags & (1 << 15)
    np.testing.assert_allclose(m.minx.cscale, [10, 10, 10])
    np.testing.assert_allclose(m.minx.ctrans, [0, 0, 0])


def test_writer_keeps_ids_in_order(tmp_path):
    c = _coords()
    c[:, 0] = np.where(c[:, 0] == 0, 7, 3)  # ids need not start at 0
    p = str(tmp_path / "out.mod")
    write_imod_model(p, c, 10.0, (64, 48, 6))
    o = read_imod_model(p).objects[0]
    assert [len(k.points) for k in o.contours] == [3, 2]


@needs_imod
def test_writer_read_by_imod(tmp_path):
    p = str(tmp_path / "out.mod")
    write_imod_model(p, _coords(), 10.0, (64, 48, 6))
    txt = str(tmp_path / "out.txt")
    run_imod("model2point", "-contour", p, txt)
    rows = np.loadtxt(txt)
    np.testing.assert_allclose(rows[0], [1, 11.0, 13.0, 3.0], atol=1e-3)
    np.testing.assert_allclose(rows[-1], [2, 31.0, 22.0, 6.0], atol=1e-3)
    info = run_imod("imodinfo", p)
    assert "microtubules" in info


def test_pixel_size_read_as_short_decimal(tmp_path):
    from pandorica.io.imod import model_pixel_size_A

    p = str(tmp_path / "m.mod")
    write_imod_model(p, _coords(), 23.2, (50, 40, 12))
    assert model_pixel_size_A(read_imod_model(p)) == 23.2  # 32-bit 23.2 reads 23.2000007...
