# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Tests for boundary-end extraction (``mt_endpoints.py``).

All cases use small hand-built synthetic graphs so the expected values are
exact; no dataset required.
"""

import numpy as np
import pytest

from pandorica.stitch.matching.mt_endpoints import face_endpoints


def _line_mt(mt_id, xy, z_vals):
    """One straight MT: column-0 id, fixed (x, y), varying z → [n, 4]."""
    x, y = xy
    return np.array([[mt_id, x, y, z] for z in z_vals], dtype=float)


# --------------------------------------------------------------------------- #
# face_endpoints (lengths in Å; the section spans z = 0 .. 2000)
# --------------------------------------------------------------------------- #
def _tip(ends, mt_id):
    """The fields of one microtubule's tip."""
    i = ends.index_of([mt_id])[0]
    return {"pos": ends.pos[i], "dir": ends.dir[i], "zgap": ends.zgap[i]}


def _path(mt_id, pts):
    """One microtubule from (x, y, z) points in path order → [n, 4]."""
    return np.array([[mt_id, *p] for p in pts], dtype=float)


def _vertical(mt_id, xy, z0, z1, step=100.0):
    z = np.arange(z0, z1 + 1e-9, step)
    return _path(mt_id, [(xy[0], xy[1], v) for v in z])


def _section():
    """Two vertical MTs spanning the whole section, so each has a tip at both faces."""
    return np.vstack(
        [_vertical(0, (0.0, 0.0), 0.0, 2000.0), _vertical(1, (500.0, 0.0), 0.0, 2000.0)]
    )


def test_top_face_takes_high_z_tips_and_bottom_low_z():
    top = face_endpoints(_section(), "top")
    bottom = face_endpoints(_section(), "bottom")
    assert set(top.ids) == set(bottom.ids) == {0, 1}
    assert top.pos[:, 2] == pytest.approx([2000.0, 2000.0])
    assert bottom.pos[:, 2] == pytest.approx([0.0, 0.0])
    assert np.concatenate([top.zgap, bottom.zgap]) == pytest.approx(np.zeros(4))


def test_direction_is_unit_and_points_plus_z_on_both_faces():
    for face in ("top", "bottom"):
        for d in face_endpoints(_section(), face).dir:
            assert np.linalg.norm(d) == pytest.approx(1.0)
            assert d == pytest.approx([0.0, 0.0, 1.0])


def test_zone_keeps_only_tips_near_the_face():
    coords = np.vstack([_section(), _path(2, [(900.0, 0.0, 0.0), (900.0, 0.0, 1850.0)])])
    assert 2 not in face_endpoints(coords, "top", zone_A=100.0).ids
    kept = face_endpoints(coords, "top", zone_A=200.0)
    assert _tip(kept, 2)["zgap"] == pytest.approx(150.0)


def test_zone_on_the_bottom_face_measures_up_from_the_bottom():
    coords = np.vstack([_section(), _path(2, [(900.0, 0.0, 500.0), (900.0, 0.0, 2000.0)])])
    assert 2 not in face_endpoints(coords, "bottom", zone_A=100.0).ids
    kept = face_endpoints(coords, "bottom", zone_A=600.0)
    assert _tip(kept, 2)["zgap"] == pytest.approx(500.0)
    assert _tip(kept, 2)["pos"][2] == pytest.approx(500.0)


def test_tip_is_found_along_the_path_not_by_z():
    """A wavy MT whose highest point is interior: its tip is the path end, not that point."""
    wavy = _path(
        2, [(0.0, 900.0, 0.0), (0.0, 900.0, 900.0), (300.0, 900.0, 1990.0), (600.0, 900.0, 1900.0)]
    )
    coords = np.vstack([_section(), wavy])
    tip = _tip(face_endpoints(coords, "top"), 2)
    assert tip["pos"] == pytest.approx([600.0, 900.0, 1900.0])
    assert tip["zgap"] == pytest.approx(100.0)


def test_direction_skips_a_bent_tip():
    """A straight MT whose last 100 Å is bent sideways keeps its body direction."""
    body = [(0.0, 900.0, z) for z in np.arange(0.0, 1901.0, 100.0)]
    bent = _path(2, [*body, (100.0, 900.0, 2000.0)])
    coords = np.vstack([_section(), bent])
    tip = _tip(face_endpoints(coords, "top"), 2)
    assert tip["dir"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)
    near = _tip(face_endpoints(coords, "top", dir_skip_A=0.0, dir_len_A=100.0), 2)
    assert near["dir"][0] > 0.5  # without the skip the bend dominates


def test_short_path_falls_back_to_the_whole_chord():
    short = _path(2, [(0.0, 900.0, 1950.0), (50.0, 900.0, 2000.0)])  # shorter than the skip
    coords = np.vstack([_section(), short])
    tip = _tip(face_endpoints(coords, "top"), 2)
    assert tip["dir"] == pytest.approx(np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0))


def test_face_rejects_bad_label():
    with pytest.raises(ValueError):
        face_endpoints(_section(), "sideways")
