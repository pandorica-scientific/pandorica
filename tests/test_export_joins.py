# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The export keeps every decided join: one microtubule across a seam is one edge.

Regression guard for the removed export joint split (1.6.0), which cut decided joins
whenever the in-plane (XY) chords of the two section pieces pointed more than 45° apart.
A steep microtubule moves only a few nanometres sideways within a section, so those
chords were mostly tracing wobble and good joins were cut.
"""

import numpy as np

from pandorica.io.amira import read_spatial_graph
from pandorica.stitch.dataset import Dataset, Section
from pandorica.stitch.stitch import export_stitched
from pandorica.stitch.transform.solver import make_pose

_IDENTITY = make_pose(0.0, 0.0, 0.0, 1.0)


def _steep_piece(x0: float, dx: float, z0: float) -> np.ndarray:
    """One steep microtubule piece: 1,650 Å deep, drifting ``dx`` Å sideways in X."""
    t = np.linspace(0.0, 1.0, 12)
    pts = np.zeros((t.size, 4))
    pts[:, 0] = 0  # local id
    pts[:, 1] = x0 + dx * t
    pts[:, 2] = 5000.0
    pts[:, 3] = z0 + 1650.0 * t
    return pts


def _section(idx: int, coords: np.ndarray) -> Section:
    return Section(
        name=f"sec{idx}", index=idx, image_path=None, coord_path=None, coords=coords, pixel_size=1.0
    )


def test_steep_join_with_opposite_xy_wobble_stays_one_edge(tmp_path):
    # Section 0's piece drifts +70 Å in X, section 1's drifts -70 Å: the XY chords point
    # 180° apart, but in 3D both pieces run almost straight down (about 2.4° off vertical).
    s0 = _section(0, _steep_piece(5000.0, +70.0, 0.0))
    s1 = _section(1, _steep_piece(5070.0, -70.0, 0.0))
    ds = Dataset(folder=str(tmp_path), sections=[s0, s1])

    written = export_stitched(
        ds,
        [_IDENTITY, _IDENTITY],
        str(tmp_path),
        write_volume=False,
        interface_id_pairs=[[(0, 0, 1.0)]],
        interface_accepted=[True],
    )

    g = read_spatial_graph(written["graph"])
    assert len(g.num_edge_points) == 1, "the decided join was cut at export"
    assert sorted(set(np.asarray(g.point_int_fields["SectionIdx"]).tolist())) == [0, 1]
    assert "WasSplit" not in g.edge_int_fields
