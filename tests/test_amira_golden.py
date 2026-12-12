# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Existing Amira 8-bit data must stitch exactly as before the file-format work (1.12.0).

The digests below were recorded with the code of commit 8f7b342, before MRC, TIFF and IMOD
support was added. A synthetic three-section Amira stack is written with the project's own
writers, loaded with ``load_dataset`` and exported on fixed poses; the stitched voxel bytes and
the stitched graph's points must give the same digests. The file headers are left out of the
digests because they name the version.
"""

import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

from pandorica.io.amira import (
    read_segmented_points,
    write_amira_volume_streamed,
    write_spatial_graph,
)
from pandorica.stitch import stitch as st
from pandorica.stitch.dataset import load_dataset
from pandorica.stitch.transform.solver import IDENTITY, make_pose

GOLDEN = {
    1: ("bf60b6a4f42335a251156c7582c2d2a998997268", "bb8f838157ff2bbe8d451c9fcfa86efb016e0168"),
    2: ("fbba4975160757e1cc9fe594fe208cd398f132be", "bb8f838157ff2bbe8d451c9fcfa86efb016e0168"),
}

_SHAPE = (6, 48, 64)  # (z, y, x)
_PX = 10.0  # Å
_Z_ORIGIN = 20.0  # Å, BoundingBox z-origin of every section


def _synthetic_amira_stack(tmp_path) -> str:
    """Three 8-bit Amira sections with their spatial graphs, written by today's writers."""
    folder = tmp_path / "stack"
    folder.mkdir()
    rng = np.random.default_rng(7)
    nz, ny, nx = _SHAPE
    for i in range(3):
        vol = rng.integers(0, 256, size=_SHAPE, dtype=np.uint8)
        raw = tmp_path / f"raw{i}.dat"
        raw.write_bytes(vol.tobytes())
        am = folder / f"sec{i + 1:02d}.am"
        write_amira_volume_streamed(str(am), [str(raw)], _SHAPE, _PX)
        # Move the BoundingBox z-origin to 20 Å, as the curated volumes have one.
        data = am.read_bytes()
        head, sep, body = data.partition(b"\n@1\n")
        head = re.sub(
            rb"BoundingBox 0 (\S+) 0 (\S+) 0 (\S+),",
            lambda m: b"BoundingBox 0 %s 0 %s %s %s,"
            % (
                m.group(1),
                m.group(2),
                str(_Z_ORIGIN).encode(),
                str(_Z_ORIGIN + (nz - 1) * _PX).encode(),
            ),
            head,
        )
        am.write_bytes(head + sep + body)
        pts = []
        for mt in range(5):
            x0, y0 = rng.uniform(80, (nx - 8) * _PX), rng.uniform(80, (ny - 8) * _PX)
            for k, z in enumerate(np.linspace(_Z_ORIGIN, _Z_ORIGIN + (nz - 1) * _PX, 4)):
                pts.append([mt, x0 + 3.0 * k, y0 - 2.0 * k, z])
        write_spatial_graph(str(folder / f"sec{i + 1:02d}_spatialGraph.am"), np.array(pts))
    return str(folder)


def _stitched_digests(folder: str, out: str, downscale: int):
    ds = load_dataset(folder)
    poses = [IDENTITY, make_pose(3.0, 25.0, -40.0, 1.0), make_pose(-2.0, -15.0, 30.0, 1.0)]
    written = st.export_stitched(
        ds, poses, out, downscale=downscale, write_volume=True, use_gpu=False
    )
    data = Path(written["volume"]).read_bytes()
    voxels = data[data.index(b"\n@1\n") + 4 :]
    graph = np.round(read_segmented_points(written["graph"]), 3)
    return (
        hashlib.sha1(voxels).hexdigest(),
        hashlib.sha1(np.ascontiguousarray(graph).tobytes()).hexdigest(),
    )


@pytest.mark.parametrize("d", [1, 2])
def test_amira_8bit_output_unchanged(tmp_path, d):
    folder = _synthetic_amira_stack(tmp_path)
    assert _stitched_digests(folder, str(tmp_path / f"out{d}"), d) == GOLDEN[d]
