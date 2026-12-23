# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""A section stored inverted, shared and replayed (the 640 px demo stack).

The slowest test of the suite, in a file of its own so that tests run on several cores
(``pytest -n auto --dist loadfile``) run it beside the other replay tests, not after them.
"""

import io

import numpy as np

from pandorica.share.bundle import Bundle
from pandorica.share.replay import replay
from tests.share_helpers import run_case
from tests.test_share_replay import _copy_stack, _quiet, _same_outputs
from tests.test_share_replay import _nothing_left_installed  # noqa: F401  (runs after the test)


def test_a_section_stored_inverted_is_flipped_shared_as_stored_and_replays(tmp_path, share_demo):
    # the bundle holds the file's values and the replay finds the flip again (1.17.0)
    from pandorica.io.mrc import LazyMrcVolume
    from pandorica.share.capture import ExportGeometry
    from pandorica.share.stitched import StitchedView, bundle_source
    from tests.mrc_helpers import make_mrc

    folder = _copy_stack(share_demo, tmp_path / "in")
    v = LazyMrcVolume(str(folder / "sec02.mrc"))
    nz, ny, nx = v.shape
    px = v.pixel_size
    make_mrc(folder / "sec02.mrc", 255 - np.asarray(v[:]), cell=(nx * px, ny * px, nz * px))
    case = run_case(folder, tmp_path / "out", share=True)
    record = case.record()
    assert list(record["contrast_flipped"]) == ["sec02"]
    assert all(iface["chained"] and iface["joins"] for iface in record["interfaces"])
    with Bundle(case.bundle) as b:
        # the stitched volume's blocks render from the bundle as written: the gap join's
        # block crosses the flipped section, whose boxes the bundle holds as the stitch read
        view = StitchedView(ExportGeometry.load(b), bundle_source(b))
        blocks = b.manifest["density_blocks"]
        assert blocks
        for d in blocks:
            lo = tuple(d["lo"])
            hi = tuple(a + n for a, n in zip(lo, d["shape"], strict=True))
            kept = np.load(io.BytesIO(b.read_bytes(d["name"])), allow_pickle=False)
            step = np.abs(view.render(lo, hi).astype(int) - kept.astype(int))
            assert step.max() <= 1, (lo, hi, int(step.max()))
    result = replay(case.bundle, tmp_path / "replay", log=_quiet)
    assert result["comparison"].same, result["comparison"].lines
    _same_outputs(case.out, tmp_path / "replay")
