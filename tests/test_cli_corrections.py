# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""One run of ``run_stitch`` whose cuts need correcting: what the image step hands on reaches the
stitch, and what the stitch did reaches the terminal, the export and the report page."""

import numpy as np
import pytest

from pandorica.stitch import cli as stitch_cli
from pandorica.stitch import image_pose
from pandorica.stitch.image_warp import FillOutcome, FillResult, fill_settings
from pandorica.stitch.transform.solver import (
    IDENTITY,
    compose_poses,
    linear_part,
    make_pose,
    pose_from_matrix,
)
from tests.test_cli_refine import _memory_stack
from tests.test_stitcher import _few_continue
from tests.test_warps_to_coarse import _stack


class _Stop(Exception):
    pass


def test_a_run_with_a_wrong_stretch_and_a_weak_cut(tmp_path, monkeypatch):
    # Cut 1: the image step's rotation and shift, a little off, then a stretch the sections do not
    # have, which turned the pose. Cut 2: placed right, a fifth of the microtubules cross it.
    gt = make_pose(2.8, 6000.0, -7000.0)
    lower, middle = _stack([IDENTITY, gt], m=200, seed=3, spread=(40000.0, 30000.0))
    (weak_lower, weak_upper), gt2 = _few_continue()
    weak_lower[:, 0] += 1000
    middle = np.vstack([middle, weak_lower])
    _memory_stack(tmp_path, monkeypatch, [lower, middle, weak_upper], with_volumes=True)
    plain = pose_from_matrix(
        linear_part(make_pose(3.0)) @ linear_part(gt), np.array([gt.tx + 2400.0, gt.ty - 2400.0])
    )
    stretched = pose_from_matrix(
        linear_part(make_pose(12.0)) @ linear_part(gt) @ np.diag([1.25, 0.8]),
        np.array([gt.tx, gt.ty]),
    )

    def poses(ds, on_interface, **kw):
        info = {"shift": np.zeros(2), "agree": 0.4, "trans_ok": True, "flagged": False}
        for label, rel, stretch in (
            ("sec00->sec01", plain, (1.25, 0.8)),
            ("sec01->sec02", gt2, None),
        ):
            sx, sy = stretch or (1.0, 1.0)
            committed = {"aniso_committed": stretch is not None, "sx": sx, "sy": sy}
            on_interface({**info, **committed, "label": label, "rot": rel.angle, "plain": rel})
        return [IDENTITY, stretched, compose_poses(stretched, gt2)]

    seen = {}

    def fill(ds, poses, mt_warps=None, joins=None, **kw):
        seen["pins"] = [len(j) for j in joins]
        n = len(mt_warps)
        return FillResult([], fill_settings(23.2), [FillOutcome.NOT_BETTER] * n, details=[None] * n)

    def export(ds, poses, out, **kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(image_pose, "image_only_poses", poses)
    monkeypatch.setattr(stitch_cli.imgwarp, "read_faces", lambda ds, **k: None)
    monkeypatch.setattr(stitch_cli.imgwarp, "check_mt_warps", lambda *a, **k: [None, None])
    monkeypatch.setattr(stitch_cli.imgwarp, "image_residual_warps", fill)
    monkeypatch.setattr(stitch_cli.stitch, "export_stitched", export)
    lines: list[str] = []
    out = tmp_path / "out"
    with pytest.raises(_Stop):
        stitch_cli.run_stitch(
            str(tmp_path), str(out), workers=1, use_gpu=False, refine_tracks=False, log=lines.append
        )
    text = "\n".join(lines)
    first = next(x for x in lines if "sec00 → sec01" in x and "matched" in x)
    second = next(x for x in lines if "sec01 → sec02" in x and "matched" in x)
    assert first.lstrip().startswith("✓") and "image stretch dropped" in first
    assert "placement refitted from its own joins" in first
    assert "(1/1)" in text and "(2/1)" not in text  # each correction counts its own cuts
    kept, before = len(seen["interface_id_pairs"][1]), seen["interface_weak"][1]
    assert seen["interface_weak"][0] is None and 0 < kept <= before
    assert f"few ends joined: the {kept} surest of {before} joins kept" in second
    assert second.lstrip().startswith("!")
    assert seen["interface_accepted"] == [True, True]
    assert seen["pins"] == [len(p) for p in seen["interface_id_pairs"]]
    log = (out / "stitch_log.txt").read_text(encoding="utf-8")
    assert "without the stretch (match" in log and "Placement refit: 1 interface(s)" in log
    page = (out / "stitch_report.html").read_text(encoding="utf-8")
    for words in ("stretch dropped", "placement refitted", "few ends joined"):
        assert words in page
