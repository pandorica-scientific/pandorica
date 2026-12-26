# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""A whole run on a small made stack: what the files, the log and the terminal say of the cuts."""

import json

import numpy as np
import pytest

from pandorica.io.amira import write_spatial_graph
from pandorica.stitch.cli import _cut_line, run_stitch
from tests.cut_maker import make_result
from tests.test_cuts import _stack


def _folder(tmp_path, graphs):
    for k, g in enumerate(graphs):
        write_spatial_graph(str(tmp_path / f"sec{k}_spatialGraph.am"), g)
    return str(tmp_path)


def _run(folder, **kwargs):
    lines = []
    written = run_stitch(folder, workers=1, use_gpu=False, log=lines.append, **kwargs)
    with open(written["record"]) as f:
        return written, "\n".join(lines), json.load(f)


def test_graphs_alone_are_placed_joined_and_reported(tmp_path):
    written, said, record = _run(_folder(tmp_path, _stack(n=60)[0]))
    cuts = record["interfaces"]
    assert [c["placed"] and c["chained"] for c in cuts] == [True, True]
    assert all(len(c["joins"]) >= 50 for c in cuts)
    for c in cuts:
        assert f"joined · {len(c['joins'])} sure, {len(c['possible'])} possible" in said
    assert "\n  ! " not in said and "matched" not in said
    for gone in ("rescue", "refit", "crossing guard", "accepted"):
        assert gone not in written["report"].lower()


def test_a_stranger_in_the_stack_is_named_everywhere(tmp_path):
    graphs, _ = _stack(n=60)
    graphs[1] = _stack(n=60, sections=1, seed=99)[0][0]
    _, said, record = _run(_folder(tmp_path, graphs))
    assert [c["placed"] for c in record["interfaces"]] == [False, False]
    assert said.count("✗") >= 2 and "not placed: " in said


def test_the_removed_options_are_gone(tmp_path):
    for name in ("warp_tangent_weight", "cut_vertical_jog_rho", "cpd_coarse"):
        with pytest.raises(TypeError, match=name):
            run_stitch(str(tmp_path), **{name: 1})


def test_the_line_of_a_cut():
    sure = [(i, 1, i, 0) for i in range(9)]
    maybe = [((20, 1, 20, 0), 2, "x")]
    line = lambda *a, **k: _cut_line("a->b", make_result(*a, **k))  # noqa: E731
    assert line(sure, maybe) == "  ✓ a → b   joined · 9 sure, 1 possible"
    assert line(sure[:3]).startswith("  ! a → b   joined · 3 sure, 0 possible · few sure joins")
    assert line([], maybe).startswith("  ! a → b   not joined · 0 sure, 1 possible")
    assert line(placed=False).startswith("  ✗ a → b   not placed · its position is a guess")


def test_the_poses_of_the_record_put_the_sections_together(tmp_path):
    graphs, poses = _stack(n=60)
    _, _, record = _run(_folder(tmp_path, graphs), refine_tracks=False)
    from pandorica.stitch.transform.solver import Pose

    at = np.random.default_rng(0).uniform(0, 20000, (30, 2))
    for k in (1, 2):
        found = Pose.from_dict(record["poses"][k]).apply(at)
        assert np.median(np.linalg.norm(found - poses[k].apply(at), axis=1)) < 100 * k
