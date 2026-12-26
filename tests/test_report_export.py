# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The export's report hooks: its lines, its warnings, the seam keeper, the image fill."""

import json
from pathlib import Path

import numpy as np
import pytest

from pandorica.stitch import stitch as st
from pandorica.stitch.dataset import Dataset, Section
from pandorica.stitch.refine.settings import RefineSettings
from pandorica.stitch.report.seams import SeamKeeper
from pandorica.stitch.transform.solver import Pose
from tests.cut_maker import make_result
from tests.test_export_writing import _HW, _POSES, _amira_stack
from tests.test_export_inverse import _smooth_tps

_JOIN = [(0, 1, 0, 0)]


def _cuts(warped=True, **first):
    """Two cuts across which the stack's one microtubule is joined; ``first`` changes the
    first of them."""
    warps = [_smooth_tps(_HW, _HW, seed=1 + k) if warped else None for k in range(2)]
    first = {"sure": _JOIN, **first}
    return [make_result(warp=warps[0], **first), make_result(_JOIN, warp=warps[1])]


def _export(tmp_path, out="out", **kw):
    kw = {"cuts": _cuts(), "refine": RefineSettings(), **kw}
    return st.export_stitched(_amira_stack(tmp_path), _POSES, str(tmp_path / out), **kw)


def test_with_a_log_the_export_sends_its_lines_and_writes_no_log(tmp_path):
    lines = []
    written = _export(tmp_path, log=lines.append)
    assert "log" not in written
    assert not (tmp_path / "out" / "stitch_log.txt").exists()
    assert any(line.startswith("stitched volume:") for line in lines)
    assert any(line.startswith("merged graph:") for line in lines)
    head = lines.index("--- Track clean-up after the joins (--refine-tracks) ---")
    assert any(line.startswith("refine end:") for line in lines[head:])
    assert all("\n" not in line for line in lines)


def test_the_export_alone_still_writes_its_log(tmp_path):
    written = _export(tmp_path)
    text = Path(written["log"]).read_text(encoding="utf-8")
    assert "merged graph:" in text
    assert "--- Track clean-up after the joins (--refine-tracks) ---\nrefine end:" in text


class _NeverConverges(st._SliceInverse):
    @property
    def converged(self):
        return False

    @converged.setter
    def converged(self, value):
        pass


def test_the_inverse_warning_goes_to_warn(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "_SliceInverse", _NeverConverges)
    lines, warnings = [], []
    _export(tmp_path, log=lines.append, warn=warnings.append)
    assert len(warnings) == 3
    assert warnings[0].startswith("s0: the warp inverse did not converge everywhere")
    assert not any("did not converge" in line for line in lines)


def test_the_record_names_each_cut_s_image_fill(tmp_path):
    fill = ["filled", "refused by the guard"]
    for given in (fill, None):
        written = _export(tmp_path, write_volume=False, interface_fill=given)
        interfaces = json.loads(Path(written["record"]).read_text())["interfaces"]
        assert [i.get("image_fill") for i in interfaces] == (given or [None, None])


def test_the_export_feeds_the_seam_keeper(tmp_path):
    seams = SeamKeeper(["s0", "s1", "s2"])
    _export(tmp_path, seams=seams)
    assert seams.enabled
    data = seams.seam_data()
    assert len(data["seams"]) == 2
    for k, seam in enumerate(data["seams"]):
        assert seam["a"] and seam["b"]
        assert seam["arrows"]
        assert len(seam["pairs"]) == 1, k
        assert seam["pairs"][0][4] < 30.0  # Å at the cut: the poses and warps keep them close
        assert seam["possible"] == []
    assert seams.section_counts()[1] == {"neighbour": 1, "skip": 0, "none": 0, "removed": 0}
    assert seams.graph_numbers()["through_all"] == 1
    assert seams.seconds > 0


@pytest.mark.parametrize("refine", [None, RefineSettings()])
def test_the_export_tells_the_keeper_which_ends_have_a_possible_join(tmp_path, refine):
    """Three sections 2,000 Å deep: one microtubule through all, one with a possible join at the
    first cut and none at the second, one that runs through the first section only."""

    def piece(pid, x):
        z = np.linspace(0.0, 2000.0, 15)
        return np.column_stack([np.full(15, pid), np.full(15, x), np.full(15, 5000.0), z])

    first, other = [piece(0, 1000.0), piece(1, 3000.0)], [piece(0, 1000.0), piece(1, 3040.0)]
    graphs = [np.vstack([*first, piece(2, 7000.0)]), np.vstack(other), np.vstack(other)]
    ds = Dataset(str(tmp_path), [Section(f"s{k}", k, None, None, g) for k, g in enumerate(graphs)])
    cuts = [make_result(_JOIN, [((1, 1, 1, 0), 2, "x")]), make_result(_JOIN)]
    seams, out = SeamKeeper(ds.names), str(tmp_path / "out")
    st.export_stitched(ds, [Pose()] * 3, out, cuts=cuts, refine=refine, seams=seams)
    assert seams.enabled
    below, above = seams.seam_data()["seams"]
    assert [p[4:] for p in below["possible"]] == [[40.0, 1, 2]] and above["possible"] == []
    assert [len(s["pairs"]) for s in (below, above)] == [1, 1]
    assert (len(below["ends_a"]), len(below["ends_b"])) == (1, 0)
    assert (len(above["ends_a"]), len(above["ends_b"])) == (1, 1)


def test_a_seam_keeper_that_raises_changes_nothing_but_a_warning(tmp_path, monkeypatch):
    def boom(*args):
        raise RuntimeError("no faces today")

    # Without the clean-up, which would remove microtubules as short as these.
    kw = {"cuts": _cuts(sure=[], possible=[(_JOIN[0], 2, "x")]), "refine": None}
    plain = _export(tmp_path, "a", **kw)
    for hook in ("write", "keep_joins", "keep_graph"):
        with monkeypatch.context() as patch:
            patch.setattr(SeamKeeper, hook, boom)
            seams, warnings = SeamKeeper(["s0", "s1", "s2"]), []
            got = _export(tmp_path, hook, seams=seams, warn=warnings.append, **kw)
        assert not seams.enabled
        for key in ("volume", "graph"):
            assert Path(got[key]).read_bytes() == Path(plain[key]).read_bytes()
        assert warnings == [
            "the report's seam pictures, section bars and graph numbers were left out: "
            "RuntimeError: no faces today"
        ]


@pytest.mark.parametrize("write_volume", [True, False])
def test_cut_planes_lie_between_the_sections(tmp_path, write_volume):
    seams = SeamKeeper(["s0", "s1", "s2"])
    _export(tmp_path, write_volume=write_volume, seams=seams, cuts=_cuts(warped=False))
    # 9 slices of 1 Å a section; without a volume the graph's own Z (0-8 Å a section) stacks.
    expected = [8.5, 17.5] if write_volume else [8.0, 16.0]  # midway between the faces
    assert seams._cuts == pytest.approx(expected)
