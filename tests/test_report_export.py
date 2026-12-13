# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The export's report hooks: its lines, its warnings, the seam keeper, the image fill."""

import json
from pathlib import Path

import pytest

from pandorica.stitch import stitch as st
from pandorica.stitch.report.seams import SeamKeeper
from tests.test_export_writing import _POSES, _amira_stack, _warps
from tests.test_refine_density import _export_stack

_CHAIN = {"interface_id_pairs": [[(0, 0, 1.0)], [(0, 0, 1.0)]], "interface_accepted": [True, True]}


def test_with_a_log_the_export_sends_its_lines_and_writes_no_log(tmp_path, monkeypatch):
    lines = []
    written, _ = _export_stack(tmp_path, monkeypatch, write_volume=True, log=lines.append)
    assert "log" not in written
    assert not (tmp_path / "out" / "stitch_log.txt").exists()
    assert any(line.startswith("stitched volume:") for line in lines)
    assert any(line.startswith("merged graph:") for line in lines)
    head = lines.index("--- Track clean-up after the joins (--refine-tracks) ---")
    assert any(line.startswith("refine end:") for line in lines[head:])
    assert all("\n" not in line for line in lines)


def test_the_export_alone_still_writes_its_log(tmp_path, monkeypatch):
    written, _ = _export_stack(tmp_path, monkeypatch, write_volume=True)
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
    ds = _amira_stack(tmp_path)
    st.export_stitched(
        ds, _POSES, str(tmp_path / "out"), warps=_warps(), log=lines.append, warn=warnings.append
    )
    assert len(warnings) == 3
    assert warnings[0].startswith("s0: the warp inverse did not converge everywhere")
    assert not any("did not converge" in line for line in lines)


def test_the_record_names_each_cut_s_image_fill(tmp_path):
    ds = _amira_stack(tmp_path)
    fill = ["filled", "refused by the guard"]
    out = tmp_path / "out"
    st.export_stitched(ds, _POSES, str(out), write_volume=False, interface_fill=fill, **_CHAIN)
    record = json.loads((out / "stitch_record.json").read_text())
    assert [i["image_fill"] for i in record["interfaces"]] == fill
    st.export_stitched(ds, _POSES, str(out), write_volume=False, **_CHAIN)
    record = json.loads((out / "stitch_record.json").read_text())
    assert all("image_fill" not in i for i in record["interfaces"])


def test_the_export_feeds_the_seam_keeper(tmp_path):
    ds = _amira_stack(tmp_path)
    seams = SeamKeeper(ds.names)
    st.export_stitched(ds, _POSES, str(tmp_path / "out"), warps=_warps(), seams=seams, **_CHAIN)
    assert seams.enabled
    data = seams.seam_data()
    assert len(data["seams"]) == 2
    for k, seam in enumerate(data["seams"]):
        assert seam["a"] and seam["b"]
        assert seam["arrows"]
        assert len(seam["pairs"]) == 1, k
        assert seam["pairs"][0][4] < 30.0  # Å at the cut: the poses and warps keep them close
    assert seams.section_counts()[1] == {"neighbour": 1, "skip": 0, "none": 0, "removed": 0}
    assert seams.graph_numbers()["through_all"] == 1
    assert seams.seconds > 0


def test_a_seam_keeper_that_raises_changes_nothing_but_a_warning(tmp_path, monkeypatch):
    plain = st.export_stitched(_amira_stack(tmp_path), _POSES, str(tmp_path / "a"), warps=_warps())

    def boom(self, buf):
        raise RuntimeError("no faces today")

    monkeypatch.setattr(SeamKeeper, "write", boom)
    ds = _amira_stack(tmp_path)
    seams, warnings = SeamKeeper(ds.names), []
    got = st.export_stitched(
        ds, _POSES, str(tmp_path / "b"), warps=_warps(), seams=seams, warn=warnings.append
    )
    assert Path(got["volume"]).read_bytes() == Path(plain["volume"]).read_bytes()
    assert warnings == [
        "the report's seam pictures, section bars and graph numbers were left out: "
        "RuntimeError: no faces today"
    ]
    assert not seams.enabled


@pytest.mark.parametrize("write_volume", [True, False])
def test_cut_planes_lie_between_the_sections(tmp_path, write_volume):
    ds = _amira_stack(tmp_path)
    seams = SeamKeeper(ds.names)
    st.export_stitched(
        ds, _POSES, str(tmp_path / "out"), write_volume=write_volume, seams=seams, **_CHAIN
    )
    # 9 slices of 1 Å a section; without a volume the graph's own Z (0-8 Å a section) stacks.
    expected = [8.5, 17.5] if write_volume else [8.0, 16.0]  # midway between the faces
    assert seams._cuts == pytest.approx(expected)
