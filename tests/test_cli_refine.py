# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The ``--refine-tracks`` option of ``pandorica stitch`` and its wiring in ``run_stitch``."""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from pandorica import cli
from pandorica.io.amira import write_spatial_graph
from pandorica.stitch import cli as stitch_cli
from pandorica.stitch import contrast
from pandorica.stitch.cli import run_stitch
from pandorica.stitch.dataset import Dataset, Section
from pandorica.stitch.report.journal import strip_time

_N_MTS = 40
_DEPTH_A = 3000.0  # thickness of each section's graph


def _graph_stack(folder: Path, n_sections: int = 3, seed: int = 3) -> int:
    """
    Graphs only: ``_N_MTS`` straight, slightly tilted microtubules that run through every
    section at the same place, and in section 0 an exact copy of piece 0 under a new id.

    :return: the copy's id.
    """
    folder.mkdir()
    rng = np.random.default_rng(seed)
    # Spread the microtubules at least 1500 Å apart, so no clean-up step but the copy acts.
    xy: list[np.ndarray] = []
    while len(xy) < _N_MTS:
        p = rng.uniform(2000.0, 38000.0, size=2)
        if all(np.linalg.norm(p - q) >= 1500.0 for q in xy):
            xy.append(p)
    tilt = rng.uniform(-0.05, 0.05, size=(_N_MTS, 2))
    z = np.linspace(0.0, _DEPTH_A, 31)
    for k in range(n_sections):
        rows = []
        for mt in range(_N_MTS):
            z_stack = k * _DEPTH_A + z
            pts = xy[mt] + tilt[mt] * z_stack[:, None]
            rows.append(np.column_stack([np.full(z.size, mt), pts, z]))
        coords = np.vstack(rows)
        if k == 0:
            copy = rows[0].copy()
            copy[:, 0] = _N_MTS
            coords = np.vstack([coords, copy])
        write_spatial_graph(str(folder / f"sec{k + 1:02d}_spatialGraph.am"), coords)
    return _N_MTS


def _run(tmp_path: Path, **kwargs) -> tuple[dict, list[str]]:
    folder = tmp_path / "graphs"
    _graph_stack(folder)
    lines: list[str] = []
    written = run_stitch(
        str(folder),
        str(tmp_path / "out"),
        workers=1,
        use_gpu=False,
        log=lines.append,
        **kwargs,
    )
    return written, lines


@pytest.mark.parametrize(
    "args, expected", [([], True), (["--refine-tracks"], True), (["--no-refine-tracks"], False)]
)
def test_the_stitch_command_takes_the_refine_tracks_flag(monkeypatch, tmp_path, args, expected):
    seen = {}

    def capture(**kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr("pandorica.stitch.cli.run_stitch", capture)
    res = CliRunner().invoke(cli.main, ["stitch", "--input-dir", str(tmp_path), *args])
    assert res.exit_code == 0, res.output
    assert seen["refine_tracks"] is expected


def test_refine_tracks_removes_a_planted_copy_and_records_it(tmp_path):
    written, lines = _run(tmp_path, refine_tracks=True)
    out = tmp_path / "out"

    removed = out / "stitched_spatialGraph_removed.am"
    assert removed.is_file()
    assert written["removed"] == str(removed)
    record = json.loads((out / "stitch_record.json").read_text())
    assert record["refine"]["start"]["copies"] == [[0, _N_MTS]]
    assert all(iface["chained"] for iface in record["interfaces"])

    # The settings echo, the start steps and the end steps reach both the log callback and
    # stitch_log.txt (whose lines carry the time since the start).
    saved = [strip_time(line) for line in (out / "stitch_log.txt").read_text().splitlines()]
    for text in (lines, saved):
        assert any(re.match(r"refine_tracks +: True$", line) for line in text)
        assert "  exact copies removed     : 1" in text
        assert any(line.startswith("  refine end:") for line in text)
        assert any(line.startswith("  removed tracks:") for line in text)


def test_without_refine_tracks_there_is_no_clean_up(tmp_path):
    written, lines = _run(tmp_path, refine_tracks=False)
    out = tmp_path / "out"

    assert not (out / "stitched_spatialGraph_removed.am").exists()
    assert "removed" not in written
    record = json.loads((out / "stitch_record.json").read_text())
    assert "refine" not in record
    saved = [strip_time(line) for line in (out / "stitch_log.txt").read_text().splitlines()]
    for text in (lines, saved):
        assert any(re.match(r"refine_tracks +: False$", line) for line in text)
        assert not any("Track clean-up" in line or "refine end:" in line for line in text)


class _Stop(Exception):
    pass


def _memory_stack(tmp_path, monkeypatch, pieces, with_volumes=False):
    """``run_stitch`` reads these sections, one piece each (``None``: no graph)."""
    sections = [
        Section(
            name=f"sec0{i}",
            index=i,
            image_path=str(tmp_path / f"sec0{i}.am") if with_volumes else None,
            coord_path=None if p is None else f"sec0{i}.am",
            coords=np.zeros((0, 4)) if p is None else p,
            pixel_size_full=23.2,
        )
        for i, p in enumerate(pieces)
    ]
    monkeypatch.setattr(
        stitch_cli, "load_dataset", lambda *a, **k: Dataset(str(tmp_path), sections)
    )
    monkeypatch.setattr(stitch_cli, "stack_formats_line", lambda ds: "amira")
    monkeypatch.setattr(contrast, "check_contrast", lambda *a, **k: None)  # no volume files


def _line(i: int, length: float) -> np.ndarray:
    return np.array([[0, 1000.0 * i, 0.0, 0.0], [0, 1000.0 * i, 0.0, length]])


def test_a_section_the_clean_up_empties_keeps_the_run_on_the_graphs(monkeypatch, tmp_path):
    # Section 1 holds one piece of 50 Å, which the start steps remove as very short. The run
    # still stitches on the graphs: whether every section has one is decided before.
    _memory_stack(tmp_path, monkeypatch, [_line(0, 300.0), _line(1, 50.0), _line(2, 300.0)])
    seen = {}

    def capture(coords, **kwargs):
        seen["coords"] = coords
        raise _Stop

    monkeypatch.setattr(stitch_cli, "stitch_sections", capture)
    lines: list[str] = []
    with pytest.raises(_Stop):
        run_stitch(str(tmp_path), str(tmp_path / "out"), workers=1, log=lines.append)
    assert [len(c) for c in seen["coords"]] == [2, 0, 2]
    assert "  mode: MT-based" in lines
    assert any(line.startswith("  very short pieces removed: 1") for line in lines)
    # The loaded counts are those before the clean-up.
    assert any(line.strip().startswith("sec01:     1 MTs") for line in lines)


def test_without_a_graph_for_every_section_the_clean_up_is_skipped(monkeypatch, tmp_path):
    from pandorica.stitch import image_pose

    _memory_stack(tmp_path, monkeypatch, [_line(0, 300.0), None], with_volumes=True)

    def never(*a, **k):
        raise AssertionError("the start steps ran without a graph for every section")

    def stop(ds, **kw):
        raise _Stop

    monkeypatch.setattr(stitch_cli, "refine_sections", never)
    monkeypatch.setattr(image_pose, "image_only_poses", stop)
    lines: list[str] = []
    with pytest.raises(_Stop):
        run_stitch(str(tmp_path), str(tmp_path / "out"), workers=1, log=lines.append)
    assert any("Track clean-up skipped" in line for line in lines)


def test_the_guard_is_logged_only_where_it_acted():
    guard = [
        None,
        {"swapped": [], "reassigned": [], "refused": []},
        {"swapped": [[1, 2, 3, 4]], "reassigned": [], "refused": [[5, 6]]},
    ]
    lines = stitch_cli._guard_lines(guard, ["a->b", "b->c", "c->d"])
    assert lines == ["  crossing guard c → d: swapped 1, reassigned 0, refused 1"]


def test_the_log_says_which_faces_the_removals_moved():
    from pandorica.stitch.refine.start import StartReport

    lines = stitch_cli._start_lines(StartReport(face_moved=[1]), ["sec00", "sec01"])
    assert lines[-1] == (
        "  faces moved by removals  : sec01   (a removed piece held the section's lowest or "
        "highest point)"
    )
    assert not any("faces" in line for line in stitch_cli._start_lines(StartReport(), []))


def test_the_summary_panel_shows_the_removed_graph():
    from rich.console import Console

    console = Console(record=True, width=200)
    written = {"graph": "out/g.am", "removed": "out/stitched_spatialGraph_removed.am", "log": "l"}
    cli._summary_panel(console, written)
    rows = [line.strip("│ ") for line in console.export_text().splitlines()]
    assert "removed  out/stitched_spatialGraph_removed.am" in rows
    assert rows.index("graph    out/g.am") < rows.index(
        "removed  out/stitched_spatialGraph_removed.am"
    )
