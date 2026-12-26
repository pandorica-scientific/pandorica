# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""``run_stitch`` with its report: the log written as it goes, the page, failures, the CLI."""

import inspect
import re
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from pandorica import cli
from pandorica.share.terms import Consent
from pandorica.stitch import cli as stitch_cli
from pandorica.stitch.cli import run_stitch
from pandorica.stitch.dataset import Dataset, Section
from pandorica.stitch.report import view
from pandorica.stitch.report.journal import HINT_PREFIX, RunTerminated, strip_time
from tests.test_cli_refine import _graph_stack, _line, _memory_stack

_TIMED = re.compile(r"^\[\d+:\d\d:\d\d\.\d\] ")


class _Stop(Exception):
    pass


def _run(tmp_path, **kw):
    folder = tmp_path / "graphs"
    if not folder.exists():
        _graph_stack(folder)
    lines: list[str] = []
    written = run_stitch(
        str(folder), str(tmp_path / "out"), workers=1, use_gpu=False, log=lines.append, **kw
    )
    return written, lines


def _log(tmp_path) -> list[str]:
    return (tmp_path / "out" / "stitch_log.txt").read_text(encoding="utf-8").splitlines()


@pytest.fixture(scope="module")
def default_run(tmp_path_factory) -> tuple[Path, dict, list[str]]:
    """One run of the graphs-only stack with the default settings, for the tests that only
    read its outputs: ``(folder, written, terminal lines)``; ``folder / "out"`` is the output
    folder. Read only."""
    folder = tmp_path_factory.mktemp("default_run")
    written, lines = _run(folder)
    return folder, written, lines


@pytest.fixture
def default(default_run) -> tuple[Path, dict, list[str]]:
    """:func:`default_run`, its returned values copied."""
    folder, written, lines = default_run
    return folder, dict(written), list(lines)


def test_a_run_writes_the_page_and_the_log(default):
    folder, written, _ = default
    page = Path(written["page"])
    assert page == folder / "out" / "stitch_report.html"
    html = page.read_text(encoding="utf-8")
    assert "All 2 cuts joined." in html and "Microtubules per section" in html
    log = _log(folder)
    assert log[0].startswith("#")
    timed = [line for line in log if line and not line.startswith("#")]
    assert timed and all(_TIMED.match(line) for line in timed)
    text = [strip_time(line) for line in log]
    assert "--- Writing the volume and the graph ---" in text
    assert any(line.startswith("  merged graph:") for line in text)
    assert "--- Resources ---" in text
    assert "merged graph:" in written["report"]
    assert written["log"] == str(folder / "out" / "stitch_log.txt")


def test_the_settings_list_every_run_stitch_argument(default):
    folder = default[0]
    text = [strip_time(line) for line in _log(folder)]
    head = text.index("--- Settings (every value, for reproducing the run) ---")
    block = text[head + 1 : text.index("", head)]
    names = [line.split(":")[0].strip() for line in block]
    params = inspect.signature(run_stitch).parameters
    # share_consent and replay carry no annotation (not options); a replay prints only when set
    expected = [p for p, v in params.items() if v.annotation is not v.empty and p != "log"]
    assert names == expected
    assert re.search(r"^share +: no$", "\n".join(text), re.M)


def test_the_log_gives_the_joins_of_each_cut_and_the_worker_processes(default):
    folder = default[0]
    text = "\n".join(strip_time(line) for line in _log(folder))
    assert re.search(r"sec01->sec02: .*sure=40  possible=0 ", text)
    assert "worker processes: none, the cuts run in this process" in text
    assert "--- Environment ---" in text and "psutil" in text


def test_the_default_terminal_view_gets_no_new_lines(default):
    _, _, lines = default
    assert not any(line.startswith("[") for line in lines)  # no times on the terminal
    for hidden in ("--- Resources ---", "--- Environment ---", "warp smoothing="):
        assert not any(hidden in line for line in lines), hidden
    assert any(line.startswith("  refine end:") for line in lines)


def test_every_cut_line_has_a_mark_and_says_joined(default):
    _, _, lines = default
    cuts = [line for line in lines if re.match(r"^  [✓!✗] sec\d+ → sec\d+   ", line)]
    assert len(cuts) == 2
    assert all(line.endswith("   joined · 40 sure, 0 possible") for line in cuts)
    assert not any("connected" in line for line in lines)


def test_the_headings_get_their_explanation_once(default):
    _, _, lines = default
    cuts = next(k for k, line in enumerate(lines) if line.startswith("--- Placing the sections"))
    assert lines[cuts + 1].startswith(HINT_PREFIX + "sure: joins drawn as one microtubule")
    assert sum(line.startswith(HINT_PREFIX + "sure:") for line in lines) == 1
    loaded = next(k for k, line in enumerate(lines) if line.startswith("--- Loaded "))
    assert lines[loaded + 1] == HINT_PREFIX + "MTs: microtubules traced in each section's graph."


def test_the_log_has_no_terminal_only_lines(default):
    folder = default[0]
    log = "\n".join(_log(folder))
    assert HINT_PREFIX not in log and "joins drawn as one microtubule" not in log
    assert not any(mark in log for mark in ("✓", "✗"))


def test_the_run_returns_the_page_s_verdict(default):
    folder, written, lines = default
    assert written["verdict"]["headline"] == "All 2 cuts joined."
    assert written["verdict"]["to_check"] == []
    assert not any("verdict" in line for line in _log(folder) + lines)


def test_a_section_of_another_stack_is_not_placed_on_the_page_and_in_the_result(tmp_path):
    """The middle section replaced by one of another stack: neither cut can be placed."""
    graphs, other = tmp_path / "graphs", tmp_path / "other"
    _graph_stack(graphs)
    _graph_stack(other, seed=11)
    (other / "sec02_spatialGraph.am").replace(graphs / "sec02_spatialGraph.am")
    written, _ = _run(tmp_path)
    assert written["verdict"]["headline"] == "0 of 2 cuts joined."
    what = [item["what"] for item in written["verdict"]["to_check"]]
    assert what == [
        "sec01 → sec02: the section could not be placed",
        "sec02 → sec03: the section could not be placed",
    ]
    html = Path(written["page"]).read_text(encoding="utf-8")
    assert html.count("</span> NOT PLACED</span>") == 4  # the figure of the stack and the table


def test_the_command_shows_the_result_before_the_done_panel(tmp_path):
    _graph_stack(tmp_path / "graphs")
    args = ["--output-dir", str(tmp_path / "out"), "--workers", "1", "--no-use-gpu"]
    res = CliRunner().invoke(cli.main, ["stitch", "--input-dir", str(tmp_path / "graphs"), *args])
    assert res.exit_code == 0, res.output
    assert res.output.index("All 2 cuts joined.") < res.output.index("─ done ─")


def test_a_failing_step_leaves_a_log_and_a_page_and_raises(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(stitch_cli, "stitch_sections", boom)
    with pytest.raises(RuntimeError, match="boom"):
        _run(tmp_path)
    text = [strip_time(line) for line in _log(tmp_path)]
    i = text.index("--- Stopped ---")
    assert text[i + 1] == "  failed, during: Placing and joining the cuts"
    assert text[i + 2] == "  RuntimeError: boom"
    html = (tmp_path / "out" / "stitch_report.html").read_text(encoding="utf-8")
    assert "Did not finish: stopped during placing and joining the cuts." in html


def test_ctrl_c_is_written_down_and_raised(tmp_path, monkeypatch):
    def interrupt(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(stitch_cli, "stitch_sections", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path)
    html = (tmp_path / "out" / "stitch_report.html").read_text(encoding="utf-8")
    assert "Stopped with Ctrl-C" in html


def test_a_failed_rerun_keeps_the_earlier_run_s_log_as_previous(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    (out / "stitch_log.txt").write_text("the earlier run")

    def bad(*a, **k):
        raise ValueError("no sections here")

    monkeypatch.setattr(stitch_cli, "load_dataset", bad)
    with pytest.raises(ValueError):
        run_stitch(str(tmp_path), str(out), workers=1, use_gpu=False, log=lambda line: None)
    assert (out / "stitch_log.previous.txt").read_text() == "the earlier run"
    text = [strip_time(line) for line in _log(tmp_path)]
    assert "--- Stopped ---" in text and "  ValueError: no sections here" in text


def test_a_run_into_a_new_folder_that_fails_while_loading_leaves_no_folder(tmp_path, monkeypatch):
    def bad(*a, **k):
        raise ValueError("no sections here")

    monkeypatch.setattr(stitch_cli, "load_dataset", bad)
    with pytest.raises(ValueError):
        run_stitch(str(tmp_path), str(tmp_path / "new"), workers=1, log=lambda line: None)
    assert not (tmp_path / "new").exists()


def test_load_errors_become_warnings_and_items_to_check(tmp_path, monkeypatch):
    _memory_stack(tmp_path, monkeypatch, [_line(0, 300.0), _line(1, 300.0)])
    ds = stitch_cli.load_dataset()
    ds.load_errors.append("sec02_spatialGraph.am: not a graph")
    monkeypatch.setattr(stitch_cli, "load_dataset", lambda *a, **k: ds)

    def stop(*a, **k):
        raise _Stop

    monkeypatch.setattr(stitch_cli, "stitch_sections", stop)
    lines: list[str] = []
    with pytest.raises(_Stop):
        run_stitch(str(tmp_path), str(tmp_path / "out"), workers=1, log=lines.append)
    assert "! sec02_spatialGraph.am could not be read: not a graph" in lines
    html = (tmp_path / "out" / "stitch_report.html").read_text(encoding="utf-8")
    assert "sec02_spatialGraph.am could not be read: not a graph" in html


def test_method_mi_says_the_rotation_step_uses_ncc(tmp_path):
    _run(tmp_path, method="mi")
    text = "\n".join(_log(tmp_path))
    assert "the rotation and shift step uses ncc; mi is used by the image fill" in text


def test_some_sections_without_a_volume_are_named(tmp_path, monkeypatch):
    sections = [
        Section(
            name=f"sec0{i}",
            index=i,
            image_path=None if i == 1 else str(tmp_path / f"sec0{i}.am"),
            coord_path=f"sec0{i}.am",
            coords=_line(i, 300.0),
            pixel_size_full=23.2,
        )
        for i in range(3)
    ]
    monkeypatch.setattr(
        stitch_cli, "load_dataset", lambda *a, **k: Dataset(str(tmp_path), sections)
    )
    monkeypatch.setattr(stitch_cli, "stack_formats_line", lambda ds: "amira")

    def stop(*a, **k):
        raise _Stop

    monkeypatch.setattr(stitch_cli, "stitch_sections", stop)
    lines: list[str] = []
    with pytest.raises(_Stop):
        run_stitch(str(tmp_path), str(tmp_path / "out"), workers=1, log=lines.append)
    assert "! no volume is written and the image fill is skipped: sec01 has no volume" in lines


def test_a_page_that_cannot_be_built_does_not_stop_the_run(tmp_path, monkeypatch):
    def broken(*a, **k):
        raise KeyError("no page today")

    monkeypatch.setattr(view, "build_view", broken)
    written, lines = _run(tmp_path)
    assert "graph" in written
    assert any("the report page could not be updated" in line for line in lines)


def test_the_command_exits_143_when_terminated(monkeypatch, tmp_path):
    def terminated(**kwargs):
        raise RunTerminated("the system asked the run to end (SIGTERM)")

    monkeypatch.setattr("pandorica.stitch.cli.run_stitch", terminated)
    res = CliRunner().invoke(cli.main, ["stitch", "--input-dir", str(tmp_path)])
    assert res.exit_code == 143
    assert "stopped by the system" in res.output


def test_the_done_panel_names_the_page():
    from rich.console import Console

    console = Console(record=True, width=200)
    cli._summary_panel(console, {"graph": "out/g.am", "page": "out/stitch_report.html", "log": "l"})
    rows = [line.strip("│ ") for line in console.export_text().splitlines()]
    assert "report  out/stitch_report.html" in rows


def test_a_graph_that_cannot_be_read_is_kept_as_a_load_error(tmp_path):
    from pandorica.io.amira import write_spatial_graph
    from pandorica.stitch.dataset import load_dataset

    write_spatial_graph(str(tmp_path / "sec01_spatialGraph.am"), _line(0, 300.0))
    (tmp_path / "sec02_spatialGraph.am").write_text("# AmiraMesh 3D ASCII 2.0\nnot a graph\n")
    ds = load_dataset(str(tmp_path))
    assert len(ds.load_errors) == 1
    assert ds.load_errors[0].startswith("sec02_spatialGraph.am: ")


def test_the_run_returns_its_numbers_once(default):
    _, written, _ = default
    assert written["seconds"] > 0
    assert np.isfinite(written["seconds"])


def test_the_report_s_own_cost_counts_the_page_builds(default):
    folder = default[0]
    text = [strip_time(line) for line in _log(folder)]
    (line,) = [x for x in text if x.startswith("  the report's own cost")]
    assert re.search(
        r": seam pictures [\d.]+ s, page [\d.]+ s \(\d+ builds\), "
        r"resource sampling [\d.]+ s of processor time$",
        line,
    ), line


# ------------------------------------------------------------------ final review fixes
def test_the_failure_is_written_with_sigterm_ignored(tmp_path, monkeypatch):
    import signal

    from pandorica.stitch.report import journal as jn

    seen = {}
    real = jn.RunJournal.fail

    def fail(self, exc):
        seen["handler"] = signal.getsignal(signal.SIGTERM)
        seen["quiet"] = jn._term.quiet
        real(self, exc)

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(jn.RunJournal, "fail", fail)
    monkeypatch.setattr(stitch_cli, "stitch_sections", boom)
    with pytest.raises(RuntimeError, match="boom"):
        _run(tmp_path)
    assert seen["handler"] is jn._on_sigterm
    assert seen["quiet"] is True
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL


def test_report_code_that_fails_on_a_finished_run_is_only_a_warning(tmp_path, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("no metadata today")

    monkeypatch.setattr(stitch_cli, "_environment", broken)
    monkeypatch.setattr(stitch_cli, "_resource_lines", broken)
    written, lines = _run(tmp_path)
    assert "graph" in written
    assert any("the environment could not be listed" in line for line in lines)
    assert any("the resources could not be listed" in line for line in lines)


def test_the_share_setting_line_names_the_terms_version_and_the_time():
    consent = Consent(1, "yes", "2026-12-14T09:12:41+01:00")
    assert (
        stitch_cli._share_setting(True, consent) == "yes (terms version 1, agreed 2026-12-14 09:12)"
    )
    assert stitch_cli._share_setting(False, None) == "no"


def test_a_replay_prints_the_bundle_file_name_only(tmp_path):
    _run(tmp_path, replay="/somewhere/pandorica_case_2026-12-14_0912.zip")
    text = "\n".join(strip_time(line) for line in _log(tmp_path))
    assert re.search(r"^replay +: pandorica_case_2026-12-14_0912\.zip$", text, re.M)
    assert "/somewhere" not in text
