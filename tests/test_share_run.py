# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""``run_stitch(share=True)``: one bundle per run, the same outputs, the log, the failures and
the command line around it."""

from __future__ import annotations

import errno
import inspect
import os
import re
import time
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from pandorica import cli
from pandorica.io import volume
from pandorica.share import browser, capture, terms
from pandorica.share.bundle import Bundle, BundleWriter, redact_home
from pandorica.share.capture import FullTap, QuarterTap, ShareHooks
from pandorica.share.store import ArrayWriter
from pandorica.stitch import stitch as st
from pandorica.stitch.cli import run_stitch
from pandorica.stitch.report import journal as jn
from pandorica.stitch.report.journal import RunTerminated, strip_time
from tests.share_helpers import (
    FORM_URL,
    SECTIONS,
    demo_consent,
    doubled_case,
    make_demo_stack,
    run_case,
    sharing_set_up,
    small_case_at_downscale_two,
    small_stack,
)
from tests.test_cli_refine import _graph_stack

NAME = re.compile(r"pandorica_case_\d{4}-\d\d-\d\d_\d{6}\.zip")
LEFT_OUT = "the case bundle was left out: "
WIDE = {"COLUMNS": "200"}  # the command's panels on one line each


def _lines(text: str) -> list[str]:
    return [strip_time(line) for line in text.splitlines()]


def _block(lines: list[str]) -> list[str]:
    """The ``--- Case bundle ---`` block's lines, up to the next blank line or the end."""
    head = lines.index("--- Case bundle ---")
    rest = lines[head + 1 :]
    return rest[: rest.index("")] if "" in rest else rest


@pytest.fixture(autouse=True)
def _no_recorder_left():
    """Whatever a run did (finished, failed, stopped, sharing off), the read recorder is
    removed: the next run in the process must not find one installed."""
    yield
    assert volume._recorder is None, "the read recorder was left installed"


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """The session's 256 px demo stack, read only (``tests/share_helpers.py``): its joins are
    the true ones, and every step runs."""
    return small_stack(tmp_path_factory)


# --------------------------------------------------------------------------- #
# A finished run
# --------------------------------------------------------------------------- #
def test_a_shared_run_writes_one_bundle_with_every_kind_of_piece(shared_case):
    case = shared_case
    found = [p.name for p in case.out.iterdir() if p.name.startswith("pandorica_case_")]
    assert len(found) == 1 and NAME.fullmatch(found[0]), found  # and no .partial beside it
    path = case.out / found[0]
    assert case.written["bundle"] == str(path)
    assert case.written["bundle_bytes"] == path.stat().st_size
    with Bundle(path) as b:
        m = b.manifest
        assert m["status"] == "finished"
        assert m["consent"] == demo_consent().to_dict()
        arrays = {a["name"]: a for a in m["arrays"]}
        assert {a["kind"] for a in m["arrays"]} == {"read", "quarter", "full"}
        for s in SECTIONS:
            reads = [n for n in arrays if n.startswith(f"volumes/{s}/read_d")]
            assert reads and all(arrays[n]["chunks_written"] > 0 for n in reads)
            quarter = b.array(f"volumes/{s}/quarter")
            assert quarter.shape == (12, 160, 160)  # every slice of the section, averaged
            assert arrays[f"volumes/{s}/quarter"]["chunks_written"] == 12
            assert arrays[f"volumes/{s}/full"]["chunks_written"] > 0
        assert m["density_blocks"] and m["full_boxes"]["every_end"] > 0
        sizes = m["size_by_kind"]
        for kind in ("read", "quarter", "full", "density", "geometry", "inputs", "run"):
            assert sizes[kind] > 0, kind
        assert m["notes"] == []

        # inputs/: each graph byte for byte, each volume's header and nothing else
        for s in SECTIONS:
            graph = (case.folder / f"{s}_spatialGraph.am").read_bytes()
            assert b.read_bytes(f"inputs/{s}_spatialGraph.am") == graph
            vol = (case.folder / f"{s}.mrc").read_bytes()
            stub = b.read_bytes(f"inputs/{s}.mrc")
            assert 1024 <= len(stub) < len(vol) and vol.startswith(stub)

        # run/: the run's own files; the text ones with the home folder as ~
        run = sorted(n for n in b.names() if n.startswith("run/"))
        keys = ("graph", "possible", "removed", "record", "log", "page")
        want = sorted(f"run/{Path(case.written[k]).name}" for k in keys if k in case.written)
        assert run == want and len(run) >= 4
        graph = (case.out / "stitched_spatialGraph.am").read_bytes()
        assert b.read_bytes("run/stitched_spatialGraph.am") == graph
        for name in ("stitch_record.json", "stitch_log.txt", "stitch_report.html"):
            text = (case.out / name).read_text(encoding="utf-8")
            assert b.read_bytes(f"run/{name}").decode("utf-8") == redact_home(text), name

        # the manifest: the settings as called, the sections, the device and the machine
        params = inspect.signature(run_stitch).parameters
        annotated = [k for k, p in params.items() if p.annotation is not p.empty]
        assert list(m["settings"]) == annotated
        assert m["settings"]["share"] is True and m["settings"]["workers"] == 1
        assert m["device"] == "cpu"
        assert [s["name"] for s in m["sections"]] == SECTIONS
        sec = m["sections"][0]
        assert sec["volume"] == "sec01.mrc" and sec["graph"] == "sec01_spatialGraph.am"
        assert sec["shape"] == [48, 640, 640] and sec["dtype"] == "|u1"
        assert sec["header"]["format"] == "mrc" and sec["header"]["pixel_size"] == 25.0
        machine = m["machine"]
        assert set(machine) == {
            "platform",
            "system",
            "processor",
            "linear_algebra",
            "threads",
            "workers",
        }
        assert machine["workers"] == 1 and machine["linear_algebra"]["name"]


def test_sharing_changes_no_output_byte(shared_case, plain_case):
    for key in ("volume", "graph", "possible", "removed", "record"):
        assert (key in shared_case.written) == (key in plain_case.written), key
        if key in plain_case.written:
            got = Path(shared_case.written[key]).read_bytes()
            assert got == Path(plain_case.written[key]).read_bytes(), key
    assert plain_case.bundle is None and "bundle" not in plain_case.written
    assert not any(k.startswith("share") or k == "bundle" for k in shared_case.record())


def test_the_log_says_share_and_lists_the_bundle(shared_case):
    case = shared_case
    lines = _lines(case.log())
    text = "\n".join(lines)
    assert re.search(r"^share +: yes \(terms version 1, agreed 2026-12-14 09:12\)$", text, re.M)
    # the machine as the manifest records it: the log's Environment block lists it too
    with Bundle(case.bundle) as b:
        machine = b.manifest["machine"]
    assert f"  {'processor':<22}: {machine['processor']}" in lines
    lib = machine["linear_algebra"]
    assert any(line.startswith(f"  {'linear algebra':<22}: {lib['name']}") for line in lines), lib
    assert f"  {'platform':<22}: {machine['platform']}" in lines
    assert lines.index("--- Case bundle ---") > lines.index("--- Resources ---")
    block = _block(lines)
    assert block[0] == f"  file     : {case.written['bundle']}"
    labels = [line.split(":")[0].strip() for line in block]
    assert labels[1] == "size" and labels[-1] == "time"
    for kind in ("read", "quarter", "full", "density", "geometry", "inputs", "run"):
        assert kind in labels, kind
    # an estimate before the bundle is finished, given as the done panel gives sizes
    size = re.fullmatch(r"  size     : about (\d+(?:\.\d)?) (MB|GB)", block[1])
    bundle_bytes = case.written["bundle_bytes"]
    assert size, block[1]
    unit = {"MB": 1e6, "GB": 1e9}[size.group(2)]
    assert abs(float(size.group(1)) * unit - bundle_bytes) < 0.05 * bundle_bytes
    assert re.fullmatch(r"  time     : \d+\.\d s", block[-1])
    # the terminal shows the block, the returned log and the bundle's own copy end with it
    assert "--- Case bundle ---" in case.lines
    assert _block(_lines(case.written["report"])) == block
    with Bundle(case.bundle) as b:
        copy = b.read_bytes("run/stitch_log.txt").decode("utf-8")
    assert _block(_lines(copy)) == [redact_home(line) for line in block]


# --------------------------------------------------------------------------- #
# Runs that fail or are stopped
# --------------------------------------------------------------------------- #
def _fail_record(monkeypatch, error: BaseException) -> None:
    """The export fails as it writes stitch_record.json: after the volume and the graph."""

    def boom(*args, **kwargs):
        raise error

    monkeypatch.setattr(st, "write_stitch_record", boom)


def test_a_run_that_fails_in_the_export_leaves_a_failed_bundle_with_its_own_files(
    tmp_path, monkeypatch, small
):
    """The bundle of a run that fails as it writes the record holds this run's files and not
    an earlier run's, whatever the clocks say: the earlier record is dated in the future and
    this process's clock runs ahead of the output drive's."""
    out = tmp_path / "out"
    out.mkdir()
    stale = out / "stitch_record.json"  # an earlier run's, dated in the future (a clock ahead)
    stale.write_text("{}", encoding="utf-8")
    ahead = time.time() + 3600
    os.utime(stale, (ahead, ahead))
    real_init = jn.RunJournal.__init__

    def lagging(self, *args, **kwargs):
        # The output drive's clock lags this process's by 5 s (a network share), or the
        # file times have 1-2 s steps and the run fails within the second it started.
        real_init(self, *args, **kwargs)
        self.started_at += 5.0

    monkeypatch.setattr(jn.RunJournal, "__init__", lagging)
    _fail_record(monkeypatch, RuntimeError("the record could not be written"))
    with pytest.raises(RuntimeError, match=r"^the record could not be written$") as info:
        run_case(small, out, share=True)
    facts = info.value.share_bundle
    path = Path(facts["path"])
    assert facts["status"] == "failed" and facts["bytes"] == path.stat().st_size
    assert [p.name for p in out.glob("pandorica_case_*")] == [path.name]  # no .partial
    with Bundle(path) as b:
        m = b.manifest
        assert m["status"] == "failed"
        assert {"read", "quarter", "full"} <= {a["kind"] for a in m["arrays"]}
        run = sorted(n for n in b.names() if n.startswith("run/"))
        log = b.read_bytes("run/stitch_log.txt").decode("utf-8")
    # the graph written before the failure, and not the earlier run's record
    assert run == ["run/stitch_log.txt", "run/stitch_report.html", "run/stitched_spatialGraph.am"]
    assert "--- Stopped ---" in log and "RuntimeError: the record could not be written" in log
    assert "--- Case bundle ---" in log and "  status   : failed" in _lines(log)


def test_a_bundle_holds_at_most_half_of_the_volume_at_full_resolution(
    tmp_path, monkeypatch, real_boxes_share, small
):
    """What the terms promise, on a whole run: pieces are left out until it holds, and that is
    said in the log's own block, not as a thing for the user to check."""
    monkeypatch.setattr(capture, "BOXES_SHARE", real_boxes_share)
    case = run_case(small, tmp_path / "out", share=True)
    with Bundle(case.bundle) as b:
        full = [a for a in b.manifest["arrays"] if a["kind"] == "full"]
        held = sum(a["chunks_written"] * np.prod(a["chunks"]) for a in full)
        assert held <= sum(np.prod(a["shape"]) for a in full) / 2
        assert any("more than 50% of the volume" in note for note in b.manifest["notes"])
    assert "50% of the volume" in (case.out / "stitch_log.txt").read_text()
    assert not any(line.startswith("WARNING") for line in case.lines)


def test_the_export_tells_the_bundle_which_ends_have_a_possible_join(tmp_path_factory):
    with Bundle(doubled_case(tmp_path_factory).bundle) as b:
        assert b.manifest["full_boxes"]["possible_ends"] > 0


def test_ctrl_c_leaves_a_stopped_bundle_and_sigterm_none(tmp_path, monkeypatch, small):
    _fail_record(monkeypatch, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt) as info:
        run_case(small, tmp_path / "c", share=True)
    facts = info.value.share_bundle
    assert facts["status"] == "stopped"
    with Bundle(facts["path"]) as b:
        assert b.manifest["status"] == "stopped"
        assert "  status   : stopped" in _lines(b.read_bytes("run/stitch_log.txt").decode())

    _fail_record(monkeypatch, RunTerminated("the system asked the run to end (SIGTERM)"))
    with pytest.raises(RunTerminated) as info:
        run_case(small, tmp_path / "t", share=True)
    assert not hasattr(info.value, "share_bundle")
    assert not list((tmp_path / "t").glob("pandorica_case_*"))  # nor a .partial
    block = _block(_lines((tmp_path / "t" / "stitch_log.txt").read_text(encoding="utf-8")))
    assert block == ["  none     : the run was stopped by the system, the partial bundle deleted"]


@pytest.fixture(scope="module")
def downscale_two(tmp_path_factory):
    """The session's run of the 256 px stack with sharing at ``downscale=2``, read only
    (``tests/share_helpers.py``; ``tests/test_share_replay.py`` replays it)."""
    return small_case_at_downscale_two(tmp_path_factory)


def test_downscale_two_leaves_the_full_boxes_out_with_a_note(downscale_two):
    case = downscale_two
    with Bundle(case.bundle) as b:
        m = b.manifest
        assert m["status"] == "finished" and m["settings"]["downscale"] == 2
        assert "full-resolution boxes left out: the run used --downscale 2" in m["notes"]
        names = {a["name"] for a in m["arrays"]}
        assert not any(n.endswith("/full") for n in names)
        for s in SECTIONS:
            assert any(n.startswith(f"volumes/{s}/read_d") for n in names)
            quarter = b.array(f"volumes/{s}/quarter")
            assert quarter.attrs["from_downscale"] == 2 and quarter.shape == (12, 64, 64)
    assert any(line.endswith("--downscale 2") for line in _block(_lines(case.log())))


def test_the_bundle_copies_have_no_home_folder(tmp_path, monkeypatch):
    home = tmp_path / "home"
    folder = make_demo_stack(home / "data" / "in", "mrc")
    monkeypatch.setenv("HOME", str(home))
    case = run_case(folder, home / "data" / "out", share=True)
    assert str(home) in case.log()  # the run's own log keeps the paths
    forms = {str(home).encode(), os.path.realpath(home).encode()}
    with Bundle(case.bundle) as b:
        assert b.manifest["settings"]["input_dir"] == "~/data/in"
        assert b.manifest["settings"]["output_dir"] == "~/data/out"
        log = _lines(b.read_bytes("run/stitch_log.txt").decode("utf-8"))
        assert any(re.fullmatch(r"input_dir +: ~/data/in", line) for line in log)
        for name in b.names():
            if name.startswith("volumes/"):
                continue
            data = b.read_bytes(name)
            assert not any(form in data for form in forms), name


def test_a_disk_full_while_sharing_turns_sharing_off_and_the_run_finishes(
    tmp_path, monkeypatch, small
):
    real = ArrayWriter.write_chunk

    def full_disk(self, index, block):
        if self.name.endswith("/full"):  # during the export, after the image steps
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, index, block)

    monkeypatch.setattr(ArrayWriter, "write_chunk", full_disk)
    case = run_case(small, tmp_path / "out", share=True)
    assert {"volume", "graph", "record"} <= set(case.written) and "bundle" not in case.written
    assert not list((tmp_path / "out").glob("pandorica_case_*"))  # nor a .partial
    lines = _lines(case.log())
    warning = f"! {LEFT_OUT}OSError: [Errno 28] No space left on device"
    assert [line for line in lines if LEFT_OUT in line] == [warning]
    assert "--- Case bundle ---" not in lines
    monkeypatch.undo()
    plain = run_case(small, tmp_path / "plain")
    for key in ("volume", "graph", "record"):
        assert Path(case.written[key]).read_bytes() == Path(plain.written[key]).read_bytes()


def test_a_warning_that_cannot_be_written_never_fails_the_run(tmp_path, monkeypatch, small):
    """The drive that is full for the bundle is full for the warning too: the run finishes and
    no partial bundle is left. The export's guard turns sharing off here: a warning that
    escaped ``ReadRecorder.fail`` would reach the run from there. (A failed read reaches
    ``ReadRecorder.fail`` twice, and the second call would hide such a warning; the disk-full
    test above covers the read path.)"""
    real_warn = jn.RunJournal.warn
    tried: list[str] = []

    def warn(self, msg):
        if str(msg).startswith(LEFT_OUT):
            tried.append(str(msg))
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_warn(self, msg)

    def no_plan(self, *args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(jn.RunJournal, "warn", warn)
    monkeypatch.setattr(ShareHooks, "plan", no_plan)
    case = run_case(small, tmp_path / "out", share=True)
    assert tried == [f"{LEFT_OUT}OSError: [Errno 28] No space left on device"]  # it was tried
    assert {"volume", "graph", "record"} <= set(case.written) and "bundle" not in case.written
    assert not list((tmp_path / "out").glob("pandorica_case_*"))  # nor a .partial


def test_a_tap_that_never_got_a_planned_section_says_so_in_the_manifest(tmp_path):
    writer = BundleWriter(tmp_path / "t.zip", demo_consent())
    quarter = QuarterTap(writer, {"s1": ((8, 8, 8), np.uint8), "s2": ((8, 8, 8), np.uint8)})
    quarter.planes("s1", 1, range(4), np.zeros((4, 8, 8), np.uint8))
    quarter.planes("s9", 1, range(1), np.zeros((1, 8, 8), np.uint8))  # unknown: ignored
    quarter.finish()
    full = FullTap(
        writer,
        {"s1": {(0, 0, 0), (2, 0, 0)}, "s2": {(0, 0, 0)}},
        {"s1": (40, 8, 8), "s2": (8, 8, 8)},
        np.uint8,
    )
    full.planes("s1", 1, range(20), np.zeros((20, 8, 8), np.uint8))
    full.finish()
    writer.finish("failed")
    with Bundle(tmp_path / "t.zip") as b:
        notes = b.manifest["notes"]
    assert notes == [
        "quarter of s1: the export stopped after slice 3",
        "quarter of s2: the export read none of its slices",
        "full of s1: 1 planned chunk(s) in chunk row(s) 2 left out, the export stopped after "
        "slice 19",
        "full of s2: 1 planned chunk(s) left out, the export read none of its slices",
    ]


# --------------------------------------------------------------------------- #
# Asking from Python
# --------------------------------------------------------------------------- #
def _graphs_run(tmp_path, **kw) -> dict:
    """A run of a stack of graphs only (no volumes), fast."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    folder = tmp_path / "graphs"
    _graph_stack(folder)
    return run_stitch(
        str(folder), str(tmp_path / "out"), workers=1, use_gpu=False, log=lambda s: None, **kw
    )


def _share_line(tmp_path) -> str:
    log = (tmp_path / "out" / "stitch_log.txt").read_text(encoding="utf-8")
    return next(line for line in _lines(log) if line.startswith("share "))


def test_a_bundle_without_image_pieces_says_why(tmp_path, monkeypatch):
    from pandorica.stitch import cli as stitch_cli

    with sharing_set_up():  # graphs only: nothing to read, no volume written
        written = _graphs_run(tmp_path / "a", share=True, share_consent=demo_consent())
    with Bundle(written["bundle"]) as b:
        m = b.manifest
        assert m["status"] == "finished" and m["arrays"] == []
        assert "no quarter or full-resolution boxes: the run wrote no volume" in m["notes"]
        assert all(s["volume"] is None and s["graph"] for s in m["sections"])
        assert sorted(n for n in b.names() if n.startswith("inputs/")) == [
            f"inputs/{s['graph']}" for s in m["sections"]
        ]

    def boom(*args, **kwargs):
        raise RuntimeError("no joins today")

    monkeypatch.setattr(stitch_cli, "stitch_sections", boom)  # fails before the export
    with sharing_set_up(), pytest.raises(RuntimeError, match="no joins today") as info:
        _graphs_run(tmp_path / "b", share=True, share_consent=demo_consent())
    with Bundle(info.value.share_bundle["path"]) as b:
        assert b.manifest["status"] == "failed"
        assert (
            "no quarter or full-resolution boxes: the run stopped before the export planned them"
            in b.manifest["notes"]
        )


def test_share_from_python_without_consent_asks_and_needs_a_terminal(tmp_path, capsys):
    with sharing_set_up():
        written = _graphs_run(tmp_path, share=True)
    assert terms.NO_TERMINAL in capsys.readouterr().out  # pytest's input is not a terminal
    assert "bundle" not in written and not list((tmp_path / "out").glob("pandorica_case_*"))
    assert re.fullmatch(r"share +: no", _share_line(tmp_path))


def test_share_in_a_build_without_the_upload_form_says_so_and_runs_without(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.setattr(terms, "UPLOAD_FORM_URL", "")  # a build without them
    monkeypatch.setattr(terms, "CONTACT", "")
    assert not terms.available()
    written = _graphs_run(tmp_path, share=True, share_consent=demo_consent())
    assert terms.NOT_AVAILABLE in capsys.readouterr().out
    assert "bundle" not in written and not list((tmp_path / "out").glob("pandorica_case_*"))
    assert re.fullmatch(r"share +: no", _share_line(tmp_path))


@pytest.mark.parametrize("error", [OSError("the terminal went away"), ValueError("bad read")])
def test_a_broken_terminal_read_at_the_prompt_is_no_answer(tmp_path, monkeypatch, error):
    def broken(console, stdin=None):
        raise error

    monkeypatch.setattr(terms, "ask", broken)
    with sharing_set_up():
        calls = []
        monkeypatch.setattr("pandorica.stitch.cli.run_stitch", lambda **kw: calls.append(kw) or {})
        res = CliRunner().invoke(cli.main, ["stitch", "--input-dir", "in", "--share"], env=WIDE)
    assert res.exit_code == 0, res.output
    assert terms.NO_TERMINAL in res.output and "cannot stitch" not in res.output
    assert calls[0]["share"] is False and "share_consent" not in calls[0]

    monkeypatch.undo()
    monkeypatch.setattr(terms, "ask", broken)
    with sharing_set_up():
        written = _graphs_run(tmp_path, share=True)  # from Python: the same
    assert "bundle" not in written


# --------------------------------------------------------------------------- #
# The command line
# --------------------------------------------------------------------------- #
def _command(monkeypatch, outcome, desktop: bool = True):
    """``pandorica stitch --share`` around a stand-in run that returns ``outcome`` (the
    written paths) or raises it; the browser is never opened, only asked."""
    opened: list[str] = []
    with sharing_set_up():
        monkeypatch.setattr(terms, "ask", lambda console, stdin=None: demo_consent())
        monkeypatch.setattr(browser, "has_desktop", lambda *a, **k: desktop)
        monkeypatch.setattr(browser, "open_form", lambda url, opener=None: not opened.append(url))

        def fake(**kwargs):
            assert kwargs["share"] is True and kwargs["share_consent"] == demo_consent()
            if isinstance(outcome, BaseException):
                raise outcome
            return dict(outcome)

        monkeypatch.setattr("pandorica.stitch.cli.run_stitch", fake)
        res = CliRunner().invoke(cli.main, ["stitch", "--input-dir", "in", "--share"], env=WIDE)
    return res, opened


BUNDLE = "out/pandorica_case_2026-12-14_091203.zip"


def _stopped(error: BaseException, status: str, nbytes: int = 5_000_000) -> BaseException:
    error.share_bundle = {"path": BUNDLE, "bytes": nbytes, "status": status}
    return error


def test_the_cli_opens_the_form_after_a_finished_run_and_not_after_ctrl_c(monkeypatch):
    written = {"log": "out/stitch_log.txt", "bundle": BUNDLE, "bundle_bytes": 31e6, "seconds": 1.0}
    res, opened = _command(monkeypatch, written)
    assert res.exit_code == 0, res.output
    assert opened == [FORM_URL]
    assert re.search(r"upload +the upload form is open in your browser", res.output)
    assert re.search(r"size +31 MB", res.output) and BUNDLE in res.output
    # the done panel's rows in this order
    panel = res.output[res.output.index("─ done ─") :]
    rows = [panel.index(f"│ {label} ") for label in ("log", "bundle", "size", "upload", "elapsed")]
    assert rows == sorted(rows), panel

    res, opened = _command(monkeypatch, written, desktop=False)  # over SSH, a cluster
    assert opened == [] and f"open {FORM_URL} to upload the bundle" in res.output

    res, opened = _command(monkeypatch, _stopped(KeyboardInterrupt(), "stopped"))
    assert res.exit_code == 130 and opened == []
    assert "interrupted by user" in res.output
    assert res.output.index("interrupted by user") < res.output.index(BUNDLE)
    assert f"open {FORM_URL} to upload the bundle" in res.output
    assert re.search(r"size +5 MB", res.output)


def test_the_cli_prints_the_bundle_after_an_error_it_does_not_catch(monkeypatch):
    error = _stopped(RuntimeError("a cut could not be solved"), "failed", 12_000_000)
    res, opened = _command(monkeypatch, error)
    assert res.exception is error  # not caught: Python shows it
    assert BUNDLE in res.output and re.search(r"size +12 MB", res.output)
    assert opened == [FORM_URL] and "the upload form is open in your browser" in res.output

    # one it catches: the "cannot stitch" panel first, then the bundle
    res, opened = _command(monkeypatch, _stopped(ValueError("nothing to stitch"), "failed"))
    assert res.exit_code == 1 and opened == [FORM_URL]
    assert res.output.index("cannot stitch") < res.output.index(BUNDLE)

    # SIGTERM leaves no bundle: no rows
    res, opened = _command(monkeypatch, RunTerminated("the system asked the run to end"))
    assert res.exit_code == 143 and opened == [] and "pandorica_case_" not in res.output


@pytest.mark.parametrize(
    "nbytes, shown",
    [
        (7_710_000_000, "7.7 GB"),
        (1_000_000_000, "1.0 GB"),
        (999_400_000, "999 MB"),
        (66_800_000, "67 MB"),
        (5e6, "5 MB"),
        (960_000, "1 MB"),
        (200_000, "0.2 MB"),  # a piece below 1 MB does not read "0 MB"
    ],
)
def test_the_bundle_size_reads_in_gigabytes_from_one_gigabyte(monkeypatch, nbytes, shown):
    from pandorica.share.session import size_text

    assert size_text(nbytes) == shown
    assert cli._size(nbytes) == shown  # the done panel's size is the log block's
    written = {"log": "out/stitch_log.txt", "bundle": BUNDLE, "bundle_bytes": nbytes}
    res, _ = _command(monkeypatch, written)
    assert res.exit_code == 0, res.output
    assert re.search(rf"size +{re.escape(shown)}", res.output)


def test_the_log_block_gives_sizes_as_the_done_panel_does(tmp_path):
    """The total and each kind row: gigabytes with one decimal from 1 GB up, megabytes below."""
    from types import SimpleNamespace

    from pandorica.share.session import ShareSession

    said: list[str] = []
    session = ShareSession(demo_consent(), SimpleNamespace(say=said.append), dict)
    session.path = tmp_path / "pandorica_case_2026-12-14_091203.zip"
    session.state = "open"
    session.hooks = SimpleNamespace(planned=object(), seconds=0.0)
    session.recorder = SimpleNamespace(seconds=0.0, failed=False)
    sizes = {"read": 410_000_000, "quarter": 380_000_000, "full": 6_900_000_000, "geometry": 2e5}
    session.writer = SimpleNamespace(
        nbytes=sum(sizes.values()),
        size_by_kind=sizes,
        notes=[],
        has=lambda name: False,
        note=lambda text: None,
    )
    log = tmp_path / "stitch_log.txt"
    log.write_bytes(b"x" * 1_200_000)
    session._block({"log": str(log)}, "finished")
    lines = said[0].splitlines()
    assert "  size     : about 7.7 GB" in lines
    assert "  full     : 6.9 GB   full-resolution boxes" in lines
    assert "  read     : 410 MB   the planes the image steps read" in lines
    assert "  geometry : 0.2 MB   how the export placed each section" in lines
    assert any(line.startswith("  run      : about 1 MB   ") for line in lines), lines
