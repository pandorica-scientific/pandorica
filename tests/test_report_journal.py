# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The run journal: ``stitch_log.txt`` written as the run goes, steps, failures, SIGTERM."""

import re
import signal
import subprocess
import sys
import textwrap
import threading

import pytest

from pandorica.stitch.report import journal as jn
from pandorica.stitch.report.journal import RunJournal, RunTerminated, strip_time

_TIMED = re.compile(r"^\[\d+:\d\d:\d\d\.\d\] ")


class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _log(folder):
    return (folder / "stitch_log.txt").read_text(encoding="utf-8").splitlines()


def test_lines_before_the_folder_exists_are_written_when_it_opens(tmp_path):
    j = RunJournal(terminal=lambda line: None)
    j.say("# banner")
    j.say("loaded 3 sections")
    j.open(str(tmp_path))
    j.say("after")
    j.close()
    assert [strip_time(x) for x in _log(tmp_path)] == ["# banner", "loaded 3 sections", "after"]


def test_each_line_is_on_disk_as_soon_as_it_is_logged(tmp_path):
    j = RunJournal(terminal=lambda line: None)
    j.open(str(tmp_path))
    j.say("first")
    assert strip_time(_log(tmp_path)[-1]) == "first"
    j.detail("second")
    assert strip_time(_log(tmp_path)[-1]) == "second"
    j.close()


def test_every_line_after_the_banner_starts_with_the_time(tmp_path):
    clock = _Clock()
    j = RunJournal(terminal=lambda line: None, clock=clock)
    j.open(str(tmp_path))
    j.say("# PANDORICA")
    clock.now += 72.4
    j.say("--- Loaded ---")
    j.say("")
    j.close()
    lines = _log(tmp_path)
    assert lines[0] == "# PANDORICA"
    assert lines[1] == "[0:01:12.4] --- Loaded ---"
    assert lines[2] == ""


def test_a_message_with_line_breaks_becomes_several_timed_lines(tmp_path):
    shown = []
    j = RunJournal(terminal=shown.append)
    j.open(str(tmp_path))
    j.say("  mode: MT-based\n")
    j.export_line("\nstitched volume: (3, 4, 5)")
    j.close()
    lines = _log(tmp_path)
    assert all("\n" not in line for line in lines)
    assert strip_time(lines[0]) == "  mode: MT-based"
    assert "  stitched volume: (3, 4, 5)" in [strip_time(x) for x in lines]
    assert shown == ["  mode: MT-based", ""]


@pytest.mark.parametrize("dev", [False, True])
def test_detail_and_export_lines_reach_the_terminal_only_with_dev(tmp_path, dev):
    shown = []
    j = RunJournal(terminal=shown.append, dev=dev)
    j.open(str(tmp_path))
    j.detail("inner")
    j.export_line("canvas HxW: 4 x 5")
    j.clean("pretty")
    j.close()
    text = [strip_time(x) for x in _log(tmp_path)]
    assert text == ["inner", "  canvas HxW: 4 x 5"]
    assert shown == (["inner", "  canvas HxW: 4 x 5"] if dev else ["pretty"])


def test_held_terminal_lines_come_out_when_the_hold_ends():
    shown = []
    j = RunJournal(terminal=shown.append)
    with j.hold_terminal():
        j.warn("the warp inverse did not converge")
        assert shown == []
    # Marked "!" as the terminal's warning panel expects; kept without the mark for the page.
    assert shown == ["! the warp inverse did not converge"]
    assert j.warnings == ["the warp inverse did not converge"]


class _Monitor:
    def __init__(self):
        self.calls = 0

    def sample_now(self):
        self.calls += 1
        return 0.0


def test_a_step_records_its_times_samples_and_calls_on_change(tmp_path):
    clock = _Clock()
    changes = []
    j = RunJournal(terminal=lambda line: None, clock=clock)
    j.monitor = _Monitor()
    j.on_change = lambda: changes.append([s.end for s in j.steps])
    j.open(str(tmp_path))
    clock.now += 1.0
    with j.step("load", "Loaded 3 sections"):
        assert j.current_step().key == "load"
        clock.now += 2.5
    (s,) = j.steps
    assert (s.key, s.title, s.start, s.end) == ("load", "Loaded 3 sections", 1.0, 3.5)
    assert j.monitor.calls == 2
    assert changes == [[None], [3.5]]  # rebuilt as the step begins (named running) and ends
    assert "--- Loaded 3 sections ---" in [strip_time(x) for x in _log(tmp_path)]
    j.close()


def test_begin_and_end_mark_a_step_from_a_callback():
    clock = _Clock()
    j = RunJournal(terminal=lambda line: None, clock=clock)
    with j.step("export", "Export"):
        j.begin("merge", "Merging the microtubules", sub=True)
        clock.now += 1.0
        j.begin("warp", "Warping the sections", sub=True)  # ends the merge
        clock.now += 4.0
    merge, warp = [s for s in j.steps if s.sub]
    assert (merge.start, merge.end) == (0.0, 1.0)
    assert (warp.start, warp.end) == (1.0, 5.0)  # the main step's end ends it
    assert j.steps[0].end == 5.0


def test_a_failing_on_change_becomes_a_warning_not_an_error(tmp_path):
    shown = []
    j = RunJournal(terminal=shown.append)

    def boom():
        raise RuntimeError("no page")

    j.on_change = boom
    with j.step("load", "Load"):
        pass
    assert any("no page" in w for w in j.warnings)


def test_an_earlier_run_s_files_become_previous_and_go_when_this_run_finishes(tmp_path):
    (tmp_path / "stitch_log.txt").write_text("old log")
    (tmp_path / "stitch_report.html").write_text("old page")
    j = RunJournal(terminal=lambda line: None)
    j.open(str(tmp_path))
    assert (tmp_path / "stitch_log.previous.txt").read_text() == "old log"
    assert (tmp_path / "stitch_report.previous.html").read_text() == "old page"
    assert j.previous_files == ["stitch_log.previous.txt", "stitch_report.previous.html"]
    j.finish()
    j.close()
    assert not (tmp_path / "stitch_log.previous.txt").exists()
    assert not (tmp_path / "stitch_report.previous.html").exists()
    assert j.status == "finished"


def test_fail_writes_where_the_run_stopped_and_the_traceback(tmp_path):
    j = RunJournal(terminal=lambda line: None)
    j.open(str(tmp_path))
    try:
        with j.step("export", "Export"):
            err = ValueError("boom")
            err.add_note("in sec01->sec02")
            raise err
    except ValueError as e:
        j.fail(e)
    j.close()
    text = "\n".join(strip_time(x) for x in _log(tmp_path))
    assert "--- Stopped ---" in text
    assert "during: Export" in text
    assert "ValueError: boom" in text
    assert "in sec01->sec02" in text
    assert "Traceback" in text
    assert j.status == "failed"
    assert j.failure["step"] == "Export"
    assert j.steps[0].end is not None


@pytest.mark.parametrize(
    "exc, status",
    [(KeyboardInterrupt(), "stopped by the user"), (RunTerminated(), "stopped by the system")],
)
def test_ctrl_c_and_sigterm_have_their_own_status(exc, status):
    j = RunJournal(terminal=lambda line: None)
    j.fail(exc)
    assert j.status == status


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM to a process is POSIX")
def test_sigterm_becomes_run_terminated_and_reaches_the_workers(tmp_path):
    script = textwrap.dedent("""
        import os, signal, subprocess, sys, time
        from pandorica.stitch.report.journal import RunTerminated, terminate_raises
        worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            with terminate_raises(lambda: [worker.pid]):
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(5)
        except RunTerminated:
            print("RunTerminated")
        print("worker", worker.wait(timeout=5))
        print("handler back", signal.getsignal(signal.SIGTERM) == signal.SIG_DFL)
        """)
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    ).stdout.split("\n")
    assert out[0] == "RunTerminated"
    assert out[1] == f"worker {-signal.SIGTERM}"
    assert out[2] == "handler back True"


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM handlers are POSIX here")
def test_a_host_s_own_sigterm_handler_is_left_alone():
    def host(signum, frame):
        pass

    old = signal.signal(signal.SIGTERM, host)
    try:
        with jn.terminate_raises(list):
            assert signal.getsignal(signal.SIGTERM) is host
    finally:
        signal.signal(signal.SIGTERM, old)


def test_outside_the_main_thread_no_handler_is_installed():
    seen = []

    def run():
        before = signal.getsignal(signal.SIGTERM)
        with jn.terminate_raises(list):
            seen.append(signal.getsignal(signal.SIGTERM) is before)

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert seen == [True]


def test_strip_time_leaves_an_untimed_line_alone():
    assert strip_time("[0:00:01.5] x") == "x"
    assert strip_time("# banner") == "# banner"


def test_a_step_without_a_header_writes_no_line(tmp_path):
    j = RunJournal(terminal=lambda line: None)
    j.open(str(tmp_path))
    with j.step("load", "Loading the sections", header=False):
        j.say("--- Loaded 3 sections ---")
    j.close()
    assert [strip_time(x) for x in _log(tmp_path)] == ["--- Loaded 3 sections ---"]
    assert j.steps[0].title == "Loading the sections"


def test_the_export_s_section_lines_stay_rules(tmp_path):
    j = RunJournal(terminal=lambda line: None)
    j.open(str(tmp_path))
    for line in ("merged graph: 3 pieces", "", "--- Track clean-up after the joins ---", "x: 1"):
        j.export_line(line)
    j.close()
    assert [strip_time(x) for x in _log(tmp_path)] == [
        "  merged graph: 3 pieces",
        "",
        "--- Track clean-up after the joins ---",
        "  x: 1",
    ]


# ------------------------------------------------------------------ final review fixes
@pytest.mark.parametrize("host", [signal.SIG_IGN, "handler"])
def test_under_a_host_s_sigterm_handler_the_run_s_own_error_comes_out(host):
    old = signal.signal(signal.SIGTERM, (lambda s, f: None) if host == "handler" else host)
    try:
        with pytest.raises(ValueError, match="Nothing to stitch"), jn.terminate_raises(list):
            raise ValueError("Nothing to stitch")
    finally:
        signal.signal(signal.SIGTERM, old)


def test_the_running_page_names_the_step_it_is_in(tmp_path):
    j = RunJournal(terminal=lambda line: None)
    j.open(str(tmp_path))
    seen = []
    j.on_change = lambda: seen.append((j.current_step() or jn.Step("-", None, 0.0)).title)
    j.begin("load", "Loading the sections")
    j.begin("cuts", "Placing and joining the cuts")
    j.end()
    j.close()
    assert seen == ["Loading the sections", "Placing and joining the cuts", None]


def test_two_failed_reruns_keep_the_finished_run_s_log(tmp_path):
    (tmp_path / "stitch_log.txt").write_text("run 1, finished")
    (tmp_path / "stitch_report.html").write_text("page 1")
    for n in (2, 3):
        j = RunJournal(terminal=lambda line: None)
        j.open(str(tmp_path))
        j.say(f"run {n}")
        j.fail(ValueError("no sections here"))
        j.close()
        (tmp_path / "stitch_report.html").write_text(f"page {n}")
    assert (tmp_path / "stitch_log.previous.txt").read_text() == "run 1, finished"
    assert (tmp_path / "stitch_report.previous.html").read_text() == "page 1"
    j = RunJournal(terminal=lambda line: None)
    j.open(str(tmp_path))
    j.finish()
    j.close()
    assert not (tmp_path / "stitch_log.previous.txt").exists()
    assert not (tmp_path / "stitch_report.previous.html").exists()


def test_a_failure_after_the_last_step_says_after_it(tmp_path):
    j = RunJournal(terminal=lambda line: None)
    j.open(str(tmp_path))
    with j.step("export", "Writing the volume and the graph"):
        pass
    j.fail(OSError("disk full"))
    j.close()
    text = [strip_time(x) for x in _log(tmp_path)]
    assert "  failed, after: Writing the volume and the graph" in text
    assert j.failure["after"] == "Writing the volume and the graph"
