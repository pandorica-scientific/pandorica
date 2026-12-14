# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Opening the upload form, the --share flag and its place in the stitch command."""

import threading

import pytest
from click.testing import CliRunner
from rich.console import Console

from pandorica import cli
from pandorica.share import browser, terms
from pandorica.share.browser import has_desktop, open_form
from pandorica.share.errors import MissingBundleData


@pytest.mark.parametrize(
    "system, env, desktop",
    [
        ("Darwin", {}, True),
        ("Darwin", {"SSH_TTY": "/dev/ttys001"}, False),
        ("Windows", {}, True),
        ("Linux", {}, False),
        ("Linux", {"DISPLAY": ":0"}, True),
        ("Linux", {"WAYLAND_DISPLAY": "w", "SSH_CONNECTION": "x"}, False),
    ],
)
def test_has_desktop(system, env, desktop):
    assert has_desktop(env=env, system=system) is desktop


class _Controller:
    def __init__(self, name, block=None):
        self.name = name
        self.block = block
        self.opened = []

    def open(self, url, new=0):
        self.opened.append((url, new))
        if self.block is not None:
            self.block.wait()
        return True


class _Opener:
    def __init__(self, controller):
        self.controller = controller

    def get(self):
        return self.controller


def test_open_form_does_not_wait_for_a_browser_that_never_returns(monkeypatch):
    monkeypatch.setattr(browser, "_WAIT_SECONDS", 0.3)
    forever = threading.Event()
    try:
        assert open_form("https://x.org", _Opener(_Controller("safari", forever))) is True
    finally:
        forever.set()


def test_open_form_refuses_text_browsers():
    lynx = _Controller("lynx")
    assert open_form("https://x.org", _Opener(lynx)) is False and lynx.opened == []
    gui = _Controller("firefox")
    assert open_form("https://x.org", _Opener(gui)) is True
    assert gui.opened == [("https://x.org", 2)]


def test_open_form_without_any_browser_is_false():
    class Nothing:
        def get(self):
            raise RuntimeError("no browser")

    assert open_form("https://x.org", Nothing()) is False


def test_missing_bundle_data_carries_its_parts():
    err = MissingBundleData("array read_d1", section="sec01")
    assert err.section == "sec01" and err.what == "array read_d1"
    assert str(err) == "array read_d1 (section sec01)" and isinstance(err, LookupError)
    assert str(MissingBundleData("a box")) == "a box"


def test_share_is_a_flag_and_consent_and_replay_are_not_options():
    result = CliRunner().invoke(cli.main, ["stitch", "--help"])
    assert "--share" in result.output and "--no-share" in result.output
    assert "--share-consent" not in result.output and "--replay" not in result.output


def _record_run(monkeypatch, calls):
    def fake(**kwargs):
        calls.append(("run", kwargs))
        return {}

    monkeypatch.setattr("pandorica.stitch.cli.run_stitch", fake)


def test_share_when_not_set_up_says_so_and_runs_without(monkeypatch, tmp_path):
    monkeypatch.setattr(terms, "UPLOAD_FORM_URL", "")
    calls = []
    _record_run(monkeypatch, calls)
    res = CliRunner().invoke(cli.main, ["stitch", "--input-dir", str(tmp_path), "--share"])
    assert res.exit_code == 0, res.output
    assert "--share is not available in this build: no upload form is set." in res.output
    assert calls[0][1]["share"] is False


def test_the_stitch_command_asks_before_the_startup_panel(monkeypatch, tmp_path):
    monkeypatch.setattr(terms, "available", lambda: True)
    calls = []
    _record_run(monkeypatch, calls)
    monkeypatch.setattr(cli, "_startup_panel", lambda *a, **k: calls.append(("startup", {})))
    consent = terms.Consent(1, "yes", "2026-12-14T09:12:00+01:00")
    answers = [consent]

    def fake_ask(console, stdin=None):
        calls.append(("ask", {}))
        return answers.pop(0)

    monkeypatch.setattr(terms, "ask", fake_ask)
    args = ["stitch", "--input-dir", str(tmp_path), "--share"]
    assert CliRunner().invoke(cli.main, args).exit_code == 0
    assert [c[0] for c in calls] == ["ask", "startup", "run"]
    assert calls[2][1]["share"] is True and calls[2][1]["share_consent"] is consent

    calls.clear()
    answers.append(None)  # declined
    assert CliRunner().invoke(cli.main, args).exit_code == 0
    assert calls[2][1]["share"] is False and "share_consent" not in calls[2][1]


def test_ctrl_c_at_the_prompt_is_the_aborted_panel_and_exit_130(monkeypatch, tmp_path):
    monkeypatch.setattr(terms, "available", lambda: True)

    def interrupt(console, stdin=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(terms, "ask", interrupt)
    _record_run(monkeypatch, [])
    res = CliRunner().invoke(cli.main, ["stitch", "--input-dir", str(tmp_path), "--share"])
    assert res.exit_code == 130
    assert "aborted" in res.output and "interrupted by user" in res.output


def test_the_done_panel_shows_the_bundle_size_and_upload():
    console = Console(width=100, record=True, force_terminal=False)
    written = {
        "log": "out/stitch_log.txt",
        "bundle": "out/pandorica_case_2026-12-14_0912.zip",
        "bundle_bytes": 312_000_000,
        "upload": "the upload form is open in your browser",
        "seconds": 1.0,
    }
    cli._summary_panel(console, written)
    text = console.export_text()
    lines = text.splitlines()
    assert any("bundle" in ln and "pandorica_case_2026-12-14_0912.zip" in ln for ln in lines)
    assert any("size" in ln and "312 MB" in ln for ln in lines)
    assert any("upload" in ln and "open in your browser" in ln for ln in lines)
    assert text.index("log") < text.index("bundle") < text.index("elapsed")
