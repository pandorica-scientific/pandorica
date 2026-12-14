# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The --share terms: their wording, the panel, the question and the consent."""

import dataclasses
import io

import pytest
from rich.console import Console

from pandorica.share import terms
from pandorica.share.terms import TERMS, TERMS_VERSION, Consent, ask, terms_panel, terms_text


class FakeTty:
    def __init__(self, answers, tty=True):
        self._answers = list(answers)
        self._tty = tty
        self.asked = 0

    def isatty(self):
        return self._tty

    def fileno(self):
        return 0

    def readline(self):
        self.asked += 1
        if not self._answers:
            raise EOFError
        return self._answers.pop(0) + "\n"


def _console(width=80, terminal=True):
    buf = io.StringIO()
    return Console(file=buf, width=width, force_terminal=terminal, color_system=None), buf


def render(panel, width=80):
    console, buf = _console(width)
    console.print(panel)
    return buf.getvalue()


def test_the_panel_holds_the_terms_word_for_word(monkeypatch):
    monkeypatch.setattr(terms, "CONTACT", "privacy@example.org")
    text = " ".join(render(terms_panel()).replace("│", " ").split())
    plain = " ".join(terms_text().split())
    for lead, rest in TERMS:
        full = " ".join(f"{lead} {rest}".replace("{contact}", "privacy@example.org").split())
        assert full in text, full
        assert full in plain, full
    assert "PolyForm Noncommercial 1.0.0" in text and "law applies" not in text
    assert "3. Technical use only. Your data are used only as test cases" in terms_text()
    assert "Nothing is sent." in text and "version 1" in text


# What a bundle holds, as the terms, the --share help and the bundle's README say it.
SAVES = (
    "your microtubule graphs and the file headers; a copy of every section at a quarter of its "
    "resolution, and the image slices the stitch read; full-resolution boxes around microtubule "
    "ends near each cut (on a dense stack, up to about half of your volume); and the run's log, "
    "record and report. A bundle can be several gigabytes."
)


def _flat(text: str) -> str:
    return " ".join(text.replace("│", " ").split())


def test_the_terms_say_all_a_bundle_holds():
    want = f"This run will also save a case bundle: {SAVES}"
    for width in (80, 140):
        assert want in _flat(render(terms_panel(), width))
    assert want in _flat(terms_text())
    for old in ("small parts", "not included"):
        assert old not in terms_text()


def test_the_share_help_and_the_readme_say_the_same():
    from pandorica.cli import _help_map
    from pandorica.share.bundle import README
    from pandorica.stitch.cli import run_stitch

    assert _help_map(run_stitch)["share"] == (
        "also save a case bundle (a ZIP file in the output folder) that you can upload: "
        f"{SAVES} Nothing is sent. The data-sharing terms are shown first and need your "
        "agreement."
    )
    assert SAVES in _flat(README)


@pytest.mark.parametrize("width", [60, 80, 140])
def test_the_panel_fills_the_console_width(width):
    lines = render(terms_panel(), width).splitlines()
    borders = [line for line in lines if line[:1] in "╭╰│"]
    assert borders and all(len(line) == width for line in borders)


@pytest.mark.parametrize(
    "answers, agreed",
    [
        (["y"], True),
        (["YES "], True),
        (["no"], False),
        (["n"], False),
        (["maybe", "y"], True),
        ([""], False),
    ],
)
def test_ask_takes_y_yes_n_no_and_asks_again(answers, agreed):
    console, buf = _console()
    consent = ask(console, stdin=FakeTty(answers))
    assert (consent is not None) == agreed
    if agreed:
        assert consent.terms_version == 1 and consent.answer == "yes"
        assert consent.to_dict()["agreed_at"] == consent.agreed_at
    assert "Agree and save the bundle? Type y or yes, or n or no: " in buf.getvalue()


def test_end_of_input_declines():
    console, _ = _console()
    assert ask(console, stdin=FakeTty([])) is None


def test_without_a_terminal_there_is_no_prompt_and_one_line():
    console, buf = _console()
    tty = FakeTty(["y"], tty=False)
    assert ask(console, stdin=tty) is None and tty.asked == 0
    assert buf.getvalue().strip() == terms.NO_TERMINAL
    assert terms.NO_TERMINAL == (
        "--share needs an answer typed in a terminal: this run goes on without it."
    )
    assert "╭" not in buf.getvalue()


@pytest.mark.parametrize("case", ["stdout redirected", "background job", "stdin is None"])
def test_no_prompt_when_the_answer_could_not_be_seen_or_typed(case, monkeypatch):
    console, buf = _console(terminal=case != "stdout redirected")
    tty = FakeTty(["y"])
    if case == "background job":
        monkeypatch.setattr(terms.os, "tcgetpgrp", lambda fd: terms.os.getpgrp() + 1, raising=False)
    if case == "stdin is None":
        monkeypatch.setattr(terms.sys, "stdin", None)
        tty = None
    assert ask(console, stdin=tty) is None
    assert buf.getvalue().strip() == terms.NO_TERMINAL
    if tty is not None:
        assert tty.asked == 0


def test_terms_text_is_plain_and_names_the_contact(monkeypatch):
    monkeypatch.setattr(terms, "CONTACT", "privacy@example.org")
    text = terms_text()
    assert text.splitlines()[0].endswith(f"version {TERMS_VERSION}")
    assert "privacy@example.org" in text and "{contact}" not in text
    assert "[bold]" not in text and "\x1b" not in text
    assert text.splitlines()[-1].startswith("7. Personal data")  # no clause on the law


def test_available_needs_both_the_form_and_the_contact(monkeypatch):
    monkeypatch.setattr(terms, "UPLOAD_FORM_URL", "https://example.org/f")
    monkeypatch.setattr(terms, "CONTACT", "")
    assert not terms.available()
    monkeypatch.setattr(terms, "CONTACT", "a@b.c")
    assert terms.available()


def test_consent_is_frozen():
    c = Consent(1, "yes", "2026-12-14T09:12:00+01:00")
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.answer = "no"
