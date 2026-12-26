# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""What ``pandorica stitch`` shows in the terminal: marks, colours, explanations, the Result."""

import io
import re

import pytest
from rich.console import Console

from pandorica import cli
from pandorica.stitch.cli import _HINTS, _pose_line
from pandorica.stitch.report.journal import HINT_PREFIX, RunJournal


def _styles(text, word: str) -> set[str]:
    """The styles on the first occurrence of ``word`` in a rich ``Text``."""
    start = text.plain.index(word)
    end = start + len(word)
    return {str(s.style) for s in text.spans if s.start <= start and s.end >= end}


def _console(encoding: str = "utf-8", width: int = 120) -> Console:
    file = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    return Console(file=file, width=width, force_terminal=True, color_system="truecolor")


def _shown(console: Console) -> str:
    console.file.flush()
    return console.file.buffer.getvalue().decode(console.file.encoding)


@pytest.mark.parametrize(
    "line, mark, red",
    [
        ("  ✓ sec01 → sec02   joined · 76 sure, 3 possible", "bold green", None),
        ("  ! sec02 → sec03   joined · 4 sure, 9 possible · few sure joins", "bold yellow", None),
        ("  ! sec02 → sec03   not joined · 0 sure, 9 possible", "bold yellow", "not joined"),
        ("  ✗ sec03 → sec04   not placed · its position is a guess", "bold red", "not placed"),
    ],
)
def test_a_cut_line_gets_its_mark_and_its_bad_news_in_red(line, mark, red):
    styled = cli._PrettyLog(_console())._style_line(line)
    assert mark in _styles(styled, line[2])
    said = {line[span.start : span.end] for span in styled.spans if span.start > 2}
    assert said == ({red} if red else set())
    assert red is None or _styles(styled, red) == {"bold red"}


def test_agree_is_dim_and_never_a_verdict_colour():
    pretty = cli._PrettyLog(_console())
    line = pretty._style_line("    sec05 → sec06   rotate -0.1°, shift 38×56 px   (27% agree)")
    assert _styles(line, "27% agree") == {"dim"}


def test_hint_lines_reach_the_terminal_dim_and_never_the_log(tmp_path):
    lines: list[str] = []
    journal = RunJournal(terminal=lines.append)
    journal.open(str(tmp_path))
    journal.say("--- Joins ---")
    journal.hint("sure: joins drawn as one microtubule.")
    journal.close()
    assert lines == [
        "--- Joins ---",
        HINT_PREFIX + "sure: joins drawn as one microtubule.",
    ]
    log = (tmp_path / "stitch_log.txt").read_text(encoding="utf-8")
    assert "sure: joins drawn" not in log and HINT_PREFIX not in log
    console = _console()
    cli._PrettyLog(console)(lines[1])
    shown = _shown(console)
    assert "~" not in shown and "sure: joins drawn" in shown
    assert "\x1b[2m" in shown  # dim


def test_hint_lines_show_with_dev_too():
    lines: list[str] = []
    RunJournal(terminal=lines.append, dev=True).hint("x")
    assert lines == [HINT_PREFIX + "x"]


def _verdict(to_check=(), checked=()):
    return {
        "headline": "1 of 2 cuts joined." if to_check else "All 2 cuts joined.",
        "sub": "1 thing to check." if to_check else "Nothing to check.",
        "to_check": list(to_check),
        "checked": list(checked),
    }


_NOT_PLACED = {
    "what": "sec01 → sec02: the section could not be placed",
    "where": "Its position is a guess. Look at this seam.",
    "table": None,
    "why": "Its microtubules stay separate in the graph.",
    "warning": False,
}
_FILL = {"bold": "Image fill", "rest": " used at 1 of 2 cuts."}


def _panel_text(written, width=100) -> str:
    console = Console(record=True, width=width)
    cli._result_panel(console, written)
    return console.export_text()


def test_the_result_panel_lists_what_to_check():
    written = {"verdict": _verdict([_NOT_PLACED], [_FILL]), "page": "out/stitch_report.html"}
    panel = cli._result_view(written)
    assert panel.border_style == "yellow" and "Result" in str(panel.title)
    text = " ".join(_panel_text(written).replace("│", " ").split())
    assert "1 of 2 cuts joined. 1 thing to check." in text
    assert "! sec01 → sec02: the section could not be placed Its position is a guess." in text
    assert "· Image fill used at 1 of 2 cuts." in text
    assert "Details: out/stitch_report.html" in text
    assert "stay separate" not in text  # the why is the page's


def test_a_to_check_item_with_a_table_points_to_the_page():
    item = {
        **_NOT_PLACED,
        "what": "2 joins across a skipped section show no microtubule in the image",
        "where": "Marked RefineJoin 3 in the graph. Look at them in Amira:",
        "table": {"head": ["Join"], "rows": [["a"], ["b"]], "num": [False]},
    }
    shown = _panel_text({"verdict": _verdict([item]), "page": "p.html"})
    text = " ".join(shown.replace("│", " ").split())
    assert "Look at them in Amira; the list is in the report page." in text


def test_the_result_panel_is_green_with_nothing_to_check():
    panel = cli._result_view({"verdict": _verdict(), "page": "p.html"})
    assert panel.border_style == "green"


def test_no_result_panel_without_a_verdict():
    assert cli._result_view({"page": "p.html"}) is None
    assert _panel_text({"page": "p.html"}) == ""


# --- the image poses' lines and the explanations (pandorica.stitch.cli) -------------------- #


def _pose(flagged=False, trans_ok=True):
    return {
        "label": "sec01->sec02",
        "shift": (38, -56),
        "rot": -0.1,
        "agree": 0.27,
        "flagged": flagged,
        "trans_ok": trans_ok,
    }


def test_a_pose_line_has_no_mark_unless_unsure():
    assert _pose_line(_pose()) == (
        "    sec01 → sec02   rotate -0.1°, shift 38×56 px   (27% agree)",
        False,
    )


@pytest.mark.parametrize(
    "flagged, trans_ok, why",
    [
        (True, True, "unsure"),
        (False, False, "too few image patches agreed"),
        (True, False, "unsure; too few image patches agreed"),
    ],
)
def test_an_unsure_pose_is_marked_and_says_why(flagged, trans_ok, why):
    line, marked = _pose_line(_pose(flagged, trans_ok))
    assert marked and line.startswith("  ! sec01 → sec02")
    assert line.endswith(f"   {why}; look at this seam")


def test_the_explanations_name_what_the_cut_lines_say():
    said = " ".join(_HINTS["cuts"])
    assert "sure: joins drawn as one microtubule; they alone align the sections." in said
    assert "possible: joins that may be right, labelled in the graph and used for nothing." in said
    for word in ("✗ not placed", "! few sure joins"):
        assert word in said
    assert "agree: the share of image patches that fit it" in " ".join(_HINTS["image-only"])


def test_a_wrapped_explanation_never_starts_a_line_with_percent():
    for width in range(60, 101):
        console = _console(width=width)
        pretty = cli._PrettyLog(console)
        for lines in _HINTS.values():
            for line in lines:
                pretty(HINT_PREFIX + line)
        shown = re.sub(r"\x1b\[[0-9;]*m", "", _shown(console))
        assert not any(line.strip().startswith("%") for line in shown.splitlines()), width


def test_a_windows_console_gets_the_real_lines_in_plain_characters():
    console = _console(encoding="cp1252")  # a Windows console: no ✓, ✗ or →
    pretty = cli._PrettyLog(console)
    pretty("  ✓ sec01 → sec02   joined · 76 sure, 3 possible")
    pretty("  ✗ sec02 → sec03   not placed · its position is a guess")
    pretty("    sec01 → sec02   rotate -0.1°, shift 38×56 px   (27% agree)")
    pretty("  done sec01 → sec02  (1/2)")
    shown = re.sub(r"\x1b\[[0-9;]*m", "", _shown(console))  # without the colours
    assert "  ok sec01 -> sec02   joined · 76 sure, 3 possible" in shown
    assert "  x sec02 -> sec03   not placed · its position is a guess" in shown
    assert "  done sec01 -> sec02  (1/2)" in shown


def test_brackets_in_a_warning_or_a_heading_print_as_they_are():
    console = _console()
    pretty = cli._PrettyLog(console)
    pretty("--- Loaded 2 sections ([a], [/tmp]) ---")
    pretty("! sec02 could not be read: [/tmp] [data] missing")
    pretty("  next line")
    shown = re.sub(r"\x1b\[[0-9;]*m", "", _shown(console))
    assert "[a], [/tmp]" in shown and "[/tmp] [data] missing" in shown


def test_the_result_panel_on_a_windows_console_spells_the_arrow():
    console = _console(encoding="cp1252")
    cli._result_panel(console, {"verdict": _verdict([_NOT_PLACED], [_FILL]), "page": "p.html"})
    assert "sec01 -> sec02: the section could not be placed" in re.sub(
        r"\x1b\[[0-9;]*m", "", _shown(console)
    )
