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
from pandorica.stitch.pipeline.core import CutSettings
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
    "pct, style", [(0, "bold red"), (29, "bold red"), (30, "yellow"), (49, "yellow"), (50, "green")]
)
def test_matched_colours_at_the_thresholds(pct, style):
    assert cli._matched_style(pct) == style


def test_the_gate_is_the_stitchers():
    assert CutSettings().qc_min_match_fraction == cli.MATCH_GATE / 100


def test_a_cut_line_gets_its_mark_and_matched_colour():
    pretty = cli._PrettyLog(_console())
    ok = pretty._style_line("  ✓ sec01 → sec02   joined · 76% matched")
    assert "bold green" in _styles(ok, "✓") and "green" in _styles(ok, "76% matched")
    weak = pretty._style_line("  ! sec02 → sec03   joined · 41% matched · warp left out")
    assert "bold yellow" in _styles(weak, "!") and "yellow" in _styles(weak, "41% matched")
    few = pretty._style_line("  ! sec02 → sec03   joined · 22% matched · few ends joined")
    assert "yellow" in _styles(few, "22% matched")
    lost = pretty._style_line("  ✗ sec03 → sec04   not joined · 12% matched")
    assert "bold red" in _styles(lost, "✗") and "bold red" in _styles(lost, "12% matched")
    assert "bold red" in _styles(lost, "not joined")


def test_agree_is_dim_and_never_a_verdict_colour():
    pretty = cli._PrettyLog(_console())
    line = pretty._style_line("    sec05 → sec06   rotate -0.1°, shift 38×56 px   (27% agree)")
    assert _styles(line, "27% agree") == {"dim"}


def test_hint_lines_reach_the_terminal_dim_and_never_the_log(tmp_path):
    lines: list[str] = []
    journal = RunJournal(terminal=lines.append)
    journal.open(str(tmp_path))
    journal.say("--- Joints ---")
    journal.hint("matched: the share of microtubule ends joined across the cut.")
    journal.close()
    assert lines == [
        "--- Joints ---",
        HINT_PREFIX + "matched: the share of microtubule ends " "joined across the cut.",
    ]
    log = (tmp_path / "stitch_log.txt").read_text(encoding="utf-8")
    assert "matched: the share" not in log and HINT_PREFIX not in log
    console = _console()
    cli._PrettyLog(console)(lines[1])
    shown = _shown(console)
    assert "~" not in shown and "matched: the share" in shown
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


_NOT_JOINED = {
    "what": "sec01 → sec02 was not joined",
    "where": "12% of microtubule ends matched; too few microtubule ends matched.",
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
    written = {"verdict": _verdict([_NOT_JOINED], [_FILL]), "page": "out/stitch_report.html"}
    panel = cli._result_view(written)
    assert panel.border_style == "yellow" and "Result" in str(panel.title)
    text = " ".join(_panel_text(written).replace("│", " ").split())
    assert "1 of 2 cuts joined. 1 thing to check." in text
    assert "! sec01 → sec02 was not joined 12% of microtubule ends matched" in text
    assert "· Image fill used at 1 of 2 cuts." in text
    assert "Details: out/stitch_report.html" in text
    assert "stay separate" not in text  # the why is the page's


def test_a_to_check_item_with_a_table_points_to_the_page():
    item = {
        **_NOT_JOINED,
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


# --- the stitcher's cut and pose lines (pandorica.stitch.cli) ----------------------------- #


def _row(chained=True, warp_ok=True, match=0.76, reasons=""):
    return {
        "interface": "sec01->sec02",
        "match_frac": match,
        "chained": chained,
        "warp_ok": warp_ok,
        "reasons": reasons,
    }


def test_a_joined_cut_is_marked_ok():
    from pandorica.stitch.cli import _cut_line

    assert _cut_line(_row()) == "  ✓ sec01 → sec02   joined · 76% matched"


@pytest.mark.parametrize(
    "kw, note",
    [
        (
            {"rescue": (-131.5, -0.7)},
            "the image rotation (-131.5°) was wrong; the microtubules set -0.7°",
        ),
        (
            {"rescue": (0.4, 0.4), "rescue_shift_um": 2.3},
            "the image shift was wrong; the microtubules moved it 2.3 µm",
        ),
        (
            {"rescue": (-131.5, -0.7), "rescue_shift_um": 1.1},
            "the image pose (-131.5°) was wrong; the microtubules set -0.7° and moved the shift "
            "1.1 µm",
        ),
        ({"refused": 1}, "crossing guard refused 1 join"),
        ({"refused": 2}, "crossing guard refused 2 joins"),
    ],
)
def test_a_cut_the_run_changed_is_marked_warn(kw, note):
    from pandorica.stitch.cli import _cut_line

    assert _cut_line(_row(), **kw) == f"  ! sec01 → sec02   joined · 76% matched · {note}"


@pytest.mark.parametrize("n, joins", [(1, "1 join"), (4, "4 joins")])
def test_a_softened_warp_is_marked_warn(n, joins):
    from pandorica.stitch.cli import _cut_line

    assert _cut_line({**_row(), "warp_softened": n}) == (
        f"  ! sec01 → sec02   joined · 76% matched · warp follows {joins} less closely "
        "(too twisty there)"
    )


def test_a_warp_left_out_is_marked_warn():
    from pandorica.stitch.cli import _cut_line

    line = _cut_line(_row(warp_ok=False))
    assert line.startswith("  ! sec01 → sec02   joined · 76% matched · warp left out (too twisty)")


def test_an_unsure_rotation_the_microtubules_confirmed_stays_ok():
    from pandorica.stitch.cli import _cut_line

    line = _cut_line(_row(), rotation_unsure=True, stretch_dropped=True)
    assert line == (
        "  ✓ sec01 → sec02   joined · 76% matched · rotation unsure; the microtubule match "
        "confirmed it · image stretch dropped"
    )


def test_a_cut_with_few_ends_joined_is_marked_and_says_what_was_kept():
    from pandorica.stitch.cli import _cut_line

    line = _cut_line({**_row(), "match_frac": 0.22, "weak": True, "joins": 64, "joins_before": 145})
    assert line == (
        "  ! sec01 → sec02   joined · 22% matched · few ends joined: the 64 surest of 145 joins "
        "kept, check them"
    )


def test_a_refitted_placement_is_named_and_stays_ok():
    from pandorica.stitch.cli import _cut_line

    line = _cut_line(_row(), refitted=True)
    assert line.lstrip().startswith("✓") and "placement refitted from its own joins" in line


def test_a_warp_the_image_check_refused_is_named():
    from pandorica.stitch.cli import _cut_line

    check = {"pose": 0.081, "warp": 0.055, "noise": 0.004, "kept": False}
    line = _cut_line({**_row(warp_ok=False), "warp_check": check})
    assert line == (
        "  ! sec01 → sec02   joined · 76% matched · warp left out (the faces agree better "
        "without it); the volume keeps the rotation and shift"
    )
    kept = {**check, "kept": True}
    assert _cut_line({**_row(), "warp_check": kept}) == "  ✓ sec01 → sec02   joined · 76% matched"


def test_a_cut_not_joined_never_says_confirmed():
    from pandorica.stitch.cli import _cut_line

    line = _cut_line(
        _row(chained=False, match=0.12, reasons="low match fraction (0.12 < 0.3)"),
        rotation_unsure=True,
    )
    assert line == (
        "  ✗ sec01 → sec02   not joined · 12% matched · low match fraction (0.12 < 0.3) · the "
        "rotation was unsure too"
    )
    assert "confirmed" not in line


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
    from pandorica.stitch.cli import _pose_line

    assert _pose_line(_pose(), use_mt=True) == (
        "    sec01 → sec02   rotate -0.1°, shift 38×56 px   (27% agree)",
        False,
    )


@pytest.mark.parametrize(
    "flagged, trans_ok, use_mt, note",
    [
        (True, True, True, "unsure; the microtubules check it next"),
        (False, False, True, "too few image patches agreed; the microtubules check it next"),
        (True, False, True, "unsure; too few image patches agreed; the microtubules check it next"),
        (True, True, False, "unsure; look at this seam"),
    ],
)
def test_an_unsure_pose_is_marked_and_says_why(flagged, trans_ok, use_mt, note):
    from pandorica.stitch.cli import _pose_line

    line, marked = _pose_line(_pose(flagged, trans_ok), use_mt=use_mt)
    assert marked and line.startswith("  ! sec01 → sec02") and line.endswith(f"   {note}")


def test_the_explanations_are_the_design_s_words():
    from pandorica.stitch.cli import _HINTS

    assert " ".join(_HINTS["image-poses"]) == (
        "A first guess of each cut's rotation and shift, from the images. agree: the share of "
        "image patches that fit it; 20–90% is usual. The microtubules check the guess next."
    )
    assert _HINTS["joints"] == (
        "matched: the share of microtubule ends joined across the cut; 60–90% is usual; under "
        "30% only the surest joins are kept; under 10%, or with too few sure joins, the cut is not "
        "joined.",
    )


def test_a_wrapped_explanation_never_starts_a_line_with_percent():
    from pandorica.stitch.cli import _HINTS

    for width in range(60, 101):
        console = _console(width=width)
        pretty = cli._PrettyLog(console)
        for key in ("joints", "image-poses"):
            for line in _HINTS[key]:
                pretty(HINT_PREFIX + line)
        shown = re.sub(r"\x1b\[[0-9;]*m", "", _shown(console))
        assert not any(line.strip().startswith("%") for line in shown.splitlines()), width


def test_a_windows_console_gets_the_real_lines_in_plain_characters():
    console = _console(encoding="cp1252")  # a Windows console: no ✓, ✗ or →
    pretty = cli._PrettyLog(console)
    pretty("  ✓ sec01 → sec02   joined · 76% matched")
    pretty("  ✗ sec02 → sec03   not joined · 12% matched")
    pretty("    sec01 → sec02   rotate -0.1°, shift 38×56 px   (27% agree)")
    pretty("  aligned sec01 → sec02  (1/2)")
    shown = re.sub(r"\x1b\[[0-9;]*m", "", _shown(console))  # without the colours
    assert "  ok sec01 -> sec02   joined · 76% matched" in shown
    assert "  x sec02 -> sec03   not joined · 12% matched" in shown
    assert "  aligned sec01 -> sec02  (1/2)" in shown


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
    cli._result_panel(console, {"verdict": _verdict([_NOT_JOINED], [_FILL]), "page": "p.html"})
    assert "sec01 -> sec02 was not joined" in re.sub(r"\x1b\[[0-9;]*m", "", _shown(console))
