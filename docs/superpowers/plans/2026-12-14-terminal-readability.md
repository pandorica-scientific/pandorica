# Terminal readability (option B) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the `pandorica stitch` terminal output readable for a first-time user: colours by threshold, a mark per cut line, one explanation line per heading, and a Result panel with the report page's verdict.

**Architecture:** The stitcher (`pandorica/stitch/cli.py`) keeps emitting plain text lines through its `RunJournal`; terminal-only lines are added (explanations through a new `RunJournal.hint`, marks in the existing terminal-only cut lines). The terminal printer `_PrettyLog` (`pandorica/cli.py`) styles them. The verdict is returned by `run_stitch` as `written["verdict"]` and drawn by the CLI as a panel. `stitch_log.txt` does not change.

**Tech Stack:** Python 3.11+, rich, click, pytest.

**Spec:** `docs/superpowers/specs/2026-12-14-terminal-readability-design.md`

## Global Constraints

- Terminal only: `stitch_log.txt` (times removed), the record, the page and the outputs stay the same.
- Matched %: `green` from 50, `yellow` 30–49, `bold red` under 30; 30 % is `CutSettings.qc_min_match_fraction` (0.3).
- Agree % is dim; never a verdict colour.
- Marks: `✓` green, `!` yellow, `✗` red; if the console cannot encode them: `ok`, `!`, `x`.
- Explanation lines: the exact words of the spec's table.
- Words on cut lines: "joined" / "not joined".

## Review Focus

- `--dev`: the explanation lines and the Result panel still make sense next to the full lines.
- Image-only runs (no graphs): pose lines get marks; there is no Joints block.
- Graph-only runs (no volumes): the MT pose solve heading; no image poses.
- A run with one section (no cuts): no Result items, no crash.
- A Python caller with `log=print`: plain text, readable, no rich markup.

---

### Task 1: The printer: explanation lines, marks, thresholds

**Files:** Modify `pandorica/stitch/report/journal.py` (add `HINT_PREFIX = "  ~ "`, `RunJournal.hint(msg)`: terminal only, with or without `--dev`), `pandorica/cli.py` (`_PrettyLog`). Test: `tests/test_terminal_view.py` (new).

**Interfaces — Produces:** `journal.HINT_PREFIX`; `RunJournal.hint(msg) -> None`; in `pandorica/cli.py`: `MATCH_GATE = 30`, `MATCH_GOOD = 50`, `_matched_style(pct: int) -> str`, `_PrettyLog._style_line(line: str) -> Text`, `_marks_ok(console) -> bool`.

- [ ] Tests first: `test_matched_colours_at_the_thresholds` (29 → bold red, 30 → yellow, 49 → yellow, 50 → green); `test_the_gate_is_the_stitchers` (`MATCH_GATE / 100 == CutSettings().qc_min_match_fraction`); `test_a_cut_line_gets_its_mark_and_matched_colour`; `test_agree_is_dim`; `test_hint_lines_reach_the_terminal_dim_and_never_the_log`; `test_marks_fall_back_without_unicode` (console on an ASCII file: `✓`→`ok`, `✗`→`x`).
- [ ] Run: fail. Implement. Run: pass.

### Task 2: The stitcher: explanations and marks

**Files:** Modify `pandorica/stitch/cli.py` (`_coarse_clean`, `_joint_status`, the headings listed in the spec). Test: `tests/test_report_run.py`.

**Consumes:** `journal.hint`. Cut lines: `"  {mark} {label}   {joined|not joined} · {pct}% matched"` + `" · {note}"` per note; pose lines: `"  {mark or space} {label}   {bits}   ({agree}% agree)"` + `"   {note}"` when unsure.

- [ ] Tests first: `test_every_cut_line_has_a_mark_and_says_joined` (graph-only stack: `✓` lines, "joined · NN% matched"); `test_the_headings_get_their_explanation_once` (the Joints hint follows its heading); `test_the_log_has_no_terminal_only_lines` (no `HINT_PREFIX`, no marks in `stitch_log.txt`).
- [ ] Run: fail. Implement. Run: pass.

### Task 3: The Result panel

**Files:** Modify `pandorica/stitch/report/view.py` (public `verdict(journal, record)`), `pandorica/stitch/cli.py` (`written["verdict"]` set last, after the bundle is finished), `pandorica/cli.py` (`_result_panel(console, written)`, called after `pretty.close()` and before the upload row and the done panel). Test: `tests/test_terminal_view.py`, `tests/test_report_run.py`.

- [ ] Tests first: `test_the_run_returns_the_page_s_verdict` (equals `view.verdict(...)`'s headline; not in the log's Outputs block); `test_the_result_panel_lists_what_to_check` (yellow border, `!` items, "Details:" with the page); `test_the_result_panel_is_green_with_nothing_to_check`; `test_no_result_panel_without_a_verdict`.
- [ ] Run: fail. Implement. Run: pass.

### Task 4: Check and document

- [ ] The curated stack before and after: `stitch_log.txt` without times the same (apart from the dates and durations); outputs the same bytes; look at the terminal (curated, FemalePN, Monopoles through a recorded run).
- [ ] Docs: `docs/stitch-workflow.html` terminal sample, `docs/stitch-map.html` terminal lines, CHANGELOG 1.15.0 (🔧 terminal), and the terms change (technical use, no law clause).
- [ ] Full suite, flake8, black, ruff.
