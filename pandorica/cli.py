# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Pandorica's command-line interface.

A ``pandorica`` console script with the subcommands ``pandorica stitch``, ``pandorica score``
(a stitch against a curated ground truth), ``pandorica replay`` (a case bundle rerun from the
bundle alone), ``pandorica bench`` (every bundle of a folder replayed) and ``pandorica truth``
(the seam inspector's marks on a bundle turned into a truth file). Flags for ``stitch`` are
derived at import time from
:func:`pandorica.stitch.cli.run_stitch` — adding/renaming a parameter in
``run_stitch`` automatically updates the CLI without code changes here.

Rich rendering lives **only in this module**. :func:`pandorica.stitch.cli
.run_stitch` stays library-pure and defaults to ``log=print``, so scripts that
call it get plain output. The rich panel + styled log callback are wired up by
this CLI alone.
"""

from __future__ import annotations

import inspect
import re
import types
import typing
import warnings
from contextlib import suppress
from datetime import datetime
from pathlib import Path

import click
from docstring_parser import parse as _parse_docstring
from rich.console import Console, Group
from rich.padding import Padding
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from pandorica._version import version as _VERSION
from pandorica.stitch.report.journal import HINT_PREFIX

warnings.simplefilter("ignore", UserWarning)


# ---------------------------------------------------------------------------
# Stream-based pretty log
# ---------------------------------------------------------------------------


_SECTION_RE = re.compile(r"^---\s+(.*?)\s+---\s*$")
_WARNING_LINE = "!"

# Matched % on a cut line: under the stitcher's join gate (``CutSettings.qc_min_match_fraction``)
# a cut is not joined, or joined by its surest joins only; from MATCH_GOOD on it is as the test
# stacks' joined cuts (60-90 %).
MATCH_GATE = 30
MATCH_GOOD = 50
# The mark that starts a cut or pose line, its style, and what a console without it prints.
_MARKS = {"✓": ("bold green", "ok"), "!": ("bold yellow", "!"), "✗": ("bold red", "x")}
_MARK_RE = re.compile(r"^  ([✓!✗]) ")
_MATCHED_RE = re.compile(r"(\d+)% matched")
_AGREE_RE = re.compile(r"\d+% agree")
_NOT_JOINED_RE = re.compile(r"\bnot joined\b")


def _matched_style(pct: int) -> str:
    """The colour of a cut's matched %: red under the join gate, yellow below MATCH_GOOD."""
    if pct < MATCH_GATE:
        return "bold red"
    if pct < MATCH_GOOD:
        return "yellow"
    return "green"


# What a console without them prints for the characters a Windows code page lacks.
_PLAIN = {"✓": "ok", "✗": "x", "→": "->"}


def _marks_ok(console: Console) -> bool:
    """Whether the console can print the marks ✓ and ✗ and the arrow → (a Windows code page
    cannot)."""
    try:
        "".join(_PLAIN).encode(console.encoding or "utf-8")
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def _plain(text: str) -> str:
    """``text`` with ✓, ✗ and → spelled ``ok``, ``x`` and ``->``."""
    for char, plain in _PLAIN.items():
        text = text.replace(char, plain)
    return text


class _PrettyLog:
    """Stream the report lines emitted by ``run_stitch`` and render them with rich.

    ``run_stitch`` writes a structured text report one line at a time via its
    ``log`` callable. We classify each line on the fly:

    * ``--- foo ---`` headers become :class:`rich.rule.Rule` dividers.
    * ``! ...`` lines (the run's warnings and the image-only warning block)
      collect into one yellow warning panel.
    * ``ok`` / ``FAIL`` / ``accepted`` tokens get green / red highlighting.
    * A cut or pose line's mark (``✓`` / ``!`` / ``✗``) is green / yellow / red, its matched %
      coloured by :func:`_matched_style`, its agree % dim (agree alone says nothing of right or
      wrong). Without the marks in the console's encoding they print ``ok`` / ``!`` / ``x``.
    * Lines starting with :data:`HINT_PREFIX` (what a block's numbers mean) are shown dim.
    * Any line whose first non-space character is ``#`` is **dropped** from
      the terminal — that's the banner/citation block, which the CLI already
      replaced with its own rich panel. The plain-text version still lands
      in ``stitch_log.txt``, which ``run_stitch`` writes as the run goes,
      whatever the log callback does.
    """

    def __init__(self, console: Console) -> None:
        self.console = console
        self._warn_buf: list[str] = []
        self._plain_marks = not _marks_ok(console)
        self._blank = True  # the last line shown was empty, or nothing is shown yet

    # ----- internal helpers ------------------------------------------------

    def _flush_warn(self) -> None:
        if not self._warn_buf:
            return
        text = "\n".join(self._warn_buf).strip()
        if self._plain_marks:
            text = _plain(text)
        # Text, never markup: a warning can name a path such as [/tmp].
        self.console.print(Panel(Text(text), title="warning", border_style="yellow", expand=False))
        self._warn_buf = []
        self._blank = False

    def _style_status_tokens(self, line: str) -> Text:
        """Style ``ok`` / ``FAIL`` / ``True``/``False`` tokens inline."""
        styled = Text(line)
        for token, style in (
            ("FAIL", "bold red"),
            ("ok", "green"),
            ("accepted", "green"),
            ("rejected", "bold red"),
        ):
            for m in re.finditer(rf"\b{re.escape(token)}\b", line):
                styled.stylize(style, m.start(), m.end())
        return styled

    def _style_line(self, line: str) -> Text:
        """A report line with its mark, matched %, agree % and status words styled."""
        mark = _MARK_RE.match(line)
        if self._plain_marks:
            line = _plain(line)
        styled = self._style_status_tokens(line)
        if mark:
            style, plain = _MARKS[mark.group(1)]
            styled.stylize(style, 2, 2 + (len(plain) if self._plain_marks else 1))
        for m in _MATCHED_RE.finditer(line):
            style = _matched_style(int(m.group(1)))
            if style == "bold red" and not _NOT_JOINED_RE.search(line):
                style = "yellow"  # few ends joined, but joined
            styled.stylize(style, m.start(), m.end())
        for m in _AGREE_RE.finditer(line):
            styled.stylize("dim", m.start(), m.end())
        for m in _NOT_JOINED_RE.finditer(line):
            styled.stylize("bold red", m.start(), m.end())
        return styled

    # ----- callback --------------------------------------------------------

    def __call__(self, line: str) -> None:
        # Banner / citation block from run_stitch: every line in it starts
        # with ``#`` (border, title, BibTeX entry, upstream-citation list).
        # Drop them all — the CLI showed its own rich panel before
        # run_stitch was invoked; the full text remains in stitch_log.txt.
        if line.lstrip().startswith("#"):
            return

        # ``!`` warning block from the image-only branch: buffer until the
        # block ends (next non-``!`` line), then emit as one yellow panel.
        if line.startswith(_WARNING_LINE):
            stripped = line.lstrip("!").lstrip()
            if stripped:
                self._warn_buf.append(stripped)
            return
        if self._warn_buf:
            self._flush_warn()

        # Section dividers (``--- foo ---``) → rich.rule.
        m = _SECTION_RE.match(line)
        if m:
            title = _plain(m.group(1)) if self._plain_marks else m.group(1)
            if not self._blank:  # every heading has an empty line above it
                self.console.print()
            self.console.print(Rule(Text(title), style="cyan"))  # Text: brackets as they are
            self._blank = False
            return

        if line == "":
            self.console.print()
            self._blank = True
            return
        self._blank = False

        if line.startswith(HINT_PREFIX):
            # Wrapped lines keep the indent.
            hint = line[len(HINT_PREFIX) :]
            hint = Text(_plain(hint) if self._plain_marks else hint, style="dim")
            self.console.print(Padding(hint, (0, 0, 0, 2), expand=False))
            return

        self.console.print(self._style_line(line))

    # ----- lifecycle -------------------------------------------------------

    def close(self) -> None:
        """Flush any pending warning panel."""
        self._flush_warn()


# ---------------------------------------------------------------------------
# Startup / summary panels
# ---------------------------------------------------------------------------


def _startup_panel(console: Console, input_dir: str, output_dir: str | None) -> None:
    out = output_dir or f"{input_dir.rstrip('/')}/stitched_output"
    body = Text()
    body.append("pandorica ", style="bold")
    body.append(f"v{_VERSION}", style="cyan")
    body.append("  ·  serial-section stitcher\n", style="dim")
    body.append(f"started   : {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    body.append(f"input_dir : {input_dir}\n")
    body.append(f"output_dir: {out}")
    console.print(Panel(body, title="PANDORICA", border_style="cyan", expand=False))


def _result_view(written: dict, plain: bool = False) -> Panel | None:
    """The Result panel: the report page's verdict (``written["verdict"]``), each thing to check
    marked ``!`` with where to look, each thing the run checked itself as one dim line, and the
    page's path; ``None`` without a verdict. Yellow when there is something to check. With
    ``plain``, → is spelled ``->`` (a console that cannot print it)."""
    v = written.get("verdict")
    if not v:
        return None
    spell = _plain if plain else str
    head = Text(spell(v["headline"]), style="bold")
    if v.get("sub"):
        head.append(" " + spell(v["sub"]))
    grid = Table.grid(padding=(0, 1))
    grid.add_column(no_wrap=True)
    grid.add_column()
    for item in v.get("to_check", []):
        cell = Text(spell(item["what"]))
        where = item.get("where") or ""
        if item.get("table"):  # the page shows the list; here only where to find it
            where = where.rstrip(" :.") + "; the list is in the report page."
        if where:
            cell.append("\n" + spell(where), style="dim")
        grid.add_row(Text("!", style="bold yellow"), cell)
    for item in v.get("checked", []):
        cell = Text(spell(item["bold"]), style="bold")
        cell.append(spell(item["rest"]), style="dim")
        grid.add_row(Text("·", style="dim"), cell)
    parts = [head]
    if grid.row_count:
        parts += [Text(""), grid]
    if written.get("page"):
        parts += [Text(""), Text(f"Details: {written['page']}")]
    border = "yellow" if v.get("to_check") else "green"
    return Panel(Group(*parts), title="Result", border_style=border, expand=False)


def _result_panel(console: Console, written: dict) -> None:
    panel = _result_view(written, plain=not _marks_ok(console))
    if panel is not None:
        console.print(panel)


def _summary_panel(console: Console, written: dict) -> None:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold")
    table.add_column()
    for k, label in (
        ("volume", "volume"),
        ("graph", "graph"),
        ("removed", "removed"),
        ("page", "report"),
        ("log", "log"),
    ):
        if k in written:
            table.add_row(label, str(written[k]))
    if "bundle" in written:
        table.add_row("bundle", str(written["bundle"]))
        if "bundle_bytes" in written:
            table.add_row("size", _size(written["bundle_bytes"]))
    if "upload" in written:
        table.add_row("upload", str(written["upload"]))
    if "seconds" in written:
        table.add_row("elapsed", f"{written['seconds']:.1f} s")
    console.print(Panel(table, title="done", border_style="green", expand=False))


def _size(nbytes: float) -> str:
    """A bundle's size, as the log's ``--- Case bundle ---`` block gives it."""
    from pandorica.share.session import size_text

    return size_text(nbytes)


def _upload(open_browser: bool) -> str:
    """The ``upload`` row: the form opened in the browser (only on a desktop), or its
    address to open by hand."""
    from pandorica.share import browser, terms

    url = terms.UPLOAD_FORM_URL
    if open_browser and browser.has_desktop() and browser.open_form(url):
        return "the upload form is open in your browser"
    return f"open {url} to upload the bundle"


def _bundle_after_error(console: Console, error: BaseException) -> None:
    """After the error panel: the bundle a failed or stopped run left (``share_bundle`` on
    the error) and the upload row. The browser opens after a failure, not after Ctrl-C (the
    user stopped on purpose)."""
    facts = getattr(error, "share_bundle", None)
    if not isinstance(facts, dict) or not facts.get("path"):
        return
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold")
    table.add_column()
    table.add_row("bundle", str(facts["path"]))
    if facts.get("bytes") is not None:
        table.add_row("size", _size(facts["bytes"]))
    table.add_row("upload", _upload(open_browser=facts.get("status") == "failed"))
    title = f"case bundle, {facts.get('status', 'failed')} run"
    console.print(Panel(table, title=title, border_style="yellow", expand=False))


def _error_panel(console: Console, message: str, title: str = "error") -> None:
    # Plain text, not markup: a path or a note can hold square brackets.
    console.print(Panel(Text(message), title=title, border_style="red", expand=False))


# ---------------------------------------------------------------------------
# stitch subcommand — auto-derived from run_stitch's signature
# ---------------------------------------------------------------------------


def _unwrap_optional(ann):
    """``Optional[T]`` or ``T | None`` → ``T``; pass-through otherwise.

    Before Python 3.14 ``T | None`` is a :class:`types.UnionType`, not a ``typing.Union``.
    """
    if typing.get_origin(ann) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(ann) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return ann


def _is_exposable(p: inspect.Parameter) -> bool:
    if p.annotation is inspect.Parameter.empty:
        return False
    return not (callable(p.default) and not isinstance(p.default, type))


def _help_map(fn) -> dict[str, str]:
    if not fn.__doc__:
        return {}
    parsed = _parse_docstring(inspect.getdoc(fn) or "")
    return {
        p.arg_name: " ".join((p.description or "").split())
        for p in parsed.params
        if (p.description or "").strip()
    }


def _build_stitch_options() -> list[click.Option]:
    from pandorica.stitch.cli import run_stitch

    sig = inspect.signature(run_stitch)
    helps = _help_map(run_stitch)
    options: list[click.Option] = []
    for name, p in sig.parameters.items():
        if not _is_exposable(p):
            continue
        ann = _unwrap_optional(p.annotation)
        has_default = p.default is not inspect.Parameter.empty
        default = p.default if has_default else None
        required = not has_default
        flag = name.replace("_", "-")
        help_text = helps.get(name, "")
        if ann is bool:
            options.append(
                click.Option(
                    [f"--{flag}/--no-{flag}"],
                    default=default,
                    show_default=True,
                    help=help_text,
                )
            )
        else:
            # click only enforces ``required`` when no ``default`` is passed at all;
            # an explicit ``default=None`` silently satisfies it (the callback would
            # then run with None). So omit ``default`` for required params.
            opt_kwargs = {
                "type": ann,
                "required": required,
                "show_default": True,
                "help": help_text,
            }
            if has_default:
                opt_kwargs["default"] = default
            options.append(click.Option([f"--{flag}"], **opt_kwargs))
    return options


def _stitch_short_help() -> str:
    from pandorica.stitch.cli import run_stitch

    d = _parse_docstring(inspect.getdoc(run_stitch) or "")
    return d.short_description or "Stitch serial-section tomograms into one volume + merged graph."


def _stitch_callback(**kwargs) -> None:
    from pandorica.share import terms
    from pandorica.stitch.cli import run_stitch
    from pandorica.stitch.report.journal import RunTerminated

    console = Console(stderr=False, highlight=False)
    pretty = _PrettyLog(console)
    failure: BaseException | None = None
    try:
        if kwargs.get("share"):
            # The terms come before anything else; Ctrl-C here is the aborted panel too.
            if not terms.available():
                console.print(terms.NOT_AVAILABLE, style="yellow", markup=False)
                kwargs["share"] = False
            else:
                try:
                    consent = terms.ask(console)
                except (OSError, ValueError):  # a broken terminal read: no answer
                    console.print(terms.NO_TERMINAL, style="yellow", markup=False)
                    consent = None
                kwargs["share"] = consent is not None
                if consent is not None:
                    kwargs["share_consent"] = consent
        _startup_panel(console, kwargs.get("input_dir", "?"), kwargs.get("output_dir"))
        written = run_stitch(log=pretty, **kwargs)
    except (OSError, ValueError) as e:
        failure = e
        # OSError covers FileNotFoundError (input dir missing) and
        # PermissionError / read-only filesystem on output makedirs;
        # ValueError covers "nothing to stitch" and similar validation.
        pretty.close()
        # A failure inside one cut carries the cut's name as a note ("in sec01->sec02").
        _error_panel(
            console, "\n".join([str(e), *getattr(e, "__notes__", ())]), title="cannot stitch"
        )
        raise SystemExit(1) from None
    except KeyboardInterrupt as e:
        failure = e
        pretty.close()
        _error_panel(console, "interrupted by user", title="aborted")
        raise SystemExit(130) from None
    except RunTerminated as e:
        failure = e
        # SIGTERM (a cluster's time limit, kill): the log and the page say where it stopped.
        pretty.close()
        _error_panel(console, "stopped by the system (SIGTERM)", title="aborted")
        raise SystemExit(143) from None
    except BaseException as e:  # not caught here: Python shows it after the bundle's rows
        failure = e
        pretty.close()
        raise
    finally:
        if failure is not None:  # the bundle the run left, after the error panel
            with suppress(Exception):  # never replaces the run's own error
                _bundle_after_error(console, failure)
    pretty.close()
    _result_panel(console, written)
    if "bundle" in written:
        written["upload"] = _upload(open_browser=True)
    _summary_panel(console, written)


def _build_stitch_command() -> click.Command:
    return click.Command(
        "stitch",
        params=_build_stitch_options(),
        callback=_stitch_callback,
        help=_stitch_short_help(),
        no_args_is_help=True,  # bare ``pandorica stitch`` prints help, not an error
    )


# ---------------------------------------------------------------------------
# Top-level ``pandorica`` group
# ---------------------------------------------------------------------------


@click.group(
    name="pandorica",
    help="Pandorica — serial-section tomogram stitcher and related tools.",
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.version_option(version=_VERSION, prog_name="pandorica")
def main() -> None:
    """Group root; subcommands do the work."""


main.add_command(_build_stitch_command())


@main.command("score", no_args_is_help=True)
@click.argument("output", type=click.Path(exists=True))
@click.argument("truth", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--data",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="Input dataset folder; enables pose errors (truth poses, else <data>/coarse_gt.json).",
)
@click.option("--json", "as_json", is_flag=True, help="Print the full result as JSON.")
def _score_command(output: str, truth: str, data: str | None, as_json: bool) -> None:
    """Score a stitch against a curated ground truth.

    OUTPUT is the stitch output folder (or its stitch_record.json). TRUTH is a truth
    JSON or an Amira SerialSectionStack .am file.
    """
    import json
    import os

    from pandorica.stitch import score as sc

    try:
        record = sc.load_record(output)
    except FileNotFoundError:
        _error_panel(
            Console(),
            f"no stitch_record.json in {output}: it is written by pandorica 1.8.0 and later",
            title="cannot score",
        )
        raise SystemExit(1) from None
    try:
        gt = sc.load_truth(truth)
        dataset = None
        # The options the stitch loaded the stack with (records from 1.12.0 on).
        opts = {k: v for k, v in (record.get("load_options") or {}).items() if v is not None}
        if "imod_objects" in opts:
            opts["imod_objects"] = tuple(opts["imod_objects"])
        if data is not None:
            from pandorica.stitch.dataset import load_dataset

            dataset = load_dataset(data, **opts)
            coarse_gt = os.path.join(data, "coarse_gt.json")
            if not gt.poses and os.path.isfile(coarse_gt):
                with open(coarse_gt) as f:
                    gt.poses = json.load(f)
        result = sc.score(record, gt, dataset)
    except (OSError, ValueError, KeyError) as e:  # AmiraFormatError is a ValueError
        _error_panel(Console(), f"{type(e).__name__}: {e}", title="cannot score")
        raise SystemExit(1) from None
    if as_json:
        if data is not None:
            result["load_options"] = record.get("load_options")
        click.echo(json.dumps(result, indent=1))
        return

    console = Console(highlight=False)
    if data is not None and opts:
        named = {"pixel_size": "--pixel-size", "force_pixel_size": "--force-pixel-size"}
        bits = [f"{named[k]} {v:g} Å" for k, v in opts.items() if k in named]
        if "imod_objects" in opts:
            bits.append("--imod-objects " + ",".join(str(o) for o in opts["imod_objects"]))
        console.print(f"data reloaded with {', '.join(bits)}")
    console.print(
        f"[bold]joins[/bold]  {result['predicted']} predicted · {result['truth']} in the truth · "
        f"{result['correct']} correct · {result['wrong_partner']} wrong partner · "
        f"{result['unmatched_end']} unmatched end · {result['ignored']} ignored piece · "
        f"{result['no_evidence']} no evidence · {result['missed']} missed"
        + (f" · {result['unsure']} unsure (not scored)" if result["unsure"] else "")
    )
    console.print(
        f"[bold]recall[/bold] {result['recall']:.3f}  [bold]precision[/bold] "
        f"{result['precision']:.3f}  [bold]F1[/bold] {result['f1']:.3f}"
    )
    # Every interface of the record, with or without joins (an unchained one still has a pose).
    labels = [it["label"] for it in record["interfaces"]]
    rows = {r["interface"]: r for r in result["interfaces"]}
    table = Table(box=None, pad_edge=False)
    for col in ("interface", "predicted", "correct", "truth", "pose RMS (Å)"):
        table.add_column(col, justify="left" if col == "interface" else "right")
    for k in sorted(set(range(len(labels))) | set(rows)):
        row = rows.get(k, {"predicted": 0, "correct": 0, "truth": 0})
        label = labels[k] if k < len(labels) else str(k)
        rms = result["pose_rms_A"].get(label)
        table.add_row(
            label,
            str(row["predicted"]),
            str(row["correct"]),
            str(row["truth"]),
            "" if rms is None else f"{rms:,.0f}",
        )
    console.print(table)


@main.command("replay", no_args_is_help=True)
@click.argument("bundle", type=click.Path(exists=True, dir_okay=False))
@click.argument("output", type=click.Path(file_okay=False))
@click.option("--json", "as_json", is_flag=True, help="Print the comparison as JSON.")
def _replay_command(bundle: str, output: str, as_json: bool) -> None:
    """Rerun a case bundle and check it gives the same graphs and record.

    BUNDLE is a case bundle (pandorica_case_*.zip, made by pandorica stitch --share). OUTPUT is
    the folder the replay writes to; it gets the graphs, the record, the log, the report page and
    replay_check.txt, which says what differs from the bundle's own run, cut by cut. No volume
    is written. Its input files are extracted to OUTPUT/.bundle_inputs, which is emptied first.
    """
    import json
    import zipfile

    from pandorica.share.replay import replay
    from pandorica.stitch.report.journal import RunTerminated

    console = Console(highlight=False)
    # With --json the run's lines are not shown: the output is the comparison alone.
    pretty = None if as_json else _PrettyLog(console)

    def _quiet(line: str) -> None:
        pass

    try:
        try:
            result = replay(bundle, output, log=_quiet if pretty is None else pretty)
        finally:
            if pretty is not None:
                pretty.close()
    except (
        LookupError,
        ArithmeticError,
        OSError,
        ValueError,
        zipfile.BadZipFile,
        TypeError,
    ) as e:
        # LookupError: the run needed what the bundle does not hold (MissingBundleData), or a
        # value of it points nowhere; ValueError: not a well-formed bundle, or the stitch
        # refused it; OSError: a file could not be read; BadZipFile: not a ZIP file, or a
        # damaged one; TypeError, ArithmeticError: a value of the bundle the run cannot use
        # (the bundle is a stranger's file, read as untrusted).
        message = "\n".join([f"{type(e).__name__}: {e}", *getattr(e, "__notes__", ())])
        _error_panel(console, message, title="cannot replay")
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        _error_panel(console, "interrupted by user", title="aborted")
        raise SystemExit(130) from None
    except RunTerminated:
        _error_panel(console, "stopped by the system (SIGTERM)", title="aborted")
        raise SystemExit(143) from None
    comparison = result["comparison"]
    if as_json:
        click.echo(json.dumps(comparison.to_dict(), indent=1))
        return
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold")
    table.add_column()
    table.add_row("verdict", Text(comparison.verdict))
    table.add_row("check", Text(str(result["check"])))
    for key, label in (("page", "report"), ("log", "log")):
        if key in result:
            table.add_row(label, Text(str(result[key])))
    style = "green" if comparison.same else "yellow"
    console.print(Panel(table, title="replay", border_style=style, expand=False))


@main.command("bench", no_args_is_help=True)
@click.argument("folder", type=click.Path(exists=True, file_okay=False))
@click.option(
    "--out",
    type=click.Path(file_okay=False),
    default=None,
    help="Where the replays go (default FOLDER/bench_<version>_<date>_<time>).",
)
@click.option(
    "--against",
    type=click.Path(exists=True),
    default=None,
    help="An earlier bench (its folder or bench.json): its results are the 'before' columns.",
)
@click.option("--json", "as_json", is_flag=True, help="Print the full result as JSON.")
def _bench_command(folder: str, out: str | None, against: str | None, as_json: bool) -> None:
    """Replay every case bundle in FOLDER with this version and report what changed.

    Each *.zip is rerun; per cut the table gives the joins before and now, those added and
    removed, and, when <bundle>.truth.json lies next to a bundle, recall, precision and F1
    before and now. A bundle that lacks data is reported and the bench goes on. Results are
    written to bench.json in the output folder.
    """
    import json

    from pandorica.share.bench import bench, list_bundles
    from pandorica.stitch.report.journal import RunTerminated

    console = Console(highlight=False)
    if not list_bundles(folder):
        _error_panel(console, f"no case bundles (*.zip) in {folder}", title="cannot bench")
        raise SystemExit(1)

    def say(line: str) -> None:
        if not as_json:
            console.print(Text(line))

    try:
        result = bench(folder, out=out, against=against, log=say)
    except (OSError, ValueError, TypeError) as e:
        _error_panel(console, f"{type(e).__name__}: {e}", title="cannot bench")
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        _error_panel(console, "interrupted by user", title="aborted")
        raise SystemExit(130) from None
    except RunTerminated:
        _error_panel(console, "stopped by the system (SIGTERM)", title="aborted")
        raise SystemExit(143) from None
    if as_json:
        click.echo(json.dumps(result, indent=1))
        return
    _print_bench(console, result)


@main.command("truth", no_args_is_help=True)
@click.argument("marks", type=click.Path(exists=True, dir_okay=False))
@click.argument("bundle", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--out",
    type=click.Path(dir_okay=False),
    default=None,
    help="The truth file to write (default <bundle stem>.truth.json next to the bundle, "
    "where pandorica bench finds it).",
)
@click.option("--force", is_flag=True, help="Replace the truth file if it exists.")
def _truth_command(marks: str, bundle: str, out: str | None, force: bool) -> None:
    """Turn the seam inspector's marks on a case bundle into a truth file.

    MARKS is the marks file the seam inspector wrote while the bundle's stitched graph was
    reviewed. BUNDLE is that case bundle (pandorica_case_*.zip). The truth file lists each join
    marked across a seam and each end marked as a real end, named as pandorica score and
    pandorica bench read them; marks inside one section, not traced or unsure, and marks it
    cannot use (with the reason), are listed under "review". An existing truth file is replaced
    only with --force.
    """
    import zipfile

    from pandorica.share.truth import marks_to_truth, truth_path

    console = Console(highlight=False)
    path = Path(out) if out is not None else truth_path(bundle)
    replacing = path.exists()
    try:
        truth = marks_to_truth(marks, bundle, out=out, force=force)
    except (
        LookupError,
        ArithmeticError,
        OSError,
        ValueError,
        TypeError,
        zipfile.BadZipFile,
    ) as e:
        # LookupError: the bundle lacks an entry (MissingBundleData) or holds a malformed one;
        # OSError: a file could not be read or written, or the truth file exists; ValueError:
        # marks made on another graph, or a file that is not what it should be; BadZipFile:
        # not a ZIP file, or a damaged one; ArithmeticError, TypeError: a value they cannot
        # be used with. The bundle and the marks are read as untrusted.
        _error_panel(console, f"{type(e).__name__}: {e}", title="cannot make the truth file")
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        _error_panel(console, "interrupted by user", title="aborted")
        raise SystemExit(130) from None

    def count(n: int, word: str) -> str:
        return f"{n} {word}{'' if n == 1 else 's'}"

    r = truth["review"]
    console.print(
        Text(f"truth file: {path}" + (" (replaced the file that was there)" if replacing else ""))
    )
    found = [count(len(truth["joins"]), "join"), count(len(truth["unmatched_ends"]), "real end")]
    console.print(Text(f"  {', '.join(found)}"))
    console.print(
        Text(
            f"  review: {len(r['same_section'])} inside one section, {len(r['not_traced'])} not "
            f"traced, {len(r['unsure'])} unsure, {len(r['skipped'])} skipped"
        )
    )
    for s in r["skipped"]:
        console.print(Text(f"  skipped vertex {s['vertex']} ({s['mark']}): {s['reason']}"))


def _print_bench(console: Console, result: dict) -> None:
    """One block per bundle: a title, the joins per cut and, with a truth file, the scores.
    Each figure is ``before → now``; a bundle that did not run is one line."""

    def change(a, b) -> str:
        return f"{a} \u2192 {b}"

    def score(s: dict, key: str) -> str:
        return change(f"{s['before'][key]:.3f}", f"{s['now'][key]:.3f}")

    console.print(Text(f"bench, pandorica {result['version']}: each figure is before \u2192 now"))
    notes = []
    for b in result["bundles"]:
        if b["status"] != "ok":
            notes.append(f"{b['name']}: {b['message']}")
            continue
        joins = Table(title=b["name"], title_justify="left")
        joins.add_column("cut")
        for name in ("joins", "added", "removed"):
            joins.add_column(name, justify="right", no_wrap=True)
        for c in b["cuts"]:
            joins.add_row(
                c["label"],
                change(c["before"], c["now"]),
                str(len(c["added"])),
                str(len(c["removed"])),
            )
        console.print(joins)
        if b["score"] is not None:
            scores = Table(title=f"{b['name']}: against the truth file", title_justify="left")
            scores.add_column("cut")
            for name in ("recall", "precision", "F1"):
                scores.add_column(name, justify="right", no_wrap=True)
            rows = [(c["label"], c["score"]) for c in b["cuts"]] + [("all cuts", b["score"])]
            for label, s in rows:
                scores.add_row(label, score(s, "recall"), score(s, "precision"), score(s, "f1"))
            console.print(scores)
        if b["comparison"].get("machine"):
            notes.append(f"{b['name']}: {b['comparison']['machine']}")
        notes += [f"{b['name']}: {n}" for n in b["notes"]]
    for note in notes:
        console.print(Text(note))
    console.print(Text(f"written to {result['out']}"))


if __name__ == "__main__":
    main()
