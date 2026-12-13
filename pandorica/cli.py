# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Pandorica's command-line interface.

A ``pandorica`` console script with two subcommands: ``pandorica stitch`` and
``pandorica score`` (a stitch against a curated ground truth). Flags for ``stitch``
are derived at import time from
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
from datetime import datetime

import click
from docstring_parser import parse as _parse_docstring
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from pandorica._version import version as _VERSION

warnings.simplefilter("ignore", UserWarning)


# ---------------------------------------------------------------------------
# Stream-based pretty log
# ---------------------------------------------------------------------------


_SECTION_RE = re.compile(r"^---\s+(.*?)\s+---\s*$")
_WARNING_LINE = "!"


class _PrettyLog:
    """Stream the report lines emitted by ``run_stitch`` and render them with rich.

    ``run_stitch`` writes a structured text report one line at a time via its
    ``log`` callable. We classify each line on the fly:

    * ``--- foo ---`` headers become :class:`rich.rule.Rule` dividers.
    * ``! ...`` lines (the run's warnings and the image-only warning block)
      collect into one yellow warning panel.
    * ``ok`` / ``FAIL`` / ``accepted`` tokens get green / red highlighting.
    * Any line whose first non-space character is ``#`` is **dropped** from
      the terminal — that's the banner/citation block, which the CLI already
      replaced with its own rich panel. The plain-text version still lands
      in ``stitch_log.txt``, which ``run_stitch`` writes as the run goes,
      whatever the log callback does.
    """

    def __init__(self, console: Console) -> None:
        self.console = console
        self._warn_buf: list[str] = []

    # ----- internal helpers ------------------------------------------------

    def _flush_warn(self) -> None:
        if not self._warn_buf:
            return
        text = "\n".join(self._warn_buf).strip()
        self.console.print(Panel(text, title="warning", border_style="yellow", expand=False))
        self._warn_buf = []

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
            self.console.print(Rule(m.group(1), style="cyan"))
            return

        if line == "":
            self.console.print()
            return

        self.console.print(self._style_status_tokens(line))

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
    if "seconds" in written:
        table.add_row("elapsed", f"{written['seconds']:.1f} s")
    console.print(Panel(table, title="done", border_style="green", expand=False))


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
    from pandorica.stitch.cli import run_stitch
    from pandorica.stitch.report.journal import RunTerminated

    console = Console(stderr=False, highlight=False)
    _startup_panel(console, kwargs.get("input_dir", "?"), kwargs.get("output_dir"))
    pretty = _PrettyLog(console)
    try:
        written = run_stitch(log=pretty, **kwargs)
    except (OSError, ValueError) as e:
        # OSError covers FileNotFoundError (input dir missing) and
        # PermissionError / read-only filesystem on output makedirs;
        # ValueError covers "nothing to stitch" and similar validation.
        pretty.close()
        # A failure inside one cut carries the cut's name as a note ("in sec01->sec02").
        _error_panel(
            console, "\n".join([str(e), *getattr(e, "__notes__", ())]), title="cannot stitch"
        )
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        pretty.close()
        _error_panel(console, "interrupted by user", title="aborted")
        raise SystemExit(130) from None
    except RunTerminated:
        # SIGTERM (a cluster's time limit, kill): the log and the page say where it stopped.
        pretty.close()
        _error_panel(console, "stopped by the system (SIGTERM)", title="aborted")
        raise SystemExit(143) from None
    pretty.close()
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


if __name__ == "__main__":
    main()
