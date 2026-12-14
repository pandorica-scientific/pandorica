# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The data-sharing terms of ``--share``, shown before anything is saved, and the question."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

TERMS_VERSION = 1
UPLOAD_FORM_URL = (
    "https://docs.google.com/forms/d/e/"
    "1FAIpQLSce2c2aGAYeH5eaV12pBkEK0c4kYZXV2gyd45AfrSXYgYneZA/viewform"
)
CONTACT = "robert.kiewisz@gmail.com"

TITLE = f"--share: data-sharing terms, version {TERMS_VERSION}"
NOT_AVAILABLE = "--share is not available in this build: no upload form is set."
NO_TERMINAL = "--share needs an answer typed in a terminal: this run goes on without it."
QUESTION = "  Agree and save the bundle? Type y or yes, or n or no: "

_SAVES = (
    "your microtubule graphs and the file headers; a copy of every section at a quarter of its "
    "resolution, and the image slices the stitch read; full-resolution boxes around microtubule "
    "ends near each cut (on a dense stack, up to about half of your volume); and the run's log, "
    "record and report. A bundle can be several gigabytes."
)
_DECIDE = " You decide whether to upload the bundle. By uploading it you agree that:"

# (lead words, rest); {contact} is filled in when shown.
TERMS = [
    ("Your data stay yours.", "You keep all rights in them."),
    (
        "Use.",
        "You give Robert Kiewisz, the author and owner of pandorica, a non-exclusive, "
        "royalty-free right to use them only to develop, test and validate pandorica and its "
        "future extensions, including keeping them as a test case.",
    ),
    (
        "Technical use only.",
        "Your data are used only as test cases for pandorica: nobody studies, interprets or "
        "publishes their biology, and no biological conclusion is drawn from them. They are "
        "handled as de-identified data: results name them by a case number, never by your "
        "file, sample or folder names.",
    ),
    (
        "Confidential.",
        "Only people who work on pandorica and are bound by the same confidentiality see "
        "your data. Results are shown only in a way that does not reveal your unpublished "
        "data.",
    ),
    (
        "No software rights.",
        "Sharing gives you no ownership of pandorica or of changes made using your data, and "
        "no rights beyond its licence (PolyForm Noncommercial 1.0.0). Your right to publish "
        "your own results is not affected.",
    ),
    (
        "Deletion.",
        "Ask at any time and your data are deleted: {contact}. Copies in routine backups go "
        "when those backups expire.",
    ),
    (
        "Personal data",
        "(your name or e-mail from the upload, user names in file paths) are handled under "
        "the GDPR, only for this purpose.",
    ),
]


@dataclass(frozen=True)
class Consent:
    """What the user agreed to, and when."""

    terms_version: int
    answer: str
    agreed_at: str

    def to_dict(self) -> dict:
        return asdict(self)


def available() -> bool:
    """Whether this build has an upload form and a contact address."""
    return bool(UPLOAD_FORM_URL) and bool(CONTACT)


def _term(rest: str) -> str:
    return rest.replace("{contact}", CONTACT)


def terms_text() -> str:
    """The terms as plain lines, with the contact filled in (``terms.txt`` in the bundle)."""
    lines = [
        TITLE,
        "",
        f"This run will also save a case bundle: {_SAVES}",
        "",
        f"Nothing is sent.{_DECIDE}",
        "",
    ]
    for i, (lead, rest) in enumerate(TERMS, 1):
        lines.append(f"{i}. {lead} {_term(rest)}")
    return "\n".join(lines) + "\n"


def terms_panel() -> Panel:
    """The terms for the terminal: the width of the console, as ``Text`` and never markup."""
    intro = Text()
    intro.append("This run will also save a case bundle: ", style="bold")
    intro.append(_SAVES + "\n\n")
    intro.append("Nothing is sent.", style="bold")
    intro.append(_DECIDE)
    grid = Table.grid(padding=(0, 1))
    grid.add_column(justify="right", style="yellow", no_wrap=True)
    grid.add_column()
    for i, (lead, rest) in enumerate(TERMS, 1):
        text = Text()
        text.append(lead, style="bold")
        text.append(" " + _term(rest))
        grid.add_row(f"{i}", text)
        if i < len(TERMS):
            grid.add_row("", "")
    return Panel(
        Group(intro, Text(""), grid),
        title=TITLE,
        title_align="left",
        border_style="yellow",
        padding=(1, 2),
        expand=True,
    )


def _in_foreground(stdin) -> bool:
    """False for a job started with ``&``: reading the terminal would stop it."""
    try:
        return os.tcgetpgrp(stdin.fileno()) == os.getpgrp()
    except (AttributeError, OSError, ValueError):  # no POSIX, no file number: nothing to check
        return True


def _can_ask(console: Console, stdin) -> bool:
    if stdin is None or not console.is_terminal:
        return False
    try:
        if not stdin.isatty():
            return False
    except (AttributeError, ValueError):
        return False
    return _in_foreground(stdin)


def ask(console: Console, stdin=None) -> Consent | None:
    """Show the terms and ask; ``Consent`` when agreed, ``None`` when declined or not asked.

    Asks only when the answer can be seen and typed: standard input and output are a
    terminal and the process is in the terminal's foreground. Otherwise prints one line.
    """
    stdin = sys.stdin if stdin is None else stdin
    if not _can_ask(console, stdin):
        console.print(NO_TERMINAL, style="yellow", markup=False)
        return None
    console.print(terms_panel())
    while True:
        console.print(QUESTION, end="", markup=False)
        console.file.flush()
        try:
            line = stdin.readline()
        except EOFError:
            line = ""
        if line == "":  # end of input
            console.print()
            return None
        answer = line.strip().lower()
        if answer in ("y", "yes"):
            return Consent(
                terms_version=TERMS_VERSION,
                answer="yes",
                agreed_at=datetime.now().astimezone().isoformat(timespec="seconds"),
            )
        if answer in ("n", "no", ""):
            return None
