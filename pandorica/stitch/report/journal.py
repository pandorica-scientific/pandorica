# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The run journal: ``stitch_log.txt`` written line by line as the run goes.

Every line is on disk as soon as it is logged, so a run that stops (an error, Ctrl-C, the system
ending the process) leaves a log that says how far it got. Lines carry the time since the run
started (``[0:01:12.4] ``); the banner (lines starting with ``#``) and empty lines do not.

Routing, as the stitcher always had it: :meth:`RunJournal.say` goes to the file and the terminal,
:meth:`~RunJournal.detail` to the file (and the terminal with ``--dev``), :meth:`~RunJournal.clean`
to the terminal only (the short form of a detail line), :meth:`~RunJournal.warn` to both and to
the page's list of things to check, :meth:`~RunJournal.export_line` (the export's own lines) to
the file indented, and to the terminal only with ``--dev``.
"""

from __future__ import annotations

import os
import re
import signal
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass

LOG_NAME = "stitch_log.txt"
PAGE_NAME = "stitch_report.html"
_PREVIOUS = {LOG_NAME: "stitch_log.previous.txt", PAGE_NAME: "stitch_report.previous.html"}

_TIME_RE = re.compile(r"^\[\d+:\d\d:\d\d\.\d\] ")
# The start of a line that explains a block of the terminal view: terminal only, never the log.
HINT_PREFIX = "  ~ "


def strip_time(line: str) -> str:
    """The line without its time prefix (a line without one is returned as it is)."""
    return _TIME_RE.sub("", line, count=1)


def format_elapsed(seconds: float) -> str:
    """``H:MM:SS.s``."""
    tenths = round(max(seconds, 0.0) * 10)
    h, rest = divmod(tenths, 36000)
    m, rest = divmod(rest, 600)
    return f"{h}:{m:02d}:{rest / 10:04.1f}"


class RunTerminated(BaseException):  # noqa: N818 - named for what happened, like KeyboardInterrupt
    """The system asked the run to end (SIGTERM)."""


@dataclass
class Step:
    """One step of the run, in seconds since the run started (``end`` is ``None`` while open)."""

    key: str
    title: str
    start: float
    end: float | None = None
    sub: bool = False

    @property
    def seconds(self) -> float | None:
        return None if self.end is None else self.end - self.start


class RunJournal:
    """
    The run's text log, its steps, the facts the page is built from, and how it ended.

    :param terminal: receives each line meant for the terminal, without the time.
    :param dev: show detail and export lines on the terminal too.
    :param clock: the clock steps and line times are read from (seconds).
    """

    def __init__(
        self,
        terminal: Callable[[str], None] = print,
        dev: bool = False,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self._terminal = terminal
        self.dev = dev
        self.clock = clock
        self.origin = clock()
        self.started_at = time.time()
        self.folder: str | None = None
        self.path: str | None = None
        self._file = None
        self._pending: list[str] = []  # file lines before the folder exists
        self._held: list[str] | None = None  # terminal lines while a progress bar is live
        self.steps: list[Step] = []
        self.warnings: list[str] = []
        self.facts: dict = {}
        self.monitor = None
        self.on_change: Callable[[], None] | None = None
        self.status = "running"
        self.failure: dict | None = None
        self.previous_files: list[str] = []
        self._stopped_in: tuple[str, str | None] | None = None

    # -- time -------------------------------------------------------------------------------- #
    def now(self) -> float:
        """Seconds since the run started."""
        return self.clock() - self.origin

    # -- the file ---------------------------------------------------------------------------- #
    def open(self, folder: str) -> None:
        """Start writing into ``folder`` (which exists): an earlier run's log and page are kept as
        ``*.previous.*``, and the lines logged so far are written.

        A ``*.previous.*`` file that is already there is kept as it is: a finished run deletes
        them, so the log and page beside it are those of a run that did not finish, and the one
        kept describes the run whose outputs may still be in the folder."""
        if self._file is not None:
            return
        self.folder = folder
        for name, previous in _PREVIOUS.items():
            here, kept = os.path.join(folder, name), os.path.join(folder, previous)
            if os.path.exists(kept):
                self.previous_files.append(previous)
            elif os.path.exists(here):
                os.replace(here, kept)
                self.previous_files.append(previous)
        self.path = os.path.join(folder, LOG_NAME)
        self._file = open(self.path, "w", encoding="utf-8", buffering=1)  # noqa: SIM115
        for line in self._pending:
            self._file.write(line + "\n")
        self._pending = []
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def _stamp(self, line: str) -> str:
        if not line or line.startswith("#"):
            return line
        return f"[{format_elapsed(self.now())}] {line}"

    def _to_file(self, line: str) -> None:
        stamped = self._stamp(line)
        if self._file is None:
            self._pending.append(stamped)
        else:
            self._file.write(stamped + "\n")

    def _to_terminal(self, line: str) -> None:
        if self._held is not None:
            self._held.append(line)
        else:
            self._terminal(line)

    @contextmanager
    def hold_terminal(self) -> Iterator[None]:
        """Keep terminal lines until the block ends (a progress bar is live meanwhile)."""
        if self._held is not None:
            yield
            return
        self._held = []
        try:
            yield
        finally:
            held, self._held = self._held, None
            for line in held:
                self._terminal(line)

    # -- lines ------------------------------------------------------------------------------- #
    @staticmethod
    def _lines(msg) -> list[str]:
        return str(msg).split("\n")

    def say(self, msg) -> None:
        """File and terminal."""
        for line in self._lines(msg):
            self._to_file(line)
            self._to_terminal(line)

    def detail(self, msg) -> None:
        """File; terminal only with ``--dev``."""
        for line in self._lines(msg):
            self._to_file(line)
            if self.dev:
                self._to_terminal(line)

    def clean(self, msg) -> None:
        """Terminal only, and only without ``--dev`` (the file has the fuller detail line)."""
        if self.dev:
            return
        for line in self._lines(msg):
            self._to_terminal(line)

    def echo(self, msg) -> None:
        """Terminal only, with or without ``--dev`` (the file has the line already)."""
        for line in self._lines(msg):
            self._to_terminal(line)

    def hint(self, msg) -> None:
        """Terminal only, with or without ``--dev``: what a block's numbers mean, as lines
        starting with :data:`HINT_PREFIX` (the command shows them dim)."""
        for line in self._lines(msg):
            self._to_terminal(HINT_PREFIX + line)

    def warn(self, msg) -> None:
        """File and terminal, marked ``!``, and kept for the page's list of things to check."""
        text = str(msg).strip()
        self.warnings.append(text)
        for line in self._lines(text):
            self._to_file(f"! {line}")
            self._to_terminal(f"! {line}")

    def export_line(self, msg) -> None:
        """One of the export's own lines: in the file indented (its ``---`` section lines are
        not); terminal only with ``--dev``."""
        for line in self._lines(msg):
            line = f"  {line}" if line and not line.startswith("---") else line
            self._to_file(line)
            if self.dev:
                self._to_terminal(line)

    # -- steps ------------------------------------------------------------------------------- #
    def _open(self, sub: bool) -> Step | None:
        for s in reversed(self.steps):
            if s.end is None and s.sub == sub:
                return s
        return None

    def current_step(self) -> Step | None:
        """The innermost open step."""
        return self._open(sub=True) or self._open(sub=False)

    def _sample(self) -> None:
        if self.monitor is not None:
            with suppress(Exception):  # the report never stops a run
                self.monitor.sample_now()

    def begin(self, key: str, title: str, sub: bool = False, header: bool = True) -> None:
        """Start a step (ending the open one of the same level). A main step writes
        ``--- title ---`` unless ``header`` is false (the caller writes its own); a sub-step
        (part of the open main step) writes nothing."""
        self._end(sub=sub)
        self._sample()
        if not sub and header:
            self.say(f"--- {title} ---")
        self.steps.append(Step(key, title, self.now(), sub=sub))
        if not sub:
            self.refresh()  # the page shows the step now running

    def end(self, sub: bool = False) -> None:
        """End the open sub-step, or (``sub=False``) the open main step and its sub-step."""
        if self._end(sub=sub):
            self.refresh()

    def _end(self, sub: bool) -> bool:
        """End the open step(s) of this level; whether a main step ended."""
        inner = self._open(sub=True)
        outer = None if sub else self._open(sub=False)
        if inner is None and outer is None:
            return False
        self._sample()
        t = self.now()
        if inner is not None:
            inner.end = t
        if outer is not None:
            outer.end = t
        return outer is not None

    @contextmanager
    def step(self, key: str, title: str, header: bool = True) -> Iterator[Step]:
        """A main step around a block of the run."""
        self.begin(key, title, header=header)
        step = self.steps[-1]
        try:
            yield step
        except BaseException:
            self._note_stop()
            raise
        finally:
            if step.end is None:
                self.end()

    def _note_stop(self) -> None:
        if self._stopped_in is None:
            outer, inner = self._open(sub=False), self._open(sub=True)
            if outer is not None:
                self._stopped_in = (outer.title, inner.title if inner else None)

    def refresh(self) -> None:
        """Call ``on_change`` (the page is rebuilt); an error in it becomes one warning."""
        if self.on_change is None:
            return
        try:
            self.on_change()
        except Exception as e:  # noqa: BLE001 - a page that cannot be built is a warning
            self.warn(f"the report page could not be updated: {type(e).__name__}: {e}")

    # -- the end ----------------------------------------------------------------------------- #
    def finish(self) -> None:
        """The run finished: the earlier run's log and page are no longer needed."""
        self.status = "finished"
        if self.folder is None:
            return
        for name in self.previous_files:
            with suppress(OSError):
                os.remove(os.path.join(self.folder, name))

    def fail(self, exc: BaseException) -> None:
        """Write down why and where the run stopped; never raises."""
        with quiet_sigterm(), suppress(Exception):  # never replace the run's own error
            self._fail(exc)

    def _fail(self, exc: BaseException) -> None:
        if isinstance(exc, KeyboardInterrupt):
            self.status = "stopped by the user"
        elif isinstance(exc, RunTerminated):
            self.status = "stopped by the system"
        else:
            self.status = "failed"
        self._note_stop()
        where, inner = self._stopped_in or (None, None)
        done = [s for s in self.steps if not s.sub and s.end is not None]
        after = done[-1].title if where is None and done else None
        t = self.now()
        for s in self.steps:
            if s.end is None:
                s.end = t
        tb = "".join(traceback.format_exception(exc)).rstrip("\n")
        message = str(exc)
        self.failure = {
            "status": self.status,
            "step": where,
            "sub": inner,
            "after": after,
            "type": type(exc).__name__,
            "message": message,
            "notes": [str(n) for n in getattr(exc, "__notes__", ()) or ()],
            "traceback": tb,
        }
        if where:
            place = f"during: {where}" + (f" ({inner})" if inner else "")
        elif after:
            place = f"after: {after}"
        else:
            place = "before the first step"
        self.say("")
        self.say("--- Stopped ---")
        self.say(f"  {self.status}, {place}")
        self.say(f"  {type(exc).__name__}: {message}" if message else f"  {type(exc).__name__}")
        for note in self.failure["notes"]:
            self.say(f"  {note}")
        self.detail("")
        for line in tb.split("\n"):
            self.detail(f"  {line}")


# --------------------------------------------------------------------------------------------- #
# SIGTERM
# --------------------------------------------------------------------------------------------- #
class _TermState:
    def __init__(self):
        self.quiet = False
        self.forward: Callable[[], list[int]] | None = None


_term = _TermState()


def _on_sigterm(signum, frame):
    if _term.quiet:
        return
    _term.quiet = True  # one RunTerminated: a second signal during the clean-up is ignored
    pids: list[int] = []
    if _term.forward is not None:
        try:
            pids = list(_term.forward())
        except Exception:  # noqa: BLE001
            pids = []
    for pid in pids:
        with suppress(OSError):
            os.kill(int(pid), signal.SIGTERM)
    raise RunTerminated("the system asked the run to end (SIGTERM)")


def _install():
    """Install the SIGTERM handler; the handler it replaced, or ``None`` when it was not
    installed (not the main thread, no SIGTERM, or a host's handler already there)."""
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGTERM"):
        return None
    try:
        if signal.getsignal(signal.SIGTERM) != signal.SIG_DFL:
            return None
        return signal.signal(signal.SIGTERM, _on_sigterm)
    except (ValueError, OSError):
        return None


@contextmanager
def terminate_raises(forward: Callable[[], list[int]]) -> Iterator[None]:
    """
    Turn SIGTERM into :class:`RunTerminated` for the block, after passing it on to the processes
    ``forward()`` lists (the cut pool's workers, so a running cut does not hold the run up).

    Installed only in the main thread and only while SIGTERM has its default handler, so a host
    program's own handler is never replaced; the old handler is put back afterwards.
    """
    old = _install()
    if old is None:  # left to the host's own handler, or not possible here
        yield
        return
    _term.quiet = False
    _term.forward = forward
    try:
        yield
    finally:
        _term.quiet = True
        _term.forward = None
        with suppress(ValueError, OSError):
            signal.signal(signal.SIGTERM, old)
        _term.quiet = False


@contextmanager
def quiet_sigterm() -> Iterator[None]:
    """SIGTERM is ignored inside the block (while the failure is written down)."""
    before = _term.quiet
    _term.quiet = True
    try:
        yield
    finally:
        _term.quiet = before
