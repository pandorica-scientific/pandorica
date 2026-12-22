# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The case bundle of one ``run_stitch(share=True)``.

:class:`ShareSession` opens the bundle once the output folder exists, with the inputs (each
graph byte for byte, each volume's header stub) and the run's settings, device and machine;
installs the read recorder for the rest of the run and gives the export its hooks. At the end
it writes the ``--- Case bundle ---`` block into the log, and once the log is closed it copies
the run's own files and finishes the bundle: ``finished``, ``failed`` or ``stopped``
(Ctrl-C). A run the system stops (SIGTERM) leaves no bundle.

Sharing never fails a run and never replaces the run's own error: every step is guarded, and
an error turns sharing off with one warning (``the case bundle was left out: <Type>:
<message>``) and deletes the partial file.
"""

from __future__ import annotations

import os
import time
from contextlib import ExitStack, suppress
from datetime import datetime
from pathlib import Path

BUNDLE_PREFIX = "pandorica_case_"
# The run's own files a bundle copies into run/ when they are there; the text ones with the
# home folder written as ~.
RUN_FILES = (
    "stitch_log.txt",
    "stitch_record.json",
    "stitch_report.html",
    "stitched_spatialGraph.am",
    "stitched_spatialGraph_removed.am",
    "stitched_model.mod",
)
# Written anew by this run: the journal opens the log afresh and rebuilds the report page.
FRESH_FILES = ("stitch_log.txt", "stitch_report.html")
_TEXT = (".txt", ".json", ".html")
# The kinds of piece, as the log's block lists them.
KINDS = (
    ("read", "the planes the image steps read"),
    ("quarter", "each section averaged over blocks of 4 x 4 x 4 voxels"),
    ("full", "full-resolution boxes"),
    ("density", "the blocks of the stitched volume the density step read"),
    ("geometry", "how the export placed each section"),
    ("inputs", "the graphs and the volumes' headers"),
)
_RUN_KIND = "the run's log, record, report and graphs, copied when this log is closed"
SIGTERM_LINE = "  none     : the run was stopped by the system, the partial bundle deleted"


def bundle_name(started_at: float) -> str:
    """``pandorica_case_<YYYY-MM-DD_HHMMSS>.zip`` for a run started at ``started_at``."""
    return f"{BUNDLE_PREFIX}{datetime.fromtimestamp(started_at):%Y-%m-%d_%H%M%S}.zip"


def size_text(nbytes: float) -> str:
    """A bundle's size as the done panel and the log's block give it: gigabytes with one
    decimal from 1 GB up, whole megabytes below, and one decimal below 1 MB (a small piece
    does not read "0 MB")."""
    if nbytes >= 999.5e6:  # what would read as "1000 MB"
        return f"{nbytes / 1e9:.1f} GB"
    if nbytes >= 0.95e6:  # what would read as "1.0 MB"
        return f"{nbytes / 1e6:.0f} MB"
    return f"{nbytes / 1e6:.1f} MB"


def _file_id(path) -> tuple[int, int, int] | None:
    """``(mtime_ns, inode, size)`` of a file, ``None`` when it is not there: whether a file
    changed, without comparing the file system's clock with this process's."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_ino, st.st_size


class ShareSession:
    """
    The case bundle of one run.

    :param consent: the :class:`~pandorica.share.terms.Consent` the run was given.
    :param journal: the run's :class:`~pandorica.stitch.report.journal.RunJournal`: the
        warning, the block and the start time (the bundle's name).
    :param describe: called once when the bundle opens; the run's facts for the manifest
        (``settings``, ``device``, ``machine``).
    """

    def __init__(self, consent, journal, describe):
        self.consent = consent
        self.journal = journal
        self._describe = describe
        self.writer = None
        self.recorder = None
        self.hooks = None
        self.path: Path | None = None
        self.state = "new"  # open, finishing, finished, off
        self.seconds = 0.0  # this session's own steps; the recorder and the hooks count theirs
        self._recording = ExitStack()
        self._before: dict[str, tuple | None] = {}  # the run's files as they were at the start
        self._warned = False

    # -- state ------------------------------------------------------------------------------ #
    @property
    def active(self) -> bool:
        """The bundle is open and sharing has not been turned off."""
        return self.state == "open" and self.recorder is not None and not self.recorder.failed

    def export_hooks(self):
        """What ``export_stitched(share=...)`` gets: the hooks, or ``None`` once sharing is off."""
        return self.hooks if self.active else None

    @property
    def total_seconds(self) -> float:
        """The time the bundle cost the run so far."""
        total = self.seconds
        for part in (self.recorder, self.hooks):
            if part is not None:
                total += part.seconds
        return total

    def _fail(self, error: BaseException) -> None:
        """Sharing off: the recorder removed, the partial bundle deleted, the one warning.
        Never raises: a warning that cannot be written is left out."""
        self._stop_recording()
        self.state = "off"
        if self.recorder is not None:
            self.recorder.fail(error)  # deletes the partial bundle and warns once
            return
        self._abort()
        if not self._warned:
            self._warned = True
            with suppress(Exception):
                self.journal.warn(f"the case bundle was left out: {type(error).__name__}: {error}")

    def _abort(self) -> None:
        if self.writer is not None:
            with suppress(Exception):
                self.writer.abort()

    def _stop_recording(self) -> None:
        with suppress(Exception):
            self._recording.close()

    def _guard(self, step, *args):
        """Run one step of the session, timed; an exception turns sharing off."""
        t = time.perf_counter()
        try:
            return step(*args)
        except Exception as e:  # noqa: BLE001 - sharing never fails a run
            self._fail(e)
            return None
        finally:
            self.seconds += time.perf_counter() - t

    # -- the start -------------------------------------------------------------------------- #
    def start(self, dataset, output_dir: str) -> None:
        """Open the bundle in ``output_dir`` (which exists), copy the inputs, install the
        recorder for the rest of the run and make the export's hooks."""
        self._guard(self._start, dataset, output_dir)

    def _start(self, dataset, output_dir: str) -> None:
        from pandorica.io.volume import recording
        from pandorica.share.bundle import BundleWriter
        from pandorica.share.capture import ReadRecorder, ShareHooks

        # The files an earlier run left: after a failure only the new or changed are copied.
        self._before = {
            name: _file_id(Path(output_dir) / name) for name in RUN_FILES if name not in FRESH_FILES
        }
        self.path = Path(output_dir) / bundle_name(self.journal.started_at)
        self.writer = BundleWriter(self.path, self.consent)
        self.state = "open"
        sections = {s.image_path: s.name for s in dataset.sections if s.image_path}
        self.recorder = ReadRecorder(self.writer, sections, warn=self.journal.warn)
        self.recorder.resampled = {s.name for s in dataset.sections if s.resample is not None}
        for name in sorted(self.recorder.resampled):
            self.writer.note(
                f"{name}: read resampled to the stack's pixel size; the stitched volume's "
                "parts of it are left out"
            )
        self.hooks = ShareHooks(self.writer, self.recorder)
        self.writer.manifest.update(self._describe())
        self.writer.manifest["sections"] = self._inputs(dataset)
        self._recording.enter_context(recording(self.recorder))

    def contrast_checked(self, dataset) -> None:
        """After the contrast check: the export's taps get the flipped sections' planes as the
        stitch reads them (:attr:`.ReadRecorder.flipped`)."""
        self._guard(self._contrast_checked, dataset)

    def _contrast_checked(self, dataset) -> None:
        if self.recorder is not None:
            self.recorder.flipped = {
                s.name: s.contrast_pivot for s in dataset.sections if s.contrast_pivot is not None
            }

    def _inputs(self, dataset) -> list[dict]:
        """``inputs/``: each graph byte for byte and each volume's header stub, under their own
        file names (a folder ``load_dataset`` reads again); each section for the manifest."""
        from pandorica.io.volume import _open_reader  # the header only, never the recorder's
        from pandorica.share.capture import header_attributes, header_stub

        w = self.writer
        before = w.nbytes
        out = []
        for s in dataset.sections:
            entry = {
                "name": s.name,
                "volume": None,
                "graph": None,
                "volume_format": s.volume_format,
                "graph_format": s.graph_format,
            }
            if s.coord_path:
                entry["graph"] = os.path.basename(s.coord_path)
                w.add_file(f"inputs/{entry['graph']}", s.coord_path)
            if s.image_path:
                entry["volume"] = os.path.basename(s.image_path)
                reader = _open_reader(s.image_path, 1)
                w.add_bytes(f"inputs/{entry['volume']}", header_stub(s.image_path, reader))
                attrs = header_attributes(reader)
                entry.update(header=attrs, shape=attrs["shape"], dtype=attrs["dtype"])
            out.append(entry)
        w.size_by_kind["inputs"] = w.size_by_kind.get("inputs", 0) + w.nbytes - before
        return out

    # -- the end ---------------------------------------------------------------------------- #
    def _run_files(self, written: dict | None) -> list[tuple[str, str, bool]]:
        """The run's own files to copy: ``(name, path, text)``. After a finished run, those
        ``written`` lists. After a failure, the log and the report page (this run's: the
        journal writes them anew), and the others that are new or changed since the bundle
        opened (an earlier run's file is left as it was), told by their modification time,
        inode and size, not by the clock."""
        if written is not None:
            keys = ("log", "record", "page", "graph", "removed")
            paths = [str(written[k]) for k in keys if written.get(k)]
        else:
            paths = [str(self.path.parent / name) for name in RUN_FILES]
        found = []
        for p in paths:
            if not os.path.isfile(p):
                continue
            name = os.path.basename(p)
            unchanged = name not in FRESH_FILES and _file_id(p) == self._before.get(name)
            if written is None and unchanged:
                continue  # as it was when the run started: an earlier run's file
            if self.writer.has(f"run/{name}"):  # the hooks' Amira copy of an IMOD graph
                continue
            found.append((name, p, name.endswith(_TEXT)))
        return found

    def _note_unplanned(self, status: str, written: dict | None) -> None:
        if self.hooks.planned is not None:
            return
        if status == "finished":
            if "volume" not in (written or {}):
                self.writer.note("no quarter or full-resolution boxes: the run wrote no volume")
        else:
            self.writer.note(
                "no quarter or full-resolution boxes: the run stopped before the export "
                "planned them"
            )

    def log_block(self, written: dict | None = None, status: str = "finished") -> None:
        """The ``--- Case bundle ---`` block, from the sizes known so far (the run's own files
        as they are on the disk now); the recorder is removed first."""
        self._stop_recording()
        if self.active:
            self._guard(self._block, written, status)

    def _block(self, written: dict | None, status: str) -> None:
        self._note_unplanned(status, written)
        w = self.writer
        run_bytes = sum(os.path.getsize(p) for _, p, _ in self._run_files(written))
        lines = ["", "--- Case bundle ---", f"  file     : {self.path}"]
        if status != "finished":
            lines.append(f"  status   : {status}")
        lines.append(f"  size     : about {size_text(w.nbytes + run_bytes)}")
        known = {kind for kind, _ in KINDS}
        kinds = list(KINDS) + [(k, "") for k in w.size_by_kind if k not in known and k != "run"]
        for kind, what in kinds:
            n = w.size_by_kind.get(kind, 0)
            if n:
                lines.append(f"  {kind:<9}: {size_text(n)}" + (f"   {what}" if what else ""))
        lines.append(f"  {'run':<9}: about {size_text(run_bytes)}   {_RUN_KIND}")
        lines += [f"  note     : {note}" for note in w.notes]
        lines.append(f"  time     : {self.total_seconds:.1f} s")
        self.journal.say("\n".join(lines))

    def finish(self, written: dict, status: str = "finished") -> dict | None:
        """After the log is closed: the run's own files, then the bundle finished. ``written``
        (of a finished run) gains ``bundle`` and ``bundle_bytes``.

        :return: ``{"path", "bytes", "status"}``, or ``None`` when sharing is off.
        """
        self._stop_recording()
        if not self.active:
            return None
        facts = self._guard(self._finish, written, status)
        if facts is not None and written is not None:
            written["bundle"] = facts["path"]
            written["bundle_bytes"] = facts["bytes"]
        return facts

    def _finish(self, written: dict | None, status: str) -> dict:
        self.state = "finishing"
        w = self.writer
        before = w.nbytes
        for name, path, text in self._run_files(written):
            w.add_file(f"run/{name}", path, redact=text)
        w.size_by_kind["run"] = w.size_by_kind.get("run", 0) + w.nbytes - before
        nbytes = w.finish(status)
        self.state = "finished"
        return {"path": str(self.path), "bytes": int(nbytes), "status": status}

    def end_failed(self, error: BaseException) -> None:
        """The run failed or was stopped, its failure lines written: the block, the log closed,
        the run's files and the bundle finished as ``failed`` or ``stopped`` (Ctrl-C); after
        SIGTERM the partial bundle is deleted. The bundle's facts go on ``error`` as
        ``share_bundle``. Never raises: nothing from sharing replaces the run's own error."""
        try:
            self._end_failed(error)
        except Exception as e:  # noqa: BLE001
            self._fail(e)
        except BaseException:  # noqa: BLE001 - a second Ctrl-C while finishing: no bundle
            self._stop_recording()
            self.state = "off"
            self._abort()

    def _end_failed(self, error: BaseException) -> None:
        from pandorica.stitch.report.journal import RunTerminated

        self._stop_recording()
        if self.state == "finishing":  # stopped while the bundle was being finished
            self.state = "off"
            self._abort()
            return
        if not self.active:
            return
        if isinstance(error, RunTerminated):
            self.state = "off"
            self._abort()
            self.journal.say("\n".join(["", "--- Case bundle ---", SIGTERM_LINE]))
            return
        status = "stopped" if isinstance(error, KeyboardInterrupt) else "failed"
        self.log_block(None, status)
        self.journal.close()
        facts = self.finish(None, status)
        if facts is not None:
            with suppress(Exception):  # an exception that takes no attributes
                error.share_bundle = facts

    def close(self) -> None:
        """Whatever happened: the recorder removed, and a bundle not finished deleted."""
        self._stop_recording()
        if self.state in ("open", "finishing"):
            self.state = "off"
            self._abort()
