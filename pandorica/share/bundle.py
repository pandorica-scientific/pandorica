# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The case bundle file: one uncompressed ZIP, written as ``.partial`` and renamed when complete."""

from __future__ import annotations

import contextlib
import html as _html
import json
import os
import re
import shutil
import zipfile
from pathlib import Path

from pandorica.share.errors import MissingBundleData
from pandorica.share.store import ArrayReader, ArrayWriter
from pandorica.share.terms import Consent, terms_text

BUNDLE_FORMAT = 1
BUNDLE_BUDGET_BYTES = 8_000_000_000
_MAX_MANIFEST_BYTES = 256 * 1024 * 1024
_RESERVED = ("manifest.json", "terms.txt", "README.txt")

README = """PANDORICA case bundle
=====================

This file was made by "pandorica stitch --share". It is a ZIP file whose entries are stored
without compression. It holds what a stitching run read, so the run can be repeated and checked
without the original volumes: your microtubule graphs and the file headers; a copy of every
section at a quarter of its resolution, and the image slices the stitch read; full-resolution
boxes around microtubule ends near each cut (on a dense stack, up to about half of your
volume); and the run's log, record and report. A bundle can be several gigabytes.

What is inside
--------------
manifest.json   What the bundle is: format version, PANDORICA version, the terms you agreed to,
                how the run ended (finished, failed or stopped), the run's settings (the home
                folder is written as ~), the device, each section (name, input file names,
                header attributes, full-resolution shape and type), the list of arrays, the
                size of each kind of piece, and notes (for example what was left out).
terms.txt       The data-sharing terms as you agreed to them.
README.txt      This file.
inputs/         Each graph file as it was, and for each volume a header stub: the file's own
                header bytes and nothing else.
volumes/        One folder per section, with image arrays: read_d<d> (the planes the image
                steps read at downscale d), quarter (the whole section averaged over blocks of
                4 x 4 x 4 voxels) and full (boxes at full resolution, only where they were
                needed; chunks that are absent were not saved).
stitched/       The blocks of the stitched volume the density step read (.npy files).
geometry/       What is needed to rebuild boxes of the stitched volume: export.json and
                fields.npz (the warp at the grid nodes of each cut).
run/            Copies of the run's own outputs: log, record, report and the graphs, with the
                home folder written as ~.

How to open the arrays
----------------------
Each array in volumes/ is in the Zarr version 2 layout, with no compressor: a .zarray file (shape,
chunks, type), a .zattrs file, and one raw file per chunk, named z.y.x, in the order z, y, x. Any
Zarr version 2 reader opens it after the ZIP is opened as a store (for example zarr.storage.ZipStore
in Python), or unzip the file and open the folder. Chunks that are absent were not saved and read
as zero.
"""


def _html_forms(form: str) -> set[str]:
    """``form`` as an HTML page writes it: ``html.escape`` (``&#x27;``, ``&quot;``) and the
    report page's Jinja (``&#39;``, ``&#34;``)."""
    escaped = _html.escape(form)
    return {escaped, escaped.replace("&#x27;", "&#39;").replace("&quot;", "&#34;")}


def _home_forms(home: str, windows: bool, in_html: bool = False) -> list[str]:
    forms = {home}
    if windows:
        flat = home.replace("/", "\\")
        forms |= {flat, flat.replace("\\", "\\\\"), flat.replace("\\", "/")}
    else:
        forms.add(home.replace("\\", "\\\\"))
    if in_html:
        forms |= {e for f in forms for e in _html_forms(f)}
    return sorted((f for f in forms if f.strip("/\\")), key=len, reverse=True)


def redact_home(
    text: str, home: str | None = None, windows: bool | None = None, html: bool = False
) -> str:
    """Replace the home folder (and its real path) by ``~`` in every written form; with
    ``html`` (a page's text) also in its HTML-escaped forms (``O'Brien`` as ``O&#39;Brien``).

    Only at path boundaries: ``/Users/jane2`` is not ``/Users/jane``. `home` and `windows`
    exist for tests; by default the user's home and the platform are used.
    """
    if home is not None:
        homes = [home]
    else:
        base = os.path.expanduser("~")
        homes = [base, os.path.realpath(base)]
    for h in dict.fromkeys(homes):
        if len(h.rstrip("/\\")) < len(h):
            h = h.rstrip("/\\") or h
        win = (
            windows
            if windows is not None
            else (os.name == "nt" or bool(re.match(r"^[A-Za-z]:", h)))
        )
        forms = _home_forms(h, win, html)
        if not forms:
            continue
        pattern = r"(?<!\w)(?:" + "|".join(re.escape(f) for f in forms) + r")(?![\w-])"
        text = re.sub(pattern, "~", text, flags=re.IGNORECASE if win else 0)
    return text


class BundleWriter:
    """Writes a bundle to ``<path>.partial``; ``finish`` renames it to ``path``."""

    def __init__(self, path, consent: Consent):
        self.path = Path(path)
        self.partial = self.path.with_name(self.path.name + ".partial")
        self.consent = consent
        self.manifest: dict = {}
        self.size_by_kind: dict[str, int] = {}
        self.nbytes = 0
        self._names: set[str] = set(_RESERVED)
        self._notes: list[str] = []
        self._entries: list[str] = []
        self._arrays: list[ArrayWriter] = []
        self._zf: zipfile.ZipFile | None = zipfile.ZipFile(
            self.partial, "w", zipfile.ZIP_STORED, allowZip64=True
        )

    def _claim(self, name: str, reserved_ok: bool = False) -> None:
        if name in self._names and not (reserved_ok and name in _RESERVED):
            raise ValueError(f"entry {name} would be written twice")
        self._names.add(name)

    def _put(self, name: str, data: bytes, reserved_ok: bool = False) -> None:
        self._claim(name, reserved_ok)
        self.nbytes += len(data)
        info = zipfile.ZipInfo(name)
        info.compress_type = zipfile.ZIP_STORED
        self._zf.writestr(info, data)
        self._entries.append(name)

    def array(self, name, shape, chunks, dtype, attrs=None) -> ArrayWriter:
        self._claim(name.strip("/"))
        kind = (attrs or {}).get("kind")

        def count(n: int) -> None:
            self.nbytes += n
            if kind is not None:
                self.size_by_kind[kind] = self.size_by_kind.get(kind, 0) + n

        writer = ArrayWriter(self._zf, name, shape, chunks, dtype, attrs, count)
        self._arrays.append(writer)
        return writer

    def add_bytes(self, name: str, data: bytes) -> None:
        self._put(name, bytes(data))

    def add_text(self, name: str, text: str, redact: bool = True) -> None:
        if redact:
            text = redact_home(text, html=name.lower().endswith((".html", ".htm")))
        self._put(name, text.encode("utf-8"))

    def add_file(self, name: str, src, redact: bool = False) -> None:
        if redact:
            text = Path(src).read_text(encoding="utf-8", errors="replace")
            self.add_text(name, text)
            return
        self._claim(name)
        info = zipfile.ZipInfo(name)
        info.compress_type = zipfile.ZIP_STORED
        with open(src, "rb") as fin, self._zf.open(info, "w", force_zip64=True) as fout:
            shutil.copyfileobj(fin, fout, 1 << 20)
        self._entries.append(name)
        self.nbytes += self._zf.getinfo(name).file_size

    def note(self, text: str) -> None:
        self._notes.append(text)

    @property
    def notes(self) -> list[str]:
        """The notes so far (the manifest's ``notes``, besides any it was given)."""
        return list(self._notes)

    def has(self, name: str) -> bool:
        """Whether an entry or array of this name is written (or claimed)."""
        return name.strip("/") in self._names

    def finish(self, status: str) -> int:
        for arr in self._arrays:
            arr.close()
        self._put("terms.txt", terms_text().encode("utf-8"), reserved_ok=True)
        self._put("README.txt", README.encode("utf-8"), reserved_ok=True)
        manifest = dict(self.manifest)
        manifest.update(
            format=BUNDLE_FORMAT,
            pandorica_version=_version(),
            consent=self.consent.to_dict(),
            status=status,
            arrays=[
                {
                    "name": a.name,
                    "shape": list(a.shape),
                    "chunks": list(a.chunks),
                    "dtype": a.dtype.str,
                    "chunks_written": a.chunks_written,
                    "kind": a.attrs.get("kind"),
                }
                for a in self._arrays
            ],
            size_by_kind=dict(self.size_by_kind),
            notes=list(manifest.get("notes", [])) + self._notes,
            entries=list(self._entries),
        )
        info = zipfile.ZipInfo("manifest.json")
        info.compress_type = zipfile.ZIP_STORED
        self._zf.writestr(info, json.dumps(manifest, indent=1, default=str).encode("utf-8"))
        self._zf.close()
        self._zf = None
        os.replace(self.partial, self.path)
        return self.path.stat().st_size

    def abort(self) -> None:
        if self._zf is not None:
            with contextlib.suppress(Exception):
                self._zf.close()
            self._zf = None
        self.partial.unlink(missing_ok=True)


def _version() -> str:
    from pandorica import __version__

    return str(__version__)


class Bundle:
    """A finished bundle, read only by the names its manifest lists."""

    def __init__(self, path):
        self.path = Path(path)
        self._zf = zipfile.ZipFile(self.path)
        try:
            self._load()
        except BaseException:
            self._zf.close()
            raise

    def _load(self) -> None:
        # pandorica stores every entry; a compressed one (a deflate bomb) is a stranger's
        for entry in self._zf.infolist():
            if entry.compress_type != zipfile.ZIP_STORED:
                raise ValueError(
                    f"{self.path.name} is not a case bundle: its entry {entry.filename} is "
                    "compressed (pandorica stores every entry)"
                )
        try:
            info = self._zf.getinfo("manifest.json")
        except KeyError:
            raise ValueError(f"{self.path.name} is not a case bundle: no manifest.json") from None
        if info.file_size > _MAX_MANIFEST_BYTES:
            raise ValueError("manifest.json is too large")
        manifest = json.loads(self._zf.read(info))
        if not isinstance(manifest, dict) or manifest.get("format") != BUNDLE_FORMAT:
            raise ValueError(f"{self.path.name} is not a case bundle of format {BUNDLE_FORMAT}")
        entries = manifest.get("entries", [])
        arrays = manifest.get("arrays", [])
        if not isinstance(entries, list) or not all(isinstance(e, str) for e in entries):
            raise ValueError("manifest entries must be a list of names")
        ok = isinstance(arrays, list) and all(
            isinstance(a, dict) and isinstance(a.get("name"), str) for a in arrays
        )
        if not ok:
            raise ValueError("manifest arrays must be a list of objects with a name")
        self.manifest = manifest
        self._names = {"manifest.json", *entries}
        self._arrays = {a["name"] for a in arrays}

    def names(self) -> list[str]:
        return sorted(self._names)

    def read_bytes(self, name: str) -> bytes:
        if name not in self._names or name not in self._zf.NameToInfo:
            raise MissingBundleData(f"{name} is not an entry of the bundle")
        return self._zf.read(name)

    def array(self, name: str) -> ArrayReader:
        if name not in self._arrays:
            parts = name.split("/")
            section = parts[1] if len(parts) > 2 and parts[0] == "volumes" else None
            raise MissingBundleData(f"array {name} is not in the bundle", section)
        return ArrayReader(self._zf, name)

    def close(self) -> None:
        self._zf.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
