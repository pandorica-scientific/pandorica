# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The case bundle file: written to a partial name, renamed when complete."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from pandorica.share.bundle import (
    BUNDLE_BUDGET_BYTES,
    BUNDLE_FORMAT,
    Bundle,
    BundleWriter,
    redact_home,
)
from pandorica.share.errors import MissingBundleData
from pandorica.share.terms import Consent, terms_text

CONSENT = Consent(terms_version=1, answer="yes", agreed_at="2026-12-14T10:00:00")


def test_constants():
    assert BUNDLE_FORMAT == 1 and BUNDLE_BUDGET_BYTES == 8_000_000_000


def test_the_bundle_appears_only_when_finished(tmp_path):
    path = tmp_path / "case.zip"
    w = BundleWriter(path, CONSENT)
    w.add_text("run/stitch_log.txt", "hello")
    assert not path.exists() and (tmp_path / "case.zip.partial").exists()
    size = w.finish("finished")
    assert path.exists() and not (tmp_path / "case.zip.partial").exists()
    assert size == path.stat().st_size


def test_abort_leaves_nothing(tmp_path):
    path = tmp_path / "case.zip"
    w = BundleWriter(path, CONSENT)
    w.add_text("run/x.txt", "x")
    w.abort()
    assert list(tmp_path.iterdir()) == []


def test_the_manifest_holds_the_consent_and_the_status(tmp_path):
    path = tmp_path / "case.zip"
    w = BundleWriter(path, CONSENT)
    w.manifest["settings"] = {"downscale": 1}
    w.note("full-resolution boxes left out")
    w.add_bytes("inputs/a.am", b"abc")
    arr = w.array("volumes/s1/quarter", (2, 4, 4), (1, 256, 256), "<u2", {"kind": "quarter"})
    arr.write_region((0, 0, 0), np.ones((1, 4, 4), np.uint16))
    arr.write_region((1, 0, 0), np.ones((1, 4, 4), np.uint16))
    w.finish("stopped")
    with Bundle(path) as b:
        m = b.manifest
        assert m["format"] == BUNDLE_FORMAT
        assert m["status"] == "stopped"
        assert m["consent"] == CONSENT.to_dict()
        assert m["settings"] == {"downscale": 1}
        assert m["notes"] == ["full-resolution boxes left out"]
        assert m["size_by_kind"] == {"quarter": 2 * 256 * 256 * 2}
        assert "inputs/a.am" in b.names() and "README.txt" in b.names()
        assert b.read_bytes("inputs/a.am") == b"abc"
        r = b.array("volumes/s1/quarter")
        assert r.read((0, 0, 0), (2, 4, 4)).sum() == 32
        with pytest.raises(MissingBundleData):
            b.array("volumes/s9/full")
        with pytest.raises(MissingBundleData):
            b.read_bytes("../../etc/passwd")


def test_terms_txt_is_the_agreed_text(tmp_path):
    path = tmp_path / "case.zip"
    BundleWriter(path, CONSENT).finish("finished")
    with Bundle(path) as b:
        assert b.read_bytes("terms.txt").decode() == terms_text()
        readme = b.read_bytes("README.txt").decode()
        assert "Zarr" in readme and "volumes/" in readme


def test_entries_are_stored_uncompressed(tmp_path):
    path = tmp_path / "case.zip"
    w = BundleWriter(path, CONSENT)
    w.add_text("run/a.txt", "a" * 10000)
    a = w.array("volumes/s/full", (4, 8, 8), (4, 8, 8), "u1")
    a.write_chunk((0, 0, 0), np.zeros((4, 8, 8), np.uint8))
    w.finish("finished")
    with zipfile.ZipFile(path) as zf:
        assert zf.namelist()
        assert all(i.compress_type == zipfile.ZIP_STORED for i in zf.infolist())


def test_add_file_copies_bytes_or_redacts(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    src = tmp_path / "log.txt"
    src.write_text(f"at {home}/data/x\n")
    path = tmp_path / "case.zip"
    w = BundleWriter(path, CONSENT)
    w.add_file("inputs/raw.txt", src)
    w.add_file("run/log.txt", src, redact=True)
    w.finish("finished")
    with Bundle(path) as b:
        assert str(home) in b.read_bytes("inputs/raw.txt").decode()
        assert b.read_bytes("run/log.txt").decode() == "at ~/data/x\n"


def test_text_copies_replace_the_home_folder(tmp_path, monkeypatch):
    home = tmp_path / "home" / "jane"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    text = f"in {home}/data and {home} and {home}2/other and {home.resolve()}/z"
    out = redact_home(text)
    assert out == f"in ~/data and ~ and {home}2/other and ~/z"
    path = tmp_path / "case.zip"
    w = BundleWriter(path, CONSENT)
    w.add_text("run/log.txt", text)
    w.add_text("run/keep.txt", text, redact=False)
    w.finish("finished")
    with Bundle(path) as b:
        assert b.read_bytes("run/log.txt").decode() == out
        assert b.read_bytes("run/keep.txt").decode() == text


@pytest.mark.parametrize(
    "form, want",
    [
        ("C:\\Users\\Jane\\data", "~\\data"),
        ("C:\\\\Users\\\\Jane", "~"),
        ("C:/Users/Jane/x", "~/x"),
        ("c:\\users\\jane\\x", "~\\x"),
        ("C:\\Users\\Janet\\x", "C:\\Users\\Janet\\x"),
    ],
)
def test_windows_home_forms_are_replaced_and_a_longer_name_is_not(form, want):
    assert redact_home(form, home="C:\\Users\\Jane") == want


def test_a_posix_name_that_only_starts_like_the_home_is_kept():
    assert redact_home("/Users/jane2/x /Users/jane/x", home="/Users/jane") == ("/Users/jane2/x ~/x")


def test_the_manifest_is_valid_json_and_names_every_entry(tmp_path):
    path = tmp_path / "case.zip"
    w = BundleWriter(path, CONSENT)
    w.add_bytes("inputs/a.bin", b"1")
    w.finish("failed")
    with zipfile.ZipFile(path) as zf:
        m = json.loads(zf.read("manifest.json"))
        assert set(m["entries"]) <= set(zf.namelist())
        assert m["status"] == "failed"


def test_size_by_kind_and_nbytes_are_running_totals(tmp_path):
    w = BundleWriter(tmp_path / "case.zip", CONSENT)
    assert w.nbytes == 0 and w.size_by_kind == {}
    a = w.array("volumes/s/full", (4, 8, 8), (4, 8, 8), "u1", {"kind": "full"})
    a.write_chunk((0, 0, 0), np.zeros((4, 8, 8), np.uint8))
    assert w.size_by_kind == {"full": 256} and w.nbytes == 256
    w.add_bytes("inputs/a", b"12345")
    assert w.nbytes == 261 and w.size_by_kind == {"full": 256}
    src = tmp_path / "f.bin"
    src.write_bytes(b"abc")
    w.add_file("inputs/f", src)
    assert w.nbytes == 264
    w.finish("finished")
    with Bundle(tmp_path / "case.zip") as b:
        assert b.manifest["size_by_kind"] == {"full": 256}


@pytest.mark.parametrize(
    "bad",
    [
        b"{not json",
        b"[1, 2]",
        b'{"format": 1, "arrays": [1]}',
        b'{"format": 1, "entries": 5}',
        b'{"format": 1, "entries": [1], "arrays": []}',
        b'{"format": 1, "arrays": [{"name": 3}]}',
    ],
)
def test_a_crafted_manifest_raises_value_error_and_closes_the_zip(tmp_path, bad):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("manifest.json", bad)
    with pytest.raises(ValueError):
        Bundle(path)
    path.unlink()  # a still-open handle would not stop this on macOS, so check the leak below
    import gc
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        gc.collect()


def test_an_oversized_manifest_closes_the_zip(tmp_path, monkeypatch):
    import pandorica.share.bundle as mod

    monkeypatch.setattr(mod, "_MAX_MANIFEST_BYTES", 10)
    path = tmp_path / "big.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("manifest.json", b'{"format": 1, "pad": "' + b"x" * 50 + b'"}')
    closed = []
    real = zipfile.ZipFile.close
    monkeypatch.setattr(zipfile.ZipFile, "close", lambda self: (closed.append(1), real(self))[1])
    with pytest.raises(ValueError):
        Bundle(path)
    assert closed


def test_duplicate_entry_names_are_refused(tmp_path):
    w = BundleWriter(tmp_path / "case.zip", CONSENT)
    w.add_bytes("run/a", b"1")
    with pytest.raises(ValueError, match="twice"):
        w.add_text("run/a", "2")
    w.array("volumes/s/full", (1, 1, 1), (1, 1, 1), "u1")
    with pytest.raises(ValueError, match="twice"):
        w.array("volumes/s/full", (1, 1, 1), (1, 1, 1), "u1")
    for name in ("manifest.json", "terms.txt", "README.txt"):
        with pytest.raises(ValueError):
            w.add_bytes(name, b"x")
    w.abort()


def test_finish_failing_partway_then_abort_leaves_nothing(tmp_path):
    path = tmp_path / "case.zip"
    w = BundleWriter(path, CONSENT)
    w.manifest["bad"] = object()
    w.manifest["x"] = {1, 2}
    # a manifest json cannot hold a bare object() once default=str is gone; force a failure
    w.consent = None
    with pytest.raises(AttributeError):
        w.finish("finished")
    w.abort()
    assert list(tmp_path.iterdir()) == []


def test_an_array_with_no_chunks_still_has_its_zarray(tmp_path):
    path = tmp_path / "case.zip"
    w = BundleWriter(path, CONSENT)
    w.array("volumes/s/full", (4, 8, 8), (4, 8, 8), "u2", {"kind": "full"})
    w.finish("finished")
    with Bundle(path) as b:
        r = b.array("volumes/s/full")
        with pytest.raises(MissingBundleData):
            r.read((0, 0, 0), (1, 1, 1))


def test_redact_home_works_when_the_home_ends_with_a_separator():
    assert redact_home("/Users/jane/x", home="/Users/jane/") == "~/x"
    assert redact_home("C:\\Users\\Jane\\x", home="C:\\Users\\Jane\\") == "~\\x"


@pytest.mark.parametrize("name", ["README.txt", "manifest.json", "volumes/s/full/0.0.0"])
def test_a_compressed_entry_is_refused_naming_it(tmp_path, name):
    """Pandorica stores every entry: a compressed one is a stranger's (a deflate bomb)."""
    path = tmp_path / "case.zip"
    w = BundleWriter(path, CONSENT)
    w.array("volumes/s/full", (4, 8, 8), (4, 8, 8), "u1").write_chunk(
        (0, 0, 0), np.zeros((4, 8, 8), np.uint8)
    )
    w.finish("finished")
    crafted = tmp_path / "crafted.zip"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(crafted, "w") as zout:
        for info in zin.infolist():
            kind = zipfile.ZIP_DEFLATED if info.filename == name else zipfile.ZIP_STORED
            zout.writestr(info.filename, zin.read(info), compress_type=kind)
    with pytest.raises(ValueError, match=name):
        Bundle(crafted)


def test_html_copies_also_lose_the_escaped_home_folder():
    home = "C:\\Users\\O'Brien"
    page = (
        "<td>C:\\Users\\O&#39;Brien\\data</td> <td>C:\\Users\\O&#x27;Brien</td> "
        "<td>C:\\Users\\O&#39;Briens\\x</td>"
    )
    want = "<td>~\\data</td> <td>~</td> <td>C:\\Users\\O&#39;Briens\\x</td>"
    assert redact_home(page, home=home, html=True) == want
    assert redact_home(page, home=home) == page  # a text file has no escaped forms


def test_the_report_page_copy_loses_the_escaped_home_folder(tmp_path, monkeypatch):
    import html

    home = tmp_path / "home" / "o'brien & co"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    escaped = html.escape(str(home))  # &#x27; and &amp;
    markup = str(home).replace("&", "&amp;").replace("'", "&#39;")  # as the page's Jinja
    page = f"<p>{escaped}/a</p><p>{markup}/b</p><p>{home}/c</p>"
    path = tmp_path / "case.zip"
    w = BundleWriter(path, CONSENT)
    w.add_text("run/stitch_report.html", page)
    w.finish("finished")
    with Bundle(path) as b:
        assert b.read_bytes("run/stitch_report.html").decode() == "<p>~/a</p><p>~/b</p><p>~/c</p>"
