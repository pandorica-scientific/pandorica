# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The read recorder: what the image steps read of a section is kept, once."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from pandorica.io.mrc import LazyMrcVolume
from pandorica.io.volume import open_volume_file, recording, volume_overlay
from pandorica.share.bundle import Bundle, BundleWriter
from pandorica.share.capture import (
    RecordingVolume,
    ReadRecorder,
    header_attributes,
    header_stub,
)
from pandorica.share.terms import Consent
from tests.mrc_helpers import make_mrc

CONSENT = Consent(terms_version=1, answer="yes", agreed_at="2026-12-14T10:00:00")


def _data(shape=(9, 40, 40)):
    return np.random.default_rng(3).integers(0, 255, shape).astype(np.uint8)


def _setup(tmp_path, shape=(9, 40, 40)):
    p = make_mrc(tmp_path / "s1.mrc", _data(shape))
    w = BundleWriter(tmp_path / "case.zip", CONSENT)
    warnings: list[str] = []
    rec = ReadRecorder(w, {p: "s1"}, warn=warnings.append)
    return p, w, rec, warnings


@pytest.mark.parametrize("d", [1, 2])
def test_a_recording_volume_reads_what_the_reader_reads(tmp_path, d):
    p, w, rec, _ = _setup(tmp_path)
    plain = LazyMrcVolume(p, downscale=d)
    with recording(rec):
        vol = open_volume_file(p, d)
        assert isinstance(vol, RecordingVolume)
        assert vol.shape == plain.shape and vol.dtype == plain.dtype and len(vol) == len(plain)
        for key in (3, slice(None, 2), slice(-2, None)):
            assert np.array_equal(vol[key], plain[key])
        assert np.array_equal(np.asarray(vol), np.asarray(plain))
    w.abort()


def test_the_image_planes_are_stored_once_at_their_downscale(tmp_path):
    p, w, rec, _ = _setup(tmp_path)
    with recording(rec):
        vol = open_volume_file(p, 2)  # 5 decimated planes of 20 x 20
        a = vol[-5:]
        b = vol[-5:]
    assert np.array_equal(a, b)
    arr = rec._arrays[("s1", 2)]
    assert arr.name == "volumes/s1/read_d2" and arr.shape == (5, 20, 20)
    assert arr.chunks == (1, 256, 256) and arr.chunks_written == 5
    assert w.size_by_kind["read"] > 0
    w.finish("finished")
    with zipfile.ZipFile(tmp_path / "case.zip") as zf:
        assert "volumes/s1/read_d2/.zarray" in zf.namelist()


def test_export_planes_go_to_the_taps_and_are_not_stored(tmp_path):
    p, w, rec, _ = _setup(tmp_path)
    seen = []

    class Tap:
        def planes(self, section, downscale, ks, planes):
            seen.append((section, downscale, list(ks), planes.shape))

    rec.phase = "export"
    rec.taps.append(Tap())
    with recording(rec):
        vol = open_volume_file(p, 1)
        vol[2:5]
        vol[7]
    assert seen == [("s1", 1, [2, 3, 4], (3, 40, 40)), ("s1", 1, [7], (1, 40, 40))]
    assert rec._arrays == {} and w.size_by_kind.get("read", 0) == 0
    w.abort()


def test_headers_are_kept_at_the_first_open(tmp_path):
    p, w, rec, _ = _setup(tmp_path)
    with recording(rec):
        open_volume_file(p, 2)
        open_volume_file(p, 1)
    h = rec.headers[p]
    assert h["format"] == "mrc" and h["dtype"] == "|u1"
    assert h["dims"] == [9, 40, 40] and h["shape"] == [9, 40, 40]  # full resolution
    assert h["pixel_size"] == 10.0 and h["spacing"] == [10.0, 10.0, 10.0]
    assert h["imod_origin"] == [0.0, 0.0, 0.0] and h["tilt_angles"] == [0.0, 0.0, 0.0]
    assert h["origin"] == [0.0, 0.0, 0.0] and "flipped_rows" in h
    w.abort()


def test_amira_headers(tmp_path):
    from tests.test_lazy_volume import _write_lattice

    p = _write_lattice(tmp_path, "byte", (6, 8, 10))
    h = header_attributes(open_volume_file(p, 2))
    assert h["format"] == "amira" and h["shape"] == [6, 8, 10]
    assert h["pixel_size"] is not None and len(h["origin"]) == 3
    assert len(h["physical_size"]) == 3
    assert "dims" not in h


def test_header_stub_of_an_amira_file_is_its_header_only(tmp_path):
    from tests.test_lazy_volume import _write_lattice

    p = _write_lattice(tmp_path, "byte", (6, 8, 10))
    stub = header_stub(p, open_volume_file(p))
    raw = Path(p).read_bytes()
    assert raw.startswith(stub) and len(stub) < len(raw) - 6 * 8 * 10 + 1
    assert stub.rstrip().endswith(b"@1") and len(stub) <= 32768


def test_header_stub_of_an_mrc_file_is_1024_bytes_plus_extended(tmp_path):
    p = make_mrc(tmp_path / "e.mrc", _data(), ext=b"x" * 128, ext_type=b"FEI1")
    stub = header_stub(p, open_volume_file(p))
    assert len(stub) == 1024 + 128 and Path(p).read_bytes().startswith(stub)
    p2 = make_mrc(tmp_path / "n.mrc", _data())
    assert len(header_stub(p2, open_volume_file(p2))) == 1024


def test_without_a_recorder_open_volume_file_is_unchanged(tmp_path):
    p = make_mrc(tmp_path / "s1.mrc", _data())
    assert type(open_volume_file(p, 2)) is LazyMrcVolume


def test_an_overlay_answers_first(tmp_path):
    p, w, _rec, _ = _setup(tmp_path)
    sentinel = object()
    asked = []

    def resolver(path, d):
        asked.append((path, d))
        return sentinel

    with volume_overlay(resolver):
        assert open_volume_file(p, 2) is sentinel
    assert asked == [(p, 2)] and type(open_volume_file(p)) is LazyMrcVolume
    with volume_overlay(lambda path, d: None):
        assert type(open_volume_file(p)) is LazyMrcVolume
    w.abort()


def test_nested_recording_is_refused(tmp_path):
    p, w, rec, _ = _setup(tmp_path)
    with recording(rec), pytest.raises(RuntimeError), recording(rec):
        pass
    assert type(open_volume_file(p)) is LazyMrcVolume  # uninstalled
    w.abort()


def test_a_volume_that_is_not_a_section_is_not_recorded(tmp_path):
    _p, w, rec, _ = _setup(tmp_path)
    other = make_mrc(tmp_path / "stitched.mrc", _data())
    with recording(rec):
        assert type(open_volume_file(other)) is LazyMrcVolume
    assert other not in rec.headers
    w.abort()


def test_a_recorder_that_fails_turns_sharing_off_and_the_read_succeeds(tmp_path):
    p, _w, rec, warnings = _setup(tmp_path)

    class Bad:
        def planes(self, *a):
            raise OSError("disk full")

    rec.phase = "export"
    rec.taps.append(Bad())
    plain = LazyMrcVolume(p)
    with recording(rec):
        vol = open_volume_file(p)
        assert np.array_equal(vol[1:3], plain[1:3])
        assert np.array_equal(vol[4], plain[4])
    assert warnings == ["the case bundle was left out: OSError: disk full"]
    assert rec.failed and not (tmp_path / "case.zip.partial").exists()


def test_a_resampled_section_s_export_planes_skip_the_taps(tmp_path):
    # its planes are the file's own grid; the taps follow the stitch's (1.17.0)
    p, w, rec, warnings = _setup(tmp_path)
    seen = []

    class Tap:
        def planes(self, section, d, ks, planes):
            seen.append(section)

    rec.phase = "export"
    rec.taps.append(Tap())
    with recording(rec):
        open_volume_file(p)[2]
        rec.resampled = {"s1"}
        open_volume_file(p)[3]
    assert seen == ["s1"] and not warnings
    w.abort()


def test_a_flipped_section_s_planes_are_stored_as_the_file_holds_them_and_tapped_flipped(
    tmp_path,
):
    # the bundle keeps the file's own values (a replay finds the flip again); the stitched
    # volume's taps see what the stitch reads (1.17.0)
    p, w, rec, warnings = _setup(tmp_path)
    seen = []

    class Tap:
        def planes(self, section, d, ks, planes):
            seen.append(np.array(planes))

    rec.flipped = {"s1": 300.0}
    with recording(rec):
        open_volume_file(p)[2]
    rec.phase = "export"
    rec.taps.append(Tap())
    with recording(rec):
        open_volume_file(p)[3]
    plain = LazyMrcVolume(p)
    assert np.array_equal(seen[0][0], np.clip(300 - plain[3].astype(int), 0, 255)) and not warnings
    w.finish("finished")
    with Bundle(tmp_path / "case.zip") as b:
        assert np.array_equal(
            b.array("volumes/s1/read_d1").read((2, 0, 0), (3, 40, 40)), plain[2:3]
        )


def test_a_failing_report_never_reaches_the_reader_s_caller(tmp_path):
    p, w, rec, warnings = _setup(tmp_path)
    plain = LazyMrcVolume(p)

    def boom(*args):
        raise ValueError("report broke")

    rec.on_read = boom
    with recording(rec):
        vol = open_volume_file(p)
        assert np.array_equal(vol[2:4], plain[2:4])
    assert warnings == ["the case bundle was left out: ValueError: report broke"]
    assert not (tmp_path / "case.zip.partial").exists()
    w.abort()


def test_a_warning_that_cannot_be_written_still_removes_the_partial_bundle(tmp_path):
    _p, w, rec, _ = _setup(tmp_path)

    def full_drive(message):
        raise OSError(28, "No space left on device")

    rec.warn = full_drive
    rec.fail(RuntimeError("no bundle today"))  # never raises: sharing never fails a run
    assert rec.failed and not w.partial.exists()


def test_a_session_whose_warning_cannot_be_written_still_removes_its_bundle(tmp_path):
    from pandorica.share.session import ShareSession

    class FullDrive:
        def warn(self, message):
            raise OSError(28, "No space left on device")

    session = ShareSession(CONSENT, FullDrive(), dict)
    session.writer = BundleWriter(tmp_path / "case.zip", CONSENT)
    session.state = "open"
    session._fail(RuntimeError("no bundle today"))  # before the recorder: never raises
    assert session.state == "off" and not session.writer.partial.exists()


def test_a_recording_volume_without_a_reader_does_not_recurse(tmp_path):
    import copy

    p, w, rec, _ = _setup(tmp_path)
    with recording(rec):
        vol = open_volume_file(p)
    bare = object.__new__(RecordingVolume)
    assert getattr(bare, "_reader", None) is None
    with pytest.raises(AttributeError):
        bare.shape  # noqa: B018
    clone = copy.copy(vol)
    assert clone.shape == vol.shape
    w.abort()
