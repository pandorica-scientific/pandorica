"""
The volume writers of the export (1.12.0): one file written as the data come, complete or absent.

``_old_amira`` and ``_old_mrc`` are verbatim copies of the slab-file writers as they were
before the export wrote straight into its file (commit 2ff5844; removed in 1.18.1). They are
the reference: the new writers must give the same bytes, headers included.
"""

import shutil
from os import path as _osp
from pathlib import Path

import numpy as np
import pytest

from pandorica.io import _raw
from pandorica.io.amira import AmiraVolumeWriter, _lattice_header_lines
from pandorica.io.mrc import MrcVolumeWriter, _header_bytes, _write_mode


# --------------------------------------------------------------------------- #
# the reference: the writers of commit 2ff5844, verbatim
# --------------------------------------------------------------------------- #
def _old_amira(p, slabs, shape, pixel_size_A, *, dtype=np.uint8, header=None):
    if not p.endswith(".am"):
        raise ValueError(f"volume path must end in .am: {p!r}")
    nz, ny, nx = shape
    head_lines = _lattice_header_lines(nz, ny, nx, pixel_size_A, header, dtype=dtype)
    with open(p, "w", encoding="utf-8") as f:
        for line in head_lines:
            f.write(line + "\n")
    with open(p, "ab") as out:
        for sp in slabs:
            with open(sp, "rb") as src:
                shutil.copyfileobj(src, out, length=1 << 20)
        out.write(b"\n")


def _old_mrc(p, slabs, shape, pixel_size_A, *, dtype, label=None):
    from pandorica._version import version

    mode = _write_mode(dtype)
    stored = np.dtype("i1") if mode == 0 else np.dtype(dtype).newbyteorder("<")
    text = f"pandorica {version}" + (f": {label}" if label else "")
    nz, ny, nx = shape
    n = 0
    lo, hi, total, total_sq = np.inf, -np.inf, 0.0, 0.0
    chunk = (1 << 20) - ((1 << 20) % stored.itemsize)
    with open(p, "wb") as out:
        out.write(bytes(1024))
        for sp in slabs:
            with open(sp, "rb") as src:
                while True:
                    buf = src.read(chunk)
                    if not buf:
                        break
                    if mode == 0:  # unsigned 0..255 -> signed -128..127
                        u = np.frombuffer(buf, dtype=np.uint8) ^ np.uint8(0x80)
                        buf = u.tobytes()
                    vals = np.frombuffer(buf, dtype=stored).astype(np.float64)
                    if vals.size:
                        lo, hi = min(lo, vals.min()), max(hi, vals.max())
                        total += vals.sum()
                        total_sq += np.square(vals).sum()
                        n += vals.size
                    out.write(buf)
        if n != nz * ny * nx:
            raise ValueError(f"{_osp.basename(p)}: slabs hold {n} values, expected {nz * ny * nx}")
        mean = total / n if n else 0.0
        rms = float(np.sqrt(max(total_sq / n - mean * mean, 0.0))) if n else 0.0
        out.seek(0)
        out.write(_header_bytes(shape, mode, pixel_size_A, (lo, hi, mean, rms), text))


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
_SHAPE = (5, 300, 701)  # slabs of 2 and 3 slices: none a multiple of 1 MiB
_SIZES = [1, 777, (1 << 20) + 3, 65_536]  # writes that cut across the 1 MiB pieces


def _data(dt: str, shape=_SHAPE) -> np.ndarray:
    rng = np.random.default_rng(11)
    vals = rng.standard_normal(shape) * 300 + 100
    dtype = np.dtype(dt)
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        vals = np.clip(np.rint(vals), info.min, info.max)
    return vals.astype(dtype.newbyteorder("<"))


def _slab_files(tmp_path, data) -> list[str]:
    paths = []
    for i, part in enumerate((data[:2], data[2:])):
        sp = tmp_path / f"slab{i}.dat"
        sp.write_bytes(np.ascontiguousarray(part).tobytes())
        paths.append(str(sp))
    return paths


def _feed(writer, slabs: list[str]) -> None:
    """Every slab's bytes in writes of cycling sizes, ``end_slab`` after each slab."""
    k = 0
    for sp in slabs:
        raw = Path(sp).read_bytes()
        at = 0
        while at < len(raw):
            size = _SIZES[k % len(_SIZES)]
            writer.write(raw[at : at + size])
            at += size
            k += 1
        writer.end_slab()


def _new_writer(fmt, path, data, **kw):
    if fmt == "am":
        return AmiraVolumeWriter(path, data.shape, 12.5, dtype=data.dtype, **kw)
    return MrcVolumeWriter(path, data.shape, 12.5, dtype=data.dtype, label="stitched volume", **kw)


def _old(fmt, path, slabs, data):
    if fmt == "am":
        _old_amira(path, slabs, data.shape, 12.5, dtype=data.dtype)
    else:
        _old_mrc(path, slabs, data.shape, 12.5, dtype=data.dtype, label="stitched volume")


_CASES = [("am", dt) for dt in ("u1", "i2", "u2", "f4")] + [
    ("mrc", dt) for dt in ("u1", "i2", "u2", "f4", "f2")
]


# --------------------------------------------------------------------------- #
# same bytes as before
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("fmt", "dt"), _CASES)
def test_writers_match_the_slab_functions_of_before(tmp_path, fmt, dt):
    data = _data(dt)
    slabs = _slab_files(tmp_path, data)
    old, new = str(tmp_path / f"old.{fmt}"), str(tmp_path / f"new.{fmt}")
    _old(fmt, old, slabs, data)
    with _new_writer(fmt, new, data) as w:
        _feed(w, slabs)
    assert Path(new).read_bytes() == Path(old).read_bytes()
    assert not Path(new + ".partial").exists()


def test_empty_slab_adds_nothing(tmp_path):
    data = _data("u1")
    slabs = _slab_files(tmp_path, data)
    plain, extra = str(tmp_path / "plain.mrc"), str(tmp_path / "extra.mrc")
    with _new_writer("mrc", plain, data) as w:
        _feed(w, slabs)
    with _new_writer("mrc", extra, data) as w:
        w.end_slab()
        _feed(w, slabs[:1])
        w.end_slab()
        _feed(w, slabs[1:])
    assert Path(extra).read_bytes() == Path(plain).read_bytes()


def test_amira_header_has_unix_line_ends(tmp_path):
    data = _data("u1", shape=(2, 3, 4))
    p = str(tmp_path / "v.am")
    with _new_writer("am", p, data) as w:
        w.write(data.tobytes())
    raw = Path(p).read_bytes()
    head = raw[: raw.index(b"\n@1\n")]
    assert b"\r" not in head


# --------------------------------------------------------------------------- #
# complete or absent
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", ["am", "mrc"])
def test_no_file_after_an_error_inside_the_writer(tmp_path, fmt):
    data = _data("u1", shape=(4, 30, 40))
    p = str(tmp_path / f"v.{fmt}")
    with pytest.raises(RuntimeError, match="stop"), _new_writer(fmt, p, data) as w:
        w.write(data[:2].tobytes())
        raise RuntimeError("stop")
    assert not Path(p).exists()
    assert not Path(p + ".partial").exists()


@pytest.mark.parametrize("fmt", ["am", "mrc"])
def test_short_and_long_byte_counts_are_refused(tmp_path, fmt):
    data = _data("u1", shape=(4, 30, 40))
    p = str(tmp_path / f"v.{fmt}")
    w = _new_writer(fmt, p, data)
    w.write(data[:3].tobytes())
    with pytest.raises(ValueError, match="expected"):
        w.close()
    assert not Path(p).exists() and not Path(p + ".partial").exists()

    w = _new_writer(fmt, p, data)
    w.write(data.tobytes())
    with pytest.raises(ValueError, match="expected"):
        w.write(b"x")
    w.abort()
    assert not Path(p).exists() and not Path(p + ".partial").exists()


def test_earlier_output_stays_until_the_rename(tmp_path):
    data = _data("u1", shape=(4, 30, 40))
    p = tmp_path / "v.am"
    p.write_bytes(b"old")
    with _new_writer("am", str(p), data) as w:
        w.write(data[:2].tobytes())
        assert p.read_bytes() == b"old"
        w.write(data[2:].tobytes())
    assert p.read_bytes() != b"old" and p.read_bytes().endswith(data[2:].tobytes() + b"\n")


def test_failed_rename_keeps_the_partial(tmp_path, monkeypatch):
    def refuse(src, dst):
        raise PermissionError("file in use")

    monkeypatch.setattr(_raw, "replace", refuse)
    data = _data("u1", shape=(4, 30, 40))
    p = str(tmp_path / "v.am")
    w = _new_writer("am", p, data)
    w.write(data.tobytes())
    with pytest.raises(OSError, match=r"v\.am\.partial"):
        w.close()
    assert Path(p + ".partial").exists() and not Path(p).exists()
    assert Path(p + ".partial").read_bytes().endswith(data.tobytes() + b"\n")


def test_type_checked_before_the_partial_file(tmp_path):
    with pytest.raises(ValueError, match="int32"):
        MrcVolumeWriter(str(tmp_path / "v.mrc"), (1, 1, 1), 1.0, dtype=np.int32)
    with pytest.raises(ValueError, match="int8"):
        AmiraVolumeWriter(str(tmp_path / "v.am"), (1, 1, 1), 1.0, dtype=np.int8)
    assert list(tmp_path.iterdir()) == []


def test_mrc_statistics_follow_the_pieces_of_before(tmp_path):
    """Values near 1e7 with a spread of about 1: the standard deviation is the difference of two
    nearly equal float64 sums, so it shows the order the values were summed in. The writer must
    sum in the pieces of before to give the same header."""
    rng = np.random.default_rng(3)
    data = (1.0e7 + rng.standard_normal(_SHAPE)).astype("<f4")
    slabs = _slab_files(tmp_path, data)
    old, new = str(tmp_path / "old.mrc"), str(tmp_path / "new.mrc")
    _old("mrc", old, slabs, data)
    with _new_writer("mrc", new, data) as w:
        _feed(w, slabs)
    assert Path(new).read_bytes()[:1024] == Path(old).read_bytes()[:1024]


# --------------------------------------------------------------------------- #
# writing on a background thread
# --------------------------------------------------------------------------- #
class _RecordingSink:
    """A sink that records its calls; ``fail_on`` makes that write raise, ``gate`` holds every
    write until set."""

    def __init__(self, fail_on=None, gate=None):
        self.calls = []
        self.fail_on, self.gate = fail_on, gate
        self.writes = 0
        self.busy = False
        self.aborted_while_busy = None

    def write(self, buf):
        self.busy = True
        try:
            if self.gate is not None:
                self.gate.wait()
            self.writes += 1
            if self.writes == self.fail_on:
                raise OSError(28, "No space left on device")
            self.calls.append(("write", bytes(buf)))
        finally:
            self.busy = False

    def end_slab(self):
        self.calls.append(("end_slab",))

    def close(self):
        self.calls.append(("close",))

    def abort(self):
        self.aborted_while_busy = self.busy
        self.calls.append(("abort",))


def test_background_writer_keeps_the_order():
    sink = _RecordingSink()
    expected = []
    with _raw.BackgroundWriter(sink, max_pending_bytes=1000) as w:
        for i in range(50):
            buf = bytes([i]) * (1 + 37 * i % 300)
            w.write(buf)
            expected.append(("write", buf))
            if i % 7 == 3:
                w.end_slab()
                expected.append(("end_slab",))
    assert sink.calls == [*expected, ("close",)]


def test_background_writer_raises_the_sink_error_without_hanging():
    import threading

    sink = _RecordingSink(fail_on=3)
    caught = []

    def run():
        w = _raw.BackgroundWriter(sink, max_pending_bytes=250)
        try:
            for _ in range(23):
                w.write(b"x" * 100)
            w.close()
        except OSError as e:
            caught.append(e)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(5)
    assert not t.is_alive(), "the caller hung on a failed writer"
    assert len(caught) == 1 and caught[0].errno == 28
    assert ("abort",) in sink.calls and ("close",) not in sink.calls
    assert sink.aborted_while_busy is False  # the worker had stopped before the abort


class _WatchedFuture:
    """A write's future that notes, the first time the caller waits on it unwritten, the writes
    the caller had finished by then."""

    def __init__(self, future, done, waited):
        self._future, self._done, self._waited = future, done, waited

    def done(self):
        return self._future.done()

    def cancel(self):
        return self._future.cancel()

    def result(self):
        if not self._future.done() and not self._waited:
            self._waited.append(list(self._done))
        return self._future.result()


def test_background_writer_holds_at_most_the_bound(monkeypatch):
    import threading
    import time

    gate = threading.Event()  # the sink writes nothing until it is set
    sink = _RecordingSink(gate=gate)
    w = _raw.BackgroundWriter(sink, max_pending_bytes=250)
    done, waited = [], []
    submit = w._pool.submit
    monkeypatch.setattr(
        w._pool, "submit", lambda *a, **k: _WatchedFuture(submit(*a, **k), done, waited)
    )

    def three_writes():
        for k in range(3):
            w.write(b"y" * 100)
            done.append(k)

    t = threading.Thread(target=three_writes, daemon=True)
    t.start()
    try:
        deadline = time.monotonic() + 10.0  # generous: a loaded machine may start it late
        while not waited and t.is_alive() and time.monotonic() < deadline:
            time.sleep(0.005)
        assert waited == [[0, 1]]  # the third waits: 300 bytes would pass the bound
        assert done == [0, 1]
    finally:  # a failed check must not leave the writer's thread held at exit
        gate.set()
    t.join(10)
    assert done == [0, 1, 2]
    w.close()

    gate.clear()
    w = _raw.BackgroundWriter(_RecordingSink(gate=gate), max_pending_bytes=250)
    t = threading.Thread(target=w.write, args=(b"z" * 1000,), daemon=True)
    t.start()
    try:
        t.join(10)  # larger than the bound, nothing waiting: accepted while the sink is held
        assert not t.is_alive()
    finally:
        gate.set()
    w.close()


def test_background_writer_aborts_the_sink_even_when_interrupted_again(monkeypatch):
    """A second Ctrl-C while the writer waits for its worker must still remove the partial file."""
    sink = _RecordingSink()
    w = _raw.BackgroundWriter(sink)
    w.write(b"a" * 10)
    real_shutdown = w._pool.shutdown

    def interrupted(*args, **kwargs):
        real_shutdown(*args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(w._pool, "shutdown", interrupted)
    with pytest.raises(KeyboardInterrupt):
        w.abort()
    assert ("abort",) in sink.calls
