# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The run report's resource monitor: memory, processor, disk and graphics memory over a run."""

import os
import subprocess
import sys
import time

import pytest

from pandorica.stitch.report import resources as res
from pandorica.stitch.report.resources import ResourceMonitor

_MB = 1 << 20


def _busy(seconds: float) -> None:
    """Spin until this process has used ``seconds`` of processor time (not of clock time: on a
    machine shared with other tests a clock second can hold much less)."""
    end = time.process_time() + seconds
    x = 0
    while time.process_time() < end:
        x += 1


def test_a_busy_second_shows_the_processor_time_it_used():
    # Compared with the time this process really got: on a machine busy with other tests it
    # gets less than a core, and the monitor must say so.
    t0, c0 = time.perf_counter(), time.process_time()
    with ResourceMonitor() as mon:
        _busy(1.0)
    wall, used = time.perf_counter() - t0, time.process_time() - c0
    s = mon.summary()
    assert s["cpu_s"] == pytest.approx(used, abs=0.15)
    assert s["cores"] == pytest.approx(used / wall, abs=0.25)


def test_memory_is_measured():
    with ResourceMonitor() as mon:
        time.sleep(0.3)
    assert mon.summary()["peak_mem"] > 10 * _MB
    assert all(s["mem"] > 0 for s in mon.samples)


def test_bytes_written_by_this_process_are_counted(tmp_path):
    if res.process_io(os.getpid()) is None:
        pytest.skip("no per-process disk counters on this system")
    with ResourceMonitor(output_dir=str(tmp_path)) as mon, open(tmp_path / "f.bin", "wb") as f:
        f.write(os.urandom(20 * _MB))
        f.flush()
        os.fsync(f.fileno())
    s = mon.summary()
    assert s["written"] >= 20 * _MB
    assert s["drive_free"] > 0


def test_a_child_process_s_time_is_counted():
    # The child spins for 0.7 s of processor time, says so, and waits; the monitor stops while
    # it waits, however long the spin took on a busy machine.
    children = []
    try:
        with ResourceMonitor(pids=lambda: [c.pid for c in children]) as mon:
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        "import time\nend = time.process_time() + 0.7\n"
                        "while time.process_time() < end: pass\nprint('spun', flush=True)\n"
                        "time.sleep(60)",
                    ],
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            assert children[0].stdout.readline().strip() == "spun"
    finally:
        for c in children:
            c.kill()
            c.wait()
    assert mon.summary()["cpu_s"] >= 0.6


def test_a_long_run_keeps_at_most_max_samples():
    mon = ResourceMonitor(interval=0.005, max_samples=20)
    with mon:
        time.sleep(0.5)
    assert len(mon.samples) <= 20
    assert mon.interval > 0.005


def test_sample_now_marks_step_boundaries_exactly(tmp_path):
    if res.process_io(os.getpid()) is None:
        pytest.skip("no per-process disk counters on this system")
    mon = ResourceMonitor(interval=10.0)  # the thread itself samples once, at the start
    with mon:
        a = mon.sample_now()
        with open(tmp_path / "a.bin", "wb") as f:
            f.write(os.urandom(4 * _MB))
            f.flush()
            os.fsync(f.fileno())
        b = mon.sample_now()
        with open(tmp_path / "b.bin", "wb") as f:
            f.write(os.urandom(12 * _MB))
            f.flush()
            os.fsync(f.fileno())
        c = mon.sample_now()
    first, second = mon.per_step([("a", a, b), ("b", b, c)])
    assert 4 * _MB <= first["written"] < 8 * _MB
    assert 12 * _MB <= second["written"] < 16 * _MB


def test_no_graphics_card_is_queried_on_the_processor(monkeypatch):
    import torch

    def boom(*a, **k):
        raise AssertionError("a graphics card was queried")

    monkeypatch.setattr(torch.mps, "driver_allocated_memory", boom)
    monkeypatch.setattr(torch.cuda, "memory_allocated", boom)
    with ResourceMonitor(device="cpu") as mon:
        time.sleep(0.1)
    assert mon.summary()["gpu_peak"] is None
    assert all(s["gpu"] is None for s in mon.samples)


def test_a_failing_sample_is_skipped_and_stop_never_raises(monkeypatch, tmp_path):
    def boom(pid):
        raise OSError("gone")

    monkeypatch.setattr(res, "_process_stats", boom)
    mon = ResourceMonitor(output_dir=str(tmp_path / "never-made"), interval=0.01)
    mon.start()
    time.sleep(0.1)
    mon.stop()
    mon.stop()
    s = mon.summary()
    assert s["drive_free"] is None
    assert s["peak_mem"] == 0


def test_the_series_has_one_value_per_sample_for_each_measure():
    with ResourceMonitor(interval=0.02) as mon:
        _busy(0.3)
    ser = mon.series()
    n = len(ser["t"])
    assert n == len(mon.samples) > 3
    assert {k: len(v) for k, v in ser.items()} == dict.fromkeys(ser, n)
    assert max(ser["cores"]) > 0  # how far above depends on the machine's load


def test_samples_are_stored_in_time_order_when_two_threads_sample_at_once():
    now = [0.0]
    inner = []

    def pids():
        # The other thread samples while this sample is starting (before it takes the lock).
        if not inner:
            inner.append(True)
            now[0] = 1.0
            mon.sample_now()
        return []

    mon = ResourceMonitor(pids=pids, origin=0.0, clock=lambda: now[0])
    mon.sample_now()
    times = [s["t"] for s in mon.samples]
    assert times == sorted(times)
