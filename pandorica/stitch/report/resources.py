# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The resources a run uses: memory, processor, disk and graphics memory, sampled over time.

A thread reads the counters of the run's processes (this one and the cut pool's workers) every
quarter of a second, and the run asks for a reading at each step boundary, so the numbers of a
step do not depend on the sampling interval. One reading of one process costs a few microseconds.

Disk bytes are the operating system's own counters of each process: ``proc_pid_rusage`` on macOS
(read and written to the disk), psutil's ``io_counters`` elsewhere (on Windows they include other
input and output). Memory is the physical footprint on macOS (what Activity Monitor shows) and the
resident size elsewhere, summed over the processes, so a shared library counts once per process.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import suppress

import numpy as np
import psutil

_RUSAGE_INFO_V2 = 2


class _RusageInfoV2(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "user_time",
            "system_time",
            "pkg_idle_wkups",
            "interrupt_wkups",
            "pageins",
            "wired_size",
            "resident_size",
            "phys_footprint",
            "proc_start_abstime",
            "proc_exit_abstime",
            "child_user_time",
            "child_system_time",
            "child_pkg_idle_wkups",
            "child_interrupt_wkups",
            "child_pageins",
            "child_elapsed_abstime",
            "diskio_bytesread",
            "diskio_byteswritten",
        )
    ]


_libproc = None


def _macos_usage(pid: int) -> _RusageInfoV2 | None:
    global _libproc
    if _libproc is None:
        _libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    info = _RusageInfoV2()
    if _libproc.proc_pid_rusage(int(pid), _RUSAGE_INFO_V2, ctypes.byref(info)) != 0:
        return None
    return info


def _process_stats(pid: int) -> tuple[int, int | None, int | None]:
    """``(memory in use, bytes read, bytes written)`` of a process; the disk bytes are ``None``
    where the system keeps no count. Raises :class:`psutil.Error` or :class:`OSError` for a
    process that is gone."""
    if sys.platform == "darwin":
        info = _macos_usage(pid)
        if info is None:
            raise psutil.NoSuchProcess(pid)
        return int(info.phys_footprint), int(info.diskio_bytesread), int(info.diskio_byteswritten)
    proc = psutil.Process(pid)
    mem = int(proc.memory_info().rss)
    try:
        io = proc.io_counters()
    except (AttributeError, psutil.AccessDenied):
        return mem, None, None
    return mem, int(io.read_bytes), int(io.write_bytes)


def process_io(pid: int) -> tuple[int, int] | None:
    """Bytes read and written by a process, or ``None`` where the system keeps no count."""
    try:
        _, read, written = _process_stats(pid)
    except (psutil.Error, OSError):
        return None
    return None if read is None else (read, written)


def process_memory(pid: int) -> int | None:
    """Memory a process uses (physical footprint on macOS, resident size elsewhere)."""
    try:
        return _process_stats(pid)[0]
    except (psutil.Error, OSError):
        return None


def _gpu_bytes(device: str) -> int | None:
    """Graphics memory in use, only on a device the run uses and only once torch is loaded (a
    reading never starts the device)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    if device == "cuda" and torch.cuda.is_initialized():
        return int(torch.cuda.memory_allocated())
    if device == "mps" and torch.backends.mps.is_available():
        return int(torch.mps.driver_allocated_memory())
    return None


class ResourceMonitor:
    """
    Samples the run's processes on a thread, and on request at step boundaries.

    :param pids: the worker processes to count with this one (see :meth:`set_pids`).
    :param device: the device the run computes on (``"cpu"``, ``"cuda"`` or ``"mps"``); graphics
        memory is read only for ``cuda`` and ``mps``.
    :param output_dir: the folder whose drive's free space is noted when the monitor stops.
    :param interval: seconds between the thread's samples; doubled each time the samples reach
        ``max_samples``, when every other sample (but those taken on request) is dropped.
    :param origin: the clock value sample times count from (default: when :meth:`start` runs),
        so they can share a clock with the run's steps.
    """

    def __init__(
        self,
        pids: Callable[[], Sequence[int]] = list,
        device: str = "cpu",
        output_dir: str | None = None,
        interval: float = 0.25,
        max_samples: int = 3000,
        origin: float | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self._pids = pids
        self.device = device
        self.output_dir = output_dir
        self.interval = float(interval)
        self.max_samples = int(max_samples)
        self._clock = clock
        self._origin = origin
        self.samples: list[dict] = []
        self._marked: set[int] = set()  # ids of samples taken on request: kept when thinning
        self._last: dict[int, tuple] = {}  # pid -> (cpu seconds, memory, read, written)
        self._base: dict[int, tuple] = {}  # pid -> its values when first seen (this one only)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._own_cpu_s = 0.0
        self._drive_free: int | None = None
        self._stopped = False

    # -- life ------------------------------------------------------------------------------- #
    def start(self) -> ResourceMonitor:
        if self._origin is None:
            self._origin = self._clock()
        self.sample_now()
        self._thread = threading.Thread(target=self._run, name="pandorica-resources", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop sampling, take a last sample and note the free space; never raises."""
        if self._stopped:
            return
        self._stopped = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        with suppress(Exception):  # the monitor never breaks a run
            self.sample_now()
        try:
            if self.output_dir is not None and os.path.isdir(self.output_dir):
                self._drive_free = int(psutil.disk_usage(self.output_dir).free)
        except OSError:
            self._drive_free = None

    def __enter__(self) -> ResourceMonitor:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def set_pids(self, pids: Callable[[], Sequence[int]]) -> None:
        """Count the processes ``pids()`` lists (asked at every sample) with this one."""
        self._pids = pids

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            with suppress(Exception):  # a sample that cannot be taken is skipped
                self._sample(marked=False)
        self._own_cpu_s = time.thread_time()

    # -- sampling ---------------------------------------------------------------------------- #
    def sample_now(self) -> float:
        """Take a sample now (at a step boundary) and return its time."""
        return self._sample(marked=True)

    def _read(self, pid: int, own: bool) -> None:
        try:
            mem, read, written = _process_stats(pid)
            t = psutil.Process(pid).cpu_times()
            cpu = float(t.user + t.system)
        except (psutil.Error, OSError):
            return  # gone: keeps its last values
        values = (cpu, mem, read, written)
        if pid not in self._base:
            # This process counts from the monitor's start; a worker from its own start.
            self._base[pid] = values if own else (0.0, 0, 0, 0)
        self._last[pid] = values

    def _sample(self, marked: bool) -> float:
        me = os.getpid()
        try:
            workers = [int(p) for p in self._pids() if int(p) != me]
        except Exception:  # noqa: BLE001
            workers = []
        with self._lock:
            # The time is read under the lock, so samples are stored in time order.
            t = self._clock() - (self._origin or 0.0)
            self._read(me, own=True)
            for pid in workers:
                self._read(pid, own=False)
            live = {me, *workers}
            mem = sum(v[1] for p, v in self._last.items() if p in live)
            cpu = read = written = 0.0
            for p, v in self._last.items():
                b = self._base[p]
                cpu += v[0] - b[0]
                read += (v[2] or 0) - (b[2] or 0)
                written += (v[3] or 0) - (b[3] or 0)
            gpu = None
            if self.device in ("cuda", "mps"):
                try:
                    gpu = _gpu_bytes(self.device)
                except Exception:  # noqa: BLE001
                    gpu = None
            self.samples.append(
                {
                    "t": t,
                    "mem": int(mem),
                    "cpu_s": cpu,
                    "gpu": gpu,
                    "read": int(read),
                    "written": int(written),
                }
            )
            if marked:
                self._marked.add(id(self.samples[-1]))
            if len(self.samples) > self.max_samples:
                self._thin()
        return t

    def _thin(self) -> None:
        kept = [
            s
            for i, s in enumerate(self.samples)
            if i % 2 == 0 or id(s) in self._marked or i == len(self.samples) - 1
        ]
        self.samples = kept
        self._marked &= {id(s) for s in kept}
        self.interval *= 2.0

    # -- numbers ----------------------------------------------------------------------------- #
    def _arrays(self) -> dict[str, np.ndarray]:
        with self._lock:
            rows = list(self.samples)
        return {
            "t": np.array([s["t"] for s in rows], dtype=float),
            "mem": np.array([s["mem"] for s in rows], dtype=float),
            "cpu_s": np.array([s["cpu_s"] for s in rows], dtype=float),
            "gpu": np.array([np.nan if s["gpu"] is None else s["gpu"] for s in rows], dtype=float),
            "read": np.array([s["read"] for s in rows], dtype=float),
            "written": np.array([s["written"] for s in rows], dtype=float),
        }

    def summary(self) -> dict:
        """Totals and peaks of the run so far (bytes, seconds)."""
        a = self._arrays()
        n = len(a["t"])
        peak = int(a["mem"].argmax()) if n else 0
        wall = float(a["t"][-1] - a["t"][0]) if n > 1 else 0.0
        cpu = float(a["cpu_s"][-1] - a["cpu_s"][0]) if n else 0.0
        gpu = a["gpu"][~np.isnan(a["gpu"])]
        gpu_peak = int(gpu.max()) if gpu.size else None
        if self.device == "cuda" and gpu_peak is not None:
            torch = sys.modules.get("torch")
            if torch is not None:
                gpu_peak = max(gpu_peak, int(torch.cuda.max_memory_allocated()))
        return {
            "peak_mem": int(a["mem"][peak]) if n else 0,
            "peak_t": float(a["t"][peak]) if n else 0.0,
            "cpu_s": cpu,
            "wall_s": wall,
            "cores": cpu / wall if wall > 0 else 0.0,
            "cpu_count": psutil.cpu_count() or 1,
            "ram": int(psutil.virtual_memory().total),
            "gpu_peak": gpu_peak,
            "read": int(a["read"][-1] - a["read"][0]) if n else 0,
            "written": int(a["written"][-1] - a["written"][0]) if n else 0,
            "drive_free": self._drive_free,
            "own_cpu_s": self._own_cpu_s,
        }

    def per_step(self, steps: Sequence[tuple[str, float, float]]) -> list[dict]:
        """For each ``(name, start, end)`` (sample times): memory and graphics memory at most,
        cores busy on average, bytes read and written."""
        a = self._arrays()
        t = a["t"]
        out = []
        for name, t0, t1 in steps:
            if not len(t):
                out.append(
                    {"name": name, "mem": 0, "cores": 0.0, "read": 0, "written": 0, "gpu": None}
                )
                continue
            i0 = max(int(np.searchsorted(t, t0, side="right")) - 1, 0)
            i1 = min(int(np.searchsorted(t, t1, side="left")), len(t) - 1)
            i1 = max(i1, i0)
            span = slice(i0, i1 + 1)
            dt = t[i1] - t[i0]
            gpu = a["gpu"][span]
            gpu = gpu[~np.isnan(gpu)]
            out.append(
                {
                    "name": name,
                    "mem": int(a["mem"][span].max()),
                    "cores": float((a["cpu_s"][i1] - a["cpu_s"][i0]) / dt) if dt > 0 else 0.0,
                    "read": int(a["read"][i1] - a["read"][i0]),
                    "written": int(a["written"][i1] - a["written"][i0]),
                    "gpu": int(gpu.max()) if gpu.size else None,
                }
            )
        return out

    def series(self, window_s: float = 1.0) -> dict[str, list]:
        """One value per sample: ``t`` (s), ``mem`` and ``gpu`` (GB), ``cores``, ``read`` and
        ``write`` (MB/s), the rates over about ``window_s``."""
        a = self._arrays()
        t = a["t"]

        def rate(c: np.ndarray) -> np.ndarray:
            if len(t) < 2:
                return np.zeros_like(t)
            j = np.clip(np.searchsorted(t, t - window_s, side="right") - 1, 0, None)
            j = np.where(j == np.arange(len(t)), np.maximum(np.arange(len(t)) - 1, 0), j)
            dt = t - t[j]
            with np.errstate(invalid="ignore", divide="ignore"):
                r = np.where(dt > 0, (c - c[j]) / dt, 0.0)
            return np.clip(r, 0.0, None)

        gb = float(1 << 30)
        mb = float(1 << 20)
        return {
            "t": [round(float(v), 2) for v in t],
            "mem": [round(float(v) / gb, 3) for v in a["mem"]],
            "cores": [round(float(v), 2) for v in rate(a["cpu_s"])],
            "read": [round(float(v) / mb, 1) for v in rate(a["read"])],
            "write": [round(float(v) / mb, 1) for v in rate(a["written"])],
            "gpu": [None if np.isnan(v) else round(float(v) / gb, 3) for v in a["gpu"]],
        }
