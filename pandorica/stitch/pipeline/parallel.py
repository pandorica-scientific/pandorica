# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Run the cuts of a section stack in parallel processes.

Each cut (the gap between two sections) is registered on its own: its microtubule ends, its
relative pose and the settings are all it needs. :func:`cut_pool` gives a :class:`CutPool`
that maps a per-cut function over the cuts, in worker processes when ``workers > 1`` and in
this process otherwise, and returns the results in cut order.

The workers start with ``spawn`` on every platform: ``fork`` is unsafe with the threads that
torch and the linear-algebra libraries start, and ``spawn`` behaves the same on macOS, Linux
and Windows. Each worker limits its linear algebra (Accelerate, OpenBLAS, MKL) and OpenCV to
one thread, so the workers do not compete for the cores. The linear-algebra limits are in the
environment a worker starts with (:func:`_one_thread_environment`), so they hold before the
worker loads numpy, also when the script that made the pool imports numpy; this process gets
its own setting back as soon as the workers have started. The results do not depend on the
number of workers: on macOS the fits are byte-identical with one and with many linear-algebra
threads. OpenBLAS (Linux, Windows) can round a fit differently with another number of threads,
so there a cut aligned in this process, whose linear algebra uses every core, can differ in the
last bits from one aligned in a worker; ``OPENBLAS_NUM_THREADS=1`` makes them equal.

A process that may not start processes of its own, a daemon such as a ``multiprocessing.Pool``
worker, runs every cut itself. On Windows at most 61 workers start, the most
``ProcessPoolExecutor`` accepts there.

A worker starts by running the top level of the script that made the pool, as every
``spawn`` worker does. A script that calls the stitcher at its top level, without the
``if __name__ == "__main__":`` guard, would start a whole stitch in every worker; the stitcher
refuses to run in a worker that is still starting (:func:`check_not_starting_worker`), and the
error the script ends with names the guard.

This module imports nothing beyond the standard library.
"""

import multiprocessing
import os
import sys

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from typing import Any

# Environment variables that limit the linear-algebra libraries to one thread.
_ONE_THREAD = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

_MAX_WINDOWS_WORKERS = 61  # ProcessPoolExecutor's limit on Windows

_GUARD_HELP = (
    "pandorica runs the cuts in worker processes, and each worker starts by running the top "
    "level of the script that called pandorica. Put that call under "
    '`if __name__ == "__main__":`, or pass workers=1 to run everything in one process.'
)


def check_not_starting_worker() -> None:
    """Refuse to stitch in a worker process that is still starting.

    A worker that runs the top level of an unguarded script would otherwise start a whole
    stitch of its own, and every worker would do the same.

    :raises RuntimeError: this process is a worker that is still starting.
    """
    if getattr(multiprocessing.current_process(), "_inheriting", False):
        raise RuntimeError(
            "the stitcher was called in a worker process that is starting. " + _GUARD_HELP
        )


@contextmanager
def _one_thread_environment() -> Iterator[None]:
    """The one-thread limits in this process's environment, and the old values back after.

    A worker copies the environment when it starts, before it loads the script that made the
    pool, so the limits hold before anything in it loads numpy. ``ProcessPoolExecutor`` starts
    its workers in ``submit``, in the calling thread, so this block goes around the submits.
    """
    before = {k: os.environ.get(k) for k in _ONE_THREAD}
    os.environ.update(_ONE_THREAD)
    try:
        yield
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _start_worker() -> None:
    """Runs first in every worker: one thread for OpenCV."""
    try:
        import cv2

        cv2.setNumThreads(1)
    except ImportError:  # pragma: no cover - OpenCV is a dependency
        pass


class CutPool:
    """Maps a per-cut function over the cuts, in worker processes or in this process.

    Make one with :func:`cut_pool`. ``CutPool()`` with no executor runs every cut here.
    """

    def __init__(self, executor: ProcessPoolExecutor | None = None, workers: int = 1):
        self._executor = executor
        self.workers = workers if executor is not None else 1

    def worker_pids(self) -> list[int]:
        """The process ids of the pool's live workers: none for the serial pool, before the first
        parallel map starts them and after the pool is shut down."""
        # The executor's own process table (None once it is shut down): no search through the
        # system's processes, which takes milliseconds on macOS.
        table = getattr(self._executor, "_processes", None) or {}
        return [p.pid for p in list(table.values()) if p.is_alive()]

    def map(
        self,
        fn: Callable[..., Any],
        tasks: Sequence[tuple],
        labels: Sequence[str] | None = None,
        done: Callable[[int], None] | None = None,
    ) -> list[Any]:
        """``[fn(*task) for task in tasks]``, in task order.

        :param fn: a module-level function (a worker imports it by name).
        :param tasks: the arguments of each call.
        :param labels: a name per task (default ``"cut <i>"``). An error raised by a task is
            raised again here unchanged, with a note naming its task.
        :param done: called as ``done(i)`` when task ``i`` has finished: in task order in this
            process, in the order they finish in workers.
        """
        tasks = list(tasks)
        labels = list(labels) if labels is not None else [f"cut {i}" for i in range(len(tasks))]
        if self._executor is None or len(tasks) <= 1:
            out = []
            for i, task in enumerate(tasks):
                out.append(_named(fn, task, labels[i]))
                if done is not None:
                    done(i)
            return out
        with _one_thread_environment():  # a worker started by a submit copies the limits
            futures: dict[Future, int] = {
                self._executor.submit(fn, *t): i for i, t in enumerate(tasks)
            }
        out: list[Any] = [None] * len(tasks)
        try:
            for future in as_completed(futures):
                i = futures[future]
                try:
                    out[i] = future.result()
                except BrokenProcessPool as err:
                    err.add_note(
                        f"in {labels[i]}: a worker process stopped (it could not start, or it was "
                        f"killed, for example for lack of memory). {_GUARD_HELP}"
                    )
                    raise
                except Exception as err:
                    err.add_note(f"in {labels[i]}")
                    raise
                if done is not None:
                    done(i)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
        return out


def _named(fn: Callable[..., Any], task: tuple, label: str) -> Any:
    try:
        return fn(*task)
    except Exception as err:
        err.add_note(f"in {label}")
        raise


SERIAL = CutPool()  # every cut in this process


@contextmanager
def cut_pool(workers: int) -> Iterator[CutPool]:
    """A :class:`CutPool` with up to ``workers`` processes, shut down on leaving the block.

    ``workers <= 1`` runs every cut in this process, and so does a daemon process, which may
    not start processes. On Windows at most 61 processes start. The processes start when the
    first parallel map needs them, so a pool that maps nothing costs nothing.

    :raises RuntimeError: ``workers > 1`` in a worker that is still starting (see
        :func:`check_not_starting_worker`).
    """
    if workers <= 1 or multiprocessing.current_process().daemon:
        yield SERIAL
        return
    check_not_starting_worker()
    if sys.platform == "win32":
        workers = min(workers, _MAX_WINDOWS_WORKERS)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_start_worker,
    ) as executor:
        yield CutPool(executor, workers)
