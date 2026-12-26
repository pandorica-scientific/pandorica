# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The cuts of a stack in parallel processes: the same results as one cut after another."""

import multiprocessing
import os
import subprocess
import sys
import textwrap
from itertools import pairwise

import numpy as np
import pytest

from pandorica.stitch import image_warp as iw
from pandorica.stitch.dataset import Dataset, Section
from pandorica.stitch.cuts import stitch_sections
from pandorica.stitch import parallel as par
from pandorica.stitch.transform.solver import IDENTITY, compose_poses, invert_pose
from tests.cut_maker import make_pictures
from tests.rounding import EXACT, assert_same_values
from tests.test_cuts import _stack


def _square(x):
    return x * x


def _fails_at_two(x):
    if x == 2:
        raise ValueError("no matches")
    return x


def _worker_state():
    return {k: os.environ.get(k) for k in par._ONE_THREAD}


# --------------------------------------------------------------------------- #
# the pool
# --------------------------------------------------------------------------- #
def test_one_worker_maps_in_this_process_in_cut_order():
    done = []
    with par.cut_pool(1) as pool:
        assert pool.map(_square, [(i,) for i in range(5)], done=done.append) == [0, 1, 4, 9, 16]
    assert done == [0, 1, 2, 3, 4]


def test_workers_return_results_in_cut_order():
    done = []
    with par.cut_pool(2) as pool:
        assert pool.map(_square, [(i,) for i in range(6)], done=done.append) == [
            0,
            1,
            4,
            9,
            16,
            25,
        ]
    assert sorted(done) == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize("workers", [1, 2])
def test_a_failing_cut_keeps_its_error_and_is_named(workers):
    labels = [f"s{i} -> s{i + 1}" for i in range(4)]
    with par.cut_pool(workers) as pool, pytest.raises(ValueError, match="no matches") as err:
        pool.map(_fails_at_two, [(i,) for i in range(4)], labels=labels)
    assert any("s2 -> s3" in note for note in err.value.__notes__)


def test_workers_use_one_thread_and_this_process_keeps_its_setting():
    before = _worker_state()
    with par.cut_pool(2) as pool:
        assert pool.map(_worker_state, [(), ()]) == [par._ONE_THREAD] * 2
    assert _worker_state() == before


# --------------------------------------------------------------------------- #
# the stages: one worker and two give the same results
# --------------------------------------------------------------------------- #
def _same(x, y, path):
    """``repr`` equal with Accelerate; elsewhere the main process's many library threads may
    round differently from a worker's one (tests/rounding.py)."""
    if EXACT:
        assert repr(x) == repr(y), path
    else:
        assert_same_values(x, y, path=path)


def _same_field(x, y, grid):
    d1, d2 = x.displacement(grid), y.displacement(grid)
    assert np.array_equal(d1, d2) if EXACT else np.allclose(d1, d2, rtol=1e-6, atol=1e-6)


def _faces_of(poses):
    """Pictures of the faces of a stack whose sections lie at ``poses``."""
    cuts = [
        make_pictures(compose_poses(invert_pose(a), b), seed=k, size_A=20000.0)
        for k, (a, b) in enumerate(pairwise(poses))
    ]
    tops, bottoms = [c[0] for c in cuts] + [None], [None] + [c[1] for c in cuts]
    return [(top, bottom, 100.0) for top, bottom in zip(tops, bottoms, strict=True)]


@pytest.mark.parametrize("with_faces", [False, True])
def test_the_stitch_is_the_same_with_workers(with_faces):
    coords, poses = _stack(n=60, turns=(0.0, 10.0, 25.0))  # small turns: the pictures overlap
    faces = _faces_of(poses) if with_faces else None
    one = stitch_sections(coords, faces)
    assert all(c.placed and not c.few for c in one.cuts) and all(
        (c.placement.pictures > 0) == with_faces for c in one.cuts
    )
    with par.cut_pool(2) as pool:
        two = stitch_sections(coords, faces, pool=pool)
        assert pool.worker_pids()  # the workers started: the cuts went to them
    _same(one.poses, two.poses, "poses")
    grid = np.random.default_rng(3).uniform(0.0, 20000.0, (64, 2))
    for x, y in zip(one.cuts, two.cuts, strict=True):
        assert (x.sure, x.possible, x.ends) == (y.sure, y.possible, y.ends)
        assert (x.warp.accepted, x.warp.smoothing) == (True, y.warp.smoothing)
        for name in ("placement", "pose", "law", "spread"):
            _same(getattr(x, name), getattr(y, name), name)
        _same_field(x.warp, y.warp, grid)


def _texture(size, seed):
    return (np.random.default_rng(seed).normal(size=(size, size)) * 40 + 128).astype(np.float32)


def _shifted_faces(n, size=512, px=92.8):
    """Each bottom face is the top face below it, moved by a few pixels."""
    tops = [_texture(size, seed) for seed in range(n)]
    return [
        (tops[i], np.roll(tops[i - 1], (3, 2), axis=(0, 1)) if i else tops[i], px) for i in range(n)
    ]


def _section(i):
    return Section(
        name=f"s{i}",
        index=i,
        image_path=f"s{i}.am",
        coord_path=None,
        coords=np.empty((0, 4)),
        pixel_size_full=23.2,
    )


def test_fill_is_the_same_with_workers(monkeypatch):
    # Two cuts: the pool sends them to its workers (one cut would be filled in this process).
    faces = _shifted_faces(3)
    monkeypatch.setattr(iw, "_faces", lambda *a: faces)  # read in this process, as in a run
    ds = Dataset(folder=".", sections=[_section(i) for i in range(3)])
    poses = [IDENTITY] * 3
    one = iw.image_residual_warps(ds, poses)
    with par.cut_pool(2) as pool:
        two = iw.image_residual_warps(ds, poses, pool=pool)
        assert pool.worker_pids()  # the workers started: the cuts went to them
    assert one.outcomes == two.outcomes and iw.FillOutcome.FILLED in one.outcomes
    grid = np.random.default_rng(4).uniform(0.0, 512 * 92.8, (64, 2))
    for x, y in zip(one.warps, two.warps, strict=True):
        assert (x.accepted, x.smoothing) == (y.accepted, y.smoothing)
        _same(x.certificate, y.certificate, "certificate")
        _same_field(x, y, grid)


# A script that calls the stitcher without the ``if __name__ == "__main__":`` guard -------- #
def test_a_starting_worker_refuses_to_stitch(monkeypatch, tmp_path):
    from pandorica.stitch.cli import run_stitch

    monkeypatch.setattr(multiprocessing.current_process(), "_inheriting", True, raising=False)
    with pytest.raises(RuntimeError, match="__main__"):
        run_stitch(str(tmp_path / "no-such-folder"))
    with pytest.raises(RuntimeError, match="workers=1"), par.cut_pool(2):
        pass


def test_an_unguarded_script_stops_with_the_fix_named(tmp_path):
    script = tmp_path / "unguarded.py"
    script.write_text(textwrap.dedent("""
            import os
            from pandorica.stitch.parallel import cut_pool

            with cut_pool(2) as pool:
                print(pool.map(os.getpid, [(), (), ()]))
            """))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": root}
    run = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120, env=env
    )
    assert run.returncode != 0
    assert "BrokenProcessPool" in run.stderr
    assert 'if __name__ == "__main__":' in run.stderr and "workers=1" in run.stderr


# Review fixes ------------------------------------------------------------------------- #
def test_a_single_cut_fill_in_a_pool_matches_its_cells_with_the_pool_s_threads(monkeypatch):
    # One cut is filled in this process; its cells then share the pool's cores as threads.
    faces = _shifted_faces(2)
    monkeypatch.setattr(iw, "_faces", lambda *a: faces)
    seen = []
    real = iw.block_match

    def recording(*args, **kwargs):
        seen.append(kwargs["workers"])
        return real(*args, **kwargs)

    monkeypatch.setattr(iw, "block_match", recording)
    ds = Dataset(folder=".", sections=[_section(i) for i in range(2)])
    with par.cut_pool(3) as pool:
        iw.image_residual_warps(ds, [IDENTITY] * 2, pool=pool)
    assert seen == [3]


_SEEN_SCRIPT = """
import os

SEEN = {k: os.environ.get(k) for k in %r}  # when the worker loads this script, numpy too
import numpy  # noqa: E402,F401

from pandorica.stitch.parallel import cut_pool  # noqa: E402


def seen():
    return SEEN


if __name__ == "__main__":
    with cut_pool(2) as pool:
        print(pool.map(seen, [(), (), ()]))
    print({k: os.environ.get(k) for k in SEEN})
"""


def test_a_script_that_imports_numpy_starts_workers_with_one_thread(tmp_path):
    # A worker loads the script, and numpy with it, before anything of the pool runs; the
    # one-thread limits must already be in the environment it starts with.
    keys = sorted(par._ONE_THREAD)
    script = tmp_path / "guarded.py"
    script.write_text(_SEEN_SCRIPT % (keys,))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {k: v for k, v in os.environ.items() if k not in keys}
    env["PYTHONPATH"] = root
    run = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120, env=env
    )
    assert run.returncode == 0, run.stderr
    in_workers, parent_after = (eval(line) for line in run.stdout.splitlines())
    assert in_workers == [dict.fromkeys(keys, "1")] * 3
    assert parent_after == dict.fromkeys(keys)  # this process keeps its own setting


def test_a_stitch_inside_a_daemon_process_runs_its_cuts_there(monkeypatch):
    # A daemon process (a multiprocessing.Pool worker, say) may not start processes.
    monkeypatch.setattr(multiprocessing.current_process(), "daemon", True)
    with par.cut_pool(4) as pool:
        assert pool is par.SERIAL


def test_workers_stay_within_the_windows_limit(monkeypatch):
    # ProcessPoolExecutor refuses more than 61 processes on Windows.
    monkeypatch.setattr(sys, "platform", "win32")
    with par.cut_pool(100) as pool:
        assert pool.workers == 61


def test_a_pool_lists_its_worker_processes_while_it_is_open():
    assert par.SERIAL.worker_pids() == []
    with par.cut_pool(2) as pool:
        pool.map(_square, [(1,), (2,), (3,)])
        pids = pool.worker_pids()
    assert 1 <= len(pids) <= 2
    assert os.getpid() not in pids
    assert pool.worker_pids() == []  # closed
