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

import numpy as np
import pytest

from pandorica.stitch import image_warp as iw
from pandorica.stitch.dataset import Dataset, Section
from pandorica.stitch.pipeline import core, parallel as par
from pandorica.stitch.pipeline.stitcher import stitch_sections
from pandorica.stitch.transform.solver import (
    IDENTITY,
    compose_poses,
    linear_part,
    make_pose,
    pose_from_matrix,
)
from tests.rounding import EXACT, assert_same_values
from tests.test_warps_to_coarse import _coarse_chain, _stack, _wavy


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


def _same_interfaces(a, b):
    grid = np.random.default_rng(3).uniform(-3000.0, 3000.0, (64, 2))
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert x.id_pairs == y.id_pairs
        assert (x.warp.accepted, x.warp.smoothing) == (y.warp.accepted, y.warp.smoothing)
        for name in ("coarse", "relative", "confidence", "qc"):
            _same(getattr(x, name), getattr(y, name), name)
        _same(x.warp.certificate, y.warp.certificate, "certificate")
        _same_field(x.warp, y.warp, grid)


def test_warp_stage_is_the_same_with_workers():
    gt = _coarse_chain(4)
    coords = _stack(gt, m=30, seed=5, residual=_wavy, spread=(60.0, 60.0))
    one = core.register_warps_to_coarse(coords, gt)
    with par.cut_pool(2) as pool:
        two = core.register_warps_to_coarse(coords, gt, pool=pool)
    _same_interfaces(one.interfaces, two.interfaces)


def test_mt_only_register_is_the_same_with_workers():
    gt = _coarse_chain(4)
    coords = _stack(gt, m=30, seed=6, residual=_wavy, spread=(60.0, 60.0))
    one = core.register_section_stack(coords, [0.5, 0.5, 0.5])
    with par.cut_pool(2) as pool:
        two = core.register_section_stack(coords, [0.5, 0.5, 0.5], pool=pool)
    _same_interfaces(one.interfaces, two.interfaces)
    _same(one.poses, two.poses, "poses")


def test_stitch_with_a_correction_is_the_same_with_workers():
    # An overfit stretch on section 2 that the scale check drops: the main pass, the rescue
    # check, the scale check and the re-warp of the changed cuts all run.
    gt = _coarse_chain(4)
    coords = _stack(gt, m=45, seed=5, spread=(60.0, 60.0))
    R, t = linear_part(gt[2]), np.array([gt[2].tx, gt[2].ty])
    S, c0 = np.diag([1.16, 0.97]), np.array([5000.0, 0.0])
    bad = [gt[0], gt[1], pose_from_matrix(R @ S, R @ ((np.eye(2) - S) @ c0) + t)]
    bad.append(gt[3])

    one = stitch_sections(coords, coarse_poses=bad, workers=1)
    two = stitch_sections(coords, coarse_poses=bad, workers=2)
    assert one.scale_gates or one.rescues
    _same(one.rescues, two.rescues, "rescues")
    _same(one.scale_gates, two.scale_gates, "scale_gates")
    _same(one.refits, two.refits, "refits")
    _same(one.poses, two.poses, "poses")
    _same_interfaces(one.base.interfaces, two.base.interfaces)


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
            from pandorica.stitch.pipeline.parallel import cut_pool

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

from pandorica.stitch.pipeline.parallel import cut_pool  # noqa: E402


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


def _fails_on_the_second_cut(real):
    calls = []

    def fn(*args):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("no matches")
        return real(*args)

    return fn


@pytest.mark.parametrize("image_coarse", [True, False])
def test_a_failing_cut_is_named_by_its_sections(monkeypatch, image_coarse):
    # The fill and the log name a cut "s1->s2"; the alignment names it the same way.
    gt = _coarse_chain(3)
    coords = _stack(gt, m=30, seed=5, spread=(60.0, 60.0))
    stage = "_warp_cut" if image_coarse else "_register_cut"
    monkeypatch.setattr(core, stage, _fails_on_the_second_cut(getattr(core, stage)))
    with pytest.raises(ValueError, match="no matches") as err:
        stitch_sections(
            coords,
            coarse_poses=gt if image_coarse else None,
            section_names=["s0", "s1", "s2"],
            workers=1,
        )
    assert "in s1->s2" in err.value.__notes__


@pytest.mark.parametrize(
    "stage",
    [
        "stitch_sections",
        "register_section_stack",
        "register_warps_to_coarse",
        "warp_cuts",
        "rescue_coarse_poses",
        "gate_coarse_scale",
        "refit_placements",
    ],
)
def test_section_names_must_name_every_section(stage):
    gt = _coarse_chain(3)
    coords = _stack(gt, m=30, seed=5, spread=(60.0, 60.0))
    names = ["s0", "s1"]
    calls = {
        "stitch_sections": lambda: stitch_sections(coords, coarse_poses=gt, section_names=names),
        "register_section_stack": lambda: core.register_section_stack(
            coords, [0.0, 0.0], section_names=names
        ),
        "register_warps_to_coarse": lambda: core.register_warps_to_coarse(
            coords, gt, section_names=names
        ),
        "warp_cuts": lambda: core.warp_cuts(
            coords, gt, [0], core.CutSettings(), section_names=names
        ),
        "rescue_coarse_poses": lambda: core.rescue_coarse_poses(
            coords, gt, [1.0, 1.0], section_names=names
        ),
        "gate_coarse_scale": lambda: core.gate_coarse_scale(coords, gt, section_names=names),
        "refit_placements": lambda: core.refit_placements(
            coords, gt, [None, None], (), section_names=names
        ),
    }
    with pytest.raises(ValueError, match="2 section names for 3 sections"):
        calls[stage]()


def test_the_re_warp_after_a_rescue_names_its_cuts(monkeypatch):
    from pandorica.stitch.pipeline import stitcher

    seen = []
    real = stitcher.warp_cuts

    def spy(*args, **kwargs):
        seen.append(args[6] if len(args) > 6 else kwargs.get("section_names"))
        return real(*args, **kwargs)

    monkeypatch.setattr(stitcher, "warp_cuts", spy)
    # The rescue's decision is replaced by one that corrects the cut: on this dense synthetic
    # cloud a wrong pose keeps most ends joined, so no real decision is certain to change it.
    gt = _coarse_chain(2)
    coords = _stack(gt, m=40, seed=7)
    bad = [gt[0], compose_poses(gt[1], make_pose(90.0))]
    fixed = core.Rescue(0, 90.0, float(gt[1].angle), 0.1, 1.0, None)
    monkeypatch.setattr(stitcher, "rescue_coarse_poses", lambda *a, **k: (list(gt), [fixed]))
    kw = {"coarse_poses": bad, "section_names": ["a", "b"], "workers": 1}
    assert stitch_sections(coords, **kw).rescues == [fixed]
    assert seen == [["a", "b"]]


def test_a_pool_lists_its_worker_processes_while_it_is_open():
    assert par.SERIAL.worker_pids() == []
    with par.cut_pool(2) as pool:
        pool.map(_square, [(1,), (2,), (3,)])
        pids = pool.worker_pids()
    assert 1 <= len(pids) <= 2
    assert os.getpid() not in pids
    assert pool.worker_pids() == []  # closed
