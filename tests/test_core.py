# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Tests for the registration core (``core.register_section_stack``).

A synthetic serial-section stack with known ground-truth poses and genuine
cross-gap continuity is built; the engine must run with zero manual input,
certify the clean interfaces, and recover the poses. A data-marked test exercises
the real sec09-13 graphs end-to-end.
"""

import numpy as np
import pytest

from pandorica.stitch.pipeline import core
from pandorica.stitch.transform.solver import (
    rotation_matrix,
    IDENTITY,
    make_pose,
    apply_pose,
    invert_pose,
    compose_poses,
)


def _make_stack(n_sections=4, m=10, seed=0):
    """GT poses + section graphs whose cross-gap endpoints truly correspond."""
    rng = np.random.default_rng(seed)
    gt = [IDENTITY]
    step = make_pose(0.5, 6.0, -3.0, 1.0)
    for _ in range(n_sections - 1):
        gt.append(compose_poses(gt[-1], step))

    rows = [[] for _ in range(n_sections)]
    next_id = [0]

    def add_vertical(sec, xy, z0, z1):
        for z in np.linspace(z0, z1, 6):
            rows[sec].append([next_id[0], xy[0], xy[1], z])
        next_id[0] += 1

    for k in range(n_sections - 1):
        glob = rng.uniform(-40, 40, size=(m, 2))  # global crossing points
        loc_k = apply_pose(invert_pose(gt[k]), glob)  # section k local (bottom face)
        loc_k1 = apply_pose(invert_pose(gt[k + 1]), glob)  # section k+1 local (top)
        for xy in loc_k:
            add_vertical(k, xy, 1500.0, 3000.0)  # high-z half
        for xy in loc_k1:
            add_vertical(k + 1, xy, 0.0, 1500.0)  # low-z half

    return gt, [np.array(r, dtype=float) for r in rows]


def _record_spreads(monkeypatch):
    """The ``spread`` each jog cut is given (the cut itself is real)."""
    seen, real = [], core._cut_vertical_jog

    def spy(*args, spread=None, **kwargs):
        seen.append(spread)
        return real(*args, spread=spread, **kwargs)

    monkeypatch.setattr(core, "_cut_vertical_jog", spy)
    return seen


@pytest.fixture(scope="module")
def clean_stack():
    """One graph-only registration of the clean stack, with the spread each of its jog cuts was
    given. The tests only read it."""
    gt, coords_list = _make_stack()
    with pytest.MonkeyPatch.context() as mp:
        spreads = _record_spreads(mp)
        result = core.register_section_stack(coords_list, [0.0] * (len(coords_list) - 1))
    return gt, coords_list, result, spreads


def test_both_paths_give_the_jog_cut_the_join_decision_s_spread(clean_stack, monkeypatch):
    # cut_vertical_jog_rho None: the limit comes from the decision's fitted offset spread, on
    # the graph-only path as on the image-coarse one (the graph-only path once passed none)
    gt, coords_list, _result, graph_only = clean_stack
    image_coarse = _record_spreads(monkeypatch)
    core.register_warps_to_coarse(coords_list, gt)
    n_cuts = len(coords_list) - 1
    assert len(graph_only) == len(image_coarse) == n_cuts
    for s in graph_only + image_coarse:
        assert s is not None and len(s) and np.all(s > 0)


def test_pipeline_runs_and_certifies_clean_stack(clean_stack):
    _gt, coords_list, result, _ = clean_stack
    assert len(result.poses) == len(coords_list)
    assert result.poses[0] == IDENTITY
    assert result.accepted
    for iface in result.interfaces:
        assert iface.warp.accepted
        assert iface.qc.accepted


def test_pipeline_recovers_ground_truth_poses():
    gt, coords_list = _make_stack(n_sections=5, m=12, seed=2)
    result = core.register_section_stack(coords_list, [0.0] * (len(coords_list) - 1))
    # Gauge-anchored at section 0; far-section pose should match GT.
    assert result.poses[-1].angle == pytest.approx(gt[-1].angle, abs=0.2)
    assert result.poses[-1].tx == pytest.approx(gt[-1].tx, abs=1.0)
    assert result.poses[-1].ty == pytest.approx(gt[-1].ty, abs=1.0)


def _rotated_two_section(angle_deg=90.0, m=16, seed=0):
    """Two sections whose continuing MTs differ by a known in-plane rotation."""
    rng = np.random.default_rng(seed)
    glob = rng.uniform(-40, 40, size=(m, 2))
    c = glob.mean(0)
    R = rotation_matrix(angle_deg)
    rot = (glob - c) @ R.T + c  # section-1 local = section-0 rotated about centroid

    top_z = np.linspace(1500.0, 3000.0, 6)  # sec0 top face (high-z)
    bottom_z = np.linspace(0.0, 1500.0, 6)  # sec1 bottom face (low-z)
    rows0 = [[i, g[0], g[1], z] for i, g in enumerate(glob) for z in top_z]
    rows1 = [[i, r[0], r[1], z] for i, r in enumerate(rot) for z in bottom_z]
    return [np.array(rows0, float), np.array(rows1, float)]


def test_coarse_angle_seed_recovers_large_rotation():
    # sec1 is rotated +90° from sec0; aligning sec1→sec0 needs −90°.
    coords = _rotated_two_section(angle_deg=90.0)
    res = core.register_section_stack(coords, coarse_angles=[-90.0])
    assert res.interfaces[0].confidence["match_fraction"] > 0.8
    assert res.poses[1].angle == pytest.approx(-90.0, abs=2.0)


def test_single_section_is_trivial():
    result = core.register_section_stack([np.zeros((4, 4))], [])
    assert len(result.poses) == 1
    assert result.accepted


@pytest.mark.data
def test_runs_on_real_sections(section_graphs):
    """Zero-manual-input run over the real sec09-13 graphs (smoke + structure)."""
    coords_list = list(section_graphs.values())
    result = core.register_section_stack(coords_list, [0.0] * (len(coords_list) - 1))
    assert len(result.poses) == len(coords_list)
    assert result.poses[0] == IDENTITY
    # Every interface produces a QC record (accepted or flagged with reasons).
    assert len(result.interfaces) == len(coords_list) - 1
    for iface in result.interfaces:
        assert iface.qc.accepted or len(iface.qc.reasons) > 0


def test_rotation_seed_aligns_section_frames_offset_beyond_the_distance_gate():
    # Monopoles: the sections' own frames are offset by 1.5-4.9 µm, more than the matcher's
    # distance gate (at most 2,500 Å). Seeded in place, no end finds its partner; the seed
    # with the face centroids aligned does.
    rng = np.random.default_rng(3)
    glob = rng.uniform(0.0, 9000.0, size=(150, 2))  # end spacing about 700 Å, as on real faces
    offset = np.array([4200.0, -2600.0])
    rows0, rows1 = [], []
    for i, g in enumerate(glob):
        rows0 += [[i, g[0], g[1], z] for z in np.linspace(1500.0, 3000.0, 6)]
        rows1 += [[i, g[0] - offset[0], g[1] - offset[1], z] for z in np.linspace(0.0, 1500.0, 6)]
    result = core.register_section_stack([np.array(rows0), np.array(rows1)], [0.0])
    rel = compose_poses(invert_pose(result.poses[0]), result.poses[1])
    assert result.interfaces[0].qc.match_fraction > 0.9
    assert (rel.tx, rel.ty) == pytest.approx(tuple(offset), abs=50.0)
