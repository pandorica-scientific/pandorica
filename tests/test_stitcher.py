# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Tests for the full stitch pipeline (``stitcher.stitch_sections``)."""

import numpy as np
import pytest

from pandorica.stitch.pipeline import stitcher
from pandorica.stitch.transform.solver import (
    IDENTITY,
    make_pose,
    apply_pose,
    invert_pose,
    compose_poses,
)


def _make_stack(n_sections=4, m=12, seed=0):
    """Serial sections with genuine cross-gap continuity (small known rotations)."""
    rng = np.random.default_rng(seed)
    gt = [IDENTITY]
    step = make_pose(0.5, 6.0, -3.0, 1.0)
    for _ in range(n_sections - 1):
        gt.append(compose_poses(gt[-1], step))
    rows = [[] for _ in range(n_sections)]
    nid = [0]

    def add(sec, xy, z0, z1):
        for z in np.linspace(z0, z1, 6):
            rows[sec].append([nid[0], xy[0], xy[1], z])
        nid[0] += 1

    for k in range(n_sections - 1):
        glob = rng.uniform(-40, 40, size=(m, 2))
        for xy in apply_pose(invert_pose(gt[k]), glob):
            add(k, xy, 1500.0, 3000.0)
        for xy in apply_pose(invert_pose(gt[k + 1]), glob):
            add(k + 1, xy, 0.0, 1500.0)
    return gt, [np.array(r, float) for r in rows]


def test_stitch_certifies_a_clean_stack_and_recovers_its_poses():
    gt, coords = _make_stack(n_sections=5, m=14, seed=2)
    res = stitcher.stitch_sections(coords)
    assert len(res.poses) == len(coords)
    assert res.poses[0] == IDENTITY
    assert res.accepted
    # hybrid coarse produced one record per interface
    assert len(res.hybrid.records) == len(coords) - 1
    assert res.poses[-1].angle == pytest.approx(gt[-1].angle, abs=1.5)


def test_single_section_trivial():
    res = stitcher.stitch_sections([np.zeros((4, 4))])
    assert len(res.poses) == 1


def _few_continue(share=0.2, m=300, seed=2, gt=None):
    """Two sections in Å of which only a ``share`` of the microtubules cross the cut; the other
    ends of both faces have no partner. The microtubules are tilted each its own way: straight up
    and evenly spread, ends without a partner would pair by chance."""
    rng = np.random.default_rng(seed)
    gt = make_pose(1.5, 900.0, -700.0) if gt is None else gt
    n = round(share * m)
    here = rng.uniform(-30000.0, 30000.0, (m, 2))
    there = np.vstack([here[:n], rng.uniform(-30000.0, 30000.0, (m - n, 2))])
    there[:n] += rng.normal(0.0, 60.0, (n, 2))
    lean = rng.normal(0.0, 0.6, (2, m, 2))  # sideways per Å up
    lean[1, :n] = lean[0, :n]
    up = np.linspace(0.0, 1500.0, 6)[:, None]
    rows = [[], []]
    for i in range(m):
        lower, upper = here[i] + lean[0, i] * (up - 1500.0), there[i] + lean[1, i] * up
        rows[0] += [[i, *xy, h] for xy, h in zip(lower, up[:, 0] + 1500.0, strict=True)]
        upper = apply_pose(invert_pose(gt), upper)
        rows[1] += [[i, *xy, h] for xy, h in zip(upper, up[:, 0], strict=True)]
    return [np.array(r, float) for r in rows], gt


@pytest.mark.parametrize("images", [True, False])
def test_a_weak_cut_is_connected_by_its_strong_joins_only(images):
    coords, gt = _few_continue()
    kw = {"coarse_poses": [IDENTITY, gt]} if images else {}
    result = stitcher.stitch_sections(coords, **kw)
    cut = result.base.interfaces[0]
    assert 0.1 <= cut.qc.match_fraction < 0.3
    assert cut.qc.weak and cut.qc.chainable and not cut.qc.accepted and not result.accepted
    before = cut.confidence["joins_before"]
    assert 0 < len(cut.id_pairs) < before
    assert all(cost <= -np.log(9.0) for _, _, cost in cut.id_pairs)
    # Ends 0 to 59 continue, each into its own number: most kept joins are those.
    right = np.mean([a == b < 60 for a, b, _ in cut.id_pairs])
    assert right > 0.8


def test_a_weak_cut_without_a_strong_join_is_connected_by_none(monkeypatch):
    coords, gt = _few_continue()
    monkeypatch.setattr(stitcher, "strong_joins", lambda pairs: [])
    cut = stitcher.stitch_sections(coords, coarse_poses=[IDENTITY, gt]).base.interfaces[0]
    assert cut.qc.chainable and cut.id_pairs == []


def test_a_cut_above_the_gate_keeps_every_join():
    coords, gt = _few_continue(share=0.6)
    cut = stitcher.stitch_sections(coords, coarse_poses=[IDENTITY, gt]).base.interfaces[0]
    assert not cut.qc.weak and "joins_before" not in cut.confidence
    assert min(-c for _, _, c in cut.id_pairs) < np.log(9.0)  # an unsure join stays
