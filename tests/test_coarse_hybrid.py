# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Tests for the hybrid coarse orchestrator + continuity (``coarse_hybrid.py``)."""

import numpy as np
import pytest

from pandorica.stitch.coarse import coarse_hybrid as ch
from pandorica.stitch.coarse.rotation_search import RotationEstimate
from pandorica.stitch.transform.solver import rotation_matrix


def _est(angle, flip_ratio=3.0):
    return RotationEstimate(angle, 0.8, flip_ratio, 2.0, 0.3)


# --------------------------------------------------------------------------- #
# Continuity pass (pure logic)
# --------------------------------------------------------------------------- #
def test_continuity_resolves_small_flagged_toward_trend():
    # Confident neighbours ~0–2°; a flagged interface at angle 2° (flip = 182°)
    # → continuity picks 2°, not the 180°-off branch.
    recs = [
        ch.ResolvedRotation(1.0, "confident", False, _est(1.0)),
        ch.ResolvedRotation(2.0, "abstain", True, _est(2.0, flip_ratio=1.05)),
        ch.ResolvedRotation(0.0, "confident", False, _est(0.0)),
    ]
    ch._continuity_resolve(recs, tol=30.0)
    assert recs[1].source == "continuity" and not recs[1].flagged
    assert recs[1].angle == pytest.approx(2.0)


def test_continuity_leaves_ambiguous_large_flagged():
    # Both branches of a 90° interface (90 and −90) are far from a ~0 trend →
    # stays flagged (we don't guess a genuine large rotation's sign).
    recs = [
        ch.ResolvedRotation(0.0, "confident", False, _est(0.0)),
        ch.ResolvedRotation(90.0, "abstain", True, _est(90.0, flip_ratio=1.05)),
        ch.ResolvedRotation(1.0, "confident", False, _est(1.0)),
    ]
    ch._continuity_resolve(recs, tol=30.0)
    assert recs[1].flagged and recs[1].source == "abstain"


@pytest.mark.parametrize("confident", [[], [0.0, 1.0]])
def test_continuity_never_turns_a_rotation(confident):
    # A section stored half a turn off: the search finds 178°, unsure of its sign. The branch near
    # the trend (−2°) is the wrong one; the angle stays as found and the cut stays flagged.
    recs = [ch.ResolvedRotation(a, "confident", False, _est(a)) for a in confident]
    recs.append(ch.ResolvedRotation(178.0, "abstain", True, _est(178.0, flip_ratio=1.05)))
    ch._continuity_resolve(recs, tol=30.0)
    assert recs[-1].angle == 178.0
    assert recs[-1].flagged and recs[-1].source == "abstain"


def test_continuity_confirms_a_small_rotation_without_a_confident_cut():
    # No confident cut: the trend is 0°, sections stored roughly alike.
    recs = [ch.ResolvedRotation(4.0, "abstain", True, _est(4.0, flip_ratio=1.05))]
    ch._continuity_resolve(recs, tol=30.0)
    assert recs[0].angle == 4.0
    assert not recs[0].flagged and recs[0].source == "continuity"


# --------------------------------------------------------------------------- #
# End-to-end on a synthetic stack (no images → MT-only + continuity)
# --------------------------------------------------------------------------- #
def _make_rot_stack(rel_angles, m=28, seed=0):
    """Sections whose continuing MTs are an asymmetric set rotated by known rels."""
    rng = np.random.default_rng(seed)
    G = rng.uniform(-50, 50, size=(m, 2))  # asymmetric global crossing points
    cum = np.cumsum([0.0, *rel_angles])  # absolute angle per section
    coords = []
    for a in cum:
        loc = G @ rotation_matrix(-a).T  # section-k-local positions
        # Vertical microtubules: they reach the top and the bottom face.
        rows = [[i, xy[0], xy[1], z] for i, xy in enumerate(loc) for z in np.linspace(0.0, 10.0, 6)]
        coords.append(np.array(rows, float))
    return coords


def test_hybrid_recovers_relative_rotations_no_images():
    rels = [3.0, 90.0, -2.0]
    coords = _make_rot_stack(rels)
    res = ch.hybrid_coarse(coords)
    assert len(res.angles) == 3
    for got, want in zip(res.angles, rels, strict=True):
        err = ((got - want) + 180) % 360 - 180
        # coarse-level tolerance (downstream fine rigid fit refines to sub-degree)
        assert abs(err) <= 6.0, (got, want)
    # asymmetric constellation → all confident, none flagged
    assert all(not r.flagged for r in res.records)
