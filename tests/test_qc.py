# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Tests for the per-interface QC certificate (``qc.py``)."""

import math

import pytest

from pandorica.stitch.pipeline import qc
from pandorica.stitch.transform.diagnostics import FieldCertificate


def _cert(passed=True):
    return FieldCertificate(
        min_det_j=0.8 if passed else -0.5,
        max_abs_vorticity=0.2 if passed else 5.0,
        eps=0.05,
        omega_max=1.0,
        passed=passed,
    )


# An interface is accepted when every check passes; it is chainable when its matches are
# trustworthy (match fraction and shift coherence), whatever the warp certificate says: the
# warp only governs whether the fine pixel warp is applied.
@pytest.mark.parametrize(
    "warp_passed, match_fraction, incoherence, accepted, chainable, reasons",
    [
        pytest.param(True, 0.9, 0.1, True, True, [], id="clean"),
        pytest.param(False, 0.9, 0.1, False, True, ["diffeomorphism"], id="bad warp"),
        pytest.param(True, 0.1, 0.1, False, False, ["match fraction"], id="low match"),
        pytest.param(
            False,
            0.1,
            0.1,
            False,
            False,
            ["diffeomorphism", "match fraction"],
            id="low match, bad warp",
        ),
        pytest.param(True, 0.9, 5.0, False, False, ["incoherent"], id="incoherent shifts"),
        # About 1ρ of incoherence (real non-rigid motion the warp absorbs) passes the 2.5ρ gate.
        pytest.param(True, 0.7, 1.3, True, True, [], id="real non-rigid"),
        # The sec01->sec02 case: the fine warp is too twisty to apply to pixels, but the
        # microtubule matches are coherent. Not accepted, yet chainable: the good
        # correspondences still connect while the volume falls back to the coarse pose.
        pytest.param(
            False, 0.74, 1.86, False, True, ["diffeomorphism"], id="warp failed, matches good"
        ),
    ],
)
def test_the_qc_rules(warp_passed, match_fraction, incoherence, accepted, chainable, reasons):
    conf = {"match_fraction": match_fraction, "shift_incoherence_rho": incoherence}
    r = qc.assess_interface(_cert(warp_passed), conf)
    assert r.accepted is accepted
    assert r.chainable is chainable
    assert len(r.reasons) == len(reasons)
    assert all(word in text for word, text in zip(reasons, r.reasons, strict=True))


# Between a tenth and the gate a cut is placed right (no wrong placement of 760 joined a tenth of
# its ends with twelve joins), but fewer of its joins are: it is connected, and marked weak. Where
# few of the joins are sure, the placement is in doubt: it is not.
@pytest.mark.parametrize(
    ("share", "joins", "strong", "incoherence", "chainable", "reason"),
    [
        (0.30, 40, 40, 0.5, True, None),
        (0.29, 40, 30, 0.5, True, "few ends joined (0.29 < 0.3)"),
        (0.10, 40, 30, 0.5, True, "few ends joined (0.10 < 0.3)"),
        (0.099, 40, 40, 0.5, False, "low match fraction (0.10 < 0.3)"),
        (0.20, 12, 12, 0.5, True, "few ends joined (0.20 < 0.3)"),
        (0.20, 11, 11, 0.5, False, "low match fraction (0.20 < 0.3; 11 joins, 12 needed)"),
        (0.20, 42, 14, 0.5, True, "few ends joined (0.20 < 0.3)"),  # a third of them strong
        (0.20, 42, 13, 0.5, False, "low match fraction (0.20 < 0.3; only 13 of 42 joins are sure)"),
        (0.20, 40, 40, 3.0, False, "low match fraction (0.20 < 0.3)"),  # they do not move together
    ],
)
def test_a_cut_with_few_ends_joined(share, joins, strong, incoherence, chainable, reason):
    conf = {"match_fraction": share, "shift_incoherence_rho": incoherence}
    pairs = [(i, i, -3.0 if i < strong else -0.5) for i in range(joins)]
    r = qc.assess_interface(_cert(), conf, joins=pairs)
    assert r.chainable is chainable
    assert r.weak is (chainable and share < 0.3)
    assert r.accepted is (reason is None)
    assert r.reasons[:1] == ([] if reason is None else [reason])


def test_the_strong_joins_are_nine_to_one_or_better():
    # A join's cost is minus the log of its odds: one microtubule against two.
    at = -math.log(9.0)
    pairs = [(1, 1, at), (2, 2, at + 1e-6), (3, 3, -5.0), (4, 4, -0.1)]
    assert [a for a, _, _ in qc.strong_joins(pairs)] == [1, 3]
