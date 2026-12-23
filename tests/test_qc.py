# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Tests for the per-interface QC certificate (``qc.py``)."""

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
