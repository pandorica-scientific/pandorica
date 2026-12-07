# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Smoke tests — confirm the package imports and the test harness is wired.
These run green with or without the C.elegans dataset.
"""

import numpy as np
import pytest


def test_package_imports():
    """The package and its core reusables import cleanly."""
    import pandorica.io.amira  # noqa: F401
    from pandorica.stitch.matching.mt_endpoints import face_endpoints  # noqa: F401


def test_rng_is_seeded(rng):
    """The seeded RNG fixture is deterministic."""
    a = rng.random(5)
    other = np.random.default_rng(1729).random(5)
    assert np.allclose(a, other)


@pytest.mark.data
def test_dataset_graphs_load(section_graphs):
    """When the dataset is present, graphs load as [N, 4]."""
    assert len(section_graphs) >= 1
    for name, coords in section_graphs.items():
        assert coords.ndim == 2 and coords.shape[1] == 4, name
