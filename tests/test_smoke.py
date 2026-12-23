# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Smoke test of the real dataset: skipped without the C.elegans dataset (``PANDORICA_TEST_DATA``).
"""

import pytest


@pytest.mark.data
def test_dataset_graphs_load(section_graphs):
    """When the dataset is present, graphs load as [N, 4]."""
    assert len(section_graphs) >= 1
    for name, coords in section_graphs.items():
        assert coords.ndim == 2 and coords.shape[1] == 4, name
