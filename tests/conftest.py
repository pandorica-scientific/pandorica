# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Shared pytest fixtures: the real dataset's spatial graphs (``section_graphs``) and the case
bundle's demo stack and runs (from ``tests/share_helpers.py``).

Tests must run green without the C.elegans dataset (CI has no data): a test that needs it is
marked ``@pytest.mark.data`` and skipped when it is absent. Only the dataset's spatial graphs
are read; its multi-GB ``.rec`` volumes are never opened in tests.
"""

import os
from glob import glob
from os.path import isdir, join, basename

import numpy as np
import pytest

from pandorica.share import capture

# The case bundle's demo stack and its two session runs (``pandorica stitch --share``).
from tests.share_helpers import plain_case, share_demo, shared_case  # noqa: F401

# --------------------------------------------------------------------------- #
# Dataset discovery
# --------------------------------------------------------------------------- #
# sec09–13 dual-axis plastic-ET spatial graphs. Point PANDORICA_TEST_DATA at the
# C.elegans_FemalePN folder. CI leaves it unset → data-marked tests skip cleanly.
DATA_DIR = os.environ.get("PANDORICA_TEST_DATA", "")


def pytest_configure(config):
    """Register custom markers so unknown-marker warnings don't fail CI."""
    config.addinivalue_line(
        "markers",
        "data: test requires the C.elegans_FemalePN dataset (skipped if absent)",
    )


@pytest.fixture(scope="session", autouse=True)
def real_boxes_share():
    """The share of the volume a bundle's full-resolution boxes may hold, as users have it.

    The demo stacks are so small that their boxes, in whole chunks, cover them and more, so the
    tests run without that limit; the test of the limit itself sets this value back."""
    real = capture.BOXES_SHARE
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(capture, "BOXES_SHARE", 1000.0)
        yield real


# The slowest files are collected first. On several cores (CI: ``pytest -n auto --dist loadfile
# --no-loadscope-reorder``) whole files are handed to the workers in collection order, so the
# slowest start first, one on each worker, and do not end up together on one (by default
# pytest-xdist orders files by their number of tests). Serial times on 1.18.1, seconds:
# share_replay 36, share_replay_inverted 34, parallel 21, share_run 21, share_stitched 14.
# On four workers the suite took 71 s with this order and 87-89 s without it. The order
# within a file, and of the other files, is kept.
_SLOW_FIRST = (
    "test_share_replay.py",
    "test_share_replay_inverted.py",
    "test_parallel.py",
    "test_share_run.py",
    "test_share_stitched.py",
)


def pytest_collection_modifyitems(items):
    rank = {name: i for i, name in enumerate(_SLOW_FIRST)}
    items.sort(key=lambda item: rank.get(item.path.name, len(rank)))  # a stable sort


def _data_available() -> bool:
    return isdir(DATA_DIR) and len(_spatial_graph_paths()) > 0


def _spatial_graph_paths():
    """Sorted sec09–13 spatial-graph .am paths (volumes are NOT touched)."""
    return sorted(glob(join(DATA_DIR, "*_spatialGraph.am")))


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def section_graphs() -> "dict[str, np.ndarray]":
    """
    Load the sec09–13 spatial graphs as ``{section_name: [N, 4]}`` arrays of
    ``[id, x, y, z]``. Skips the whole test if the dataset is unavailable.

    Loads graphs only — ``ImportDataFromAmira`` is called with the spatial-graph
    path alone, so the multi-GB volume is never read.
    """
    if not _data_available():
        pytest.skip(f"dataset not found at {DATA_DIR or '<unset>'} (set PANDORICA_TEST_DATA)")

    from pandorica.io.amira import read_segmented_points

    graphs = {}
    for path in _spatial_graph_paths():
        name = basename(path).replace("_spatialGraph.am", "")
        coords = read_segmented_points(path)
        if coords is not None and len(coords) > 0:
            graphs[name] = np.asarray(coords)
    if not graphs:
        pytest.skip("no non-empty spatial graphs found in dataset")
    return graphs
