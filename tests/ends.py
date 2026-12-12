# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Build ``FaceEnds`` from a short list of end records, for writing test cases by hand."""

import numpy as np

from pandorica.stitch.matching.mt_endpoints import FaceEnds


def ends(records) -> FaceEnds:
    """``FaceEnds`` from dicts ``{id, pos, dir}`` with optional ``end`` and ``zgap`` (0)."""
    records = list(records)
    if not records:
        return FaceEnds.empty()
    return FaceEnds(
        np.array([r["id"] for r in records], np.int64),
        np.array([r.get("end", 0) for r in records], np.int8),
        np.array([np.asarray(r["pos"], float) for r in records]),
        np.array([np.asarray(r["dir"], float) for r in records]),
        np.array([float(r.get("zgap", 0.0)) for r in records]),
    )
