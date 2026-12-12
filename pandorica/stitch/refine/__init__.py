# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Track clean-up (``--refine-tracks``): exact copies, very short pieces, pieces lying on
another, tracing breaks, joins across a missing section and small jerks along the traces.

The functions work on point arrays and change nothing they are given. This file imports
nothing, so the join decision can use the shared geometry without an import cycle.
"""
