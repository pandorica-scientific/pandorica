# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
File-format I/O for pandorica.

Format-level readers and writers shared across the project, kept apart from
domain-specific data models (the stitcher's :class:`pandorica.stitch.dataset
.Dataset`, etc.). Sub-modules:

* :mod:`pandorica.io.amira` — AmiraMesh ``.am`` image lattices (every image
  type) and spatial graphs (ASCII + binary, read + write), plus the folder scan
  that pairs volumes with graphs.
* :mod:`pandorica.io.mrc` — MRC volumes, read and written without a library.
* :mod:`pandorica.io.tiff` — TIFF stacks, read page by page (OpenCV).
* :mod:`pandorica.io.imod` — IMOD binary models, read and written, and the
  checks that a model was drawn on a given volume.
* :mod:`pandorica.io.volume` — the reader for a file by its extension, and the
  check of graph points against a volume.

Import the specific reader/writer you need rather than star-importing, to
keep the package's import-time cost bounded:

    from pandorica.io.amira import read_amira_volume, write_spatial_graph
"""
