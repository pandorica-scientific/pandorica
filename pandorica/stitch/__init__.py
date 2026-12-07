# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Serial-section tomogram stitcher (MT-based, with image-only fallback).

This is the self-contained stitching core. The headless entry point is
``run_stitch``; the napari plugin in ``pandorica.napari`` is a thin UI that
calls into here and can be removed without affecting the CLI.

Layout:
    cli           headless ``run_stitch`` orchestration + reporting
    dataset       serial-section data model (``Dataset``, ``Section``,
                  ``load_dataset``); format-level Amira I/O lives in
                  ``pandorica.io.amira``.
    stitch        result accessors + stitched-output export (``export_stitched``)
    image_pose    image-only coarse poses (no-MT fallback)
    image_warp    image-fill residual warps for MT-free regions
    geometry      pose <-> pixel math
    match         image block-matching metrics
    accel         GPU/CPU device selection
    coarse/       coarse rotation search (CPD, sweep, hybrid)
    matching/     boundary ends (mt_endpoints), search matcher + join decision (matcher)
    transform/    rigid solve, guarded TPS warp, slice applier, diagnostics
    pipeline/     core.register_section_stack (engine), stitcher.stitch_sections
                  (full pipeline), QC
"""
